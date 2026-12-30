from __future__ import annotations

import math
from typing import Any

import torch

from .rita_model import RITA


PROCESS_SCALAR_FIELDS = (
    "p_tamper_mean",
    "p_tamper_p95",
    "p_tamper_max",
    "tamper_ratio",
    "entropy",
    "spatial_entropy",
    "localization_step",
    "localization_tamper_ratio",
    "steps_taken",
    "steps_to_eos",
    "reached_eos",
    "steps_to_all_eos",
    "reached_all_eos",
    "final_eos_frac",
    "step_mask_iou",
    "p_tamper_mean_across_steps",
    "p_tamper_p95_max_across_steps",
    "p_tamper_max_across_steps",
    "tamper_ratio_mean_across_steps",
    "entropy_mean_across_steps",
    "spatial_entropy_mean_across_steps",
    "p_tamper_mean_delta_last_vs_step0",
)

PROCESS_STEP_FIELDS = (
    "p_tamper_mean_step{step}",
    "p_tamper_p95_step{step}",
    "p_tamper_max_step{step}",
    "tamper_ratio_step{step}",
    "entropy_step{step}",
    "spatial_entropy_step{step}",
    "eos_frac_step{step}",
)

PROCESS_STEP_SOURCES = (
    ("p_tamper_mean_step{step}", "step_p_tamper_mean"),
    ("p_tamper_p95_step{step}", "step_p_tamper_p95"),
    ("p_tamper_max_step{step}", "step_p_tamper_max"),
    ("tamper_ratio_step{step}", "step_tamper_ratio"),
    ("entropy_step{step}", "step_entropy"),
    ("spatial_entropy_step{step}", "step_spatial_entropy"),
    ("eos_frac_step{step}", "step_eos_frac"),
)


def rita_process_feature_names(max_steps: int) -> list[str]:
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    names = list(PROCESS_SCALAR_FIELDS)
    for step in range(max_steps):
        names.extend(template.format(step=step) for template in PROCESS_STEP_FIELDS)
    return names


def _normalized_class_entropy(probabilities: torch.Tensor) -> torch.Tensor:
    safe = probabilities.clamp_min(1e-12)
    entropy = -(probabilities * safe.log()).sum(dim=1).mean(dim=(1, 2))
    return (entropy / math.log(probabilities.shape[1])).clamp(0.0, 1.0)


def _normalized_spatial_entropy(p_tamper: torch.Tensor) -> torch.Tensor:
    flat = p_tamper.flatten(1)
    total = flat.sum(dim=1, keepdim=True)
    uniform = torch.full_like(flat, 1.0 / flat.shape[1])
    distribution = torch.where(total > 0, flat / total.clamp_min(1e-12), uniform)
    entropy = -(distribution * distribution.clamp_min(1e-12).log()).sum(dim=1)
    return (entropy / math.log(flat.shape[1])).clamp(0.0, 1.0)


def _binary_tamper_iou(
    current_tamper: torch.Tensor, previous_tamper: torch.Tensor
) -> torch.Tensor:
    intersection = (current_tamper & previous_tamper).sum(dim=(1, 2)).float()
    union = (current_tamper | previous_tamper).sum(dim=(1, 2)).float()
    return torch.where(
        union > 0,
        intersection / union.clamp_min(1.0),
        torch.ones_like(intersection),
    )


def _masked_step_mean(values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(values)
    return torch.where(observed, values, zero).sum(dim=1) / observed.sum(
        dim=1
    ).clamp_min(1)


def _masked_step_max(values: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    lowest = torch.full_like(values, float("-inf"))
    return torch.where(observed, values, lowest).amax(dim=1)


@torch.no_grad()
def rita_process_stats(
    model: RITA,
    images: torch.Tensor,
    *,
    max_steps: int = 3,
    eos_ratio: float = 0.9,
    amp: bool = True,
    return_step_raw: bool = False,
) -> dict[str, Any]:
    """Run frozen RITA with the official autoregressive state transitions.

    Class semantics follow ``balanced_data.py``: 0=tampered, 1=real, 2=EOS,
    3=padding. Generation follows the official generator in ``test.py`` and
    stops only when every pixel is EOS. ``eos_ratio`` is used only for the
    official evaluation target-mask selection: choose the step before the first
    observed mask with EOS fraction >= ``eos_ratio``, or the last observed mask
    when no such step exists.

    ``steps_to_eos`` tracks the first ``eos_ratio`` threshold step, while
    ``steps_to_all_eos`` tracks the official all-EOS generator stop. Entropy and
    ``step_mask_iou`` are analysis diagnostics, not published RITA metrics.
    """
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not 0.0 < eos_ratio <= 1.0:
        raise ValueError("eos_ratio must be in (0, 1]")
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"Expected images with shape (B, 3, H, W), got {tuple(images.shape)}"
        )

    model.eval()
    batch, _, height, width = images.shape
    device = images.device
    eos_id = int(model.eos_token_id)
    pad_id = int(model.num_classes) - 1
    use_amp = amp and device.type == "cuda"

    current_mask = torch.full(
        (batch, height, width), float(pad_id), dtype=torch.float32, device=device
    )
    active = torch.ones(batch, dtype=torch.bool, device=device)
    steps_taken = torch.zeros(batch, dtype=torch.long, device=device)
    steps_to_eos = torch.full(
        (batch,), max_steps + 1, dtype=torch.long, device=device
    )
    reached_eos = torch.zeros(batch, dtype=torch.bool, device=device)
    steps_to_all_eos = torch.full(
        (batch,), max_steps + 1, dtype=torch.long, device=device
    )
    reached_all_eos = torch.zeros(batch, dtype=torch.bool, device=device)
    final_eos_frac = torch.zeros(batch, dtype=torch.float32, device=device)
    step_observed = torch.zeros(batch, max_steps, dtype=torch.bool, device=device)
    step_eos_frac = torch.full(
        (batch, max_steps), float("nan"), dtype=torch.float32, device=device
    )
    step_masks = torch.zeros(
        (batch, max_steps, height, width), dtype=torch.uint8, device=device
    )
    step_values = {
        name: torch.full(
            (batch, max_steps), float("nan"), dtype=torch.float32, device=device
        )
        for name in (
            "p_tamper_mean",
            "p_tamper_p95",
            "p_tamper_max",
            "tamper_ratio",
            "entropy",
            "spatial_entropy",
        )
    }
    iou_sum = torch.zeros(batch, dtype=torch.float32, device=device)
    iou_count = torch.zeros(batch, dtype=torch.float32, device=device)
    previous_tamper = torch.zeros(
        (batch, height, width), dtype=torch.bool, device=device
    )
    has_previous = torch.zeros(batch, dtype=torch.bool, device=device)
    raw_logits: list[torch.Tensor] = []
    raw_masks: list[torch.Tensor] = []

    for step in range(max_steps):
        iter_channel = torch.full(
            (batch, height, width), float(step), dtype=torch.float32, device=device
        )
        packed = torch.cat(
            [images, current_mask.unsqueeze(1), iter_channel.unsqueeze(1)], dim=1
        )
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(packed)
        logits = logits.float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"RITA produced non-finite logits at step {step}")
        if logits.ndim != 4 or logits.shape[1] != int(model.num_classes):
            raise ValueError(f"Unexpected RITA logits shape: {tuple(logits.shape)}")

        probabilities = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
        p_tamper = probabilities[:, 0]
        flat_tamper = p_tamper.flatten(1)
        step_metrics = {
            "p_tamper_mean": p_tamper.mean(dim=(1, 2)),
            "p_tamper_p95": torch.quantile(flat_tamper, 0.95, dim=1),
            "p_tamper_max": flat_tamper.amax(dim=1),
            "tamper_ratio": (pred == 0).float().mean(dim=(1, 2)),
            "entropy": _normalized_class_entropy(probabilities),
            "spatial_entropy": _normalized_spatial_entropy(p_tamper),
        }
        eos_frac = (pred == eos_id).float().mean(dim=(1, 2))
        finite_values = [eos_frac, *step_metrics.values()]
        if not all(torch.isfinite(value[active]).all() for value in finite_values):
            raise FloatingPointError(
                f"RITA produced non-finite summaries at step {step}"
            )

        for name, values in step_metrics.items():
            step_values[name][active, step] = values[active]
        step_eos_frac[active, step] = eos_frac[active]
        step_masks[active, step] = pred[active].to(torch.uint8)
        step_observed[active, step] = True
        steps_taken[active] = step + 1
        final_eos_frac[active] = eos_frac[active]

        ratio_reached_now = active & (eos_frac >= eos_ratio)
        newly_reached_ratio = ratio_reached_now & (~reached_eos)
        reached_eos[ratio_reached_now] = True
        steps_to_eos[newly_reached_ratio] = step + 1
        all_eos_now = active & (pred == eos_id).all(dim=(1, 2))
        reached_all_eos[all_eos_now] = True
        steps_to_all_eos[all_eos_now] = step + 1
        current_tamper = pred == 0

        # Diagnostic only: compare consecutive tamper predictions before the
        # official EOS-ratio threshold used for target-mask selection.
        iou_mask = active & (~ratio_reached_now) & has_previous
        if bool(iou_mask.any()):
            iou = _binary_tamper_iou(
                current_tamper[iou_mask], previous_tamper[iou_mask]
            )
            iou_sum[iou_mask] += iou
            iou_count[iou_mask] += 1.0

        previous_keep = active & (~ratio_reached_now)
        previous_tamper[previous_keep] = current_tamper[previous_keep]
        has_previous[previous_keep] = True

        # Official test.py generator: only an all-EOS prediction stops a sample.
        keep_going = active & (~all_eos_now)

        if return_step_raw:
            raw_logits.append(logits.detach().cpu())
            raw_masks.append(pred.detach().to(device="cpu", dtype=torch.uint8))

        active = keep_going
        if not bool(active.any()):
            break
        current_mask[active] = pred[active].float()

    observed_cpu = step_observed.cpu()
    step_values_cpu = {
        name: values.cpu() for name, values in step_values.items()
    }
    step_eos_cpu = step_eos_frac.cpu()
    for name, values in step_values_cpu.items():
        if not torch.isfinite(values[observed_cpu]).all():
            raise FloatingPointError(f"RITA produced non-finite {name} values")
    if not torch.isfinite(step_eos_cpu[observed_cpu]).all():
        raise FloatingPointError("RITA produced non-finite EOS values")

    steps_taken_cpu = steps_taken.cpu()
    localization_steps = (steps_taken_cpu - 1).clamp_min(0)
    for index in range(batch):
        ratio_hits = observed_cpu[index] & (step_eos_cpu[index] >= eos_ratio)
        hit_indices = torch.nonzero(ratio_hits, as_tuple=False).flatten()
        if hit_indices.numel() > 0:
            first_hit = int(hit_indices[0].item())
            localization_steps[index] = max(first_hit - 1, 0)
    selected_indices = localization_steps.unsqueeze(1)
    localization_class_mask = step_masks.cpu().gather(
        1, selected_indices[:, :, None, None].expand(-1, 1, height, width)
    ).squeeze(1)
    localization_mask = (localization_class_mask == 0).to(torch.uint8)
    localization_tamper_ratio = localization_mask.float().mean(dim=(1, 2))
    last_indices = (steps_taken_cpu - 1).unsqueeze(1)
    p_mean_last = step_values_cpu["p_tamper_mean"].gather(
        1, last_indices
    ).squeeze(1)
    iou_mean = torch.where(
        iou_count.cpu() > 0,
        iou_sum.cpu() / iou_count.cpu().clamp_min(1.0),
        torch.ones(batch, dtype=torch.float32),
    )

    result: dict[str, Any] = {
        "p_tamper_mean": step_values_cpu["p_tamper_mean"][:, 0],
        "p_tamper_p95": step_values_cpu["p_tamper_p95"][:, 0],
        "p_tamper_max": step_values_cpu["p_tamper_max"][:, 0],
        "tamper_ratio": step_values_cpu["tamper_ratio"][:, 0],
        "entropy": step_values_cpu["entropy"][:, 0],
        "spatial_entropy": step_values_cpu["spatial_entropy"][:, 0],
        "localization_step": localization_steps,
        "localization_tamper_ratio": localization_tamper_ratio,
        "steps_taken": steps_taken_cpu,
        "steps_to_eos": steps_to_eos.cpu(),
        "reached_eos": reached_eos.cpu(),
        "steps_to_all_eos": steps_to_all_eos.cpu(),
        "reached_all_eos": reached_all_eos.cpu(),
        "final_eos_frac": final_eos_frac.cpu(),
        "localization_class_mask": localization_class_mask,
        "localization_mask": localization_mask,
        "step_mask_iou": iou_mean,
        "p_tamper_mean_across_steps": _masked_step_mean(
            step_values_cpu["p_tamper_mean"], observed_cpu
        ),
        "p_tamper_p95_max_across_steps": _masked_step_max(
            step_values_cpu["p_tamper_p95"], observed_cpu
        ),
        "p_tamper_max_across_steps": _masked_step_max(
            step_values_cpu["p_tamper_max"], observed_cpu
        ),
        "tamper_ratio_mean_across_steps": _masked_step_mean(
            step_values_cpu["tamper_ratio"], observed_cpu
        ),
        "entropy_mean_across_steps": _masked_step_mean(
            step_values_cpu["entropy"], observed_cpu
        ),
        "spatial_entropy_mean_across_steps": _masked_step_mean(
            step_values_cpu["spatial_entropy"], observed_cpu
        ),
        "p_tamper_mean_delta_last_vs_step0": (
            p_mean_last - step_values_cpu["p_tamper_mean"][:, 0]
        ),
        "step_p_tamper_mean": step_values_cpu["p_tamper_mean"],
        "step_p_tamper_p95": step_values_cpu["p_tamper_p95"],
        "step_p_tamper_max": step_values_cpu["p_tamper_max"],
        "step_tamper_ratio": step_values_cpu["tamper_ratio"],
        "step_entropy": step_values_cpu["entropy"],
        "step_spatial_entropy": step_values_cpu["spatial_entropy"],
        "step_eos_frac": step_eos_cpu,
        "step_observed": observed_cpu,
    }
    for field in PROCESS_SCALAR_FIELDS:
        if field not in result:
            raise AssertionError(f"Missing process summary field: {field}")
        value = result[field]
        if value.dtype == torch.bool:
            value = value.float()
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"RITA produced non-finite process field {field}")
    if return_step_raw:
        result["step_logits"] = raw_logits
        result["step_masks"] = raw_masks
    return result


def rita_process_row(
    stats: dict[str, Any], offset: int, max_steps: int
) -> dict[str, float | int | None]:
    row: dict[str, float | int | None] = {}
    for field in PROCESS_SCALAR_FIELDS:
        value = stats[field][offset].item()
        if field in ("reached_eos", "reached_all_eos"):
            row[field] = int(bool(value))
        elif field in (
            "localization_step",
            "steps_taken",
            "steps_to_eos",
            "steps_to_all_eos",
        ):
            row[field] = int(value)
        else:
            row[field] = float(value)
    for step in range(max_steps):
        observed = bool(stats["step_observed"][offset, step].item())
        for output_name, source_name in PROCESS_STEP_SOURCES:
            row[output_name.format(step=step)] = (
                float(stats[source_name][offset, step].item()) if observed else None
            )
    return row
