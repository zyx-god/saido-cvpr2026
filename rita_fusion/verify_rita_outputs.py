from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from .precompute_scores import build_rita_transform
from .rita_model import load_rita_model
from .rita_process import rita_process_stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify frozen RITA output contracts and parity with the released "
            "AutoregressiveMaskGenerator."
        )
    )
    parser.add_argument("--rita-ckpt", required=True)
    parser.add_argument("--image", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--eos-ratio", type=float, default=0.9)
    parser.add_argument("--max-mask-mismatch-pixels", type=int, default=0)
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


@torch.no_grad()
def official_reference_generate(
    model: torch.nn.Module,
    image: torch.Tensor,
    *,
    max_steps: int,
) -> list[torch.Tensor]:
    """Per-sample loop copied from the released test.py generator semantics."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected one image tensor (3, H, W), got {tuple(image.shape)}")
    model.eval()
    height, width = image.shape[-2:]
    padding_id = int(model.num_classes) - 1
    eos_id = int(model.eos_token_id)
    current_mask = torch.full(
        (height, width), padding_id, dtype=torch.long, device=image.device
    )
    iter_value = 0.0
    generated: list[torch.Tensor] = []
    for _ in range(max_steps):
        iter_channel = torch.full(
            (height, width), iter_value, dtype=torch.float32, device=image.device
        )
        input_tensor = torch.cat(
            [image, current_mask.float().unsqueeze(0), iter_channel.unsqueeze(0)],
            dim=0,
        ).unsqueeze(0)
        logits = model(input_tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0)
        generated.append(pred_mask)
        if torch.all(pred_mask == eos_id):
            break
        current_mask = pred_mask
        iter_value += 1.0
    return generated


def select_reference_localization_step(
    masks: Sequence[torch.Tensor],
    *,
    eos_id: int,
    eos_ratio: float,
) -> tuple[int, list[float]]:
    """Select the step before the first EOS-ratio hit, with a nonnegative fallback."""
    eos_fractions = [
        float((mask == eos_id).float().mean().item()) for mask in masks
    ]
    for index, fraction in enumerate(eos_fractions):
        if fraction >= eos_ratio:
            return (max(index - 1, 0), eos_fractions)
    return (len(masks) - 1, eos_fractions)


def official_processed_mask(
    target_mask: torch.Tensor, *, num_classes: int
) -> torch.Tensor:
    """Mirror the processed_mask conversion in the released test.py loop."""
    padding_id = num_classes - 1
    unique_values = torch.unique(target_mask)
    unique_values = unique_values[unique_values != padding_id]
    max_value = unique_values.max() if unique_values.numel() > 0 else None
    if max_value is not None and bool(max_value):
        return torch.where(
            target_mask == max_value,
            torch.zeros_like(target_mask),
            torch.ones_like(target_mask),
        )
    return torch.ones_like(target_mask)


def make_overlay(
    image_path: Path, binary_mask: torch.Tensor, output_path: Path
) -> None:
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    array = np.asarray(original, dtype=np.float32).copy()
    mask_image = Image.fromarray(
        (binary_mask.cpu().numpy() * 255).astype(np.uint8)
    )
    resized = mask_image.resize(original.size, Image.Resampling.NEAREST)
    mask_array = np.asarray(resized, dtype=np.uint8) > 0
    red = np.array([232.0, 55.0, 55.0], dtype=np.float32)
    array[mask_array] = 0.45 * red + 0.55 * array[mask_array]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(output_path)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if not 0.0 < args.eos_ratio <= 1.0:
        raise ValueError("--eos-ratio must be in (0, 1]")
    if args.max_mask_mismatch_pixels < 0:
        raise ValueError("--max-mask-mismatch-pixels must be non-negative")

    device = resolve_device(args.device)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = [Path(path).resolve() for path in args.image]
    for image_path in image_paths:
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")

    model = load_rita_model(args.rita_ckpt, device)
    transform = build_rita_transform()
    images = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            images.append(transform(image.convert("RGB")))
    batch_images = torch.stack(images).to(device)

    stats = rita_process_stats(
        model,
        batch_images,
        max_steps=args.max_steps,
        eos_ratio=args.eos_ratio,
        amp=False,
        return_step_raw=True,
    )

    expected_shape = (len(images), *images[0].shape[-2:])
    class_mask = stats["localization_class_mask"].cpu()
    binary_mask = stats["localization_mask"].cpu()
    checks: dict[str, bool] = {
        "localization_class_mask_shape": tuple(class_mask.shape) == expected_shape,
        "localization_class_mask_dtype": class_mask.dtype == torch.uint8,
        "localization_class_mask_values": bool(
            torch.isin(
                class_mask,
                torch.arange(int(model.num_classes), dtype=torch.uint8),
            ).all()
        ),
        "localization_mask_shape": tuple(binary_mask.shape) == expected_shape,
        "localization_mask_dtype": binary_mask.dtype == torch.uint8,
        "localization_mask_binary": bool(
            torch.isin(binary_mask, torch.tensor([0, 1], dtype=torch.uint8)).all()
        ),
        "localization_mask_matches_class_zero": bool(
            torch.equal(binary_mask, (class_mask == 0).to(torch.uint8))
        ),
        "localization_step_range": bool(
            (
                (stats["localization_step"] >= 0)
                & (stats["localization_step"] < args.max_steps)
            ).all()
        ),
        "steps_taken_range": bool(
            ((stats["steps_taken"] >= 1) & (stats["steps_taken"] <= args.max_steps)).all()
        ),
        "localization_tamper_ratio_matches_mask": bool(
            torch.allclose(
                stats["localization_tamper_ratio"].float(),
                binary_mask.float().mean(dim=(1, 2)),
                atol=1e-6,
            )
        ),
    }
    probability_fields = (
        "p_tamper_mean",
        "p_tamper_p95",
        "p_tamper_max",
        "tamper_ratio",
        "localization_tamper_ratio",
    )
    for field in probability_fields:
        values = stats[field]
        checks[f"{field}_finite_bounded"] = bool(
            torch.isfinite(values).all()
            and (values >= 0).all()
            and (values <= 1).all()
        )

    sample_reports: list[dict[str, object]] = []
    total_mismatch_pixels = 0
    total_official_processed_mask_mismatch_pixels = 0
    all_reference_sequences_exact = True
    all_reference_localization_exact = True
    all_official_processed_masks_match = True

    for index, image_path in enumerate(image_paths):
        reference_masks = official_reference_generate(
            model, images[index].to(device), max_steps=args.max_steps
        )
        reference_step, eos_fractions = select_reference_localization_step(
            reference_masks,
            eos_id=int(model.eos_token_id),
            eos_ratio=args.eos_ratio,
        )
        reference_localization = reference_masks[reference_step].to(
            "cpu", torch.uint8
        )
        observed_steps = int(stats["steps_taken"][index].item())
        sequence_length_matches = len(reference_masks) == observed_steps
        mismatch_pixels = 0
        sequence_matches = sequence_length_matches
        if sequence_length_matches:
            for step, reference_mask in enumerate(reference_masks):
                observed_mask = stats["step_masks"][step][index]
                if not torch.equal(
                    observed_mask, reference_mask.cpu().to(torch.uint8)
                ):
                    reference = reference_mask.cpu().to(torch.uint8)
                    mismatch_pixels += int((observed_mask != reference).sum().item())
                    sequence_matches = False

        localization_matches = bool(
            torch.equal(class_mask[index], reference_localization)
            and int(stats["localization_step"][index].item()) == reference_step
        )
        processed_mask = official_processed_mask(
            reference_localization, num_classes=int(model.num_classes)
        )
        processed_matches = bool(
            torch.equal(processed_mask, binary_mask[index].long())
        )
        processed_mismatch_pixels = int(
            (processed_mask != binary_mask[index].long()).sum().item()
        )

        total_mismatch_pixels += mismatch_pixels
        total_official_processed_mask_mismatch_pixels += processed_mismatch_pixels
        all_reference_sequences_exact &= sequence_matches
        all_reference_localization_exact &= localization_matches
        all_official_processed_masks_match &= processed_matches

        make_overlay(
            image_path,
            binary_mask[index],
            output_dir / "overlays" / f"{index:03d}_tamper_overlay.png",
        )
        Image.fromarray(
            (class_mask[index].cpu().numpy() * 85).astype(np.uint8)
        ).save(output_dir / "overlays" / f"{index:03d}_class_mask.png")
        sample_reports.append(
            {
                "image": str(image_path),
                "steps_taken": observed_steps,
                "reference_steps_taken": len(reference_masks),
                "steps_to_eos": int(stats["steps_to_eos"][index].item()),
                "steps_to_all_eos": int(stats["steps_to_all_eos"][index].item()),
                "localization_step": int(stats["localization_step"][index].item()),
                "reference_localization_step": reference_step,
                "eos_fractions": eos_fractions,
                "localization_tamper_ratio": float(
                    stats["localization_tamper_ratio"][index].item()
                ),
                "reference_mask_sequence_exact": sequence_matches,
                "reference_mask_mismatch_pixels": mismatch_pixels,
                "reference_localization_exact": localization_matches,
                "official_processed_mask_matches_binary": processed_matches,
                "official_processed_mask_mismatch_pixels": processed_mismatch_pixels,
            }
        )

    checks["reference_mask_sequences_exact"] = all_reference_sequences_exact
    checks["reference_localization_exact"] = all_reference_localization_exact
    checks["mask_mismatch_within_limit"] = (
        total_mismatch_pixels <= args.max_mask_mismatch_pixels
    )
    checks["official_processed_masks_match_binary"] = all_official_processed_masks_match
    verification_passed = all(checks.values())

    report = {
        "verification_passed": verification_passed,
        "checkpoint": str(Path(args.rita_ckpt).resolve()),
        "device": str(device),
        "max_steps": args.max_steps,
        "eos_ratio": args.eos_ratio,
        "max_mask_mismatch_pixels": args.max_mask_mismatch_pixels,
        "total_reference_mask_mismatch_pixels": total_mismatch_pixels,
        "total_official_processed_mask_mismatch_pixels": (
            total_official_processed_mask_mismatch_pixels
        ),
        "checks": checks,
        "samples": sample_reports,
        "notes": {
            "generator_stop": "all pixels equal EOS",
            "localization_selection": (
                "step before first observed mask with EOS fraction >= eos_ratio, "
                "clamped to step 0 if the first hit is step 0; otherwise the last "
                "observed mask"
            ),
            "binary_localization_mask": "1 where selected class mask equals 0 (tampered)",
            "official_mask_comparison": (
                "Per-sample conversion mirrors the processed_mask expression in "
                "RITA test.py and is included in global verification."
            ),
        },
    }
    report_path = output_dir / "rita_output_verification.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(
        output_dir / "rita_aux_masks.npz",
        localization_class_mask=class_mask.numpy(),
        localization_mask=binary_mask.numpy(),
        localization_step=stats["localization_step"].cpu().numpy(),
        p_tamper_mean=stats["p_tamper_mean"].cpu().numpy(),
        p_tamper_p95=stats["p_tamper_p95"].cpu().numpy(),
        p_tamper_max=stats["p_tamper_max"].cpu().numpy(),
        tamper_ratio=stats["tamper_ratio"].cpu().numpy(),
        localization_tamper_ratio=stats["localization_tamper_ratio"].cpu().numpy(),
    )
    print(json.dumps(report["checks"], indent=2))
    print(f"[saved] {report_path}")
    if not verification_passed:
        raise RuntimeError("RITA output verification failed; inspect the JSON report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
