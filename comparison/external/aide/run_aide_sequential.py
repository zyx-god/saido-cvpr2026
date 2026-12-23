from __future__ import annotations

import argparse
import io
import json
import math
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from comparison.run_internal import matrix_metrics, write_matrix_csv
from rita_fusion.data import SampleSpec, load_split_manifest

from .aide_model import (
    AIDEModel,
    aide_checkpoint_state_dict,
    aide_model,
    configure_aide_trainable,
    load_convnext_xxlarge_backbone,
    load_resnet50_backbone,
)
from .dct import DCTBaseRecModule


GENERATOR_COUNT = 9
RESIZE_SIZE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def resolve_amp(mode: str, device: torch.device) -> bool:
    if mode == "off":
        return False
    if mode == "on":
        if device.type != "cuda":
            raise ValueError("--amp on requires a CUDA device")
        return True
    return device.type == "cuda"


def autocast_context(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_resize_normalize() -> T.Compose:
    return T.Compose(
        [
            T.Resize((RESIZE_SIZE, RESIZE_SIZE)),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def jpeg_roundtrip(tensor: torch.Tensor, quality: int) -> torch.Tensor:
    image = T.ToPILImage()(tensor.clamp(0.0, 1.0))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as reloaded:
        return T.ToTensor()(reloaded.convert("RGB"))


def apply_training_perturbations(
    tensor: torch.Tensor,
    *,
    blur_prob: float,
    jpeg_prob: float,
) -> tuple[torch.Tensor, bool]:
    perturbed = False
    if blur_prob > 0 and random.random() < blur_prob:
        sigma = random.uniform(0.1, 3.0)
        tensor = T.GaussianBlur(kernel_size=(3, 3), sigma=sigma)(tensor)
        perturbed = True
    if jpeg_prob > 0 and random.random() < jpeg_prob:
        quality = random.randint(30, 100)
        tensor = jpeg_roundtrip(tensor, quality)
        perturbed = True
    return tensor, perturbed


class AIDECacheDataset(Dataset):
    def __init__(self, samples: Sequence[SampleSpec]) -> None:
        self.samples = list(samples)
        self.dct = DCTBaseRecModule()
        self.resize_normalize = build_resize_normalize()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        with Image.open(sample.full_path) as image:
            tensor = T.ToTensor()(image.convert("RGB"))
        raw_dct = torch.stack(self.dct(tensor), dim=0)
        tokens = self.resize_normalize(tensor)
        return raw_dct, tokens


class AIDEManifestDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SampleSpec],
        raw_dct_cache: torch.Tensor,
        cache_indices: Sequence[int],
        *,
        train: bool,
        blur_prob: float = 0.1,
        jpeg_prob: float = 0.1,
    ) -> None:
        self.samples = list(samples)
        self.cache_indices = list(cache_indices)
        if len(self.samples) != len(self.cache_indices):
            raise ValueError("samples and cache_indices must have equal length")
        self.raw_dct_cache = raw_dct_cache
        self.train = train
        self.blur_prob = blur_prob
        self.jpeg_prob = jpeg_prob
        self.dct = DCTBaseRecModule() if train else None
        self.resize_normalize = build_resize_normalize()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        cache_index = self.cache_indices[index]
        with Image.open(sample.full_path) as image:
            tensor = T.ToTensor()(image.convert("RGB"))
        perturbed = False
        if self.train:
            tensor, perturbed = apply_training_perturbations(
                tensor,
                blur_prob=self.blur_prob,
                jpeg_prob=self.jpeg_prob,
            )
        if perturbed:
            assert self.dct is not None
            raw_dct = torch.stack(self.dct(tensor), dim=0)
        else:
            raw_dct = self.raw_dct_cache[cache_index]
        dct_inputs = torch.stack(
            [self.resize_normalize(crop) for crop in raw_dct], dim=0
        )
        original = self.resize_normalize(tensor).unsqueeze(0)
        inputs = torch.cat([dct_inputs, original], dim=0)
        return (
            inputs,
            torch.tensor(int(sample.is_fake), dtype=torch.long),
            torch.tensor(int(cache_index), dtype=torch.long),
            torch.tensor(int(perturbed), dtype=torch.bool),
        )


def filter_generator(samples: Sequence[SampleSpec], generator_id: int) -> list[SampleSpec]:
    selected = [sample for sample in samples if sample.generator_id == generator_id]
    if not selected:
        raise ValueError(f"No samples found for generator {generator_id}")
    return selected


def generator_indices(
    samples: Sequence[SampleSpec], generator_id: int
) -> list[int]:
    return [
        index
        for index, sample in enumerate(samples)
        if sample.generator_id == generator_id
    ]


@torch.no_grad()
def precompute_frozen_caches(
    model: AIDEModel,
    samples: Sequence[SampleSpec],
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(
        AIDECacheDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    raw_chunks: list[torch.Tensor] = []
    projected_chunks: list[torch.Tensor] = []
    completed = 0
    for raw_dct, tokens in loader:
        tokens = tokens.to(device)
        with autocast_context(use_amp):
            projected = model.project_convnext(tokens)
        if not torch.isfinite(projected).all():
            raise FloatingPointError("AIDE ConvNeXt produced non-finite projected features")
        raw_chunks.append(raw_dct.float().cpu())
        projected_chunks.append(projected.float().cpu())
        completed += int(tokens.shape[0])
        if completed == len(samples) or completed % max(batch_size * 20, 1) == 0:
            print(f"[aide/cache] {label}: {completed}/{len(samples)}", flush=True)
    return torch.cat(raw_chunks, dim=0), torch.cat(projected_chunks, dim=0)


@torch.no_grad()
def evaluate_accuracy(
    model: AIDEModel,
    samples: Sequence[SampleSpec],
    cache_indices: Sequence[int],
    raw_dct_cache: torch.Tensor,
    projected_cache: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
) -> float:
    model.eval()
    model.openclip_convnext_xxl.eval()
    loader = DataLoader(
        AIDEManifestDataset(
            samples,
            raw_dct_cache,
            cache_indices,
            train=False,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    correct = 0
    total = 0
    for images, labels, projected_indices, _ in loader:
        images = images.to(device)
        cached_projected = projected_cache[projected_indices].to(device)
        with autocast_context(use_amp):
            logits = model(
                images,
                cached_projected=cached_projected,
                use_cached=torch.ones(
                    images.shape[0], dtype=torch.bool, device=device
                ),
            )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("AIDE produced non-finite logits during evaluation")
        predictions = logits.argmax(dim=1).cpu()
        targets = labels.cpu()
        correct += int((predictions == targets).sum().item())
        total += int(targets.numel())
    return float(correct / max(total, 1))


def evaluate_generators(
    model: AIDEModel,
    samples_by_generator: dict[int, list[SampleSpec]],
    indices_by_generator: dict[int, list[int]],
    generator_ids,
    raw_dct_cache: torch.Tensor,
    projected_cache: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
) -> dict[int, float]:
    return {
        generator_id: evaluate_accuracy(
            model,
            samples_by_generator[generator_id],
            indices_by_generator[generator_id],
            raw_dct_cache,
            projected_cache,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            use_amp=use_amp,
        )
        for generator_id in generator_ids
    }


def _grad_norm(parameters) -> torch.Tensor:
    norms = [
        parameter.grad.detach().norm()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.linalg.vector_norm(torch.stack(norms))


def _set_cosine_lr(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    lr = min_lr + (base_lr - min_lr) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def _restore_checkpoint_state(
    model: nn.Module, state: dict[str, torch.Tensor]
) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in state:
                parameter.copy_(state[name].to(device=parameter.device))
        for name, buffer in model.named_buffers():
            if name in state:
                buffer.copy_(state[name].to(device=buffer.device))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train AIDE sequentially over the same 9 SAIDO experiences."
    )
    parser.add_argument("--resnet-path", required=True)
    parser.add_argument("--convnext-path", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--captions-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--precompute-batch-size", type=int, default=4)
    parser.add_argument("--blur-prob", type=float, default=0.1)
    parser.add_argument("--jpeg-prob", type=float, default=0.1)
    parser.add_argument("--amp", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("epochs, batch-size and grad-accum must be positive")
    if args.val_every <= 0 or args.precompute_batch_size <= 0:
        raise ValueError("val-every and precompute-batch-size must be positive")
    if not 0.0 <= args.blur_prob <= 1.0 or not 0.0 <= args.jpeg_prob <= 1.0:
        raise ValueError("blur-prob and jpeg-prob must be in [0, 1]")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative")

    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = resolve_amp(args.amp, device)
    dataset_root = Path(args.dataset_root).resolve()
    captions_dir = Path(args.captions_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    checkpoint_dir = output_dir / "model"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_split_manifest(
        captions_dir, "train", dataset_root, verify_exists=True
    )
    val_samples = load_split_manifest(
        captions_dir, "val", dataset_root, verify_exists=True
    )
    test_samples = load_split_manifest(
        captions_dir, "test", dataset_root, verify_exists=True
    )

    model = aide_model(num_classes=2)
    resnet_metadata = load_resnet50_backbone(model, args.resnet_path)
    convnext_metadata = load_convnext_xxlarge_backbone(model, args.convnext_path)
    configure_aide_trainable(model)
    model.to(device)
    model.openclip_convnext_xxl.eval()
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise FloatingPointError("Non-finite AIDE parameter after loading backbones")
    trainable_params = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for parameter in trainable_params)

    log_lines: list[str] = []
    gradient_lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    log(
        "[aide] backbones loaded: "
        f"resnet_keys={resnet_metadata['loaded_keys']} "
        f"convnext_keys={convnext_metadata['loaded_keys']} "
        f"trainable_params={trainable_count} amp={use_amp}"
    )

    train_raw, train_projected = precompute_frozen_caches(
        model,
        train_samples,
        device=device,
        batch_size=args.precompute_batch_size,
        num_workers=args.num_workers,
        use_amp=use_amp,
        label="train",
    )
    val_raw, val_projected = precompute_frozen_caches(
        model,
        val_samples,
        device=device,
        batch_size=args.precompute_batch_size,
        num_workers=args.num_workers,
        use_amp=use_amp,
        label="val",
    )
    test_raw, test_projected = precompute_frozen_caches(
        model,
        test_samples,
        device=device,
        batch_size=args.precompute_batch_size,
        num_workers=args.num_workers,
        use_amp=use_amp,
        label="test",
    )
    log(
        f"[aide/cache] complete: train={len(train_samples)} "
        f"val={len(val_samples)} test={len(test_samples)}"
    )

    val_by_generator = {
        generator_id: filter_generator(val_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }
    test_by_generator = {
        generator_id: filter_generator(test_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }
    val_indices_by_generator = {
        generator_id: generator_indices(val_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }
    test_indices_by_generator = {
        generator_id: generator_indices(test_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }

    matrix = np.full((GENERATOR_COUNT, GENERATOR_COUNT), np.nan, dtype=np.float64)
    max_grad_norm_seen = 0.0
    skipped_grad_steps = 0

    for experience_id in range(GENERATOR_COUNT):
        configure_aide_trainable(model)
        trainable_params = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        current_samples = filter_generator(train_samples, experience_id)
        current_indices = generator_indices(train_samples, experience_id)
        generator = torch.Generator().manual_seed(args.seed + experience_id)
        training_loader = DataLoader(
            AIDEManifestDataset(
                current_samples,
                train_raw,
                current_indices,
                train=True,
                blur_prob=args.blur_prob,
                jpeg_prob=args.jpeg_prob,
            ),
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scaler = make_grad_scaler(use_amp)
        steps_per_epoch = math.ceil(len(training_loader) / args.grad_accum)
        total_steps = max(steps_per_epoch * args.epochs, 1)
        optimizer_step = 0
        consecutive_skipped_steps = 0
        best_val = -1.0
        best_state: dict[str, torch.Tensor] | None = None

        log(
            f"[aide] experience {experience_id}: "
            f"train={len(current_samples)} batches={len(training_loader)} "
            f"epochs={args.epochs} effective_batch="
            f"{args.batch_size * args.grad_accum}"
        )

        for epoch in range(args.epochs):
            model.train()
            model.openclip_convnext_xxl.eval()
            total_loss = 0.0
            total_samples = 0
            max_grad_epoch = 0.0
            epoch_skipped_grad_steps = 0
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

            for batch_index, (images, labels, projected_indices, perturbed) in enumerate(
                training_loader
            ):
                images = images.to(device)
                labels = labels.to(device)
                cached_projected = train_projected[projected_indices].to(device)
                use_cached = ~perturbed.to(device)
                with autocast_context(use_amp):
                    logits = model(
                        images,
                        cached_projected=cached_projected,
                        use_cached=use_cached,
                    )
                    loss = F.cross_entropy(
                        logits,
                        labels,
                        label_smoothing=args.label_smoothing,
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite AIDE loss at experience {experience_id}, "
                        f"epoch {epoch}, batch {batch_index}"
                    )

                group_start = (batch_index // args.grad_accum) * args.grad_accum
                group_size = min(
                    args.grad_accum, len(training_loader) - group_start
                )
                scaler.scale(loss / group_size).backward()
                accum_count += 1
                total_loss += float(loss.item()) * int(labels.numel())
                total_samples += int(labels.numel())

                is_boundary = (
                    accum_count == args.grad_accum
                    or batch_index + 1 == len(training_loader)
                )
                if not is_boundary:
                    continue

                lr = _set_cosine_lr(
                    optimizer,
                    optimizer_step,
                    total_steps,
                    args.lr,
                    args.min_lr,
                )
                if use_amp:
                    scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                        trainable_params, args.grad_clip
                    )
                else:
                    grad_norm_tensor = _grad_norm(trainable_params)
                if not torch.isfinite(grad_norm_tensor):
                    if not use_amp:
                        raise FloatingPointError(
                            f"Non-finite AIDE gradient at experience {experience_id}, "
                            f"epoch {epoch}, step {optimizer_step}"
                        )
                    skipped_grad_steps += 1
                    epoch_skipped_grad_steps += 1
                    consecutive_skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()
                    log(
                        f"[aide] skipped non-finite AMP gradient at experience "
                        f"{experience_id}, epoch {epoch}, step {optimizer_step}; "
                        f"new scale={scaler.get_scale():.1f}"
                    )
                    optimizer_step += 1
                    accum_count = 0
                    if consecutive_skipped_steps >= 16:
                        raise FloatingPointError(
                            "AIDE AMP failed to recover after 16 consecutive "
                            f"non-finite gradients at experience {experience_id}"
                        )
                    continue
                grad_norm = float(grad_norm_tensor.item())
                max_grad_epoch = max(max_grad_epoch, grad_norm)
                max_grad_norm_seen = max(max_grad_norm_seen, grad_norm)
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                accum_count = 0
                consecutive_skipped_steps = 0

            if any(
                not torch.isfinite(parameter).all() for parameter in trainable_params
            ):
                raise FloatingPointError(
                    f"Non-finite AIDE parameter at experience {experience_id}, "
                    f"epoch {epoch}"
                )

            train_loss = total_loss / max(total_samples, 1)
            gradient_lines.append(
                f"experience={experience_id} epoch={epoch + 1} "
                f"max_grad_norm={max_grad_epoch:.6f} lr={lr:.8f}"
                f" skipped={epoch_skipped_grad_steps}"
            )
            should_validate = (
                (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs
            )
            val_macro = float("nan")
            if should_validate:
                val_scores = evaluate_generators(
                    model,
                    val_by_generator,
                    val_indices_by_generator,
                    range(experience_id + 1),
                    val_raw,
                    val_projected,
                    device=device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    use_amp=use_amp,
                )
                val_macro = float(np.mean(list(val_scores.values())))
                if val_macro > best_val:
                    best_val = val_macro
                    best_state = aide_checkpoint_state_dict(model)
            message = (
                f"[aide] exp={experience_id} epoch={epoch + 1}/{args.epochs} "
                f"loss={train_loss:.4f}"
            )
            if should_validate:
                message += f" val_macro={val_macro:.4f}"
            log(message)

        if best_state is None:
            raise RuntimeError("AIDE validation did not produce a checkpoint state")
        _restore_checkpoint_state(model, best_state)
        model.eval()
        model.openclip_convnext_xxl.eval()
        test_scores = evaluate_generators(
            model,
            test_by_generator,
            test_indices_by_generator,
            range(GENERATOR_COUNT),
            test_raw,
            test_projected,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=use_amp,
        )
        for generator_id, value in test_scores.items():
            matrix[experience_id, generator_id] = value
        torch.save(
            aide_checkpoint_state_dict(model),
            checkpoint_dir / f"model_aide_time{experience_id:02d}.pth",
        )
        log(
            f"[aide] row {experience_id}: "
            + " ".join(
                f"{matrix[experience_id, j]:.4f}" for j in range(GENERATOR_COUNT)
            )
        )

    if not np.isfinite(matrix).all():
        raise RuntimeError("AIDE sequential training did not produce a complete 9x9 matrix")

    metrics = matrix_metrics(matrix)
    write_matrix_csv(output_dir / "matrix.csv", matrix)
    (output_dir / "training_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    (output_dir / "gradient_norms.txt").write_text(
        "\n".join(gradient_lines) + "\n", encoding="utf-8"
    )
    result = {
        "method": "aide_sequential",
        "metrics": metrics,
        "matrix": matrix.tolist(),
        "config": {
            "backbones": {
                "resnet50": "torchvision ImageNet-1K (conv1 reinitialized for 30 SRM channels)",
                "convnext": "OpenCLIP ConvNeXt-XXLarge trunk (frozen)",
                "resnet_metadata": resnet_metadata,
                "convnext_metadata": convnext_metadata,
                "convnext_projection_frozen": True,
            },
            "trainable_params": trainable_count,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "grad_clip": args.grad_clip,
            "max_grad_norm": max_grad_norm_seen,
            "skipped_nonfinite_grad_steps": skipped_grad_steps,
            "val_every": args.val_every,
            "optimizer": "AdamW",
            "scheduler": "per-optimizer-step cosine",
            "amp": use_amp,
            "augmentation": {
                "gaussian_blur_prob": args.blur_prob,
                "jpeg_prob": args.jpeg_prob,
            },
            "frozen_cache": (
                "Raw DCT crops and projected ConvNeXt features are cached for "
                "unperturbed samples; perturbed training samples are recomputed."
            ),
            "train_transform": "AIDE perturb + DCT + resize256 + ImageNet normalize",
            "eval_transform": "AIDE DCT + resize256 + ImageNet normalize",
        },
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
