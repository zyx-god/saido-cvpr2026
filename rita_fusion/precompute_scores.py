from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .data import SampleSpec, count_by_generator, load_split_manifest
from .fusion import roc_auc
from .rita_model import load_rita_model
from .rita_process import (
    PROCESS_SCALAR_FIELDS,
    PROCESS_STEP_FIELDS,
    rita_process_feature_names,
    rita_process_row,
    rita_process_stats,
)


METADATA_FIELDS = [
    "sample_key",
    "split",
    "generator_id",
    "generator",
    "scene_id",
    "scene",
    "is_fake",
]

# Kept for callers that import the original step-0 schema.
SCORE_FIELDS = METADATA_FIELDS + [
    "p_tamper_mean",
    "p_tamper_p95",
    "tamper_ratio",
]


def score_fields(max_steps: int) -> list[str]:
    return METADATA_FIELDS + rita_process_feature_names(max_steps)


def build_rita_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize((512, 512), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class IndexedRitaDataset(Dataset):
    def __init__(self, samples: Sequence[SampleSpec], transform: T.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor]:
        sample = self.samples[index]
        with Image.open(sample.full_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return index, tensor


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute frozen RITA autoregressive process features for SAIDO captions."
        )
    )
    parser.add_argument("--rita-ckpt", required=True, help="Official RITA best.pth")
    parser.add_argument("--dataset-root", required=True, help="Root of dataset_v2")
    parser.add_argument("--captions-dir", required=True, help="Directory containing val.txt/test.txt")
    parser.add_argument("--output-dir", required=True, help="Directory for rita_scores.csv")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=3,
        help="Maximum autoregressive steps; use 1 for legacy step-0 output.",
    )
    parser.add_argument(
        "--eos-ratio",
        type=float,
        default=0.9,
        help=(
            "Official target-mask selection threshold: choose the step before "
            "the first mask reaching this EOS fraction. It does not stop generation."
        ),
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional smoke-test cap across the requested splits; 0 means all samples.",
    )
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _summary(rows: Sequence[dict[str, object]], score_name: str) -> str:
    parts = []
    for generator_id in sorted({int(row["generator_id"]) for row in rows}):
        subset = [row for row in rows if int(row["generator_id"]) == generator_id]
        labels = [int(row["is_fake"]) for row in subset]
        scores = [float(row[score_name]) for row in subset]
        auc_value = roc_auc(labels, scores)
        auc_text = "nan" if auc_value != auc_value else f"{auc_value:.4f}"
        parts.append(
            f"g{generator_id}:n={len(subset)},auc={auc_text},"
            f"mean={sum(scores) / len(scores):.4f}"
        )
    return "; ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if not 0.0 < args.eos_ratio <= 1.0:
        raise ValueError("--eos-ratio must be in (0, 1]")
    device = resolve_device(args.device)

    dataset_root = Path(args.dataset_root).resolve()
    captions_dir = Path(args.captions_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples: list[SampleSpec] = []
    for split in args.splits:
        samples.extend(
            load_split_manifest(
                captions_dir,
                split,
                dataset_root,
                verify_exists=True,
            )
        )
    expected_total = len(samples)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise ValueError("No samples selected for RITA inference")

    model = load_rita_model(Path(args.rita_ckpt), device)
    transform = build_rita_transform()
    dataset = IndexedRitaDataset(samples, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    rows: list[dict[str, object]] = []
    completed = 0
    for indices, images in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        stats = rita_process_stats(
            model,
            images,
            max_steps=args.max_steps,
            eos_ratio=args.eos_ratio,
            amp=not args.no_amp,
        )
        for offset, sample_index in enumerate(indices.tolist()):
            sample = samples[sample_index]
            row = {
                "sample_key": sample.sample_key,
                "split": sample.split,
                "generator_id": sample.generator_id,
                "generator": sample.generator,
                "scene_id": sample.scene_id,
                "scene": sample.scene,
                "is_fake": sample.is_fake,
            }
            row.update(rita_process_row(stats, offset, args.max_steps))
            rows.append(row)
        completed += len(indices)
        print(
            f"[rita] {completed}/{len(samples)} "
            f"({100.0 * completed / len(samples):.1f}%)",
            flush=True,
        )

    if len(rows) != len(samples):
        raise RuntimeError(f"Expected {len(samples)} scores, got {len(rows)}")
    keys = {str(row["sample_key"]) for row in rows}
    if len(keys) != len(rows):
        raise RuntimeError("Duplicate sample keys were produced")
    if args.max_samples <= 0 and len(rows) != expected_total:
        raise RuntimeError(f"Expected {expected_total} total rows, got {len(rows)}")

    bounded_scalars = {
        field for field in PROCESS_SCALAR_FIELDS if field != "p_tamper_mean_delta_last_vs_step0"
    } - {
        "localization_step",
        "steps_taken",
        "steps_to_eos",
        "reached_eos",
        "steps_to_all_eos",
        "reached_all_eos",
    }
    step_fields = [
        template.format(step=step)
        for step in range(args.max_steps)
        for template in PROCESS_STEP_FIELDS
    ]
    for row in rows:
        for field in PROCESS_SCALAR_FIELDS:
            value = row[field]
            if value is None:
                raise RuntimeError(f"Missing {field} for {row['sample_key']}")
            numeric = float(value)
            if not (numeric == numeric and abs(numeric) < float("inf")):
                raise RuntimeError(f"Invalid {field}={value!r} for {row['sample_key']}")
            if field in bounded_scalars and not 0.0 <= numeric <= 1.0:
                raise RuntimeError(f"Out-of-range {field}={value!r} for {row['sample_key']}")
        if not 0 <= int(row["localization_step"]) < args.max_steps:
            raise RuntimeError(f"Invalid localization_step for {row['sample_key']}")
        if not 1 <= int(row["steps_taken"]) <= args.max_steps:
            raise RuntimeError(f"Invalid steps_taken for {row['sample_key']}")
        if not 1 <= int(row["steps_to_eos"]) <= args.max_steps + 1:
            raise RuntimeError(f"Invalid steps_to_eos for {row['sample_key']}")
        if not 1 <= int(row["steps_to_all_eos"]) <= args.max_steps + 1:
            raise RuntimeError(f"Invalid steps_to_all_eos for {row['sample_key']}")
        if not -1.0 <= float(row["p_tamper_mean_delta_last_vs_step0"]) <= 1.0:
            raise RuntimeError(f"Invalid tamper delta for {row['sample_key']}")
        for field in step_fields:
            value = row[field]
            if value is not None and not (0.0 <= float(value) <= 1.0):
                raise RuntimeError(f"Invalid {field}={value!r} for {row['sample_key']}")

    output_path = output_dir / "rita_scores.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=score_fields(args.max_steps))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[saved] {output_path} ({len(rows)} rows)")
    print(
        "[counts] "
        + ", ".join(f"{split}:{sum(r['split'] == split for r in rows)}" for split in args.splits)
    )
    print("[generators] " + str(count_by_generator(samples)))
    for field in (
        "p_tamper_mean",
        "p_tamper_p95",
        "p_tamper_max",
        "p_tamper_p95_max_across_steps",
        "tamper_ratio_mean_across_steps",
        "spatial_entropy",
    ):
        print(f"[{field}] " + _summary(rows, field))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
