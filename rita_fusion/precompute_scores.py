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
from .rita_model import load_rita_model, rita_step0_stats


SCORE_FIELDS = [
    "sample_key",
    "split",
    "generator_id",
    "generator",
    "scene_id",
    "scene",
    "is_fake",
    "p_tamper_mean",
    "p_tamper_p95",
    "tamper_ratio",
]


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
        description="Precompute frozen RITA step-0 tamper scores for SAIDO captions."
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
        stats = rita_step0_stats(model, images, amp=not args.no_amp)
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
                "p_tamper_mean": float(stats["p_tamper_mean"][offset]),
                "p_tamper_p95": float(stats["p_tamper_p95"][offset]),
                "tamper_ratio": float(stats["tamper_ratio"][offset]),
            }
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

    for row in rows:
        for field in ("p_tamper_mean", "p_tamper_p95", "tamper_ratio"):
            value = float(row[field])
            if not (value == value and 0.0 <= value <= 1.0):
                raise RuntimeError(f"Invalid {field}={value!r} for {row['sample_key']}")

    output_path = output_dir / "rita_scores.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[saved] {output_path} ({len(rows)} rows)")
    print(
        "[counts] "
        + ", ".join(f"{split}:{sum(r['split'] == split for r in rows)}" for split in args.splits)
    )
    print("[generators] " + str(count_by_generator(samples)))
    print("[p_tamper_mean] " + _summary(rows, "p_tamper_mean"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
