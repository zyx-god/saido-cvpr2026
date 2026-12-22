from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from rita_fusion.data import SampleSpec, load_split_manifest
from rita_fusion.fusion import roc_auc


SCORE_FIELDS = [
    "sample_key",
    "split",
    "generator_id",
    "generator",
    "is_fake",
    "logit",
    "p_fake",
]


def build_npr_transform() -> T.Compose:
    return T.Compose(
        [
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def score_split(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    transform: T.Compose,
    device: torch.device,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for index, sample in enumerate(samples):
            with Image.open(sample.full_path) as image:
                tensor = transform(image.convert("RGB"))
            logits = model(tensor.unsqueeze(0).to(device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"NPR produced non-finite logits for {sample.sample_key}")
            logit = float(logits.flatten()[0].item())
            probability = float(torch.sigmoid(logits.flatten()[0]).item())
            rows.append(
                {
                    "sample_key": sample.sample_key,
                    "split": sample.split,
                    "generator_id": sample.generator_id,
                    "generator": sample.generator,
                    "is_fake": sample.is_fake,
                    "logit": logit,
                    "p_fake": probability,
                }
            )
            if (index + 1) % 100 == 0 or index + 1 == len(samples):
                print(f"[npr/{sample.split}] {index + 1}/{len(samples)}", flush=True)
    return rows


def _best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    best_tau = 0.5
    best_acc = -1.0
    for tau in grid:
        acc = float(np.mean((scores >= tau).astype(np.int64) == labels))
        if acc > best_acc + 1e-12 or (
            abs(acc - best_acc) <= 1e-12 and abs(tau - 0.5) < abs(best_tau - 0.5)
        ):
            best_acc = acc
            best_tau = float(tau)
    return best_tau


def summarize_split(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    generators = sorted({int(row["generator_id"]) for row in rows})
    result: dict[str, object] = {}
    accs: list[float] = []
    aucs: list[float] = []
    total_correct = 0
    for generator_id in generators:
        subset = [row for row in rows if int(row["generator_id"]) == generator_id]
        labels = np.asarray([int(row["is_fake"]) for row in subset], dtype=np.int64)
        scores = np.asarray([float(row["p_fake"]) for row in subset], dtype=np.float64)
        preds = (scores >= 0.5).astype(np.int64)
        acc = float(np.mean(preds == labels))
        auc_value = float(roc_auc(labels, scores))
        accs.append(acc)
        if np.isfinite(auc_value):
            aucs.append(auc_value)
        total_correct += int(np.sum(preds == labels))
        result[str(generator_id)] = {
            "n": len(subset),
            "accuracy_at_0.5": acc,
            "auc": auc_value,
        }
    result["macro_accuracy"] = float(np.mean(accs))
    result["micro_accuracy"] = float(total_correct / len(rows))
    result["macro_auc"] = float(np.mean(aucs)) if aucs else float("nan")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate official NPR weights on dataset_v2.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--captions-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    from .npr_model import load_npr_checkpoint, npr_resnet50

    args = parse_args(argv)
    device = resolve_device(args.device)
    dataset_root = Path(args.dataset_root).resolve()
    captions_dir = Path(args.captions_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = npr_resnet50(num_classes=1)
    load_npr_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    transform = build_npr_transform()

    all_rows: list[dict[str, object]] = []
    by_split: dict[str, list[dict[str, object]]] = {}
    for split in args.splits:
        samples = load_split_manifest(
            captions_dir, split, dataset_root, verify_exists=True
        )
        rows = score_split(model, samples, transform, device)
        by_split[split] = rows
        all_rows.extend(rows)

    scores_path = output_dir / "npr_scores.csv"
    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    metrics: dict[str, object] = {
        "method": "npr",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "preprocessing": {
            "resize": False,
            "crop": False,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "threshold": 0.5,
        },
        "splits": {},
    }
    for split, rows in by_split.items():
        metrics["splits"][split] = summarize_split(rows)

    if "val" in by_split and "test" in by_split:
        calibrated: dict[str, object] = {}
        val_rows = by_split["val"]
        test_rows = by_split["test"]
        test_accs: list[float] = []
        for generator_id in range(9):
            val_subset = [
                row for row in val_rows if int(row["generator_id"]) == generator_id
            ]
            test_subset = [
                row for row in test_rows if int(row["generator_id"]) == generator_id
            ]
            val_labels = np.asarray(
                [int(row["is_fake"]) for row in val_subset], dtype=np.int64
            )
            val_scores = np.asarray(
                [float(row["p_fake"]) for row in val_subset], dtype=np.float64
            )
            tau = _best_threshold(val_labels, val_scores)
            test_labels = np.asarray(
                [int(row["is_fake"]) for row in test_subset], dtype=np.int64
            )
            test_scores = np.asarray(
                [float(row["p_fake"]) for row in test_subset], dtype=np.float64
            )
            acc = float(np.mean((test_scores >= tau).astype(np.int64) == test_labels))
            test_accs.append(acc)
            calibrated[str(generator_id)] = {
                "validation_threshold": tau,
                "test_accuracy": acc,
            }
        calibrated["macro_test_accuracy"] = float(np.mean(test_accs))
        metrics["validation_calibrated_test"] = calibrated

    metrics_path = output_dir / "npr_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)
    print(f"[saved] {scores_path}")
    print(f"[saved] {metrics_path}")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
