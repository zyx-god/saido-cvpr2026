from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import SampleSpec, load_split_manifest
from .evaluate import (
    build_saido_model,
    build_saido_test_transform,
    load_saido_checkpoint,
    resolve_device,
    score_saido_samples,
)
from .fusion import (
    W_GRID,
    _best_threshold_for_weight,
    accuracy,
    fuse_probabilities,
    make_leave_one_generator_out_folds,
    predictions_at_threshold,
    roc_auc,
    select_rita_threshold,
    select_saido_threshold,
)
from .gating import select_fusion_against_calibrated_with_cv
from .precompute_scores import IndexedRitaDataset, build_rita_transform
from .rita_model import load_rita_model, rita_step0_stats
from .rita_process import (
    rita_process_feature_names,
    rita_process_row,
    rita_process_stats,
)
from .significance import compare_binary_predictions, holm_adjust


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate frozen SAIDO and RITA on unseen generators using only "
            "dataset_v2 validation data for calibration."
        )
    )
    parser.add_argument("--saido-checkpoint", required=True)
    parser.add_argument("--rita-ckpt", required=True)
    parser.add_argument("--open-root", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--captions-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--clip-model", default="./CLIP14")
    parser.add_argument("--saido-batch-size", type=int, default=8)
    parser.add_argument("--rita-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp-rita", action="store_true")
    parser.add_argument(
        "--rita-max-steps",
        type=int,
        default=3,
        help="Maximum RITA autoregressive steps for process features.",
    )
    parser.add_argument(
        "--rita-eos-ratio",
        type=float,
        default=0.9,
        help=(
            "Official target-mask selection threshold; generation stops only "
            "when all pixels are EOS."
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def build_scene_mapping(
    dataset_root: Path, captions_dir: Path
) -> tuple[dict[str, int], list[int]]:
    train_samples = load_split_manifest(
        captions_dir, "train", dataset_root, verify_exists=False
    )
    mapping: dict[str, int] = {}
    for sample in train_samples:
        existing = mapping.get(sample.scene)
        if existing is not None and existing != sample.scene_id:
            raise ValueError(
                f"Scene {sample.scene!r} maps to both {existing} and {sample.scene_id}"
            )
        mapping[sample.scene] = int(sample.scene_id)
    if not mapping:
        raise ValueError("Could not build a scene mapping from dataset_v2/train")
    return mapping, sorted(set(mapping.values()))


def load_open_manifest(
    open_root: Path, scene_mapping: dict[str, int]
) -> tuple[list[SampleSpec], dict[int, str]]:
    if not open_root.is_dir():
        raise FileNotFoundError(f"Open-generator root not found: {open_root}")

    generator_dirs = sorted(
        path
        for path in open_root.iterdir()
        if path.is_dir()
        and ((path / "Real").is_dir() or (path / "Fake").is_dir())
    )
    if not generator_dirs:
        raise ValueError(
            "No generator directories with Real/Fake subdirectories were found"
        )

    samples: list[SampleSpec] = []
    names: dict[int, str] = {}
    seen_keys: set[str] = set()
    for generator_id, generator_dir in enumerate(generator_dirs):
        names[generator_id] = generator_dir.name
        counts = {0: 0, 1: 0}
        for label_dir, is_fake in (("Real", 0), ("Fake", 1)):
            label_root = generator_dir / label_dir
            if not label_root.is_dir():
                raise ValueError(
                    f"Generator {generator_dir.name!r} is missing {label_dir}/"
                )
            image_files = sorted(
                path
                for path in label_root.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            for image_path in image_files:
                relative = image_path.relative_to(label_root)
                if len(relative.parts) < 2:
                    raise ValueError(
                        "Expected a scene directory under "
                        f"{label_root}, got {image_path}"
                    )
                scene = relative.parts[0]
                if scene not in scene_mapping:
                    raise ValueError(
                        f"Unknown scene {scene!r} in {image_path}; "
                        f"known scenes={sorted(scene_mapping)}"
                    )
                sample_key = image_path.relative_to(open_root).as_posix()
                if sample_key in seen_keys:
                    raise ValueError(f"Duplicate open sample key: {sample_key}")
                seen_keys.add(sample_key)
                samples.append(
                    SampleSpec(
                        sample_key=sample_key,
                        split="open",
                        is_fake=is_fake,
                        generator_id=generator_id,
                        generator=generator_dir.name,
                        scene_id=scene_mapping[scene],
                        scene=scene,
                        raw_path=str(image_path),
                        full_path=image_path.resolve(),
                    )
                )
                counts[is_fake] += 1
        if counts[0] == 0 or counts[1] == 0:
            raise ValueError(
                f"Generator {generator_dir.name!r} must contain both Real and Fake images"
            )
    return samples, names


@torch.no_grad()
def score_rita_samples(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    amp: bool,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("rita batch size must be positive")
    loader = DataLoader(
        IndexedRitaDataset(samples, build_rita_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    scores = np.empty(len(samples), dtype=np.float64)
    completed = 0
    for indices, images in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        stats = rita_step0_stats(model, images, amp=amp)
        for offset, sample_index in enumerate(indices.tolist()):
            scores[sample_index] = float(stats["p_tamper_mean"][offset])
        completed += len(indices)
        if completed == len(samples) or completed % max(batch_size * 20, 1) == 0:
            print(f"[rita/open] {completed}/{len(samples)}", flush=True)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise FloatingPointError("RITA produced invalid open-generator scores")
    return scores


@torch.no_grad()
def score_rita_process_samples(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    amp: bool,
    max_steps: int,
    eos_ratio: float,
) -> dict[str, np.ndarray]:
    if batch_size <= 0:
        raise ValueError("rita batch size must be positive")
    feature_names = rita_process_feature_names(max_steps)
    features = {
        name: np.full(len(samples), np.nan, dtype=np.float64)
        for name in feature_names
    }
    loader = DataLoader(
        IndexedRitaDataset(samples, build_rita_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    completed = 0
    for indices, images in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        stats = rita_process_stats(
            model,
            images,
            max_steps=max_steps,
            eos_ratio=eos_ratio,
            amp=amp,
        )
        for offset, sample_index in enumerate(indices.tolist()):
            row = rita_process_row(stats, offset, max_steps)
            for name, value in row.items():
                if value is not None:
                    features[name][sample_index] = float(value)
        completed += len(indices)
        if completed == len(samples) or completed % max(batch_size * 20, 1) == 0:
            print(f"[rita/process] {completed}/{len(samples)}", flush=True)
    primary = features["p_tamper_mean"]
    if not np.isfinite(primary).all() or (primary < 0).any() or (primary > 1).any():
        raise FloatingPointError("RITA produced invalid process scores")
    return features


def _mean_finite(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def select_forced_global_fusion(
    p_saido: np.ndarray,
    p_rita: np.ndarray,
    labels: np.ndarray,
    generator_ids: np.ndarray,
    *,
    saido_tau: float,
) -> dict[str, object]:
    """Choose one global w/tau on seen validation folds without a fallback gate."""
    p_s = np.asarray(p_saido, dtype=np.float64).reshape(-1)
    p_r = np.asarray(p_rita, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    generators = np.asarray(generator_ids, dtype=np.int64).reshape(-1)
    if not (p_s.size == p_r.size == y.size == generators.size):
        raise ValueError("Calibration arrays must have the same length")
    folds = make_leave_one_generator_out_folds(generators)
    if len(folds) < 2:
        return {
            "enabled": True,
            "fallback": False,
            "w": 0.0,
            "tau": float(saido_tau),
            "reason": "fewer than two calibration generators",
        }

    baseline_accs: list[float] = []
    baseline_aucs: list[float] = []
    for train_idx, val_idx in folds:
        fold_tau, _ = _best_threshold_for_weight(
            p_s[train_idx], p_s[train_idx], y[train_idx], weight=0.0
        )
        baseline_accs.append(
            accuracy(y[val_idx], predictions_at_threshold(p_s[val_idx], fold_tau))
        )
        baseline_aucs.append(roc_auc(y[val_idx], p_s[val_idx]))

    candidates: list[dict[str, float]] = []
    for weight in W_GRID:
        fold_accs: list[float] = []
        fold_aucs: list[float] = []
        for train_idx, val_idx in folds:
            tau, _ = _best_threshold_for_weight(
                p_s[train_idx], p_r[train_idx], y[train_idx], weight=weight
            )
            fused_val = fuse_probabilities(p_s[val_idx], p_r[val_idx], weight)
            fold_accs.append(
                accuracy(
                    y[val_idx],
                    predictions_at_threshold(fused_val, tau),
                )
            )
            fold_aucs.append(roc_auc(y[val_idx], fused_val))
        candidates.append(
            {
                "w": float(weight),
                "cv_accuracy": _mean_finite(fold_accs),
                "cv_auc": _mean_finite(fold_aucs),
            }
        )

    selected = sorted(
        candidates,
        key=lambda candidate: (
            -candidate["cv_accuracy"],
            -candidate["cv_auc"],
            candidate["w"],
        ),
    )[0]
    weight = float(selected["w"])
    tau, _ = _best_threshold_for_weight(p_s, p_r, y, weight)
    return {
        "enabled": True,
        "fallback": False,
        "w": weight,
        "tau": float(tau),
        "cv_saido_accuracy": _mean_finite(baseline_accs),
        "cv_saido_auc": _mean_finite(baseline_aucs),
        "cv_fused_accuracy": float(selected["cv_accuracy"]),
        "cv_fused_auc": float(selected["cv_auc"]),
        "reason": "best global seen-generator leave-one-out fusion",
    }


def tpr_at_fpr(
    labels: np.ndarray, scores: np.ndarray, *, max_fpr: float = 0.05
) -> float:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    sorted_scores = s[order]
    sorted_labels = y[order]
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    boundary = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    tprs = tp[boundary] / positives
    fprs = fp[boundary] / negatives
    valid = fprs <= max_fpr + 1e-12
    return float(np.max(tprs[valid])) if bool(valid.any()) else 0.0


def metrics_at_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    predictions = predictions_at_threshold(s, threshold)
    real_mask = y == 0
    fake_mask = y == 1
    tpr = float(predictions[fake_mask].mean()) if bool(fake_mask.any()) else float("nan")
    tnr = float((1 - predictions[real_mask]).mean()) if bool(real_mask.any()) else float("nan")
    return {
        "accuracy": accuracy(y, predictions),
        "balanced_accuracy": float((tpr + tnr) / 2.0),
        "auc": float(roc_auc(y, s)),
        "tpr": tpr,
        "tnr": tnr,
        "fpr": float(1.0 - tnr),
        "fnr": float(1.0 - tpr),
        "tpr_at_fpr_05": tpr_at_fpr(y, s, max_fpr=0.05),
        "mean_score": float(np.mean(s)),
    }


def evaluation_methods(
    p_saido: np.ndarray,
    p_rita: np.ndarray,
    calibration: dict[str, object],
) -> dict[str, dict[str, object]]:
    saido_tau = float(calibration["saido_tau"])
    rita_tau = float(calibration["rita_tau"])
    gated = calibration["gated_fusion"]
    forced = calibration["global_forced_fusion"]
    assert isinstance(gated, dict) and isinstance(forced, dict)
    gated_w = float(gated["w"])
    forced_w = float(forced["w"])
    return {
        "saido_raw": {
            "scores": p_saido,
            "threshold": 0.5,
            "weight": 0.0,
        },
        "saido_calibrated": {
            "scores": p_saido,
            "threshold": saido_tau,
            "weight": 0.0,
        },
        "rita_calibrated": {
            "scores": p_rita,
            "threshold": rita_tau,
            "weight": 1.0,
        },
        "conservative_fallback": {
            "scores": fuse_probabilities(p_saido, p_rita, 0.0),
            "threshold": saido_tau,
            "weight": 0.0,
        },
        "gated_fusion": {
            "scores": fuse_probabilities(p_saido, p_rita, gated_w),
            "threshold": float(gated["tau"]),
            "weight": gated_w,
        },
        "global_forced_fusion": {
            "scores": fuse_probabilities(p_saido, p_rita, forced_w),
            "threshold": float(forced["tau"]),
            "weight": forced_w,
        },
    }


def write_summary_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    fields = [
        "method",
        "generator_id",
        "generator",
        "n",
        "n_real",
        "n_fake",
        "weight",
        "threshold",
        "accuracy",
        "balanced_accuracy",
        "auc",
        "tpr",
        "tnr",
        "fpr",
        "fnr",
        "tpr_at_fpr_05",
        "mean_score",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_scores_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    fields = [
        "sample_key",
        "generator_id",
        "generator",
        "scene",
        "is_fake",
        "p_saido",
        "p_rita",
        "p_gated_fused",
        "p_global_forced_fused",
        "delta_gated_vs_saido",
        "delta_forced_vs_saido",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_process_features_csv(
    path: Path,
    samples: Sequence[SampleSpec],
    features: dict[str, np.ndarray],
) -> None:
    fields = ["sample_key", "generator_id", "generator", "scene", "is_fake"]
    fields.extend(features)
    rows: list[dict[str, object]] = []
    for index, sample in enumerate(samples):
        row: dict[str, object] = {
            "sample_key": sample.sample_key,
            "generator_id": sample.generator_id,
            "generator": sample.generator,
            "scene": sample.scene,
            "is_fake": sample.is_fake,
        }
        for name, values in features.items():
            value = float(values[index])
            row[name] = value if np.isfinite(value) else None
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_rita_process_features(
    features: dict[str, np.ndarray],
    labels: np.ndarray,
    generators: np.ndarray,
    generator_names: dict[int, str],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    report: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for feature, raw_scores in features.items():
        scores = np.asarray(raw_scores, dtype=np.float64)
        by_generator: dict[str, object] = {}
        aucs: list[float] = []
        for generator_id, generator_name in generator_names.items():
            mask = (generators == generator_id) & np.isfinite(scores)
            y = labels[mask]
            s = scores[mask]
            auc_value = roc_auc(y, s) if y.size else float("nan")
            if np.isfinite(auc_value):
                aucs.append(auc_value)
                direction = "higher_for_fake" if auc_value >= 0.5 else "lower_for_fake"
            else:
                direction = "undefined"
            by_generator[generator_name] = {
                "n": int(y.size),
                "n_real": int(np.sum(y == 0)),
                "n_fake": int(np.sum(y == 1)),
                "auc": float(auc_value),
                "direction": direction,
            }
            rows.append(
                {
                    "feature": feature,
                    "generator_id": generator_id,
                    "generator": generator_name,
                    **by_generator[generator_name],
                    "direction_adjusted_auc": (
                        max(auc_value, 1.0 - auc_value)
                        if np.isfinite(auc_value)
                        else float("nan")
                    ),
                }
            )
        macro_auc = float(np.mean(aucs)) if aucs else float("nan")
        macro_adjusted = (
            float(max(macro_auc, 1.0 - macro_auc)) if np.isfinite(macro_auc) else float("nan")
        )
        macro_direction = (
            "higher_for_fake"
            if np.isfinite(macro_auc) and macro_auc >= 0.5
            else "lower_for_fake"
            if np.isfinite(macro_auc)
            else "undefined"
        )
        report[feature] = {
            "macro_auc": macro_auc,
            "macro_auc_direction_adjusted": macro_adjusted,
            "preferred_direction": macro_direction,
            "by_generator": by_generator,
        }
        finite_mask = np.isfinite(scores)
        rows.append(
            {
                "feature": feature,
                "generator_id": -1,
                "generator": "MACRO",
                "n": int(np.sum(finite_mask)),
                "n_real": int(np.sum(labels[finite_mask] == 0)),
                "n_fake": int(np.sum(labels[finite_mask] == 1)),
                "auc": macro_auc,
                "direction": macro_direction,
                "direction_adjusted_auc": macro_adjusted,
            }
        )
    return report, rows


def write_feature_auc_csv(
    path: Path, rows: Sequence[dict[str, object]]
) -> None:
    fields = [
        "feature",
        "generator_id",
        "generator",
        "n",
        "n_real",
        "n_fake",
        "auc",
        "direction",
        "direction_adjusted_auc",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.saido_batch_size <= 0 or args.rita_batch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.rita_max_steps <= 0:
        raise ValueError("--rita-max-steps must be positive")
    if not 0.0 < args.rita_eos_ratio <= 1.0:
        raise ValueError("--rita-eos-ratio must be in (0, 1]")

    device = resolve_device(args.device)
    dataset_root = Path(args.dataset_root).resolve()
    captions_dir = Path(args.captions_dir).resolve()
    open_root = Path(args.open_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_mapping, scene_ids = build_scene_mapping(dataset_root, captions_dir)
    val_samples = load_split_manifest(
        captions_dir, "val", dataset_root, verify_exists=True
    )
    open_samples, generator_names = load_open_manifest(open_root, scene_mapping)
    print(
        "[open] loaded "
        f"generators={generator_names}, samples={len(open_samples)}",
        flush=True,
    )

    print("[saido/open] scoring dataset_v2 validation", flush=True)
    saido_model = build_saido_model(args.clip_model, scene_ids, device)
    load_saido_checkpoint(saido_model, Path(args.saido_checkpoint), scene_ids)
    transform = build_saido_test_transform()
    val_p_saido = score_saido_samples(
        saido_model,
        val_samples,
        transform,
        device,
        args.saido_batch_size,
    )
    open_p_saido = score_saido_samples(
        saido_model,
        open_samples,
        transform,
        device,
        args.saido_batch_size,
    )
    del saido_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[rita/open] scoring dataset_v2 validation", flush=True)
    rita_model = load_rita_model(args.rita_ckpt, device)
    rita_amp = (not args.no_amp_rita) and device.type == "cuda"
    val_rita_features = score_rita_process_samples(
        rita_model,
        val_samples,
        device=device,
        batch_size=args.rita_batch_size,
        num_workers=args.num_workers,
        amp=rita_amp,
        max_steps=args.rita_max_steps,
        eos_ratio=args.rita_eos_ratio,
    )
    open_rita_features = score_rita_process_samples(
        rita_model,
        open_samples,
        device=device,
        batch_size=args.rita_batch_size,
        num_workers=args.num_workers,
        amp=rita_amp,
        max_steps=args.rita_max_steps,
        eos_ratio=args.rita_eos_ratio,
    )
    val_p_rita = val_rita_features["p_tamper_mean"]
    open_p_rita = open_rita_features["p_tamper_mean"]
    del rita_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    val_labels = np.asarray([sample.is_fake for sample in val_samples], dtype=np.int64)
    val_generators = np.asarray(
        [sample.generator_id for sample in val_samples], dtype=np.int64
    )

    # Open labels are deliberately not passed to any calibration function.
    saido_tau, _ = select_saido_threshold(val_p_saido, val_labels)
    rita_tau, _ = select_rita_threshold(val_p_rita, val_labels)
    folds = make_leave_one_generator_out_folds(val_generators)
    gated_fusion = select_fusion_against_calibrated_with_cv(
        val_p_saido,
        val_p_rita,
        val_labels,
        folds,
        min_acc_improvement=0.01,
    )
    forced_fusion = select_forced_global_fusion(
        val_p_saido,
        val_p_rita,
        val_labels,
        val_generators,
        saido_tau=float(saido_tau),
    )
    calibration = {
        "saido_tau": float(saido_tau),
        "rita_tau": float(rita_tau),
        "gated_fusion": gated_fusion,
        "global_forced_fusion": forced_fusion,
        "calibration_split": "dataset_v2/val",
        "target_labels_used_for_calibration": False,
        "notes": {
            "gated_fusion": (
                "Global leave-one-generator-out fusion with the existing 1pp "
                "additional-accuracy gate; falls back to calibrated SAIDO."
            ),
            "global_forced_fusion": (
                "Global w/tau selected from seen validation folds and always "
                "enabled on open generators; this is the direct open-world test."
            ),
            "conservative_fallback": (
                "RITA disabled; predictions equal calibrated SAIDO."
            ),
        },
    }
    with (output_dir / "open_generator_calibration.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(calibration, handle, indent=2)

    open_labels = np.asarray([sample.is_fake for sample in open_samples], dtype=np.int64)
    open_generators = np.asarray(
        [sample.generator_id for sample in open_samples], dtype=np.int64
    )
    process_feature_auc, feature_auc_rows = evaluate_rita_process_features(
        open_rita_features,
        open_labels,
        open_generators,
        generator_names,
    )
    write_process_features_csv(
        output_dir / "open_generator_rita_process_features.csv",
        open_samples,
        open_rita_features,
    )
    write_feature_auc_csv(
        output_dir / "open_generator_rita_feature_auc.csv",
        feature_auc_rows,
    )

    method_data = evaluation_methods(open_p_saido, open_p_rita, calibration)
    summary_rows: list[dict[str, object]] = []
    prediction_store: dict[str, np.ndarray] = {}
    macro_metrics: dict[str, dict[str, float]] = {}
    for method_name, method in method_data.items():
        scores = np.asarray(method["scores"], dtype=np.float64)
        threshold = float(method["threshold"])
        weight = float(method["weight"])
        predictions_store = predictions_at_threshold(scores, threshold)
        prediction_store[method_name] = predictions_store
        metric_values: dict[str, list[float]] = {}
        for generator_id, generator_name in generator_names.items():
            mask = open_generators == generator_id
            values = metrics_at_threshold(
                open_labels[mask],
                scores[mask],
                threshold,
            )
            row = {
                "method": method_name,
                "generator_id": generator_id,
                "generator": generator_name,
                "n": int(np.sum(mask)),
                "n_real": int(np.sum(open_labels[mask] == 0)),
                "n_fake": int(np.sum(open_labels[mask] == 1)),
                "weight": weight,
                "threshold": threshold,
                **{key: float(value) for key, value in values.items()},
            }
            summary_rows.append(row)
            for key, value in values.items():
                metric_values.setdefault(key, []).append(float(value))
        macro_metrics[method_name] = {
            key: float(np.mean(values)) for key, values in metric_values.items()
        }

    write_summary_csv(output_dir / "open_generator_summary.csv", summary_rows)

    score_rows: list[dict[str, object]] = []
    gated_scores = np.asarray(method_data["gated_fusion"]["scores"])
    forced_scores = np.asarray(method_data["global_forced_fusion"]["scores"])
    for index, sample in enumerate(open_samples):
        score_rows.append(
            {
                "sample_key": sample.sample_key,
                "generator_id": sample.generator_id,
                "generator": sample.generator,
                "scene": sample.scene,
                "is_fake": int(sample.is_fake),
                "p_saido": f"{float(open_p_saido[index]):.8f}",
                "p_rita": f"{float(open_p_rita[index]):.8f}",
                "p_gated_fused": f"{float(gated_scores[index]):.8f}",
                "p_global_forced_fused": f"{float(forced_scores[index]):.8f}",
                "delta_gated_vs_saido": f"{float(gated_scores[index] - open_p_saido[index]):.8f}",
                "delta_forced_vs_saido": f"{float(forced_scores[index] - open_p_saido[index]):.8f}",
            }
        )
    write_scores_csv(output_dir / "open_generator_scores.csv", score_rows)

    comparisons: dict[str, object] = {}
    for method_name in ("gated_fusion", "global_forced_fusion"):
        by_generator: dict[str, object] = {}
        raw_p_values: dict[str, float] = {}
        deltas: list[float] = []
        for generator_id, generator_name in generator_names.items():
            mask = open_generators == generator_id
            result = compare_binary_predictions(
                open_labels[mask],
                prediction_store["saido_calibrated"][mask],
                prediction_store[method_name][mask],
            )
            by_generator[generator_name] = result
            raw_p_values[generator_name] = float(result["mcnemar_exact_p"])
            deltas.append(float(result["delta_candidate_minus_reference"]))
        adjusted = holm_adjust(raw_p_values)
        for generator_name, adjusted_p in adjusted.items():
            by_generator[generator_name]["mcnemar_p_holm"] = adjusted_p
        comparisons[f"{method_name}_vs_saido_calibrated"] = {
            "macro_accuracy_delta": float(np.mean(deltas)),
            "by_generator": by_generator,
        }

    report = {
        "calibration": calibration,
        "open_generators": generator_names,
        "sample_counts": {
            "total": len(open_samples),
            "real": int(np.sum(open_labels == 0)),
            "fake": int(np.sum(open_labels == 1)),
        },
        "macro_metrics": macro_metrics,
        "comparisons": comparisons,
        "rita_process_feature_auc": process_feature_auc,
        "config": {
            "saido_checkpoint": str(Path(args.saido_checkpoint)),
            "rita_checkpoint": str(Path(args.rita_ckpt)),
            "open_root": str(open_root),
            "dataset_root": str(dataset_root),
            "captions_dir": str(captions_dir),
            "seed": args.seed,
            "rita_max_steps": args.rita_max_steps,
            "rita_eos_ratio": args.rita_eos_ratio,
        },
        "notes": {
            "primary_open_metric": (
                "Macro average over open generators. Per-generator rows are "
                "more reliable than pooled micro metrics because some Real "
                "images are reused across generator-matched pools."
            ),
            "leakage_control": (
                "Open-generator labels are used only after frozen calibration "
                "parameters have been selected from dataset_v2 validation."
            ),
            "rita_process_features": (
                "Process-feature AUCs are descriptive final metrics on open "
                "labels; they never feed calibration or fusion weights."
            ),
        },
    }
    with (output_dir / "open_generator_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(macro_metrics, indent=2), flush=True)
    print(f"[saved] {output_dir / 'open_generator_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
