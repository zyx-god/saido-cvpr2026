from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .data import (
    SampleSpec,
    load_scene_ids,
    load_split_manifest,
)
from .fusion import (
    accuracy,
    fuse_probabilities,
    make_leave_one_generator_out_folds,
    make_stratified_folds,
    matrix_metrics,
    predictions_at_threshold,
    roc_auc,
    select_fusion_with_cv,
    select_rita_threshold,
)
from .significance import build_significance_report


AUDIT_FIELDS = [
    "checkpoint_row",
    "checkpoint_file",
    "test_generator_id",
    "test_generator",
    "sample_key",
    "is_fake",
    "p_saido",
    "p_rita",
    "p_fused",
    "pred_saido",
    "pred_saido_calibrated",
    "pred_rita",
    "pred_fused",
    "w",
    "tau",
    "fallback",
    "calibration_scope",
    "tau_saido",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate pure SAIDO, frozen RITA, and validation-gated late fusion."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Nine SAIDO checkpoint paths, a directory, or glob patterns.",
    )
    parser.add_argument("--rita-scores", required=True, help="rita_scores.csv or its containing directory")
    parser.add_argument("--dataset-root", required=True, help="Root of dataset_v2")
    parser.add_argument("--captions-dir", required=True, help="Directory containing train/val/test.txt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--clip-model", default="./CLIP14")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reference-log",
        default=None,
        help="Optional SAIDO training log used to verify the recomputed 9x9 matrix.",
    )
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def build_saido_test_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize((224, 224)),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )


def _checkpoint_time(path: Path) -> int | None:
    match = re.search(r"_time(\d+)(?=\.[^.]+$)", path.name)
    return int(match.group(1)) if match else None


def resolve_checkpoints(specs: Sequence[str]) -> list[Path]:
    found: list[Path] = []
    for spec in specs:
        path = Path(spec)
        if path.is_dir():
            found.extend(sorted(path.glob("model_SAIDO_offline_time*.pth")))
        elif path.is_file():
            found.append(path)
        elif any(char in spec for char in "*?["):
            found.extend(Path(p) for p in glob.glob(spec))
        else:
            raise FileNotFoundError(f"Checkpoint path not found: {spec}")

    unique: dict[Path, Path] = {}
    for path in found:
        resolved = path.resolve()
        unique[resolved] = resolved
    checkpoints = list(unique.values())
    if len(checkpoints) != 9:
        raise ValueError(f"Expected exactly 9 SAIDO checkpoints, found {len(checkpoints)}")

    times = [_checkpoint_time(path) for path in checkpoints]
    if all(value is not None for value in times):
        ordered = sorted(zip(times, checkpoints), key=lambda pair: int(pair[0]))
        if [int(item[0]) for item in ordered] != list(range(9)):
            raise ValueError(f"Checkpoint time indices must be 00..08, got {[item[0] for item in ordered]}")
        return [item[1] for item in ordered]
    return sorted(checkpoints)


def load_rita_scores(path: Path) -> dict[str, dict[str, str]]:
    if path.is_dir():
        path = path / "rita_scores.csv"
    if not path.is_file():
        raise FileNotFoundError(f"RITA score file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_key", "split", "is_fake", "p_tamper_mean"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            key = row["sample_key"]
            if key in rows:
                raise ValueError(f"Duplicate RITA score for {key!r}")
            value = float(row["p_tamper_mean"])
            if not (value == value and 0.0 <= value <= 1.0):
                raise ValueError(f"Invalid p_tamper_mean={value!r} for {key!r}")
            rows[key] = row
    return rows


def align_rita_scores(
    samples: Sequence[SampleSpec],
    score_rows: dict[str, dict[str, str]],
    expected_split: str,
) -> np.ndarray:
    scores: list[float] = []
    missing: list[str] = []
    for sample in samples:
        row = score_rows.get(sample.sample_key)
        if row is None:
            missing.append(sample.sample_key)
            continue
        if row["split"] != expected_split:
            raise ValueError(
                f"RITA split mismatch for {sample.sample_key}: {row['split']} != {expected_split}"
            )
        if int(row["is_fake"]) != sample.is_fake:
            raise ValueError(f"RITA label mismatch for {sample.sample_key}")
        scores.append(float(row["p_tamper_mean"]))
    if missing:
        raise ValueError(f"Missing {len(missing)} RITA scores, first keys: {missing[:5]}")
    return np.asarray(scores, dtype=np.float64)


def _torch_load_cpu(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _unwrap_checkpoint(raw: Any) -> dict[str, torch.Tensor]:
    if not isinstance(raw, dict):
        raise TypeError(f"Expected checkpoint dict in {type(raw).__name__}")
    if "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not isinstance(value, torch.Tensor):
            continue
        while key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    if not cleaned:
        raise ValueError("Checkpoint contains no tensor parameters")
    return cleaned


def _is_text_only_key(key: str) -> bool:
    return key.startswith("base_text.") or key.startswith("text_projection.")


def _is_unused_scene_adapter_key(key: str) -> bool:
    # training.py collects scene IDs without skipping the TSV header, so it
    # creates one unused adapter literally named "scene_id". It is never
    # selected during forward and can be ignored when loading old checkpoints.
    return "lora_A.scene_id." in key or "lora_B.scene_id." in key


def _required_saido_keys(model_state: dict[str, torch.Tensor], scene_ids: Sequence[int]) -> set[str]:
    required: set[str] = set()
    for key in model_state:
        if "visual_projection." in key:
            required.add(key)
        elif "fc." in key:
            required.add(key)
        else:
            for scene_id in scene_ids:
                if f"lora_A.{scene_id}." in key or f"lora_B.{scene_id}." in key:
                    required.add(key)
                    break
    if not required:
        raise RuntimeError("No required SAIDO trainable keys were identified")
    return required


def load_saido_checkpoint(model: torch.nn.Module, checkpoint_path: Path, scene_ids: Sequence[int]) -> None:
    state_dict = _unwrap_checkpoint(_torch_load_cpu(checkpoint_path))
    model_state = model.state_dict()
    unexpected = sorted(
        k
        for k in state_dict
        if k not in model_state
        and not _is_text_only_key(k)
        and not _is_unused_scene_adapter_key(k)
    )
    if unexpected:
        raise ValueError(
            f"Unexpected keys in {checkpoint_path.name}: {unexpected[:8]}"
        )

    applicable = {k: v for k, v in state_dict.items() if k in model_state}
    shape_errors = []
    for key, value in applicable.items():
        expected_shape = tuple(model_state[key].shape)
        actual_shape = tuple(value.shape)
        if actual_shape != expected_shape:
            shape_errors.append(f"{key}: {actual_shape} != {expected_shape}")
    if shape_errors:
        raise ValueError(
            f"Shape mismatch in {checkpoint_path.name}: {shape_errors[:8]}"
        )

    required = _required_saido_keys(model_state, scene_ids)
    missing_required = sorted(required - set(applicable))
    if missing_required:
        raise ValueError(
            f"Checkpoint {checkpoint_path.name} is missing required SAIDO parameters: "
            f"{missing_required[:8]}"
        )

    model.load_state_dict(applicable, strict=False)


def build_saido_model(
    clip_model: str,
    scene_ids: Sequence[int],
    device: torch.device,
) -> torch.nn.Module:
    os.environ["SAIDO_ITER_STEPS"] = "0"
    from avalanche.models.SAIDO_CLIP import SAIDO_MultiScene

    model = SAIDO_MultiScene(model_name=clip_model, with_text=False)
    model.init_all_scenes([str(scene_id) for scene_id in scene_ids])
    return model.to(device).eval()


@torch.no_grad()
def score_saido_samples(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    transform: T.Compose,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model.eval()
    scores = np.full(len(samples), np.nan, dtype=np.float64)
    by_scene: dict[int, list[int]] = {}
    for index, sample in enumerate(samples):
        by_scene.setdefault(sample.scene_id, []).append(index)

    for scene_id, indices in sorted(by_scene.items()):
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            images = []
            for index in batch_indices:
                with Image.open(samples[index].full_path) as image:
                    images.append(transform(image.convert("RGB")))
            image_tensor = torch.stack(images, dim=0).to(device)
            scene_tensor = torch.full(
                (len(batch_indices),), scene_id, dtype=torch.long, device=device
            )
            logits = model(image_tensor, scene_id=scene_tensor, batch_prompts=None)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[1] != 2:
                raise ValueError(f"Unexpected SAIDO logits shape: {getattr(logits, 'shape', None)}")
            if not torch.isfinite(logits).all():
                raise FloatingPointError("SAIDO produced non-finite logits")
            fake_prob = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            for offset, sample_index in enumerate(batch_indices):
                scores[sample_index] = float(fake_prob[offset])

    if not np.isfinite(scores).all():
        raise RuntimeError("Some SAIDO samples were not scored")
    return scores


def parse_reference_log(path: Path, n: int = 9) -> np.ndarray:
    values: list[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "Top1_Acc_Stream/eval_phase/test_stream/Task0" in line:
                values.append(float(line.split()[-1]))
    if len(values) != n * n:
        raise ValueError(f"Expected {n * n} SAIDO test metrics in {path}, got {len(values)}")
    return np.asarray(values, dtype=np.float64).reshape(n, n)


def write_matrix_csv(path: Path, matrix: np.ndarray) -> None:
    n = matrix.shape[0]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["checkpoint_row"] + [str(i) for i in range(n)])
        for row_index, row in enumerate(matrix):
            writer.writerow([row_index] + [f"{float(value):.8f}" for value in row])


def _auc_by_generator(
    labels: np.ndarray,
    scores: np.ndarray,
    generator_ids: np.ndarray,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for generator_id in sorted(set(int(v) for v in generator_ids.tolist())):
        mask = generator_ids == generator_id
        result[str(generator_id)] = float(roc_auc(labels[mask], scores[mask]))
    result["all"] = float(roc_auc(labels, scores))
    return result


def _calibration_subset(
    checkpoint_row: int,
    test_generator: int,
    val_p_saido: np.ndarray,
    val_p_rita: np.ndarray,
    val_labels: np.ndarray,
    val_generators: np.ndarray,
    seed: int,
    seen_cache: dict[int, tuple[dict[str, object], float, float, str]],
    rita_capability: dict[int, dict[str, object]],
) -> tuple[dict[str, object], float, float, str]:
    if test_generator <= checkpoint_row:
        mask = val_generators == test_generator
        if not np.any(mask):
            raise ValueError(f"No validation samples for generator {test_generator}")
        p_s = val_p_saido[mask]
        p_r = val_p_rita[mask]
        y = val_labels[mask]
        folds = make_stratified_folds(y, n_splits=5, seed=seed + checkpoint_row * 17 + test_generator)
        from .gating import select_fusion_against_calibrated_with_cv
        capability = rita_capability.get(test_generator, {"enabled": False})
        rita_tau, _ = select_rita_threshold(p_r, y)
        saido_tau, _ = select_rita_threshold(p_s, y)
        if bool(capability.get("enabled", False)):
            selection = select_fusion_against_calibrated_with_cv(p_s, p_r, y, folds)
            scope = "seen_generator_rita_capability_passed"
        else:
            selection = {"enabled": False, "fallback": True, "w": 0.0, "tau": float(saido_tau), "calibration_n": int(y.size), "reason": "RITA capability gate rejected"}
            scope = "seen_generator_rita_capability_rejected"
        selection = dict(selection)
        selection["rita_capability_auc"] = capability.get("auc")
        selection["rita_capability_ci_low"] = capability.get("ci_low")
        selection["rita_capability_ci_high"] = capability.get("ci_high")
        seen_cache[test_generator] = (selection, float(rita_tau), float(saido_tau), scope)
        return selection, float(rita_tau), float(saido_tau), scope

    seen_mask = val_generators <= checkpoint_row
    if not np.any(seen_mask):
        raise ValueError(f"No seen validation data for checkpoint row {checkpoint_row}")
    p_s = val_p_saido[seen_mask]
    p_r = val_p_rita[seen_mask]
    y = val_labels[seen_mask]
    rita_tau, _ = select_rita_threshold(p_r, y)
    saido_tau, _ = select_rita_threshold(p_s, y)
    selection = {"enabled": False, "fallback": True, "w": 0.0, "tau": float(saido_tau), "calibration_n": int(y.size), "reason": "unseen generator: RITA disabled"}
    return selection, float(rita_tau), float(saido_tau), "unseen_generator_rita_disabled"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    checkpoints = resolve_checkpoints(args.checkpoints)

    dataset_root = Path(args.dataset_root).resolve()
    captions_dir = Path(args.captions_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    val_samples = load_split_manifest(captions_dir, "val", dataset_root, verify_exists=True)
    test_samples = load_split_manifest(captions_dir, "test", dataset_root, verify_exists=True)
    scene_ids = load_scene_ids(captions_dir, dataset_root)
    score_rows = load_rita_scores(Path(args.rita_scores))
    val_p_rita = align_rita_scores(val_samples, score_rows, "val")
    test_p_rita = align_rita_scores(test_samples, score_rows, "test")

    val_labels = np.asarray([sample.is_fake for sample in val_samples], dtype=np.int64)
    test_labels = np.asarray([sample.is_fake for sample in test_samples], dtype=np.int64)
    val_generators = np.asarray([sample.generator_id for sample in val_samples], dtype=np.int64)
    test_generators = np.asarray([sample.generator_id for sample in test_samples], dtype=np.int64)
    val_test_generators = sorted(set(int(v) for v in test_generators.tolist()))
    if val_test_generators != list(range(9)):
        raise ValueError(f"Expected nine test generators 0..8, got {val_test_generators}")

    transform = build_saido_test_transform()
    model = build_saido_model(args.clip_model, scene_ids, device)

    from .gating import bootstrap_auc_ci
    rita_capability: dict[int, dict[str, object]] = {}
    for generator_id in range(9):
        mask = val_generators == generator_id
        stats = bootstrap_auc_ci(val_labels[mask], val_p_rita[mask], n_bootstrap=2000, seed=args.seed + generator_id)
        stats["enabled"] = bool(np.isfinite(stats["ci_low"]) and float(stats["ci_low"]) > 0.5)
        rita_capability[generator_id] = stats

    saido_matrix = np.full((9, 9), np.nan, dtype=np.float64)
    rita_matrix = np.full((9, 9), np.nan, dtype=np.float64)
    fused_matrix = np.full((9, 9), np.nan, dtype=np.float64)
    saido_cal_matrix = np.full((9, 9), np.nan, dtype=np.float64)
    calibration_records: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []

    for row_index, checkpoint_path in enumerate(checkpoints):
        print(f"[saido] row {row_index}/8: {checkpoint_path.name}", flush=True)
        load_saido_checkpoint(model, checkpoint_path, scene_ids)
        model.eval()
        val_p_saido = score_saido_samples(
            model, val_samples, transform, device, args.batch_size
        )
        test_p_saido = score_saido_samples(
            model, test_samples, transform, device, args.batch_size
        )

        seen_cache: dict[int, tuple[dict[str, object], float, str]] = {}
        for test_generator in range(9):
            selection, rita_tau, saido_tau, scope = _calibration_subset(
                row_index,
                test_generator,
                val_p_saido,
                val_p_rita,
                val_labels,
                val_generators,
                args.seed,
                seen_cache,
                rita_capability,
            )
            weight = float(selection["w"])
            tau = float(selection["tau"])
            fallback = bool(selection["fallback"])

            test_mask = test_generators == test_generator
            p_s = test_p_saido[test_mask]
            p_r = test_p_rita[test_mask]
            y = test_labels[test_mask]
            p_fused = fuse_probabilities(p_s, p_r, weight)
            pred_saido = predictions_at_threshold(p_s, 0.5)
            pred_saido_calibrated = predictions_at_threshold(p_s, saido_tau)
            pred_rita = predictions_at_threshold(p_r, rita_tau)
            pred_fused = predictions_at_threshold(p_fused, tau)

            saido_matrix[row_index, test_generator] = accuracy(y, pred_saido)
            saido_cal_matrix[row_index, test_generator] = accuracy(y, pred_saido_calibrated)
            rita_matrix[row_index, test_generator] = accuracy(y, pred_rita)
            fused_matrix[row_index, test_generator] = accuracy(y, pred_fused)

            calibration_record = {
                "checkpoint_row": row_index,
                "checkpoint_file": checkpoint_path.name,
                "test_generator_id": test_generator,
                "seen": test_generator <= row_index,
                "calibration_scope": scope,
                "w": weight,
                "tau": tau,
                "fallback": fallback,
                "rita_tau": float(rita_tau),
                "saido_tau": float(saido_tau),
                **{
                    key: value
                    for key, value in selection.items()
                    if key not in {"w", "tau", "fallback"}
                },
            }
            calibration_records.append(calibration_record)

            test_indices = np.flatnonzero(test_mask)
            for offset, sample_index in enumerate(test_indices.tolist()):
                sample = test_samples[sample_index]
                audit_rows.append(
                    {
                        "checkpoint_row": row_index,
                        "checkpoint_file": checkpoint_path.name,
                        "test_generator_id": test_generator,
                        "test_generator": sample.generator,
                        "sample_key": sample.sample_key,
                        "is_fake": sample.is_fake,
                        "p_saido": f"{float(p_s[offset]):.8f}",
                        "p_rita": f"{float(p_r[offset]):.8f}",
                        "p_fused": f"{float(p_fused[offset]):.8f}",
                        "pred_saido": int(pred_saido[offset]),
                        "pred_saido_calibrated": int(pred_saido_calibrated[offset]),
                        "pred_rita": int(pred_rita[offset]),
                        "pred_fused": int(pred_fused[offset]),
                        "w": f"{weight:.4f}",
                        "tau": f"{tau:.4f}",
                        "tau_saido": f"{saido_tau:.4f}",
                        "fallback": int(fallback),
                        "calibration_scope": scope,
                    }
                )

        rita_fused_auc = _auc_by_generator(test_labels, test_p_saido, test_generators)
        print(
            f"[row {row_index}] SAIDO acc={np.mean(saido_matrix[row_index]):.4f}, "
            f"RITA acc={np.mean(rita_matrix[row_index]):.4f}, "
            f"fused acc={np.mean(fused_matrix[row_index]):.4f}, "
            f"SAIDO AUC(all)={rita_fused_auc['all']:.4f}",
            flush=True,
        )

    reference_check: dict[str, object] | None = None
    if args.reference_log:
        reference_path = Path(args.reference_log).resolve()
        reference = parse_reference_log(reference_path)
        max_abs_diff = float(np.max(np.abs(saido_matrix - reference)))
        reference_check = {
            "reference_log": str(reference_path),
            "max_abs_diff": max_abs_diff,
            "matched": bool(max_abs_diff <= 1e-4),
        }
        if not reference_check["matched"]:
            raise RuntimeError(
                f"Recomputed SAIDO matrix differs from {reference_path} "
                f"(max_abs_diff={max_abs_diff:.6f})"
            )
        print(f"[reference] SAIDO matrix matched, max_abs_diff={max_abs_diff:.6f}")

    for name, matrix in (
        ("saido", saido_matrix),
        ("rita", rita_matrix),
        ("saido_calibrated", saido_cal_matrix),
        ("fused", fused_matrix),
    ):
        write_matrix_csv(output_dir / f"matrix_{name}.csv", matrix)

    final_audit = [row for row in audit_rows if int(row["checkpoint_row"]) == 8]
    significance = build_significance_report(
        np.asarray([int(row["is_fake"]) for row in final_audit], dtype=np.int64),
        np.asarray([int(row["test_generator_id"]) for row in final_audit], dtype=np.int64),
        np.asarray([int(row["pred_saido"]) for row in final_audit], dtype=np.int64),
        np.asarray([int(row["pred_saido_calibrated"]) for row in final_audit], dtype=np.int64),
        np.asarray([int(row["pred_fused"]) for row in final_audit], dtype=np.int64),
        seed=args.seed,
        n_bootstrap=5000,
    )

    with (output_dir / "fusion_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit_rows)

    report = {
        "matrices": {
            "saido": saido_matrix.tolist(),
            "rita": rita_matrix.tolist(),
            "saido_calibrated": saido_cal_matrix.tolist(),
            "fused": fused_matrix.tolist(),
        },
        "metrics": {
            "saido": matrix_metrics(saido_matrix),
            "rita": matrix_metrics(rita_matrix),
            "saido_calibrated": matrix_metrics(saido_cal_matrix),
            "fused": matrix_metrics(fused_matrix),
        },
        "calibration": calibration_records,
        "significance": significance,
        "rita_auc": {
            "val": _auc_by_generator(val_labels, val_p_rita, val_generators),
            "test": _auc_by_generator(test_labels, test_p_rita, test_generators),
        },
        "rita_capability": {str(k): v for k, v in rita_capability.items()},
        "reference_check": reference_check,
        "config": {
            "w_grid": [0.05, 0.10, 0.20, 0.30],
            "tau_grid": [round(0.05 * i, 2) for i in range(1, 20)],
            "min_accuracy_improvement": 0.01,
            "seed": args.seed,
            "checkpoints": [path.name for path in checkpoints],
            "rita_scores": str(Path(args.rita_scores).resolve()),
        },
    }
    report_path = output_dir / "fusion_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)

    significance_path = output_dir / "significance_report.json"
    with significance_path.open("w", encoding="utf-8") as handle:
        json.dump(significance, handle, indent=2, allow_nan=False)

    print(f"[saved] {report_path}")
    print(f"[saved] {output_dir / 'fusion_audit.csv'} ({len(audit_rows)} rows)")
    for name in ("saido", "saido_calibrated", "rita", "fused"):
        metrics = report["metrics"][name]
        print(
            f"[summary] {name}: average_accuracy={metrics['average_accuracy']:.4f}, "
            f"forgetting={metrics['forgetting']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
