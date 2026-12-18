from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


W_GRID = (0.05, 0.10, 0.20, 0.30)
TAU_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))
MIN_ACC_IMPROVEMENT = 0.01


def accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.size == 0:
        return float("nan")
    return float(np.mean(labels == predictions))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.size != s.size:
        raise ValueError("labels and scores must have the same length")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    sorted_labels = y[order]
    ranks = np.empty(y.size, dtype=np.float64)
    i = 0
    while i < y.size:
        j = i + 1
        while j < y.size and sorted_scores[j] == sorted_scores[i]:
            j += 1
        average_rank = (i + 1 + j) / 2.0
        ranks[i:j] = average_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[sorted_labels == 1]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fuse_probabilities(
    p_saido: np.ndarray,
    p_rita: np.ndarray,
    weight: float,
) -> np.ndarray:
    p_s = np.asarray(p_saido, dtype=np.float64)
    p_r = np.asarray(p_rita, dtype=np.float64)
    if p_s.shape != p_r.shape:
        raise ValueError("SAIDO and RITA arrays must have identical shapes")
    return (1.0 - weight) * p_s + weight * p_r


def predictions_at_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(probabilities, dtype=np.float64) >= float(threshold)).astype(np.int64)


def make_stratified_folds(
    labels: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if y.size < 2:
        return []
    classes, counts = np.unique(y, return_counts=True)
    n_splits = min(int(n_splits), int(np.min(counts)))
    if n_splits < 2:
        n_splits = min(int(n_splits), y.size)
        if n_splits < 2:
            return []
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(y.size)
        folds = [shuffled[i::n_splits] for i in range(n_splits)]
    else:
        rng = np.random.default_rng(seed)
        fold_indices: list[list[int]] = [[] for _ in range(n_splits)]
        for cls in classes:
            cls_indices = np.flatnonzero(y == cls)
            rng.shuffle(cls_indices)
            for rank, idx in enumerate(cls_indices):
                fold_indices[rank % n_splits].append(int(idx))
        folds = [np.asarray(sorted(part), dtype=np.int64) for part in fold_indices]

    all_indices = np.arange(y.size, dtype=np.int64)
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for val_idx in folds:
        if val_idx.size == 0:
            continue
        mask = np.ones(y.size, dtype=bool)
        mask[val_idx] = False
        result.append((all_indices[mask], val_idx))
    return result


def make_leave_one_generator_out_folds(
    generator_ids: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(generator_ids, dtype=np.int64).reshape(-1)
    all_indices = np.arange(groups.size, dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for group in np.unique(groups):
        val_idx = all_indices[groups == group]
        train_idx = all_indices[groups != group]
        if train_idx.size and val_idx.size:
            folds.append((train_idx, val_idx))
    return folds


def _best_threshold_for_weight(
    p_saido: np.ndarray,
    p_rita: np.ndarray,
    labels: np.ndarray,
    weight: float,
) -> tuple[float, float]:
    fused = fuse_probabilities(p_saido, p_rita, weight)
    best_tau = 0.5
    best_acc = -1.0
    for tau in TAU_GRID:
        acc = accuracy(labels, predictions_at_threshold(fused, tau))
        if acc > best_acc + 1e-12 or (
            abs(acc - best_acc) <= 1e-12 and abs(tau - 0.5) < abs(best_tau - 0.5)
        ):
            best_acc = acc
            best_tau = tau
    return best_tau, best_acc


def _mean_finite(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def select_fusion_with_cv(
    p_saido: np.ndarray,
    p_rita: np.ndarray,
    labels: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    min_acc_improvement: float = MIN_ACC_IMPROVEMENT,
) -> dict[str, object]:
    p_s = np.asarray(p_saido, dtype=np.float64).reshape(-1)
    p_r = np.asarray(p_rita, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if not (p_s.size == p_r.size == y.size):
        raise ValueError("p_saido, p_rita and labels must have the same length")

    if len(folds) < 2:
        return {
            "enabled": False,
            "fallback": True,
            "w": 0.0,
            "tau": 0.5,
            "calibration_n": int(y.size),
            "reason": "fewer than two calibration folds",
        }

    baseline_accs: list[float] = []
    baseline_aucs: list[float] = []
    for _train_idx, val_idx in folds:
        baseline_accs.append(accuracy(y[val_idx], predictions_at_threshold(p_s[val_idx], 0.5)))
        baseline_aucs.append(roc_auc(y[val_idx], p_s[val_idx]))
    baseline_cv_acc = _mean_finite(baseline_accs)
    baseline_cv_auc = _mean_finite(baseline_aucs)

    candidates: list[dict[str, float]] = []
    for weight in W_GRID:
        fold_accs: list[float] = []
        fold_aucs: list[float] = []
        for train_idx, val_idx in folds:
            tau, _ = _best_threshold_for_weight(
                p_s[train_idx], p_r[train_idx], y[train_idx], weight
            )
            fused_val = fuse_probabilities(p_s[val_idx], p_r[val_idx], weight)
            fold_accs.append(accuracy(y[val_idx], predictions_at_threshold(fused_val, tau)))
            fold_aucs.append(roc_auc(y[val_idx], fused_val))
        cv_acc = _mean_finite(fold_accs)
        cv_auc = _mean_finite(fold_aucs)
        acc_ok = np.isfinite(cv_acc) and cv_acc >= baseline_cv_acc + min_acc_improvement - 1e-12
        auc_ok = np.isfinite(cv_auc) and (
            not np.isfinite(baseline_cv_auc) or cv_auc >= baseline_cv_auc - 1e-12
        )
        if acc_ok and auc_ok:
            candidates.append(
                {
                    "w": float(weight),
                    "cv_accuracy": float(cv_acc),
                    "cv_auc": float(cv_auc),
                }
            )

    if not candidates:
        return {
            "enabled": False,
            "fallback": True,
            "w": 0.0,
            "tau": 0.5,
            "calibration_n": int(y.size),
            "cv_saido_accuracy": baseline_cv_acc,
            "cv_saido_auc": baseline_cv_auc,
            "cv_fused_accuracy": baseline_cv_acc,
            "cv_fused_auc": baseline_cv_auc,
            "reason": "no candidate passed the validation gate",
        }

    selected = sorted(
        candidates,
        key=lambda c: (-c["cv_accuracy"], -c["cv_auc"], c["w"]),
    )[0]
    weight = float(selected["w"])
    tau, _ = _best_threshold_for_weight(p_s, p_r, y, weight)
    return {
        "enabled": True,
        "fallback": False,
        "w": weight,
        "tau": float(tau),
        "calibration_n": int(y.size),
        "cv_saido_accuracy": baseline_cv_acc,
        "cv_saido_auc": baseline_cv_auc,
        "cv_fused_accuracy": float(selected["cv_accuracy"]),
        "cv_fused_auc": float(selected["cv_auc"]),
        "reason": "validation gate passed",
    }


def select_rita_threshold(p_rita: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    scores = np.asarray(p_rita, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if scores.size != y.size or scores.size == 0:
        raise ValueError("RITA scores and labels must be non-empty and aligned")
    return _best_threshold_for_weight(
        np.full_like(scores, 0.5), scores, y, weight=1.0
    )


def select_saido_threshold(p_saido: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    scores = np.asarray(p_saido, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if scores.size != y.size or scores.size == 0:
        raise ValueError("SAIDO scores and labels must be non-empty and aligned")
    return _best_threshold_for_weight(scores, scores, y, weight=0.0)


def matrix_metrics(matrix: np.ndarray) -> dict[str, float]:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square matrix, got {arr.shape}")
    n = arr.shape[0]
    lower = [arr[i, k] for i in range(n) for k in range(i + 1)]
    forgetting = [arr[k, k] - arr[n - 1, k] for k in range(n)]
    return {
        "average_accuracy": float(np.mean(lower)),
        "forgetting": float(np.mean(forgetting)),
    }
