from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .fusion import (
    MIN_ACC_IMPROVEMENT,
    W_GRID,
    _best_threshold_for_weight,
    _mean_finite,
    accuracy,
    fuse_probabilities,
    predictions_at_threshold,
    roc_auc,
)


def bootstrap_auc_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.size != s.size or y.size == 0:
        raise ValueError("labels and scores must be non-empty and aligned")
    auc_value = roc_auc(y, s)
    if not np.isfinite(auc_value):
        return {
            "auc": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": int(y.size),
            "n_bootstrap": int(n_bootstrap),
            "seed": int(seed),
        }

    pos_indices = np.flatnonzero(y == 1)
    neg_indices = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    samples = np.empty(int(n_bootstrap), dtype=np.float64)
    for iteration in range(int(n_bootstrap)):
        sampled = np.concatenate(
            [
                rng.choice(pos_indices, size=pos_indices.size, replace=True),
                rng.choice(neg_indices, size=neg_indices.size, replace=True),
            ]
        )
        samples[iteration] = roc_auc(y[sampled], s[sampled])

    return {
        "auc": float(auc_value),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "n": int(y.size),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }


def select_fusion_against_calibrated_with_cv(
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

    saido_tau, _ = _best_threshold_for_weight(p_s, p_s, y, weight=0.0)
    if len(folds) < 2:
        return {
            "enabled": False,
            "fallback": True,
            "w": 0.0,
            "tau": float(saido_tau),
            "calibration_n": int(y.size),
            "reason": "fewer than two calibration folds",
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
            fold_accs.append(
                accuracy(y[val_idx], predictions_at_threshold(fused_val, tau))
            )
            fold_aucs.append(roc_auc(y[val_idx], fused_val))
        cv_acc = _mean_finite(fold_accs)
        cv_auc = _mean_finite(fold_aucs)
        acc_ok = (
            np.isfinite(cv_acc)
            and cv_acc >= baseline_cv_acc + min_acc_improvement - 1e-12
        )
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
            "tau": float(saido_tau),
            "calibration_n": int(y.size),
            "cv_saido_accuracy": baseline_cv_acc,
            "cv_saido_auc": baseline_cv_auc,
            "cv_fused_accuracy": baseline_cv_acc,
            "cv_fused_auc": baseline_cv_auc,
            "reason": "no candidate beat calibrated SAIDO",
        }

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
        "calibration_n": int(y.size),
        "cv_saido_accuracy": baseline_cv_acc,
        "cv_saido_auc": baseline_cv_auc,
        "cv_fused_accuracy": float(selected["cv_accuracy"]),
        "cv_fused_auc": float(selected["cv_auc"]),
        "reason": "candidate beat calibrated SAIDO",
    }
