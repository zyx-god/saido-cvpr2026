from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def _mcnemar_exact_p(reference_only: int, candidate_only: int) -> float:
    discordant = reference_only + candidate_only
    if discordant == 0:
        return 1.0
    tail = 0.0
    for count in range(min(reference_only, candidate_only) + 1):
        tail += math.comb(discordant, count) * (0.5 ** discordant)
    return float(min(1.0, 2.0 * tail))


def compare_binary_predictions(
    labels: np.ndarray,
    reference_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    reference = np.asarray(reference_predictions, dtype=np.int64).reshape(-1)
    candidate = np.asarray(candidate_predictions, dtype=np.int64).reshape(-1)
    if not (y.size == reference.size == candidate.size):
        raise ValueError("labels and predictions must have the same length")

    reference_correct = reference == y
    candidate_correct = candidate == y
    reference_only = int(np.sum(reference_correct & ~candidate_correct))
    candidate_only = int(np.sum(~reference_correct & candidate_correct))
    return {
        "n": int(y.size),
        "reference_accuracy": float(np.mean(reference_correct)),
        "candidate_accuracy": float(np.mean(candidate_correct)),
        "delta_candidate_minus_reference": float(
            np.mean(candidate_correct) - np.mean(reference_correct)
        ),
        "reference_only_correct": reference_only,
        "candidate_only_correct": candidate_only,
        "discordant_pairs": reference_only + candidate_only,
        "mcnemar_exact_p": _mcnemar_exact_p(reference_only, candidate_only),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    total = len(items)
    running = 0.0
    for index, (key, p_value) in enumerate(items):
        candidate = min(1.0, (total - index) * float(p_value))
        running = max(running, candidate)
        adjusted[key] = float(running)
    return adjusted


def stratified_bootstrap_delta(
    labels: np.ndarray,
    reference_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
    strata: Sequence[object],
    *,
    n_bootstrap: int = 5000,
    seed: int = 0,
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    reference = np.asarray(reference_predictions, dtype=np.int64).reshape(-1)
    candidate = np.asarray(candidate_predictions, dtype=np.int64).reshape(-1)
    groups = np.asarray(list(strata), dtype=object).reshape(-1)
    if not (y.size == reference.size == candidate.size == groups.size):
        raise ValueError("labels, predictions, and strata must have the same length")
    if y.size == 0:
        raise ValueError("cannot bootstrap an empty sample")

    delta_each = (candidate == y).astype(np.float64) - (reference == y).astype(np.float64)
    strata_indices: list[np.ndarray] = []
    for key in sorted(set(groups.tolist()), key=lambda value: str(value)):
        strata_indices.append(np.flatnonzero(groups == key))

    rng = np.random.default_rng(seed)
    bootstrap = np.empty(int(n_bootstrap), dtype=np.float64)
    for iteration in range(int(n_bootstrap)):
        sampled_parts = []
        for indices in strata_indices:
            sampled_parts.append(
                delta_each[rng.choice(indices, size=indices.size, replace=True)]
            )
        sample = np.concatenate(sampled_parts)
        bootstrap[iteration] = float(np.mean(sample))

    return {
        "delta": float(np.mean(delta_each)),
        "bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
        "bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }


def build_significance_report(
    labels: np.ndarray,
    generator_ids: np.ndarray,
    pred_saido: np.ndarray,
    pred_saido_calibrated: np.ndarray,
    pred_fused: np.ndarray,
    *,
    seed: int = 0,
    n_bootstrap: int = 5000,
) -> dict[str, object]:
    comparisons = {
        "fused_vs_saido": (pred_saido, pred_fused),
        "fused_vs_saido_calibrated": (pred_saido_calibrated, pred_fused),
    }
    y = np.asarray(labels, dtype=np.int64)
    generators = np.asarray(generator_ids, dtype=np.int64)

    overall: dict[str, object] = {}
    by_generator: dict[str, dict[str, object]] = {}
    p_values_by_comparison: dict[str, dict[str, float]] = {}

    for comparison_name, (reference, candidate) in comparisons.items():
        overall_result = compare_binary_predictions(y, reference, candidate)
        overall_result.update(
            stratified_bootstrap_delta(
                y,
                reference,
                candidate,
                [f"{int(g)}:{int(label)}" for g, label in zip(generators, y)],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        )
        overall[comparison_name] = overall_result

        raw_p_values: dict[str, float] = {}
        for generator_id in sorted(set(int(value) for value in generators.tolist())):
            mask = generators == generator_id
            result = compare_binary_predictions(
                y[mask], reference[mask], candidate[mask]
            )
            by_generator.setdefault(str(generator_id), {})[comparison_name] = result
            raw_p_values[str(generator_id)] = float(result["mcnemar_exact_p"])
        p_values_by_comparison[comparison_name] = raw_p_values

    for comparison_name, raw in p_values_by_comparison.items():
        adjusted = holm_adjust(raw)
        for generator_id, p_adjusted in adjusted.items():
            by_generator[generator_id][comparison_name]["mcnemar_p_holm"] = p_adjusted

    return {
        "primary_checkpoint_row": 8,
        "overall": overall,
        "by_generator": by_generator,
        "notes": {
            "mcnemar": "Exact two-sided McNemar test on paired binary predictions.",
            "holm": "Holm correction is applied across the nine test generators.",
            "bootstrap": "Paired accuracy-difference bootstrap is stratified by generator and class label.",
        },
    }
