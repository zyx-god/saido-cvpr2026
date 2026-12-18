from __future__ import annotations

import unittest

import numpy as np

from rita_fusion.fusion import select_rita_threshold, select_saido_threshold
from rita_fusion.significance import (
    build_significance_report,
    compare_binary_predictions,
    holm_adjust,
    stratified_bootstrap_delta,
)


class SignificanceTests(unittest.TestCase):
    def test_exact_mcnemar_counts_and_p_value(self) -> None:
        labels = np.asarray([0, 1, 0, 1])
        reference = np.asarray([0, 1, 1, 0])
        candidate = np.asarray([0, 1, 0, 1])
        result = compare_binary_predictions(labels, reference, candidate)
        self.assertEqual(result["reference_only_correct"], 0)
        self.assertEqual(result["candidate_only_correct"], 2)
        self.assertAlmostEqual(result["delta_candidate_minus_reference"], 0.5)
        self.assertAlmostEqual(result["mcnemar_exact_p"], 0.5)

    def test_holm_adjust(self) -> None:
        adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)

    def test_stratified_bootstrap_is_finite_and_deterministic(self) -> None:
        labels = np.asarray([0, 1] * 10)
        reference = labels.copy()
        reference[[0, 1]] = 1 - reference[[0, 1]]
        candidate = labels.copy()
        strata = [f"g{i // 4}:{labels[i]}" for i in range(labels.size)]
        first = stratified_bootstrap_delta(
            labels, reference, candidate, strata, n_bootstrap=200, seed=3
        )
        second = stratified_bootstrap_delta(
            labels, reference, candidate, strata, n_bootstrap=200, seed=3
        )
        self.assertEqual(first, second)
        self.assertGreater(first["delta"], 0.0)
        self.assertLessEqual(first["bootstrap_ci_low"], first["delta"])
        self.assertGreaterEqual(first["bootstrap_ci_high"], first["delta"])

    def test_significance_report_shape(self) -> None:
        labels = np.asarray([0, 1] * 6)
        generators = np.asarray([0, 0, 1, 1, 2, 2] * 2)
        saido = labels.copy()
        saido[[0, 2]] = 1 - saido[[0, 2]]
        calibrated = labels.copy()
        fused = labels.copy()
        report = build_significance_report(
            labels, generators, saido, calibrated, fused, seed=0, n_bootstrap=100
        )
        self.assertIn("fused_vs_saido", report["overall"])
        self.assertIn("fused_vs_saido_calibrated", report["overall"])
        self.assertEqual(sorted(report["by_generator"]), ["0", "1", "2"])
        for generator in report["by_generator"].values():
            self.assertIn("mcnemar_p_holm", generator["fused_vs_saido"])


class ThresholdControlTests(unittest.TestCase):
    def test_saido_only_threshold_can_recover_miscalibration(self) -> None:
        labels = np.asarray([0, 1] * 20)
        p_saido = np.where(labels == 1, 0.40, 0.20)
        tau, acc = select_saido_threshold(p_saido, labels)
        self.assertAlmostEqual(tau, 0.4)
        self.assertAlmostEqual(acc, 1.0)

    def test_rita_threshold_helper_matches_same_behavior(self) -> None:
        labels = np.asarray([0, 1] * 20)
        scores = np.where(labels == 1, 0.40, 0.20)
        tau, acc = select_rita_threshold(scores, labels)
        self.assertAlmostEqual(tau, 0.4)
        self.assertAlmostEqual(acc, 1.0)


if __name__ == "__main__":
    unittest.main()
