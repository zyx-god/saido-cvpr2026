from __future__ import annotations

import unittest

import numpy as np

from rita_fusion.fusion import make_stratified_folds
from rita_fusion.gating import (
    bootstrap_auc_ci,
    select_fusion_against_calibrated_with_cv,
)


class CapabilityGateTests(unittest.TestCase):
    def test_bootstrap_auc_separates_signal_from_noise(self) -> None:
        labels = np.asarray([0, 1] * 30)
        good = np.where(labels == 1, 0.9, 0.1)
        bad = np.where(labels == 1, 0.1, 0.9)
        good_stats = bootstrap_auc_ci(labels, good, n_bootstrap=300, seed=0)
        bad_stats = bootstrap_auc_ci(labels, bad, n_bootstrap=300, seed=0)
        self.assertAlmostEqual(float(good_stats["auc"]), 1.0)
        self.assertGreater(float(good_stats["ci_low"]), 0.5)
        self.assertAlmostEqual(float(bad_stats["auc"]), 0.0)
        self.assertLess(float(bad_stats["ci_high"]), 0.5)


class CalibratedBaselineGateTests(unittest.TestCase):
    def test_fallback_uses_calibrated_saido_threshold(self) -> None:
        labels = np.asarray([0, 1] * 20)
        p_saido = np.where(labels == 1, 0.40, 0.20)
        p_rita = np.where(labels == 1, 0.20, 0.40)
        folds = make_stratified_folds(labels, n_splits=5, seed=0)
        result = select_fusion_against_calibrated_with_cv(
            p_saido, p_rita, labels, folds
        )
        self.assertTrue(bool(result["fallback"]))
        self.assertEqual(float(result["w"]), 0.0)
        self.assertAlmostEqual(float(result["tau"]), 0.4)

    def test_helpful_rita_must_beat_calibrated_baseline(self) -> None:
        labels = np.asarray([0, 1] * 20)
        # Reversed SAIDO margin: default and calibrated thresholds are both weak.
        p_saido = np.where(labels == 1, 0.45, 0.55)
        p_rita = np.where(labels == 1, 0.90, 0.10)
        folds = make_stratified_folds(labels, n_splits=5, seed=0)
        result = select_fusion_against_calibrated_with_cv(
            p_saido, p_rita, labels, folds
        )
        self.assertFalse(bool(result["fallback"]))
        self.assertGreater(float(result["w"]), 0.0)
        self.assertGreaterEqual(
            float(result["cv_fused_accuracy"]),
            float(result["cv_saido_accuracy"]) + 0.01 - 1e-12,
        )


if __name__ == "__main__":
    unittest.main()
