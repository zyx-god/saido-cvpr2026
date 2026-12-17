from __future__ import annotations

import hashlib
import unittest

import numpy as np
import torch

from rita_fusion.fusion import make_stratified_folds, select_fusion_with_cv
from rita_fusion.rita_model import RITA


class RitaCheckpointContractTests(unittest.TestCase):
    def test_official_state_dict_signature(self) -> None:
        model = RITA(num_classes=4)
        digest = hashlib.sha256()
        for key, value in model.state_dict().items():
            digest.update(key.encode("utf-8"))
            digest.update(b"|")
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(b"\n")
        self.assertEqual(len(model.state_dict()), 631)
        self.assertEqual(
            digest.hexdigest(),
            "6159937ebaa556171949adb4cb5880c39af268e81d8dd38ed76d8c8aa369d7eb",
        )


class ShuffledRitaGateTests(unittest.TestCase):
    def test_shuffled_rita_falls_back_for_confident_saido(self) -> None:
        labels_t = torch.tensor([0, 1] * 20, dtype=torch.int64)
        labels = labels_t.numpy()
        p_saido = torch.where(labels_t == 1, torch.tensor(0.95), torch.tensor(0.05)).numpy()
        base = torch.where(labels_t == 1, torch.tensor(0.90), torch.tensor(0.10)).numpy()
        p_rita = np.random.default_rng(7).permutation(base)
        folds = make_stratified_folds(labels, n_splits=5, seed=0)
        result = select_fusion_with_cv(p_saido, p_rita, labels, folds)
        self.assertTrue(bool(result["fallback"]))
        self.assertEqual(float(result["w"]), 0.0)
        self.assertEqual(float(result["tau"]), 0.5)


if __name__ == "__main__":
    unittest.main()
