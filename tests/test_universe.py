from __future__ import annotations

import unittest

import torch

from comparison.external.universe.run_universe_sequential import (
    _accuracy,
    train_linear_head,
)


class UniverseLinearHeadTests(unittest.TestCase):
    def test_linear_head_learns_separable_features(self) -> None:
        torch.manual_seed(0)
        labels = torch.tensor([0.0, 1.0] * 40)
        features = torch.randn(80, 16)
        features[labels == 1, 0] += 3.0
        features[labels == 0, 0] -= 3.0
        head = train_linear_head(
            features,
            labels,
            epochs=10,
            batch_size=16,
            lr=1e-2,
            weight_decay=0.0,
            seed=0,
        )
        self.assertGreater(_accuracy(head, features, labels), 0.95)


if __name__ == "__main__":
    unittest.main()
