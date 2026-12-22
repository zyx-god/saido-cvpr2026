from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from comparison.external.npr.npr_model import load_npr_checkpoint, npr_resnet50


class NprCheckpointTests(unittest.TestCase):
    def test_loads_plain_and_wrapped_prefixed_checkpoints(self) -> None:
        source = npr_resnet50()
        plain = {key: value.detach().clone() for key, value in source.state_dict().items()}
        wrapped = {"model": {f"module.{key}": value for key, value in plain.items()}}

        with tempfile.TemporaryDirectory() as tmp:
            plain_path = Path(tmp) / "plain.pth"
            wrapped_path = Path(tmp) / "wrapped.pth"
            torch.save(plain, plain_path)
            torch.save(wrapped, wrapped_path)

            for path in (plain_path, wrapped_path):
                target = npr_resnet50()
                load_npr_checkpoint(target, str(path))
                self.assertTrue(
                    torch.equal(
                        target.state_dict()["fc1.weight"],
                        source.state_dict()["fc1.weight"],
                    )
                )


if __name__ == "__main__":
    unittest.main()
