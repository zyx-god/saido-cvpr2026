from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from torch import nn

from rita_fusion import verify_rita_outputs as verify_module


class _ProcessedMaskDummy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_classes = 4
        self.eos_token_id = 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        step = int(x[0, 4, 0, 0].item())
        logits = torch.zeros((batch, 4, height, width), device=x.device)
        if step == 0:
            logits[:, 0, :, : width // 2] = 8.0
            logits[:, 3, :, width // 2 :] = 8.0
        elif step == 1:
            logits[:, 2] = 8.0
            logits[:, 1, :, -max(width // 20, 1) :] = 8.0
        else:
            logits[:, 2] = 8.0
        return logits


class VerifyRitaOutputsMainTests(unittest.TestCase):
    def test_main_flags_processed_mask_mismatch_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_path = root / "sample.png"
            Image.new("RGB", (32, 32), color=(120, 80, 40)).save(image_path)
            checkpoint = root / "best.pth"
            checkpoint.write_bytes(b"stub")
            output_dir = root / "verification"
            with mock.patch.object(
                verify_module,
                "resolve_device",
                return_value=torch.device("cpu"),
            ), mock.patch.object(
                verify_module,
                "load_rita_model",
                return_value=_ProcessedMaskDummy(),
            ):
                with self.assertRaises(RuntimeError):
                    verify_module.main(
                        [
                            "--rita-ckpt",
                            str(checkpoint),
                            "--image",
                            str(image_path),
                            "--output-dir",
                            str(output_dir),
                            "--device",
                            "cpu",
                        ]
                    )

            report = json.loads(
                (output_dir / "rita_output_verification.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertFalse(report["verification_passed"])
            self.assertFalse(
                report["checks"]["official_processed_masks_match_binary"]
            )
            self.assertGreater(
                report["total_official_processed_mask_mismatch_pixels"], 0
            )
            self.assertTrue((output_dir / "rita_aux_masks.npz").is_file())
            self.assertTrue(
                (output_dir / "overlays" / "000_tamper_overlay.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
