from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import torch
from PIL import Image
from torch import nn

from comparison.external.aide import run_aide_sequential as aide_runner
from comparison.external.aide.aide_model import AIDEModel


class _DummyResNet(nn.Module):
    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(30, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.proj(x.mean(dim=(2, 3))))


class _DummyConvNext(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_ones((x.shape[0], self.dim, 8, 8)) * self.scale


class _FakeScaler:
    def __init__(self) -> None:
        self.value = 1024.0

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        del optimizer

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        self.value = max(self.value / 2.0, 1.0)

    def get_scale(self) -> float:
        return self.value


def _tiny_model() -> AIDEModel:
    return AIDEModel(
        num_classes=2,
        convnext_dim=8,
        convnext_proj_dim=4,
        resnet_dim=16,
        convnext_trunk=_DummyConvNext(8),
        model_min=_DummyResNet(16),
        model_max=_DummyResNet(16),
    )


class AideAmpRecoveryTests(unittest.TestCase):
    def test_main_skips_one_nonfinite_gradient_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset_v2"
            captions = root / "captions"
            captions.mkdir(parents=True)
            header = "path\tcaption\tscene_id\t_\tmodel_label\trealfake_label\n"
            for split in ("train", "val", "test"):
                lines = [header]
                for generator_id in range(2):
                    for label, folder in ((0, "real"), (1, "fake")):
                        relative = (
                            Path(folder) / f"g{generator_id}_{split}_{label}.png"
                        )
                        image_path = root / relative
                        image_path.parent.mkdir(parents=True, exist_ok=True)
                        Image.new("RGB", (64, 64)).save(image_path)
                        lines.append(
                            f"./dataset_v2/{relative.as_posix()}\tAnimal\t0\t_"
                            f"\t{generator_id}\t{label}\n"
                        )
                (captions / f"{split}.txt").write_text(
                    "".join(lines), encoding="utf-8"
                )

            resnet_path = Path(tmp) / "resnet.pth"
            convnext_path = Path(tmp) / "convnext.pth"
            resnet_path.write_bytes(b"stub")
            convnext_path.write_bytes(b"stub")
            output_dir = Path(tmp) / "aide_amp_output"
            real_clip = torch.nn.utils.clip_grad_norm_
            calls = {"count": 0}

            def clip_once_overflow(parameters, max_norm):
                calls["count"] += 1
                if calls["count"] == 1:
                    return torch.tensor(float("inf"))
                return real_clip(parameters, max_norm)

            with mock.patch.object(
                aide_runner, "GENERATOR_COUNT", 2
            ), mock.patch.object(
                aide_runner, "aide_model", lambda num_classes=2: _tiny_model()
            ), mock.patch.object(
                aide_runner,
                "load_resnet50_backbone",
                return_value={"loaded_keys": 1},
            ), mock.patch.object(
                aide_runner,
                "load_convnext_xxlarge_backbone",
                return_value={"loaded_keys": 1},
            ), mock.patch.object(
                aide_runner, "resolve_amp", return_value=True
            ), mock.patch.object(
                aide_runner,
                "autocast_context",
                side_effect=lambda enabled: nullcontext(),
            ), mock.patch.object(
                aide_runner,
                "make_grad_scaler",
                side_effect=lambda enabled: _FakeScaler(),
            ), mock.patch.object(
                torch.nn.utils,
                "clip_grad_norm_",
                side_effect=clip_once_overflow,
            ):
                status = aide_runner.main(
                    [
                        "--resnet-path",
                        str(resnet_path),
                        "--convnext-path",
                        str(convnext_path),
                        "--dataset-root",
                        str(root),
                        "--captions-dir",
                        str(captions),
                        "--output-dir",
                        str(output_dir),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "2",
                        "--grad-accum",
                        "1",
                        "--val-every",
                        "1",
                        "--precompute-batch-size",
                        "2",
                        "--blur-prob",
                        "0",
                        "--jpeg-prob",
                        "0",
                        "--device",
                        "cpu",
                        "--num-workers",
                        "0",
                    ]
                )

            self.assertEqual(status, 0)
            report = json.loads(
                (output_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["config"]["skipped_nonfinite_grad_steps"], 1)
            self.assertIn(
                "skipped non-finite AMP gradient",
                (output_dir / "training_log.txt").read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
