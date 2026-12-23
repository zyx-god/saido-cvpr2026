from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image
from torch import nn

from comparison.external.aide import run_aide_sequential as aide_runner
from comparison.external.aide.aide_model import (
    AIDEModel,
    AidResNetFeatures,
    ConvNeXtXXLargeTrunk,
    aide_checkpoint_state_dict,
    configure_aide_trainable,
    load_aide_checkpoint,
    load_convnext_xxlarge_backbone,
    load_resnet50_backbone,
)
from comparison.external.aide.dct import DCTBaseRecModule


class _DummyResNet(nn.Module):
    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(30, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3))
        return self.bn(self.proj(pooled))


class _DummyConvNext(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = x.new_ones((x.shape[0], self.dim, 8, 8)) * self.scale
        return value


class _TinyTrunk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(2, 2))


def _tiny_aide_model() -> AIDEModel:
    return AIDEModel(
        num_classes=2,
        convnext_dim=8,
        convnext_proj_dim=4,
        resnet_dim=16,
        convnext_trunk=_DummyConvNext(8),
        model_min=_DummyResNet(16),
        model_max=_DummyResNet(16),
    )


class AIDEModelTests(unittest.TestCase):
    def test_convnext_structure_matches_xxlarge_signature(self) -> None:
        with torch.device("meta"):
            model = ConvNeXtXXLargeTrunk()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 843398016)
        state = model.state_dict()
        self.assertIn("stem.0.weight", state)
        self.assertIn("stages.2.blocks.29.gamma", state)
        self.assertIn("stages.3.blocks.2.gamma", state)
        self.assertIn("head.norm.weight", state)

    def test_forward_cache_scope_and_backward(self) -> None:
        torch.manual_seed(0)
        model = _tiny_aide_model()
        configure_aide_trainable(model)
        self.assertTrue(model.model_min.proj.weight.requires_grad)
        self.assertTrue(model.model_max.proj.weight.requires_grad)
        self.assertTrue(model.fc.fc1.weight.requires_grad)
        self.assertFalse(model.convnext_proj.weight.requires_grad)
        self.assertFalse(model.openclip_convnext_xxl.scale.requires_grad)
        self.assertFalse(model.hpf.hpf.weight.requires_grad)

        inputs = torch.randn(2, 5, 3, 256, 256)
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertIsNotNone(model.model_min.proj.weight.grad)
        self.assertIsNotNone(model.fc.fc1.weight.grad)
        self.assertIsNone(model.convnext_proj.weight.grad)
        self.assertIsNone(model.hpf.hpf.weight.grad)

        model.zero_grad(set_to_none=True)
        model.eval()
        cached = model.project_convnext(inputs[:, 4])
        self.assertEqual(tuple(cached.shape), (2, 4))
        self.assertFalse(cached.requires_grad)
        with torch.no_grad():
            direct = model(inputs)
            cached_logits = model(
                inputs,
                cached_projected=cached,
                use_cached=torch.tensor([True, True]),
            )
            partial_logits = model(
                inputs,
                cached_projected=cached,
                use_cached=torch.tensor([True, False]),
            )
        self.assertTrue(torch.allclose(direct, cached_logits))
        self.assertTrue(torch.allclose(direct, partial_logits))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with torch.no_grad():
                mixed_logits = model(
                    inputs,
                    cached_projected=cached,
                    use_cached=torch.tensor([True, False]),
                )
        self.assertTrue(torch.isfinite(mixed_logits).all())

    def test_dct_and_perturbation_contract(self) -> None:
        dct = DCTBaseRecModule()
        image = torch.rand(3, 128, 128)
        first = dct(image)
        second = dct(image)
        self.assertEqual(len(first), 4)
        for left, right in zip(first, second):
            self.assertEqual(tuple(left.shape), (3, 32, 32))
            self.assertTrue(torch.equal(left, right))

        tensor = torch.rand(3, 64, 64)
        perturbed, flag = aide_runner.apply_training_perturbations(
            tensor, blur_prob=1.0, jpeg_prob=1.0
        )
        self.assertTrue(flag)
        self.assertEqual(tuple(perturbed.shape), (3, 64, 64))
        self.assertTrue(torch.isfinite(perturbed).all())

    def test_backbone_loaders_and_checkpoint_roundtrip(self) -> None:
        branch = AidResNetFeatures((1, 1, 1, 1))
        source_state = branch.state_dict()
        fake_resnet = {key: value.clone() for key, value in source_state.items()}
        fake_resnet["conv1.weight"] = torch.zeros(64, 3, 7, 7)
        fake_resnet["bn1.weight"] = torch.full_like(fake_resnet["bn1.weight"], 2.5)
        for key in list(fake_resnet):
            if key.endswith(".num_batches_tracked"):
                del fake_resnet[key]
        fake_resnet["fc.weight"] = torch.zeros(1000, 2048)
        target = SimpleNamespace(
            model_min=copy.deepcopy(branch),
            model_max=copy.deepcopy(branch),
        )

        with tempfile.TemporaryDirectory() as tmp:
            resnet_path = Path(tmp) / "resnet50.pth"
            torch.save(fake_resnet, resnet_path)
            metadata = load_resnet50_backbone(target, resnet_path)
            self.assertGreater(metadata["loaded_keys"], 80)
            self.assertTrue(torch.all(target.model_min.bn1.weight == 2.5))
            self.assertTrue(torch.all(target.model_max.bn1.weight == 2.5))

            fake_convnext = {
                "visual.trunk.stem.0.weight": torch.full((2, 2), 3.0),
                "visual.trunk.stem.0.bias": torch.ones(2),
                "visual.head.weight": torch.zeros(1),
            }
            convnext_path = Path(tmp) / "open_clip.pth"
            torch.save({"state_dict": fake_convnext}, convnext_path)
            conv_target = SimpleNamespace(openclip_convnext_xxl=_TinyTrunk())
            conv_meta = load_convnext_xxlarge_backbone(conv_target, convnext_path)
            self.assertEqual(conv_meta["loaded_keys"], 2)
            self.assertTrue(
                torch.all(conv_target.openclip_convnext_xxl.stem[0].weight == 3.0)
            )

            model = _tiny_aide_model()
            model.train()
            logits = model(torch.randn(2, 5, 3, 256, 256))
            logits.sum().backward()
            checkpoint_path = Path(tmp) / "aide.pth"
            torch.save(aide_checkpoint_state_dict(model), checkpoint_path)
            restored = _tiny_aide_model()
            load_aide_checkpoint(restored, checkpoint_path)
            self.assertTrue(
                torch.equal(restored.fc.fc1.weight, model.fc.fc1.weight)
            )
            self.assertTrue(
                torch.equal(
                    restored.model_min.bn.running_mean,
                    model.model_min.bn.running_mean,
                )
            )

            broken = aide_checkpoint_state_dict(model)
            del broken[next(iter(broken))]
            torch.save(broken, checkpoint_path)
            with self.assertRaises(ValueError):
                load_aide_checkpoint(restored, checkpoint_path)

    def test_main_smoke_with_two_generators(self) -> None:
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
                        Image.new(
                            "RGB", (64, 64), color=(40 * generator_id, 100, 180)
                        ).save(image_path)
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
            output_dir = Path(tmp) / "aide_output"
            with mock.patch.object(
                aide_runner, "GENERATOR_COUNT", 2
            ), mock.patch.object(
                aide_runner, "aide_model", lambda num_classes=2: _tiny_aide_model()
            ), mock.patch.object(
                aide_runner,
                "load_resnet50_backbone",
                return_value={"loaded_keys": 1},
            ), mock.patch.object(
                aide_runner,
                "load_convnext_xxlarge_backbone",
                return_value={"loaded_keys": 1},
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
                        "--amp",
                        "off",
                        "--device",
                        "cpu",
                        "--num-workers",
                        "0",
                    ]
                )

            self.assertEqual(status, 0)
            self.assertTrue((output_dir / "matrix.csv").is_file())
            self.assertTrue((output_dir / "model" / "model_aide_time00.pth").is_file())
            self.assertTrue((output_dir / "model" / "model_aide_time01.pth").is_file())
            report = json.loads(
                (output_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(report["matrix"]), 2)
            self.assertEqual(len(report["matrix"][0]), 2)
            target = _tiny_aide_model()
            load_aide_checkpoint(
                target, output_dir / "model" / "model_aide_time01.pth"
            )


if __name__ == "__main__":
    unittest.main()
