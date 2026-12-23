from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from comparison.external.tang import run_tang_sequential as tang_runner
from comparison.external.tang.run_tang_sequential import (
    center_loss,
    knowledge_distillation_loss,
    main as tang_main,
    progressive_update_center,
    rkd_loss,
    select_rehearsal_memory,
)
from comparison.external.tang.tang_model import (
    RelaxTripletLoss,
    TangViT,
    configure_tang_trainable,
    load_google_vit_npz,
    load_tang_checkpoint,
    tang_trainable_state_dict,
)
from rita_fusion.data import SampleSpec


def _tiny_model() -> TangViT:
    return TangViT(
        embed_dim=32,
        depth=3,
        num_heads=4,
        adapter_dim=4,
        shuffle_dim=4,
    )


def _tiny_npz_arrays(
    embed_dim: int = 32, num_heads: int = 4, depth: int = 3
) -> dict[str, np.ndarray]:
    head_dim = embed_dim // num_heads
    hidden = embed_dim * 4
    arrays: dict[str, np.ndarray] = {
        "embedding/kernel": np.full(
            (16, 16, 3, embed_dim), 0.25, dtype=np.float32
        ),
        "embedding/bias": np.full(embed_dim, 0.5, dtype=np.float32),
        "cls": np.full((1, 1, embed_dim), 0.75, dtype=np.float32),
        "Transformer/posembed_input/pos_embedding": np.zeros(
            (1, 197, embed_dim), dtype=np.float32
        ),
        "Transformer/encoder_norm/scale": np.ones(embed_dim, dtype=np.float32),
        "Transformer/encoder_norm/bias": np.zeros(embed_dim, dtype=np.float32),
    }
    for index in range(depth):
        prefix = f"Transformer/encoderblock_{index}/"
        attention = prefix + "MultiHeadDotProductAttention_1/"
        arrays[prefix + "LayerNorm_0/scale"] = np.ones(
            embed_dim, dtype=np.float32
        )
        arrays[prefix + "LayerNorm_0/bias"] = np.zeros(
            embed_dim, dtype=np.float32
        )
        arrays[prefix + "LayerNorm_2/scale"] = np.ones(
            embed_dim, dtype=np.float32
        )
        arrays[prefix + "LayerNorm_2/bias"] = np.zeros(
            embed_dim, dtype=np.float32
        )
        for projection in ("query", "key", "value"):
            arrays[attention + projection + "/kernel"] = np.full(
                (embed_dim, num_heads, head_dim),
                index + 1.0,
                dtype=np.float32,
            )
            arrays[attention + projection + "/bias"] = np.zeros(
                (num_heads, head_dim), dtype=np.float32
            )
        arrays[attention + "out/kernel"] = np.full(
            (num_heads, head_dim, embed_dim),
            index + 2.0,
            dtype=np.float32,
        )
        arrays[attention + "out/bias"] = np.zeros(embed_dim, dtype=np.float32)
        arrays[prefix + "MlpBlock_3/Dense_0/kernel"] = np.full(
            (embed_dim, hidden), index + 3.0, dtype=np.float32
        )
        arrays[prefix + "MlpBlock_3/Dense_0/bias"] = np.zeros(
            hidden, dtype=np.float32
        )
        arrays[prefix + "MlpBlock_3/Dense_1/kernel"] = np.full(
            (hidden, embed_dim), index + 4.0, dtype=np.float32
        )
        arrays[prefix + "MlpBlock_3/Dense_1/bias"] = np.zeros(
            embed_dim, dtype=np.float32
        )
    return arrays


def _sample(index: int, generator_id: int, is_fake: int) -> SampleSpec:
    return SampleSpec(
        sample_key=f"sample_{index}.png",
        split="train",
        is_fake=is_fake,
        generator_id=generator_id,
        generator=str(generator_id),
        scene_id=0,
        scene="Animal",
        raw_path=f"./sample_{index}.png",
        full_path=Path(f"/tmp/sample_{index}.png"),
    )


class TangModelTests(unittest.TestCase):
    def test_forward_backward_and_trainable_scope(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model()
        configure_tang_trainable(model)
        self.assertFalse(model.patch_embed.proj.weight.requires_grad)
        self.assertTrue(model.head.weight.requires_grad)
        self.assertTrue(model.blocks[0].adapter_mlp.adapter_down.weight.requires_grad)
        self.assertTrue(
            model.blocks[-1].shuffle_mlp.shuffle_gate.gate[0].weight.requires_grad
        )

        images = torch.randn(1, 3, 224, 224)
        logits, output = model(images)
        self.assertEqual(tuple(logits.shape), (1, 2))
        self.assertEqual(
            set(output["shuffle_net"]),
            {"x_1", "x_2", "x_no_1", "x_no_2", "x_shuffle_1", "x_shuffle_2"},
        )
        logits.sum().backward()
        self.assertIsNotNone(model.head.weight.grad)
        self.assertIsNotNone(model.blocks[0].adapter_mlp.adapter_down.weight.grad)
        self.assertIsNone(model.patch_embed.proj.weight.grad)

        configure_tang_trainable(model, freeze_adapters=True)
        self.assertFalse(
            model.blocks[0].adapter_mlp.adapter_down.weight.requires_grad
        )
        self.assertTrue(model.blocks[-1].shuffle_mlp.shuffle_up.weight.requires_grad)

    def test_google_npz_loader_and_checkpoint_roundtrip(self) -> None:
        model = _tiny_model()
        original_head = model.head.weight.detach().clone()
        arrays = _tiny_npz_arrays()
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "vit_imagenet.npz"
            np.savez(npz_path, **arrays)
            metadata = load_google_vit_npz(model, npz_path)
            self.assertEqual(metadata["blocks_loaded"], 3)
            self.assertFalse(metadata["head_loaded"])
            self.assertTrue(torch.equal(original_head, model.head.weight))
            self.assertTrue(
                torch.allclose(
                    model.blocks[0].attn.qkv.weight,
                    torch.ones_like(model.blocks[0].attn.qkv.weight),
                )
            )
            self.assertTrue(
                torch.allclose(
                    model.blocks[1].attn.proj.weight,
                    torch.full_like(model.blocks[1].attn.proj.weight, 3.0),
                )
            )

            checkpoint_path = Path(tmp) / "tang.pth"
            state = tang_trainable_state_dict(model)
            torch.save(state, checkpoint_path)
            target = _tiny_model()
            load_tang_checkpoint(target, checkpoint_path)
            self.assertTrue(torch.equal(target.head.weight, model.head.weight))
            self.assertTrue(
                torch.equal(
                    target.blocks[0].adapter_mlp.adapter_up.weight,
                    model.blocks[0].adapter_mlp.adapter_up.weight,
                )
            )

            incomplete = dict(state)
            del incomplete[next(iter(incomplete))]
            torch.save(incomplete, checkpoint_path)
            with self.assertRaises(ValueError):
                load_tang_checkpoint(target, checkpoint_path)

    def test_losses_and_rehearsal_sampling(self) -> None:
        torch.manual_seed(0)
        features = torch.randn(6, 8, requires_grad=True)
        targets = torch.tensor([0, 0, 1, 1, 2, 2])
        triplet = RelaxTripletLoss()(features, targets)
        self.assertTrue(torch.isfinite(triplet))
        triplet.backward()
        self.assertIsNotNone(features.grad)

        student = torch.randn(4, 2, requires_grad=True)
        teacher = torch.randn(4, 2)
        kd = knowledge_distillation_loss(student, teacher)
        self.assertTrue(torch.isfinite(kd))
        kd.backward()

        labels = torch.tensor([0, 0, 1, 1])
        center = features.detach()[:2].mean(dim=0, keepdim=True)
        c_loss = center_loss(features.detach()[:4], labels, center)
        self.assertTrue(torch.isfinite(c_loss))
        updated = progressive_update_center(center, center + 1.0)
        self.assertEqual(tuple(updated.shape), tuple(center.shape))
        rkd = rkd_loss(features.detach(), features.detach(), center, center)
        self.assertTrue(torch.isfinite(rkd))

        by_generator = {
            generator_id: [
                _sample(generator_id * 100 + index, generator_id, label)
                for label in (0, 1)
                for index in range(10)
            ]
            for generator_id in range(3)
        }
        memory = select_rehearsal_memory(
            by_generator, range(3), memory_size=30, seed=7
        )
        self.assertEqual(len(memory), 30)
        for generator_id in range(3):
            selected = [item for item in memory if item.generator_id == generator_id]
            self.assertEqual(sum(item.is_fake == 0 for item in selected), 5)
            self.assertEqual(sum(item.is_fake == 1 for item in selected), 5)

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

            backbone_path = Path(tmp) / "tiny_backbone.npz"
            backbone_path.write_bytes(b"stub")
            output_dir = Path(tmp) / "tang_output"
            metadata = {"blocks_loaded": 3, "head_loaded": False}
            with mock.patch.object(
                tang_runner, "GENERATOR_COUNT", 2
            ), mock.patch.object(
                tang_runner,
                "vit_adapter_patch16_224",
                lambda **_: _tiny_model(),
            ), mock.patch.object(
                tang_runner, "load_google_vit_npz", return_value=metadata
            ):
                status = tang_main(
                    [
                        "--backbone-npz",
                        str(backbone_path),
                        "--dataset-root",
                        str(root),
                        "--captions-dir",
                        str(captions),
                        "--output-dir",
                        str(output_dir),
                        "--batch-size",
                        "2",
                        "--memory-size",
                        "4",
                        "--device",
                        "cpu",
                    ]
                )

            self.assertEqual(status, 0)
            self.assertTrue((output_dir / "matrix.csv").is_file())
            self.assertTrue((output_dir / "model" / "model_tang_time00.pth").is_file())
            self.assertTrue((output_dir / "model" / "model_tang_time01.pth").is_file())
            report = json.loads(
                (output_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(report["matrix"]), 2)
            self.assertEqual(len(report["matrix"][0]), 2)
            target = _tiny_model()
            load_tang_checkpoint(
                target, output_dir / "model" / "model_tang_time01.pth"
            )


if __name__ == "__main__":
    unittest.main()
