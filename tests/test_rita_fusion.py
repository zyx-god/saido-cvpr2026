from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from rita_fusion.data import load_split_manifest, resolve_dataset_path
from rita_fusion.evaluate import (
    _required_saido_keys,
    parse_reference_log,
    resolve_checkpoints,
)
from rita_fusion.fusion import (
    accuracy,
    fuse_probabilities,
    make_stratified_folds,
    matrix_metrics,
    predictions_at_threshold,
    select_fusion_with_cv,
)
from rita_fusion.rita_model import (
    RITA,
    load_state_dict_strict,
    rita_step0_stats,
)
from rita_fusion.rita_process import (
    PROCESS_SCALAR_FIELDS,
    rita_process_feature_names,
    rita_process_row,
    rita_process_stats,
)
from rita_fusion.verify_rita_outputs import (
    official_processed_mask,
    official_reference_generate,
    select_reference_localization_step,
)


class DataTests(unittest.TestCase):
    def test_resolve_dataset_path_is_portable(self) -> None:
        root = Path("D:/work/datasets/dataset_v2")
        key, full = resolve_dataset_path(
            r".\dataset_v2\fake\ADM\Activity\sample.png", root
        )
        self.assertEqual(key, "fake/ADM/Activity/sample.png")
        self.assertEqual(full, root.resolve() / "fake" / "ADM" / "Activity" / "sample.png")

        key, _ = resolve_dataset_path(
            "/kaggle/input/saido-data/dataset_v2/real/ProGAN/Person/a.jpg", root
        )
        self.assertEqual(key, "real/ProGAN/Person/a.jpg")

    def test_actual_val_and_test_manifests(self) -> None:
        root = Path("dataset_v2")
        captions = root / "captions"
        val = load_split_manifest(captions, "val", root, verify_exists=True)
        test = load_split_manifest(captions, "test", root, verify_exists=True)
        self.assertEqual(len(val), 534)
        self.assertEqual(len(test), 530)
        self.assertEqual(len({row.sample_key for row in val}), len(val))
        self.assertEqual(len({row.sample_key for row in test}), len(test))
        self.assertEqual(sorted({row.generator_id for row in test}), list(range(9)))


class FusionTests(unittest.TestCase):
    def test_helpful_rita_is_enabled(self) -> None:
        labels_t = torch.tensor([0, 1] * 20, dtype=torch.int64)
        labels = labels_t.numpy()
        p_saido = torch.where(labels_t == 1, torch.tensor(0.48), torch.tensor(0.52)).numpy()
        p_rita = torch.where(labels_t == 1, torch.tensor(0.90), torch.tensor(0.10)).numpy()
        folds = make_stratified_folds(labels, n_splits=5, seed=0)
        result = select_fusion_with_cv(p_saido, p_rita, labels, folds)
        self.assertFalse(bool(result["fallback"]))
        self.assertGreater(float(result["w"]), 0.0)
        self.assertGreaterEqual(
            float(result["cv_fused_accuracy"]),
            float(result["cv_saido_accuracy"]) + 0.01 - 1e-12,
        )

    def test_bad_rita_falls_back_exactly_to_saido(self) -> None:
        labels_t = torch.tensor([0, 1] * 20, dtype=torch.int64)
        labels = labels_t.numpy()
        p_saido = torch.where(labels_t == 1, torch.tensor(0.90), torch.tensor(0.10)).numpy()
        p_rita = torch.where(labels_t == 1, torch.tensor(0.10), torch.tensor(0.90)).numpy()
        folds = make_stratified_folds(labels, n_splits=5, seed=0)
        result = select_fusion_with_cv(p_saido, p_rita, labels, folds)
        self.assertTrue(bool(result["fallback"]))
        self.assertEqual(float(result["w"]), 0.0)
        self.assertEqual(float(result["tau"]), 0.5)
        fused = fuse_probabilities(p_saido, p_rita, float(result["w"]))
        self.assertTrue(
            (predictions_at_threshold(fused, float(result["tau"])) == predictions_at_threshold(p_saido, 0.5)).all()
        )

    def test_matrix_metrics(self) -> None:
        matrix = torch.tensor([[1.0, 0.2], [0.3, 0.5]]).numpy()
        metrics = matrix_metrics(matrix)
        self.assertAlmostEqual(metrics["average_accuracy"], 0.6)
        self.assertAlmostEqual(metrics["forgetting"], 0.35)

    def test_auc_extremes(self) -> None:
        from rita_fusion.fusion import roc_auc

        labels = torch.tensor([0, 0, 1, 1]).numpy()
        self.assertEqual(roc_auc(labels, torch.tensor([0.1, 0.2, 0.8, 0.9]).numpy()), 1.0)
        self.assertEqual(roc_auc(labels, torch.tensor([0.9, 0.8, 0.2, 0.1]).numpy()), 0.0)


class RitaModelTests(unittest.TestCase):
    def test_architecture_contract(self) -> None:
        model = RITA(num_classes=4)
        self.assertEqual(model.num_classes, 4)
        self.assertEqual(model.eos_token_id, 2)
        self.assertEqual(tuple(model.conv1.weight.shape), (4, 512, 1, 1))
        self.assertEqual(tuple(model.iter_embed.weight.shape), (256, 64))

    def test_strict_loader_handles_wrapper_and_module_prefix(self) -> None:
        target = nn.Linear(2, 2)
        source = nn.Linear(2, 2)
        wrapped = {
            "state_dict": {
                "module.weight": source.weight.detach().clone(),
                "module.bias": source.bias.detach().clone(),
                "epoch": 7,
            }
        }
        load_state_dict_strict(target, wrapped)
        self.assertTrue(torch.equal(target.weight, source.weight))
        self.assertTrue(torch.equal(target.bias, source.bias))

    def test_strict_loader_rejects_missing_keys(self) -> None:
        target = nn.Linear(2, 2)
        with self.assertRaises(ValueError):
            load_state_dict_strict(target, {"weight": torch.zeros_like(target.weight)})

    def test_step0_stats_are_bounded(self) -> None:
        class DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_classes = 4

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                batch = x.shape[0]
                logits = torch.zeros((batch, 4, 8, 8), device=x.device)
                logits[:, 0] = 2.0
                logits[:, 1] = 1.0
                logits[:, 2] = -8.0
                logits[:, 3] = -8.0
                return logits

        images = torch.zeros((2, 3, 8, 8))
        stats = rita_step0_stats(DummyModel(), images, amp=False)
        self.assertTrue(torch.isfinite(stats["p_tamper_mean"]).all())
        self.assertTrue(((stats["p_tamper_mean"] >= 0) & (stats["p_tamper_mean"] <= 1)).all())
        self.assertTrue(((stats["p_tamper_p95"] >= 0) & (stats["p_tamper_p95"] <= 1)).all())
        self.assertTrue(((stats["tamper_ratio"] >= 0) & (stats["tamper_ratio"] <= 1)).all())


class RitaProcessTests(unittest.TestCase):
    def test_multistep_ar_tracks_observed_steps_and_mask_iou(self) -> None:
        class SequenceDummy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_classes = 4
                self.eos_token_id = 2
                self.seen_steps: list[int] = []

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                batch = x.shape[0]
                height, width = x.shape[-2:]
                step = int(x[0, 4, 0, 0].item())
                self.seen_steps.append(step)
                logits = torch.zeros((batch, 4, height, width), device=x.device)
                if step == 0:
                    logits[:, 0] = 8.0
                elif step == 1:
                    for index in range(batch):
                        if float(x[index, 0, 0, 0]) < 0.5:
                            logits[index, 2] = 8.0
                        else:
                            logits[index, 1] = 8.0
                            logits[index, 0, :, : width // 2] = 8.0
                else:
                    logits[:, 2] = 8.0
                return logits

        model = SequenceDummy()
        images = torch.zeros((2, 3, 8, 8))
        images[1] = 1.0
        stats = rita_process_stats(
            model,
            images,
            max_steps=3,
            eos_ratio=0.9,
            amp=False,
            return_step_raw=True,
        )

        self.assertEqual(model.seen_steps, [0, 1, 2])
        self.assertEqual(stats["steps_taken"].tolist(), [2, 3])
        self.assertEqual(stats["steps_to_eos"].tolist(), [2, 3])
        self.assertEqual(stats["reached_eos"].tolist(), [True, True])
        self.assertEqual(stats["steps_to_all_eos"].tolist(), [2, 3])
        self.assertEqual(stats["reached_all_eos"].tolist(), [True, True])
        self.assertEqual(stats["localization_step"].tolist(), [0, 1])
        self.assertEqual(
            stats["localization_mask"][0].tolist(),
            torch.ones(8, 8).long().tolist(),
        )
        self.assertEqual(
            stats["localization_mask"][1, :, :4].tolist(),
            torch.ones(8, 4).long().tolist(),
        )
        self.assertEqual(
            stats["localization_mask"][1, :, 4:].tolist(),
            torch.zeros(8, 4).long().tolist(),
        )
        self.assertEqual(
            stats["step_observed"].tolist(),
            [[True, True, False], [True, True, True]],
        )
        self.assertTrue(torch.isnan(stats["step_p_tamper_mean"][0, 2]))
        self.assertAlmostEqual(float(stats["step_mask_iou"][0]), 1.0)
        self.assertAlmostEqual(float(stats["step_mask_iou"][1]), 0.5)
        self.assertEqual(len(stats["step_logits"]), 3)
        self.assertEqual(tuple(stats["step_logits"][0].shape), (2, 4, 8, 8))
        self.assertEqual(stats["step_masks"][0].dtype, torch.uint8)
        row = rita_process_row(stats, 0, 3)
        self.assertIsNone(row["p_tamper_mean_step2"])
        self.assertEqual(row["reached_eos"], 1)
        self.assertEqual(row["localization_step"], 0)
        self.assertTrue(set(PROCESS_SCALAR_FIELDS).issubset(row))
        self.assertEqual(
            len(rita_process_feature_names(3)), len(PROCESS_SCALAR_FIELDS) + 21
        )


class RitaOutputVerificationTests(unittest.TestCase):
    def test_batched_sequence_matches_official_per_sample_generator(self) -> None:
        class Dummy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_classes = 4
                self.eos_token_id = 2

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                batch = x.shape[0]
                height, width = x.shape[-2:]
                step = int(x[0, 4, 0, 0].item())
                logits = torch.zeros((batch, 4, height, width), device=x.device)
                if step == 0:
                    logits[:, 0] = 8.0
                elif step == 1:
                    logits[:, 1] = 8.0
                    logits[:, 0, :, : width // 2] = 8.0
                else:
                    logits[:, 2] = 8.0
                return logits

        model = Dummy()
        images = torch.zeros((2, 3, 8, 8))
        stats = rita_process_stats(
            model,
            images,
            max_steps=3,
            eos_ratio=0.9,
            amp=False,
            return_step_raw=True,
        )
        for batch_index in range(2):
            reference = official_reference_generate(
                model, images[batch_index], max_steps=3
            )
            self.assertEqual(len(reference), 3)
            for step, reference_mask in enumerate(reference):
                self.assertTrue(
                    torch.equal(
                        stats["step_masks"][step][batch_index],
                        reference_mask.to(torch.uint8),
                    )
                )
            reference_step, eos_fractions = select_reference_localization_step(
                reference, eos_id=2, eos_ratio=0.9
            )
            self.assertEqual(reference_step, 1)
            self.assertAlmostEqual(eos_fractions[-1], 1.0)
            self.assertTrue(
                torch.equal(
                    stats["localization_class_mask"][batch_index],
                    reference[reference_step].to(torch.uint8),
                )
            )
            processed = official_processed_mask(
                reference[reference_step], num_classes=4
            )
            self.assertTrue(
                torch.equal(
                    processed,
                    stats["localization_mask"][batch_index].long(),
                )
            )

    def test_eos_at_first_step_uses_nonnegative_fallback(self) -> None:
        masks = [torch.full((4, 4), 2), torch.full((4, 4), 2)]
        step, fractions = select_reference_localization_step(
            masks, eos_id=2, eos_ratio=0.9
        )
        self.assertEqual(step, 0)
        self.assertEqual(fractions, [1.0, 1.0])


class EvaluateHelperTests(unittest.TestCase):
    def test_required_keys_include_every_scene_lora_and_shared_heads(self) -> None:
        state = {
            "clip_peft.lora_A.0.weight": torch.zeros(1),
            "clip_peft.lora_B.0.weight": torch.zeros(1),
            "clip_peft.lora_A.1.weight": torch.zeros(1),
            "visual_projection.weight": torch.zeros(1),
            "fc.0.weight": torch.zeros(1),
            "clip_peft.base_model.model.vision_model.encoder.layers.0.mlp.fc1.weight": torch.zeros(1),
        }
        required = _required_saido_keys(state, [0, 1])
        self.assertEqual(
            required,
            {
                "clip_peft.lora_A.0.weight",
                "clip_peft.lora_B.0.weight",
                "clip_peft.lora_A.1.weight",
                "visual_projection.weight",
                "fc.0.weight",
            },
        )

    def test_checkpoint_resolution_orders_time_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for index in reversed(range(9)):
                (folder / f"model_SAIDO_offline_time{index:02d}.pth").write_bytes(b"x")
            paths = resolve_checkpoints([str(folder)])
            self.assertEqual([p.name[-10:-4] for p in paths], [f"time{i:02d}" for i in range(9)])

    def test_reference_log_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.txt"
            lines = [
                f"Top1_Acc_Stream/eval_phase/test_stream/Task010 = {i / 100:.4f}"
                for i in range(81)
            ]
            path.write_text("\n".join(lines), encoding="utf-8")
            matrix = parse_reference_log(path)
            self.assertEqual(matrix.shape, (9, 9))
            self.assertAlmostEqual(float(matrix[0, 0]), 0.0)
            self.assertAlmostEqual(float(matrix[8, 8]), 0.80)

    def test_accuracy(self) -> None:
        labels = torch.tensor([0, 1, 1, 0]).numpy()
        preds = torch.tensor([0, 1, 0, 0]).numpy()
        self.assertEqual(accuracy(labels, preds), 0.75)


if __name__ == "__main__":
    unittest.main()
