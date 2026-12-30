from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from rita_fusion import evaluate_open_generators as open_eval
from rita_fusion.data import SampleSpec
from rita_fusion.fusion import W_GRID
from rita_fusion.rita_process import rita_process_feature_names


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=(100, 120, 140)).save(path)


class OpenGeneratorEvaluationTests(unittest.TestCase):
    def test_open_manifest_parses_generator_real_fake_and_scene(self) -> None:
        scene_mapping = {"Activity": 0, "Person": 7}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_image(root / "gen_a" / "Real" / "Activity" / "r.jpg")
            _write_image(root / "gen_a" / "Fake" / "Activity" / "f.jpg")
            _write_image(root / "gen_b" / "Real" / "Person" / "r.jpg")
            _write_image(root / "gen_b" / "Fake" / "Person" / "f.jpg")
            samples, names = open_eval.load_open_manifest(root, scene_mapping)
        self.assertEqual(names, {0: "gen_a", 1: "gen_b"})
        self.assertEqual(len(samples), 4)
        self.assertEqual(sorted((s.generator_id, s.is_fake) for s in samples), [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        ])
        self.assertEqual({s.scene_id for s in samples}, {0, 7})

    def test_tpr_at_fpr(self) -> None:
        labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])
        perfect = np.asarray([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        reversed_scores = 1.0 - perfect
        self.assertEqual(open_eval.tpr_at_fpr(labels, perfect, max_fpr=0.05), 1.0)
        self.assertEqual(open_eval.tpr_at_fpr(labels, reversed_scores, max_fpr=0.05), 0.0)

    def test_forced_global_fusion_uses_only_seen_validation(self) -> None:
        rng = np.random.default_rng(0)
        labels = np.tile([0, 0, 0, 1, 1, 1], 6)
        generators = np.repeat(np.arange(3), 12)
        p_saido = np.clip(0.5 + rng.normal(0.0, 0.12, labels.size), 0.01, 0.99)
        p_rita = np.where(
            labels == 1,
            np.clip(0.82 + rng.normal(0.0, 0.05, labels.size), 0.01, 0.99),
            np.clip(0.18 + rng.normal(0.0, 0.05, labels.size), 0.01, 0.99),
        )
        result = open_eval.select_forced_global_fusion(
            p_saido,
            p_rita,
            labels.astype(np.int64),
            generators.astype(np.int64),
            saido_tau=0.5,
        )
        self.assertTrue(result["enabled"])
        self.assertIn(float(result["w"]), W_GRID)
        self.assertGreater(float(result["tau"]), 0.0)

    def test_main_smoke_with_frozen_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_root = base / "dataset_v2"
            captions = dataset_root / "captions"
            captions.mkdir(parents=True)
            header = "path\tcaption\tscene_id\t_\tmodel_label\trealfake_label\n"
            (captions / "train.txt").write_text(
                header
                + "./dataset_v2/train/real/a.jpg\tActivity\t0\t_\t0\t0\n"
                + "./dataset_v2/train/real/p.jpg\tPerson\t7\t_\t1\t0\n",
                encoding="utf-8",
            )
            val_lines = [header]
            for generator_id in range(2):
                for scene, scene_id in (("Activity", 0), ("Person", 7)):
                    for label, folder in ((0, "real"), (1, "fake")):
                        relative = (
                            Path("val")
                            / folder
                            / f"g{generator_id}_{scene}_{label}.jpg"
                        )
                        path = dataset_root / relative
                        _write_image(path)
                        val_lines.append(
                            f"./dataset_v2/{relative.as_posix()}\t{scene}\t{scene_id}"
                            f"\t_\t{generator_id}\t{label}\n"
                        )
            (captions / "val.txt").write_text(
                "".join(val_lines), encoding="utf-8"
            )

            open_root = base / "open"
            for generator in ("gen_a", "gen_b"):
                for label, folder in ((0, "Real"), (1, "Fake")):
                    for scene in ("Activity", "Person"):
                        _write_image(
                            open_root
                            / generator
                            / folder
                            / scene
                            / f"{label}_{scene}.jpg"
                        )

            saido_checkpoint = base / "model_SAIDO_offline_time08.pth"
            saido_checkpoint.write_bytes(b"stub")
            rita_checkpoint = base / "best.pth"
            rita_checkpoint.write_bytes(b"stub")
            output_dir = base / "output"

            def fake_saido_scores(model, samples, transform, device, batch_size):
                del model, transform, device, batch_size
                return np.asarray(
                    [0.8 if sample.is_fake else 0.2 for sample in samples],
                    dtype=np.float64,
                )

            def fake_rita_process_scores(model, samples, **kwargs):
                del model
                values = np.asarray(
                    [0.9 if sample.is_fake else 0.1 for sample in samples],
                    dtype=np.float64,
                )
                max_steps = int(kwargs["max_steps"])
                return {
                    name: values.copy()
                    for name in rita_process_feature_names(max_steps)
                }

            with mock.patch.object(
                open_eval, "resolve_device", return_value=torch.device("cpu")
            ), mock.patch.object(
                open_eval, "build_saido_model", return_value=object()
            ), mock.patch.object(
                open_eval, "load_saido_checkpoint"
            ), mock.patch.object(
                open_eval,
                "score_saido_samples",
                side_effect=fake_saido_scores,
            ), mock.patch.object(
                open_eval, "load_rita_model", return_value=object()
            ), mock.patch.object(
                open_eval,
                "score_rita_process_samples",
                side_effect=fake_rita_process_scores,
            ):
                status = open_eval.main(
                    [
                        "--saido-checkpoint",
                        str(saido_checkpoint),
                        "--rita-ckpt",
                        str(rita_checkpoint),
                        "--open-root",
                        str(open_root),
                        "--dataset-root",
                        str(dataset_root),
                        "--captions-dir",
                        str(captions),
                        "--output-dir",
                        str(output_dir),
                        "--device",
                        "cpu",
                    ]
                )

            self.assertEqual(status, 0)
            self.assertTrue((output_dir / "open_generator_summary.csv").is_file())
            self.assertTrue((output_dir / "open_generator_scores.csv").is_file())
            self.assertTrue(
                (output_dir / "open_generator_rita_process_features.csv").is_file()
            )
            self.assertTrue(
                (output_dir / "open_generator_rita_feature_auc.csv").is_file()
            )
            report = json.loads(
                (output_dir / "open_generator_report.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(report["open_generators"], {"0": "gen_a", "1": "gen_b"})
            self.assertFalse(
                report["calibration"]["target_labels_used_for_calibration"]
            )
            self.assertEqual(
                report["sample_counts"],
                {"total": 8, "real": 4, "fake": 4},
            )


if __name__ == "__main__":
    unittest.main()
