from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from comparison.run_internal import (
    _filtered_state_dict,
    _stream_accuracy,
    get_scene_ids,
    matrix_metrics,
    write_matrix_csv,
)


class ComparisonUtilityTests(unittest.TestCase):
    def test_scene_ids_skip_tsv_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.txt"
            path.write_text(
                "path\tcaption\tscene_id\t_\tmodel_label\trealfake_label\n"
                "./a\tAnimal\t1\t_\t0\t0\n"
                "./b\tClothing\t3\t_\t0\t1\n",
                encoding="utf-8",
            )
            self.assertEqual(get_scene_ids(path), ["1", "3"])

    def test_matrix_metrics_use_lower_triangle_and_final_row(self) -> None:
        matrix = np.asarray([[1.0, 0.2], [0.3, 0.5]])
        metrics = matrix_metrics(matrix)
        self.assertAlmostEqual(metrics["average_accuracy"], 0.6)
        self.assertAlmostEqual(metrics["forgetting"], 0.35)

    def test_write_matrix_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix.csv"
            write_matrix_csv(path, np.asarray([[0.5, 0.25], [0.75, 0.9]]))
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "checkpoint_row,0,1")
            self.assertEqual(len(lines), 3)

    def test_stream_accuracy_lookup(self) -> None:
        result = {
            "Top1_Acc_Stream/eval_phase/test_stream/Task001": 0.75,
            "other": 1.0,
        }
        self.assertAlmostEqual(_stream_accuracy(result, 1), 0.75)
        with self.assertRaises(KeyError):
            _stream_accuracy(result, 2)

    def test_filtered_state_dict_keeps_only_trainable_patterns(self) -> None:
        module = torch.nn.Module()
        module.clip_peft = torch.nn.Module()
        module.clip_peft.lora_A = torch.nn.Module()
        module.clip_peft.lora_A.register_parameter(
            "weight", torch.nn.Parameter(torch.zeros(1))
        )
        module.visual_projection = torch.nn.Linear(1, 1)
        module.fc = torch.nn.Linear(1, 1)
        module.other = torch.nn.Linear(1, 1)
        filtered = _filtered_state_dict(module)
        self.assertTrue(any("lora_" in key for key in filtered))
        self.assertTrue(any("visual_projection" in key for key in filtered))
        self.assertTrue(any("fc." in key for key in filtered))
        self.assertFalse(any("other" in key for key in filtered))


if __name__ == "__main__":
    unittest.main()
