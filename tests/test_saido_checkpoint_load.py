from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from rita_fusion.evaluate import load_saido_checkpoint


class _DummySaido(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.clip_peft = nn.Module()
        self.clip_peft.base = nn.Module()
        self.clip_peft.base.lora_A = nn.ModuleDict(
            {"0": nn.Linear(1, 1, bias=False), "1": nn.Linear(1, 1, bias=False)}
        )
        self.clip_peft.base.lora_B = nn.ModuleDict(
            {"0": nn.Linear(1, 1, bias=False), "1": nn.Linear(1, 1, bias=False)}
        )
        self.visual_projection = nn.Linear(1, 1)
        self.fc = nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1))


class ExistingCheckpointLoadTests(unittest.TestCase):
    def test_load_ignores_only_unused_scene_id_adapter(self) -> None:
        model = _DummySaido()
        state = {f"module.{k}": v.detach().clone() for k, v in model.state_dict().items()}
        state[
            "module.clip_peft.base.lora_A.scene_id.weight"
        ] = torch.zeros_like(model.clip_peft.base.lora_A["0"].weight)
        state[
            "module.clip_peft.base.lora_B.scene_id.weight"
        ] = torch.zeros_like(model.clip_peft.base.lora_B["0"].weight)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_SAIDO_offline_time00.pth"
            torch.save(state, path)
            load_saido_checkpoint(model, path, [0, 1])

        loaded = model.state_dict()
        self.assertIn("clip_peft.base.lora_A.0.weight", loaded)
        self.assertIn("visual_projection.weight", loaded)
        self.assertIn("fc.0.weight", loaded)


if __name__ == "__main__":
    unittest.main()
