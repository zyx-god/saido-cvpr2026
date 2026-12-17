from __future__ import annotations

import unittest

from rita_fusion.evaluate import _is_unused_scene_adapter_key


class SaidoCheckpointCompatibilityTests(unittest.TestCase):
    def test_unused_scene_id_adapter_is_ignored(self) -> None:
        self.assertTrue(
            _is_unused_scene_adapter_key(
                "clip_peft.base_model.model.vision_model.encoder.layers.0."
                "mlp.fc1.lora_A.scene_id.weight"
            )
        )
        self.assertTrue(
            _is_unused_scene_adapter_key(
                "clip_peft.base_model.model.vision_model.encoder.layers.0."
                "self_attn.q_proj.lora_B.scene_id.weight"
            )
        )

    def test_real_scene_adapters_are_not_ignored(self) -> None:
        self.assertFalse(
            _is_unused_scene_adapter_key(
                "clip_peft.base_model.model.vision_model.encoder.layers.0."
                "mlp.fc1.lora_A.0.weight"
            )
        )
        self.assertFalse(
            _is_unused_scene_adapter_key(
                "clip_peft.base_model.model.vision_model.encoder.layers.0."
                "mlp.fc1.lora_B.7.weight"
            )
        )


if __name__ == "__main__":
    unittest.main()
