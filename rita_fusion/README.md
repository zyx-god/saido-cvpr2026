# RITA + SAIDO Offline Fusion

This package adds a frozen official RITA branch and a validation-gated late-fusion
evaluator. It does not modify SAIDO training, model code, metrics, or checkpoints.

## 1. Precompute RITA step-0 scores

Run on a machine with GPU, `best.pth`, and `dataset_v2` available:

```bash
python -m rita_fusion.precompute_scores \
  --rita-ckpt /path/to/best.pth \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./rita_fusion_outputs \
  --batch-size 8
```

The command uses the official 512x512 bicubic/ImageNet preprocessing, runs only
step 0, and writes `rita_fusion_outputs/rita_scores.csv`.

## 2. Evaluate SAIDO, RITA, and fused decisions

The evaluator expects the nine SAIDO checkpoints from experiences 0 through 8:

```bash
python -m rita_fusion.evaluate \
  --checkpoints ./open_world_image_clip_nonpretrained_v2/model \
  --rita-scores ./rita_fusion_outputs/rita_scores.csv \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./rita_fusion_outputs
```

To verify the recomputed SAIDO matrix against a timestamped training log:

```bash
python -m rita_fusion.evaluate \
  --checkpoints ./open_world_image_clip_nonpretrained_v2/model \
  --rita-scores ./rita_fusion_outputs/rita_scores.csv \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./rita_fusion_outputs \
  --reference-log ./open_world_image_clip_nonpretrained_v2/log/log_SAIDO_offline_<timestamp>.txt
```

Outputs:

- `matrix_saido.csv`, `matrix_rita.csv`, `matrix_fused.csv`
- `fusion_report.json` with metrics, AUCs, and every cell's calibration decision
- `fusion_audit.csv` with per-sample SAIDO, RITA, and fused probabilities

Calibration uses validation data only. For a seen generator, it uses five-fold
stratified validation CV. A fusion weight is accepted only when CV accuracy
improves by at least 0.01 and AUC does not decrease; otherwise it falls back
to calibrated SAIDO. On cells for which the target generator has not appeared,
the conservative 9x9 evaluator disables RITA.

## 3. Evaluate unseen/open generators

The open evaluator uses the final SAIDO checkpoint and frozen RITA. It
calibrates SAIDO, RITA, and global fusion parameters only from
`dataset_v2/val`, then freezes those parameters for the new generators. Expected
layout:

```text
artifact_subset_classified/
|-- generator_a/Real/<scene>/*.jpg
|-- generator_a/Fake/<scene>/*.jpg
|-- generator_b/Real/<scene>/*.jpg
`-- generator_b/Fake/<scene>/*.jpg
```

```bash
python -m rita_fusion.evaluate_open_generators \
  --saido-checkpoint /path/to/model_SAIDO_offline_time08.pth \
  --rita-ckpt /path/to/best.pth \
  --open-root /kaggle/input/.../artifact_subset_classified \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --clip-model ./CLIP14 \
  --output-dir ./open_generator_outputs
```

The evaluator reports calibrated SAIDO, RITA alone, conservative fallback, a
gated global-fusion policy, and a forced global-fusion policy. Target labels are
used only for final metrics and are never passed to calibration.

Outputs:

- `open_generator_report.json`
- `open_generator_summary.csv`
- `open_generator_scores.csv`
- `open_generator_calibration.json`

## Rollback

All fusion code is additive under `rita_fusion/` and its tests. No existing
training or model file is modified. To disable fusion, stop running these CLIs.
To remove the feature from Git completely, revert the corresponding commit.
