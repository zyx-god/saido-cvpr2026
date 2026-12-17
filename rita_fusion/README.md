# RITA + SAIDO Offline Fusion

This package adds a frozen official RITA branch and a validation-gated late-fusion
evaluator. It does not modify SAIDO training, model code, metrics, or checkpoints.

## 1. Precompute RITA step-0 scores

Run on a machine with GPU, `best.pth`, and `dataset_v2` available:

```powershell
python -m rita_fusion.precompute_scores `
  --rita-ckpt /path/to/best.pth `
  --dataset-root ./dataset_v2 `
  --captions-dir ./dataset_v2/captions `
  --output-dir ./rita_fusion_outputs `
  --batch-size 8
```

The command uses the official 512x512 bicubic/ImageNet preprocessing, runs only
step 0, and writes `rita_fusion_outputs/rita_scores.csv`.

## 2. Evaluate SAIDO, RITA, and fused decisions

The evaluator expects the nine SAIDO checkpoints from experiences 0 through 8:

```powershell
python -m rita_fusion.evaluate `
  --checkpoints ./open_world_image_clip_nonpretrained_v2/model `
  --rita-scores ./rita_fusion_outputs/rita_scores.csv `
  --dataset-root ./dataset_v2 `
  --captions-dir ./dataset_v2/captions `
  --output-dir ./rita_fusion_outputs
```

To verify the recomputed SAIDO matrix against the timestamped training log:

```powershell
python -m rita_fusion.evaluate `
  --checkpoints ./open_world_image_clip_nonpretrained_v2/model `
  --rita-scores ./rita_fusion_outputs/rita_scores.csv `
  --dataset-root ./dataset_v2 `
  --captions-dir ./dataset_v2/captions `
  --output-dir ./rita_fusion_outputs `
  --reference-log ./open_world_image_clip_nonpretrained_v2/log/log_SAIDO_offline_<timestamp>.txt
```

Outputs:

- `matrix_saido.csv`, `matrix_rita.csv`, `matrix_fused.csv`
- `fusion_report.json` with metrics, AUCs, and every cell's calibration decision
- `fusion_audit.csv` with per-sample SAIDO, RITA, and fused probabilities

Calibration uses validation data only. For a seen generator, it uses five-fold
stratified validation CV. For an unseen generator, it uses
leave-one-generator-out validation CV over already seen generators. A fusion
weight is accepted only when CV accuracy improves by at least 0.01 and AUC does
not decrease; otherwise the cell falls back to `w=0, tau=0.5`, which is exactly
the pure SAIDO decision.

## Rollback

All fusion code is additive under `rita_fusion/` and `tests/test_rita_fusion.py`.
No existing training or model file is modified. To disable fusion, stop running
these CLIs. To remove the feature from Git completely, revert the commit that
added this directory.
