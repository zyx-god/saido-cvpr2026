# RITA + SAIDO Offline Fusion

This package adds a frozen official RITA branch and a validation-gated late-fusion
evaluator. It does not modify SAIDO training, model code, metrics, or checkpoints.

## 1. Precompute RITA autoregressive process features

Run on a machine with GPU, `best.pth`, and `dataset_v2` available:

```bash
python -m rita_fusion.precompute_scores \
  --rita-ckpt /path/to/best.pth \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./rita_fusion_outputs \
  --batch-size 8
```

The command uses the official 512x512 bicubic/ImageNet preprocessing and runs
up to three frozen RITA autoregressive steps by default (`--max-steps 3`).
Use `--max-steps 1` to reproduce the legacy step-0-only run. Output is
`rita_fusion_outputs/rita_scores.csv`.

The official README still lists autoregressive inference code as TODO. This
wrapper reconstructs it from the released `balanced_data.py` step targets and
the `AutoregressiveMaskGenerator` in `test.py`; it is a faithful reconstruction
rather than an official published inference API. Generation stops only when
all pixels are EOS. The `0.9` EOS ratio is used only for the official evaluation
rule: select the mask before the first step reaching that ratio, or the last
observed mask if no step reaches it.

The CSV keeps the original `p_tamper_mean`, `p_tamper_p95`, and `tamper_ratio`
columns at step 0 and adds:

- `localization_step` and `localization_tamper_ratio` for the selected mask;
- step-0 `p_tamper_max`, class `entropy`, and tamper-map `spatial_entropy`;
- per-step tamper summaries and EOS fraction for every observed step;
- `steps_taken`, `steps_to_eos`, `steps_to_all_eos`, and EOS flags;
- `step_mask_iou` between consecutive non-terminating tamper masks;
- across-step tamper summaries and last-step minus step-0 tamper mean.

`steps_to_eos` is the first one-based step whose EOS fraction reaches the `0.9`
selection ratio; `steps_to_all_eos` is the official generator stop. Both use
`max_steps + 1` when not reached. `step_mask_iou`, class entropy, and spatial
entropy are analysis diagnostics, not published RITA metrics. `rita_process_stats`
returns `localization_class_mask` and binary `localization_mask`; notebook
callers can pass `return_step_raw=True` for per-batch CPU step logits and masks.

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
gated global-fusion policy, and a forced global-fusion policy. It also runs
RITA for up to `--rita-max-steps` (default 3) and reports per-generator AUC
for every scalar process feature. Target labels are used only for final
metrics and are never passed to calibration.

Outputs:

- `open_generator_report.json`
- `open_generator_summary.csv`
- `open_generator_scores.csv`
- `open_generator_rita_process_features.csv`
- `open_generator_rita_feature_auc.csv`
- `open_generator_calibration.json`

## 4. Verify RITA auxiliary outputs

Run this before using RITA localization masks in a paper figure or pipeline:

```bash
python -m rita_fusion.verify_rita_outputs \
  --rita-ckpt /path/to/best.pth \
  --image /path/to/a.jpg /path/to/b.jpg \
  --output-dir ./rita_verification
```

The verifier checks strict checkpoint loading, output shapes/dtypes/ranges,
binary-mask semantics, and exact parity between the batched implementation and
the released per-sample `AutoregressiveMaskGenerator` with AMP disabled. It
writes `rita_output_verification.json`, `rita_aux_masks.npz`, tamper overlays,
and class-mask images. This verifies output correctness only; it does not claim
localization accuracy without pixel ground truth.

## Rollback

All fusion code is additive under `rita_fusion/` and its tests. No existing
training or model file is modified. To disable fusion, stop running these CLIs.
To remove the feature from Git completely, revert the corresponding commit.
The released `test.py` constructs the generator with `max_steps=10`; pass
`--max-steps 10` for literal full-budget parity. The verifier default of 3 is
a truncated three-step check and is recorded as such in the JSON report.
