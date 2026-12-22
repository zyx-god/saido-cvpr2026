# NPR External Baseline

The adapter uses the official NPR ResNet-50 architecture and preprocessing:
ImageNet normalization, `no_resize`, `no_crop`, and odd-dimension cropping.
Both official checkpoint formats are accepted:

- `NPR.pth` (`model` wrapper and `module.` prefix)
- `model_epoch_last_3090.pth` (plain state dict)

Run on the same dataset for both validation and test:

```bash
python -m comparison.external.npr.evaluate_npr \
  --checkpoint /kaggle/input/npr-weights/NPR.pth \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./comparison_runs_external/npr_NPR
```

Repeat with `model_epoch_last_3090.pth` in a separate output directory.
Select the checkpoint using validation performance only, then report its test
metrics. The primary official threshold is 0.5. A validation-calibrated test
result is also written.

Outputs:

- `npr_scores.csv`: per-image logit and Fake probability
- `npr_metrics.json`: per-generator accuracy/AUC, macro/micro summaries, and
  validation-calibrated test accuracy
