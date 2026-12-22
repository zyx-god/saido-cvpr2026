# UniVerse Sequential Baseline

UniVerse uses a frozen CLIP ViT-L/14 backbone and a trainable 768-to-1 linear
head. This adapter reuses the repository `CLIP14`, caches frozen image features,
and trains one linear head sequentially across the same 9 experiences.
The official `fc_weights.pth` is not used.

```bash
python -m comparison.external.universe.run_universe_sequential \
  --clip-model ./CLIP14 \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./comparison_runs_external/universe_sequential
```

Outputs:

- `matrix.csv` and `metrics.json` in the same 9x9 protocol
- `model/model_universe_time00.pth` through `time08.pth`
- `clip14_features.pt` cached frozen features
- `training_log.txt`
