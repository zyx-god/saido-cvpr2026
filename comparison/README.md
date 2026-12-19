# Comparison Baselines

This package runs internal baselines with the same CLIP14 backbone, scene LoRA
model, `dataset_v2` splits, 9 experiences, and 9x9 evaluation protocol as SAIDO.

## Implemented methods

- `clip_lora`: scene-aware CLIP + LoRA sequential fine-tuning without an
  anti-forgetting plugin.
- `ewc`: online EWC with scene-aware importance computation.
- `rego`: repository-style real/fake gradient masking and orthogonalization,
  extended to the scene-aware model.
- `saido`: the existing SAIDO strategy for the same runner.

Train one method:

```bash
python -m comparison.run_internal \
  --yaml mytrain_v2.yaml \
  --methods clip_lora \
  --output-dir comparison_runs
```

Train all internal methods:

```bash
python -m comparison.run_internal \
  --yaml mytrain_v2.yaml \
  --methods clip_lora ewc rego saido \
  --output-dir comparison_runs
```

Each method writes:

```text
comparison_runs/<method>/
|-- matrix.csv
|-- metrics.json
|-- training_log.txt
`-- model/model_<method>_time00.pth ... time08.pth
```

No existing SAIDO model or training file is modified. External methods must be
added under `comparison/external/` after their official code, checkpoints, and
protocols are available.
