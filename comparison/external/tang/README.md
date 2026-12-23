# Tang et al. Sequential Baseline

This adapter reimplements the Tang et al. detector model as a frozen standard
ViT-B/16 ImageNet-2012 backbone with trainable adapter, shuffle, and binary
real/fake head modules. It does not use any Tang detector checkpoint.

Required pretrained file (standard Google Flax ViT-B/16 ImageNet-2012 weights):

```text
/kaggle/input/datasets/nododywanttowin/tang-vit-backbone/vit_base_patch16_224_imagenet2012.npz
```

Run all 9 experiences in the same order as SAIDO and the other comparison
methods:

```bash
python -m comparison.external.tang.run_tang_sequential \
  --backbone-npz /kaggle/input/datasets/nododywanttowin/tang-vit-backbone/vit_base_patch16_224_imagenet2012.npz \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./comparison_runs_external/tang_sequential
```

The implementation follows the Tang training components:

- frozen ViT-B/16 backbone initialized only from the Google `.npz`;
- trainable adapter blocks in transformer blocks 0-9;
- trainable shuffle blocks in transformer blocks 10-11 and classification head;
- cross-entropy, shuffle cosine, and domain-aware relaxed triplet losses;
- optional center and RKD losses starting at `--start-center 20`;
- old-network KD and experience replay for later experiences;
- adapters frozen after experience 0, as in the official implementation;
- `Adam`, `lr=2e-3`, `weight_decay=2e-4`, `grad_clip=5.0`, and `StepLR`;
- original-style Tang resize/crop preprocessing with `Normalize(0.5, 0.5)`.

Defaults keep the official repository schedule of one epoch for the initial and
each incremental experience. You can override it with `--init-epochs` and
`--update-epochs`; center and RKD losses become active once an epoch reaches
`--start-center`.

Outputs:

- `matrix.csv`: 9x9 checkpoint-by-generator test accuracy matrix
- `metrics.json`: Average Accuracy, Forgetting, configuration, and max grad norm
- `training_log.txt`: per-epoch losses, validation macro accuracy, and matrix rows
- `gradient_norms.txt`: per-epoch maximum gradient norms
- `model/model_tang_time00.pth` through `time08.pth`

Checkpoints contain only Tang trainable parameters (`adapter`, `shuffle`, and
`head`) to avoid duplicating the 86M frozen backbone nine times. Rebuild the
model, load the standard `.npz` backbone, and then restore a checkpoint with
`comparison.external.tang.tang_model.load_tang_checkpoint`.
