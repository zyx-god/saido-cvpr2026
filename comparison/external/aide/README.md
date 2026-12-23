# AIDE Sequential Baseline

This adapter reimplements AIDE with its original hybrid experts:

- 30 SRM high-pass filters;
- two ResNet-50 branches over four DCT-extreme inputs;
- frozen OpenCLIP ConvNeXt-XXLarge visual branch;
- 256-dimensional frozen projection followed by a trainable `2304 -> 1024 -> 2`
  classifier.

It does not use any AIDE detector checkpoint. Only standard pretrained backbone
weights are needed:

1. Torchvision ResNet-50 ImageNet-1K:
   `https://download.pytorch.org/models/resnet50-0676ba61.pth`
2. OpenCLIP `convnext_xxlarge` weights such as `open_clip_pytorch_model.bin`
   from `laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg`.
   A timm/Hugging Face ConvNeXt-XXLarge `.safetensors` backbone file with the
   standard `stem` / `stages` / `head.norm` keys is also accepted.

Upload both files as one Kaggle dataset, for example under add-input name
`aide-backbones`, then run:

```bash
python -m comparison.external.aide.run_aide_sequential \
  --resnet-path /kaggle/input/aide-backbones/resnet50-0676ba61.pth \
  --convnext-path /kaggle/input/aide-backbones/open_clip_pytorch_model.bin \
  --dataset-root ./dataset_v2 \
  --captions-dir ./dataset_v2/captions \
  --output-dir ./comparison_runs_external/aide_sequential
```

Training follows AIDE's standard settings while using one T4-friendly schedule:

- `epochs=20`, `batch_size=8`, `grad_accum=4`
- AdamW with `lr=1e-4`, `min_lr=1e-6`, `weight_decay=0`
- label smoothing `0.1`, cosine learning-rate decay per optimizer step
- random Gaussian blur and JPEG perturbation, each with probability `0.1`
- unified `grad_clip=5.0`
- AMP automatically enabled on CUDA
- non-finite AMP gradients skip the update and reduce GradScaler scale automatically

The official AIDE code computes and projects the frozen ConvNeXt features
inside `torch.no_grad`, so `convnext_proj` remains fixed. This adapter preserves
that behavior.

For speed, DCT outputs and projected ConvNeXt features are cached once for
unperturbed images. Images that receive training blur or JPEG perturbation are
recomputed, so the stochastic training path is retained. Validation and test
images always use the deterministic cached path.

Outputs:

- `matrix.csv`: 9x9 checkpoint-by-generator accuracy
- `metrics.json`: Average Accuracy, Forgetting, configuration, and max grad norm
- `training_log.txt`: per-epoch loss, validation macro accuracy, and matrix rows
- `gradient_norms.txt`: per-epoch maximum gradient norms and learning rate
- `model/model_aide_time00.pth` through `time08.pth`

Checkpoints exclude the 843M-parameter frozen ConvNeXt-XXLarge backbone, but
include the two ResNets, BatchNorm statistics, SRM filters, frozen projection,
and classifier. Restore the standard backbones first, then call
`comparison.external.aide.aide_model.load_aide_checkpoint`.

If the GPU runs out of memory, use `--batch-size 4 --grad-accum 8`.
If `--convnext-path` points to a full OpenCLIP checkpoint, the loader extracts
only `visual.trunk.*`; text encoder and unrelated weights are ignored.
