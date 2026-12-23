# External Method Requirements

NPR, UniVerse, and Tang et al. have sequential adapters under this directory.
AIDE remains to be ported.
For each method we need:

1. Official source repository URL and commit/tag.
2. Pretrained checkpoint files and a description of their label classes.
3. The exact training and evaluation command from the paper.
4. Required dependency versions or a working environment lock file.
5. Whether it expects original image paths, generated datasets, or a specific
   manifest format.

Each port should expose a common output contract in this directory:

```text
comparison_runs/external/<method>/matrix.csv
comparison_runs/external/<method>/metrics.json
```

All final matrices must use the same generator ordering 0..8 and the same 9x9
protocol used by SAIDO and `comparison.run_internal`.
