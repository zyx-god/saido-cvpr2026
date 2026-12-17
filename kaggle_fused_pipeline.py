# %%
# =============================================================================
# SAIDO + Official RITA fusion pipeline for a fresh Kaggle session
#
# Run the cells in order. Every section is valid Python and can be copied into
# one Kaggle cell.
#
# Cells 0-2: pure SAIDO baseline training
# Cells 3-6: frozen official RITA scoring and validation-gated late fusion
#
# Do not rerun Cell 0 after training unless you want to update the repository;
# this version preserves an existing checkout instead of deleting it.
# =============================================================================

# %%
# ========== Cell 0: lock environment, clone/update repo, mount data =========
import collections
import os
import shutil
import subprocess
import sys


def run(cmd, *, cwd=None, env=None, check=True):
    print("$", " ".join(str(x) for x in cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=check)


run(
    [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
    check=False,
)
run(
    [sys.executable, "-m", "pip", "install", "-q", "transformers==4.53.3"],
)
run(
    [sys.executable, "-m", "pip", "install", "-q", "quadprog", "GPUtil"],
)

import peft
import transformers

print("transformers", transformers.__version__, "| peft", peft.__version__)
assert transformers.__version__ == "4.53.3", (
    "transformers version changed; restart the Kaggle session before running "
    "the remaining cells"
)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

BRANCH = "exp-aspect-preserving-crop"
REPO_URL = "https://github.com/zyx-god/saido-cvpr2026.git"
REPO_DIR = "/kaggle/working/SAIDO-CVPR2026-master"

os.chdir("/kaggle/working")
if not os.path.isdir(REPO_DIR):
    run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "-b",
            BRANCH,
            REPO_URL,
            REPO_DIR,
        ]
    )
else:
    print("Using existing repository:", REPO_DIR)
    run(["git", "-C", REPO_DIR, "checkout", BRANCH])
    run(["git", "-C", REPO_DIR, "pull", "--ff-only", "origin", BRANCH])

os.chdir(REPO_DIR)
run(["git", "log", "-1", "--oneline"])

# Locate CLIP14 with its weight file.
clip_dir = None
for dirpath, _dirnames, filenames in os.walk("/kaggle/input"):
    if os.path.basename(dirpath) == "CLIP14" and (
        "model.safetensors" in filenames or "pytorch_model.bin" in filenames
    ):
        clip_dir = dirpath
        break

# Locate dataset_v2, rejecting the old dataset whose train split has 2480 rows.
candidates = []
for dirpath, _dirnames, filenames in os.walk("/kaggle/input"):
    if os.path.basename(dirpath) == "captions" and "train.txt" in filenames:
        train_file = os.path.join(dirpath, "train.txt")
        with open(train_file, "r", encoding="utf-8-sig") as handle:
            handle.readline()
            row_count = sum(1 for line in handle if line.strip())
        candidates.append((os.path.dirname(dirpath), row_count))

print("dataset candidates (train=2480 is the old dataset):")
for dataset_dir, row_count in candidates:
    print("  train=%-5d %s" % (row_count, dataset_dir))

v2_dir = next(
    (
        dataset_dir
        for dataset_dir, row_count in candidates
        if os.path.basename(dataset_dir) == "dataset_v2" and row_count == 2486
    ),
    None,
)
print("clip_dir =", clip_dir)
print("v2_dir   =", v2_dir)
assert clip_dir is not None, "CLIP14 with model.safetensors was not found"
assert v2_dir is not None, "dataset_v2 with train=2486 was not found"

# Link CLIP14 files individually; linking the whole directory would nest CLIP14.
for name in sorted(os.listdir(clip_dir)):
    src = os.path.join(clip_dir, name)
    dst = os.path.join("./CLIP14", name)
    if not os.path.lexists(dst):
        os.symlink(src, dst)

# Link the dataset root, replacing stale links/files only.
dataset_link = "./dataset_v2"
if os.path.islink(dataset_link) or os.path.isfile(dataset_link):
    os.remove(dataset_link)
elif os.path.isdir(dataset_link):
    shutil.rmtree(dataset_link)
os.symlink(v2_dir, dataset_link)

assert os.path.isfile("./CLIP14/model.safetensors"), "CLIP weight link is missing"
assert os.path.isfile("./rita_fusion/evaluate.py"), (
    "The checked-out branch does not contain the RITA fusion package"
)

# Verify that caption paths are usable.
with open("dataset_v2/captions/train.txt", "r", encoding="utf-8-sig") as handle:
    handle.readline()
    checked = 0
    unreadable = 0
    first_path = None
    for line in handle:
        if not line.strip():
            continue
        path = line.rstrip("\n").split("\t")[0]
        if first_path is None:
            first_path = path
        checked += 1
        if checked <= 300 and not os.path.isfile(path):
            unreadable += 1

print("CLIP14 weights: %.2f GB" % (os.path.getsize("./CLIP14/model.safetensors") / 1e9))
print("train rows =", checked, "| unreadable in first 300 =", unreadable)
print("first image path =", first_path)
assert checked == 2486 and unreadable == 0, "dataset symlink/path validation failed"

counts = collections.Counter()
with open("dataset_v2/captions/train.txt", "r", encoding="utf-8-sig") as handle:
    handle.readline()
    for line in handle:
        fields = line.rstrip("\n").split("\t")
        if len(fields) == 6:
            counts[int(fields[4])] += 1
print("train samples per experience:", dict(sorted(counts.items())))
print("Cell 0 completed")

# %%
# ========== Cell 1: keep only trainable SAIDO weights in checkpoints ========
from pathlib import Path

train_path = Path("training.py")
code = train_path.read_text(encoding="utf-8")
if "any(s in k for s in" in code:
    print("checkpoint filtering patch is already present")
else:
    old = "torch.save(model.state_dict(), model_save_path)"
    new = (
        "torch.save({k: v for k, v in model.state_dict().items() "
        "if any(s in k for s in "
        "('lora_', 'visual_projection', '.fc.', 'refine.', 'step_embed.'))}, "
        "model_save_path)"
    )
    assert old in code, "checkpoint save anchor was not found"
    train_path.write_text(code.replace(old, new), encoding="utf-8")
    print("patched training.py: checkpoints keep LoRA and shared heads")

# %%
# ========== Cell 2: train pure SAIDO (fusion disabled) =====================
os.chdir(REPO_DIR)
train_env = os.environ.copy()
train_env["SAIDO_ITER_STEPS"] = "0"
run(
    [sys.executable, "training.py", "--yaml", "mytrain_v2.yaml"],
    cwd=REPO_DIR,
    env=train_env,
)

checkpoint_dir = os.path.join(
    REPO_DIR, "open_world_image_clip_nonpretrained_v2", "model"
)
checkpoints = sorted(
    os.path.join(checkpoint_dir, name)
    for name in os.listdir(checkpoint_dir)
    if name.startswith("model_SAIDO_offline_time") and name.endswith(".pth")
)
print("SAIDO checkpoints:", len(checkpoints))
for path in checkpoints:
    print(" ", os.path.basename(path))
assert len(checkpoints) == 9, "expected SAIDO checkpoints time00..time08"
print("Cell 2 completed")

# %%
# ========== Cell 3: locate official RITA weights and SAIDO log ==============
import glob

rita_candidates = sorted(glob.glob("/kaggle/input/**/best.pth", recursive=True))
print("RITA best.pth candidates:")
for path in rita_candidates:
    print(" ", path)
assert rita_candidates, "official RITA best.pth was not found under /kaggle/input"

# Put candidates whose path mentions RITA first, then use the first candidate.
rita_candidates.sort(key=lambda p: ("rita" not in p.lower(), p))
RITA_CKPT = rita_candidates[0]

saido_logs = sorted(
    glob.glob(
        os.path.join(
            REPO_DIR,
            "open_world_image_clip_nonpretrained_v2",
            "log",
            "log_SAIDO_offline_*.txt",
        )
    ),
    key=os.path.getmtime,
)
assert saido_logs, "SAIDO test-stream log was not found"
REF_LOG = saido_logs[-1]

print("using RITA checkpoint:", RITA_CKPT)
print("using SAIDO reference log:", REF_LOG)
print("Cell 3 completed")

# %%
# ========== Cell 4: precompute frozen RITA step-0 scores ====================
os.chdir(REPO_DIR)
fusion_output_dir = os.path.join(REPO_DIR, "rita_fusion_outputs")
os.makedirs(fusion_output_dir, exist_ok=True)

run(
    [
        sys.executable,
        "-m",
        "rita_fusion.precompute_scores",
        "--rita-ckpt",
        RITA_CKPT,
        "--dataset-root",
        "./dataset_v2",
        "--captions-dir",
        "./dataset_v2/captions",
        "--output-dir",
        fusion_output_dir,
        "--batch-size",
        "8",
        "--num-workers",
        "2",
    ],
    cwd=REPO_DIR,
)
print("Cell 4 completed")

# %%
# ========== Cell 5: evaluate SAIDO, RITA, and gated fusion ==================
os.chdir(REPO_DIR)
run(
    [
        sys.executable,
        "-m",
        "rita_fusion.evaluate",
        "--checkpoints",
        checkpoint_dir,
        "--rita-scores",
        os.path.join(fusion_output_dir, "rita_scores.csv"),
        "--dataset-root",
        "./dataset_v2",
        "--captions-dir",
        "./dataset_v2/captions",
        "--output-dir",
        fusion_output_dir,
        "--reference-log",
        REF_LOG,
    ],
    cwd=REPO_DIR,
)
print("Cell 5 completed")

# %%
# ========== Cell 6: print final metrics and matrices ========================
import json

import pandas as pd

report_path = os.path.join(fusion_output_dir, "fusion_report.json")
with open(report_path, "r", encoding="utf-8") as handle:
    report = json.load(handle)

print("Metrics:")
print(json.dumps(report["metrics"], indent=2))
print("RITA test AUC:")
print(json.dumps(report["rita_auc"]["test"], indent=2))

for name in ("saido", "rita", "fused"):
    print("\n=== %s matrix ===" % name.upper())
    matrix = pd.read_csv(
        os.path.join(fusion_output_dir, "matrix_%s.csv" % name),
        index_col=0,
    )
    print(matrix.round(4).to_string())

print("\nOutput directory:", fusion_output_dir)
print("Files:", sorted(os.listdir(fusion_output_dir)))
print("Pipeline completed")
