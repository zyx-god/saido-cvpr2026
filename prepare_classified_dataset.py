#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a SAIDO dataset from the hand-classified folder tree.

Source layout::

    <SRC>/<Generator>/<Real|Fake>/<SceneName>/<image>

Output layout::

    <DST>/real/<GEN>/<SceneName>/<image>
    <DST>/fake/<GEN>/<SceneName>/<image>
    <DST>/captions/train.txt | val.txt | test.txt

Rules
-----
* One (generator, scene) cell contributes min(N_PER_SCENE, n_real, n_fake)
  pairs. A cell with only one side present is skipped, a thin cell contributes
  everything it has. CLIP is not used: the scene label comes from the folder
  name, mapped through the paper taxonomy (make_annotations.py:36-47).
* Each cell is split by pairs, so the real and the fake half of a pair always
  land in the same split. Small-n rules are copied from
  classify_scenes.py:allocate_split_counts.
* The annotation keeps the 6 column format of the existing pipeline
  (path, caption, scene_id, _, model_label, realfake_label). caption is the
  scene name; it cannot change the result at batch_size=1 because the
  image-text contrastive term is exactly zero for B=1
  (SceneBaseStrategy.criterion).
* Paths in the txt are relative to the repo root (./dataset_v2/...), so the
  Kaggle "fix Windows path" cell becomes a no-op.

Usage::

    python prepare_classified_dataset.py --dry-run
    python prepare_classified_dataset.py
    python prepare_classified_dataset.py --n-per-scene 50 --dst dataset_v3
"""

import argparse
import collections
import os
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = "path\tcaption\tscene_id\t_\tmodel_label\trealfake_label"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

DEFAULT_SRC = Path(os.environ.get(
    "SAIDO_CLASSIFIED", r"C:\Users\86186\Desktop\dataset_classified"))

# paper taxonomy (make_annotations.py:36-47)
CLASS_MAPPING = {
    "Activity": 0, "Animal": 1, "Building": 2, "Clothing": 3, "Food": 4,
    "Nature": 5, "Object": 6, "Person": 7, "Plant": 8, "Vehicle": 9,
}
ID_TO_CLASS = {v: k for k, v in CLASS_MAPPING.items()}

# model_label -> display name, fake source, real source
#   source = (folder under SRC, "Fake" or "Real")
# model_label 2 is fed StyleGAN3 images and 7 is fed SDv5 images, so the
# generator encoding used by training.py (MODEL_MAP) stays untouched.
GEN_SPECS = [
    (0, "ADM",          ("ADM", "Fake"),                 ("ADM", "Real")),
    (1, "GLIDE",        ("GLIDE", "Fake"),               ("GLIDE", "Real")),
    (2, "SAGAN",        ("Hybrid_StyleGAN3", "Fake"),    ("Hybrid_StyleGAN3", "Real")),
    (3, "ProGAN",       ("ProGAN", "Fake"),              ("ProGAN", "Real")),
    (4, "VQDM",         ("VQDM", "Fake"),                ("VQDM", "Real")),
    (5, "BigGAN",       ("BigGAN", "Fake"),              ("BigGAN", "Real")),
    (6, "wukong",       ("Wukong", "Fake"),              ("Wukong", "Real")),
    (7, "diffusion1.5", ("SDv5", "Fake"),                ("SDv5", "Real")),
    (8, "midjourney",   ("Midjourney", "Fake"),          ("Midjourney", "Real")),
]

# Whole-folder corrections for the folder level classifier. The StyleGAN3 fakes
# are 512x512 faces but were filed under "Food", while their real counterpart
# (FFHQ) is "Person". Without this alias the SAGAN cell is empty on every scene
# and experience 2 would carry no data at all.
SCENE_ALIAS = {2: {"Food": "Person"}}


def list_images(folder):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXT)


def gather_cells(src, verbose=True):
    """Return {(model_id, scene_id): {"real": [...], "fake": [...]}} and notes."""
    cells = collections.defaultdict(lambda: {"real": [], "fake": []})
    notes = []
    for model_id, name, fake_src, real_src in GEN_SPECS:
        for label, (top, sub) in (("fake", fake_src), ("real", real_src)):
            base = src / top / sub
            if not base.is_dir():
                notes.append("MISSING source dir: %s/%s" % (top, sub))
                continue
            for scene_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                raw_name = scene_dir.name
                target = SCENE_ALIAS.get(model_id, {}).get(raw_name, raw_name)
                if target not in CLASS_MAPPING:
                    notes.append("UNKNOWN scene folder '%s' in %s/%s -> skipped"
                                 % (raw_name, top, sub))
                    continue
                if target != raw_name:
                    notes.append("ALIAS %-12s %s: '%s' -> '%s'"
                                 % (name, label, raw_name, target))
                cells[(model_id, CLASS_MAPPING[target])][label].extend(
                    list_images(scene_dir))
    if verbose:
        for note in notes:
            print("  [note] " + note)
    return cells, notes


def allocate(n, train_ratio, val_ratio):
    """Same small-n rules as classify_scenes.py:allocate_split_counts."""
    if n <= 2:
        return n, 0, 0
    if n < 7:
        return n - 2, 1, 1
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n_val < 1:
        n_val = 1
    if n_train + n_val > n - 1:
        n_train = n - n_val - 1
    if n_train < 1:
        n_train = 1
        n_val = max(0, n - 2)
    return n_train, n_val, n - n_train - n_val


def build_plan(cells, n_per_scene, train_ratio, val_ratio, seed, per_gen=None):
    rng = random.Random(seed)
    rows = []
    splits = {"train": [], "val": [], "test": []}
    for model_id, name, _fake, _real in GEN_SPECS:
        scenes = sorted(s for (m, s) in cells if m == model_id)
        if not scenes:
            rows.append((model_id, name, -1, 0, 0, 0, 0, 0, 0))
            continue
        for scene_id in scenes:
            cell = cells[(model_id, scene_id)]
            cap = (per_gen or {}).get(model_id, n_per_scene)
            n = min(cap, len(cell["real"]), len(cell["fake"]))
            if n <= 0:
                rows.append((model_id, name, scene_id, 0, 0, 0, 0,
                             len(cell["real"]), len(cell["fake"])))
                continue
            real = rng.sample(cell["real"], n)
            fake = rng.sample(cell["fake"], n)
            n_train, n_val, n_test = allocate(n, train_ratio, val_ratio)
            bounds = (("train", 0, n_train),
                      ("val", n_train, n_train + n_val),
                      ("test", n_train + n_val, n_train + n_val + n_test))
            for split, lo, hi in bounds:
                for path in real[lo:hi]:
                    splits[split].append((path, scene_id, model_id, 0, name))
                for path in fake[lo:hi]:
                    splits[split].append((path, scene_id, model_id, 1, name))
            rows.append((model_id, name, scene_id, n, n_train, n_val, n_test,
                         len(cell["real"]), len(cell["fake"])))
    for records in splits.values():
        rng.shuffle(records)
    return rows, splits


def relative_to_repo(path):
    try:
        return path.resolve().relative_to(HERE).as_posix()
    except ValueError:
        sys.exit("ERROR: --dst must live inside the repo (%s), got %s" % (HERE, path))


def materialise(dst, splits, copy=True):
    """Copy the selected images and build the txt lines."""
    prefix = relative_to_repo(dst)
    lines = {}
    for split, records in splits.items():
        out = []
        for path, scene_id, model_id, rf_label, name in records:
            label = "real" if rf_label == 0 else "fake"
            scene_name = ID_TO_CLASS[scene_id]
            if copy:
                target_dir = dst / label / name / scene_name
                target_dir.mkdir(parents=True, exist_ok=True)
                dest = target_dir / path.name
                if not dest.exists():
                    shutil.copy2(str(path), str(dest))
            rel = "./%s/%s/%s/%s/%s" % (prefix, label, name, scene_name, path.name)
            out.append("%s\t%s\t%d\t_\t%d\t%d"
                       % (rel, scene_name, scene_id, model_id, rf_label))
        lines[split] = out
    return lines


def main():
    parser = argparse.ArgumentParser(
        description="Build dataset_v2 from the hand-classified folder tree")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=HERE / "dataset_v2")
    parser.add_argument("--n-per-scene", type=int, default=20,
                        help="real/fake pairs taken per (generator, scene) cell")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--n-per-gen", type=str, default="",
                        help="override --n-per-scene per experience, e.g. 2=200,3=40")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="allow writing into an existing --dst directory")
    args = parser.parse_args()

    if not args.src.is_dir():
        sys.exit("ERROR: source folder not found: %s" % args.src)
    relative_to_repo(args.dst)

    print("=" * 78)
    print("Building SAIDO dataset from hand-classified folders")
    print("  source : %s" % args.src)
    print("  target : %s%s" % (args.dst, "   [dry run]" if args.dry_run else ""))
    print("  pairs per (generator, scene) cell: %d" % args.n_per_scene)
    if args.n_per_gen:
        print("  per-experience overrides: %s" % args.n_per_gen)
    print("=" * 78)

    if args.dst.exists() and not args.dry_run and not args.force:
        sys.exit("ERROR: %s already exists, pass --force to overwrite" % args.dst)

    print("\n[1/3] scanning classified folders")
    cells, _notes = gather_cells(args.src)

    print("\n[2/3] selecting pairs and splitting")
    per_gen = {}
    for item in args.n_per_gen.split(","):
        if "=" in item:
            key, value = item.split("=", 1)
            per_gen[int(key.strip())] = int(value.strip())
    rows, splits = build_plan(cells, args.n_per_scene,
                              args.train_ratio, args.val_ratio, args.seed,
                              per_gen=per_gen)

    print("\n  gen/scene cells   (avail real/fake -> pairs -> train/val/test)")
    print("  %-13s %-9s %-9s %5s %5s %5s %5s" %
          ("generator", "scene", "avail", "used", "trn", "val", "tst"))
    for model_id, name, scene_id, n, n_train, n_val, n_test, n_real, n_fake in rows:
        if scene_id < 0:
            print("  %-13s %-9s %5s %5s %5s %5s %5s   NO DATA" %
                  (name, "-", "-", "0", "0", "0", "0"))
            continue
        scene_name = ID_TO_CLASS[scene_id]
        tag = "" if n > 0 else "   <-- skipped (no real/fake pair)"
        print("  %-13s %-9s %2d/%-6d %5d %5d %5d %5d%s" %
              (name, scene_name, n_real, n_fake, n, n_train, n_val, n_test, tag))

    total = sum(len(v) for v in splits.values())
    print("\n  images: train=%d val=%d test=%d total=%d" %
          (len(splits["train"]), len(splits["val"]), len(splits["test"]), total))
    for split in ("train", "val", "test"):
        per_gen = collections.Counter(r[4] for r in splits[split])
        print("  %-5s per generator: %s" % (
            split, ", ".join("%s=%d" % kv for kv in sorted(per_gen.items()))))

    if args.dry_run:
        print("\n[3/3] dry run: nothing written")
        return

    print("\n[3/3] copying images and writing annotations")
    lines = materialise(args.dst, splits, copy=True)
    captions_dir = args.dst / "captions"
    captions_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        path = captions_dir / ("%s.txt" % split)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(HEADER + "\n")
            handle.write("\n".join(lines[split]) + "\n")
        print("  wrote %s (%d records)" % (path, len(lines[split])))

    size = sum(f.stat().st_size for f in args.dst.rglob("*") if f.is_file())
    print("\n  dataset size: %.1f MB" % (size / 1024 / 1024))
    print("  next: python training.py --yaml mytrain_v2.yaml")


if __name__ == "__main__":
    main()