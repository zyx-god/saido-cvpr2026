from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


GENERATOR_NAMES = {
    0: "ADM",
    1: "GLIDE",
    2: "SAGAN",
    3: "ProGAN",
    4: "VQDM",
    5: "BigGAN",
    6: "wukong",
    7: "diffusion1.5",
    8: "midjourney",
}


@dataclass(frozen=True)
class SampleSpec:
    sample_key: str
    split: str
    is_fake: int
    generator_id: int
    generator: str
    scene_id: int
    scene: str
    raw_path: str
    full_path: Path


def normalize_path_text(path: str) -> str:
    return path.strip().replace("\\", "/")


def _parts_without_noise(path: str) -> list[str]:
    return [p for p in normalize_path_text(path).split("/") if p not in ("", ".")]


def resolve_dataset_path(raw_path: str, dataset_root: Path) -> tuple[str, Path]:
    """Map a caption path to a portable dataset-relative key and local path."""
    root = Path(dataset_root).resolve()
    parts = _parts_without_noise(raw_path)

    marker_indices = [i for i, p in enumerate(parts) if p == root.name]
    if marker_indices:
        rel_parts = parts[marker_indices[-1] + 1 :]
    else:
        split_indices = [i for i, p in enumerate(parts) if p.lower() in ("real", "fake")]
        if split_indices:
            rel_parts = parts[split_indices[-1] :]
        elif parts and not Path(raw_path).is_absolute():
            rel_parts = parts
        else:
            raise ValueError(
                f"Cannot derive a dataset-relative path from {raw_path!r} "
                f"for root {root}"
            )

    if not rel_parts or any(p == ".." for p in rel_parts):
        raise ValueError(f"Invalid dataset-relative path derived from {raw_path!r}: {rel_parts}")

    sample_key = "/".join(rel_parts)
    return sample_key, root.joinpath(*rel_parts)


def load_split_manifest(
    captions_dir: Path,
    split: str,
    dataset_root: Path,
    *,
    verify_exists: bool = False,
) -> list[SampleSpec]:
    captions_path = Path(captions_dir) / f"{split}.txt"
    if not captions_path.is_file():
        raise FileNotFoundError(f"Caption file not found: {captions_path}")

    with captions_path.open("r", encoding="utf-8-sig") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        required = ["path", "scene_id", "model_label", "realfake_label"]
        missing_cols = [name for name in required if name not in header]
        if missing_cols:
            raise ValueError(f"Missing columns {missing_cols} in {captions_path}")
        col = {name: header.index(name) for name in header if name}
        if "caption" not in col:
            col["caption"] = None

        samples: list[SampleSpec] = []
        seen_keys: set[str] = set()
        for line_no, line in enumerate(handle, start=2):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            try:
                raw_path = fields[col["path"]]
                scene_id = int(fields[col["scene_id"]])
                generator_id = int(fields[col["model_label"]])
                is_fake = int(fields[col["realfake_label"]])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Malformed row {line_no} in {captions_path}") from exc
            if is_fake not in (0, 1):
                raise ValueError(f"Invalid realfake label {is_fake} at {captions_path}:{line_no}")

            scene = (
                fields[col["caption"]].strip()
                if col["caption"] is not None and col["caption"] < len(fields)
                else str(scene_id)
            )
            sample_key, full_path = resolve_dataset_path(raw_path, dataset_root)
            if sample_key in seen_keys:
                raise ValueError(f"Duplicate sample key {sample_key!r} in {captions_path}:{line_no}")
            if verify_exists and not full_path.is_file():
                raise FileNotFoundError(f"Image referenced by caption does not exist: {full_path}")
            seen_keys.add(sample_key)
            samples.append(
                SampleSpec(
                    sample_key=sample_key,
                    split=split,
                    is_fake=is_fake,
                    generator_id=generator_id,
                    generator=GENERATOR_NAMES.get(generator_id, str(generator_id)),
                    scene_id=scene_id,
                    scene=scene,
                    raw_path=raw_path,
                    full_path=full_path,
                )
            )

    return samples


def load_scene_ids(captions_dir: Path, dataset_root: Path) -> list[int]:
    samples = load_split_manifest(captions_dir, "train", dataset_root, verify_exists=False)
    return sorted({sample.scene_id for sample in samples})


def sample_map(samples: Sequence[SampleSpec]) -> dict[str, SampleSpec]:
    return {sample.sample_key: sample for sample in samples}


def indices_for_generator(samples: Sequence[SampleSpec], generator_id: int) -> list[int]:
    return [i for i, sample in enumerate(samples) if sample.generator_id == generator_id]


def count_by_generator(samples: Iterable[SampleSpec]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for sample in samples:
        counts[sample.generator_id] = counts.get(sample.generator_id, 0) + 1
    return dict(sorted(counts.items()))
