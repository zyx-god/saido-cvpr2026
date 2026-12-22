from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from comparison.run_internal import matrix_metrics, write_matrix_csv
from rita_fusion.data import SampleSpec, load_split_manifest


GENERATOR_COUNT = 9


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_clip_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize((256, 256)),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )


class ManifestImageDataset(Dataset):
    def __init__(self, samples: Sequence[SampleSpec], transform: T.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        sample = self.samples[index]
        with Image.open(sample.full_path) as image:
            return self.transform(image.convert("RGB"))


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def extract_split_features(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    transform: T.Compose,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    loader = DataLoader(
        ManifestImageDataset(samples, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    chunks: list[torch.Tensor] = []
    completed = 0
    with torch.no_grad():
        for images in loader:
            images = images.to(device)
            features = model.get_image_features(pixel_values=images).float()
            if not torch.isfinite(features).all():
                raise FloatingPointError("CLIP produced non-finite features")
            chunks.append(features.cpu())
            completed += int(images.size(0))
            print(f"[universe/features] {completed}/{len(samples)}", flush=True)
    return torch.cat(chunks, dim=0)


def extract_all_features(
    clip_model: str,
    train_samples: Sequence[SampleSpec],
    val_samples: Sequence[SampleSpec],
    test_samples: Sequence[SampleSpec],
    device: torch.device,
    feature_batch_size: int,
) -> dict[str, torch.Tensor]:
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(clip_model, local_files_only=True)
    model.to(device).eval()
    transform = build_clip_transform()
    features = {
        "train": extract_split_features(
            model, train_samples, transform, device, feature_batch_size
        ),
        "val": extract_split_features(
            model, val_samples, transform, device, feature_batch_size
        ),
        "test": extract_split_features(
            model, test_samples, transform, device, feature_batch_size
        ),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return features


def _generator_indices(samples: Sequence[SampleSpec]) -> dict[int, torch.Tensor]:
    generator_ids = torch.tensor(
        [sample.generator_id for sample in samples], dtype=torch.long
    )
    return {
        generator_id: (generator_ids == generator_id).nonzero(as_tuple=False).view(-1)
        for generator_id in range(GENERATOR_COUNT)
    }


def _accuracy(head: torch.nn.Module, features: torch.Tensor, labels: torch.Tensor) -> float:
    with torch.no_grad():
        logits = head(features).flatten()
        predictions = (torch.sigmoid(logits) >= 0.5).to(torch.int64)
        return float((predictions == labels).float().mean().item())


def train_linear_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> torch.nn.Linear:
    head = torch.nn.Linear(features.shape[1], 1)
    torch.nn.init.normal_(head.weight, 0.0, 0.02)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=lr, weight_decay=weight_decay
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        permutation = torch.randperm(features.size(0), generator=rng)
        total_loss = 0.0
        for start in range(0, features.size(0), batch_size):
            indices = permutation[start : start + batch_size]
            batch_x = features[indices]
            batch_y = labels[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x).flatten()
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(batch_y.numel())
        if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
            print(
                f"[universe/head] epoch={epoch + 1}/{epochs} "
                f"loss={total_loss / max(features.size(0), 1):.4f}",
                flush=True,
            )
    return head


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sequential UniVerse linear-head training with frozen CLIP14 features."
    )
    parser.add_argument("--clip-model", default="./CLIP14")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--captions-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0 or args.feature_batch_size <= 0:
        raise ValueError("epochs and batch sizes must be positive")

    set_seed(args.seed)
    device = resolve_device(args.device)
    dataset_root = Path(args.dataset_root).resolve()
    captions_dir = Path(args.captions_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    checkpoint_dir = output_dir / "model"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_split_manifest(
        captions_dir, "train", dataset_root, verify_exists=True
    )
    val_samples = load_split_manifest(
        captions_dir, "val", dataset_root, verify_exists=True
    )
    test_samples = load_split_manifest(
        captions_dir, "test", dataset_root, verify_exists=True
    )

    feature_cache = output_dir / "clip14_features.pt"
    if feature_cache.is_file():
        print(f"[universe] loading cached features: {feature_cache}", flush=True)
        features = torch.load(feature_cache, map_location="cpu")
    else:
        features = extract_all_features(
            args.clip_model,
            train_samples,
            val_samples,
            test_samples,
            device,
            args.feature_batch_size,
        )
        torch.save(features, feature_cache)

    feature_dim = int(features["train"].shape[1])
    if feature_dim != 768:
        raise ValueError(f"Expected 768-dimensional CLIP features, got {feature_dim}")

    labels = {
        split: torch.tensor(
            [sample.is_fake for sample in samples], dtype=torch.float32
        )
        for split, samples in (
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples),
        )
    }
    generator_indices = {
        split: _generator_indices(samples)
        for split, samples in (
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples),
        )
    }

    head = torch.nn.Linear(feature_dim, 1)
    torch.nn.init.normal_(head.weight, 0.0, 0.02)
    torch.nn.init.zeros_(head.bias)

    matrix = np.full((GENERATOR_COUNT, GENERATOR_COUNT), np.nan, dtype=np.float64)
    log_lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    for experience_id in range(GENERATOR_COUNT):
        train_indices = generator_indices["train"][experience_id]
        x_train = features["train"][train_indices]
        y_train = labels["train"][train_indices]
        head = train_linear_head(
            x_train,
            y_train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed + experience_id,
        )

        best_val = -1.0
        best_state = copy.deepcopy(head.state_dict())
        seen_generators = range(experience_id + 1)
        for epoch in range(args.epochs):
            # Validate the final head only; this loop is retained to mirror the
            # checkpoint timing while avoiding expensive CLIP feature extraction.
            if epoch != args.epochs - 1:
                continue
        val_scores = []
        for generator_id in seen_generators:
            indices = generator_indices["val"][generator_id]
            val_scores.append(
                _accuracy(head, features["val"][indices], labels["val"][indices])
            )
        val_macro = float(np.mean(val_scores))
        if val_macro > best_val:
            best_val = val_macro
            best_state = copy.deepcopy(head.state_dict())
        head.load_state_dict(best_state)

        for generator_id in range(GENERATOR_COUNT):
            indices = generator_indices["test"][generator_id]
            matrix[experience_id, generator_id] = _accuracy(
                head,
                features["test"][indices],
                labels["test"][indices],
            )

        torch.save(
            head.state_dict(),
            checkpoint_dir / f"model_universe_time{experience_id:02d}.pth",
        )
        log(
            f"[universe] row {experience_id}: "
            + " ".join(f"{matrix[experience_id, j]:.4f}" for j in range(GENERATOR_COUNT))
        )

    metrics = matrix_metrics(matrix)
    write_matrix_csv(output_dir / "matrix.csv", matrix)
    (output_dir / "training_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    result = {
        "method": "universe_sequential",
        "metrics": metrics,
        "matrix": matrix.tolist(),
        "config": {
            "backbone": "CLIP14 frozen",
            "feature_dim": feature_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "optimizer": "AdamW",
            "loss": "BCEWithLogitsLoss",
        },
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
