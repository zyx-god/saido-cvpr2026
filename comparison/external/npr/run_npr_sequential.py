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


def build_train_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize((256, 256)),
            T.RandomCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def build_eval_transform() -> T.Compose:
    return T.Compose(
        [
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class NprManifestDataset(Dataset):
    def __init__(self, samples: Sequence[SampleSpec], transform: T.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        with Image.open(sample.full_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(float(sample.is_fake), dtype=torch.float32)


def filter_generator(samples: Sequence[SampleSpec], generator_id: int) -> list[SampleSpec]:
    selected = [sample for sample in samples if sample.generator_id == generator_id]
    if not selected:
        raise ValueError(f"No samples found for generator {generator_id}")
    return selected


@torch.no_grad()
def evaluate_accuracy(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    transform: T.Compose,
    device: torch.device,
) -> float:
    model.eval()
    dataset = NprManifestDataset(samples, transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        logits = model(images).flatten()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("NPR produced non-finite logits during evaluation")
        predictions = (torch.sigmoid(logits) >= 0.5).to(torch.int64).cpu()
        targets = labels.to(torch.int64).cpu()
        correct += int((predictions == targets).sum().item())
        total += int(targets.numel())
    return float(correct / max(total, 1))


@torch.no_grad()
def evaluate_generators(
    model: torch.nn.Module,
    manifests: dict[int, list[SampleSpec]],
    generator_ids: Sequence[int],
    transform: T.Compose,
    device: torch.device,
) -> dict[int, float]:
    return {
        generator_id: evaluate_accuracy(
            model, manifests[generator_id], transform, device
        )
        for generator_id in generator_ids
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train NPR sequentially over the same 9 experiences as SAIDO."
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--captions-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main(argv: Sequence[str] | None = None) -> int:
    from .npr_model import npr_resnet50

    args = parse_args(argv)
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch-size must be positive")
    if args.val_every <= 0:
        raise ValueError("--val-every must be positive")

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
    train_by_generator = {
        generator_id: filter_generator(train_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }
    val_by_generator = {
        generator_id: filter_generator(val_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }
    test_by_generator = {
        generator_id: filter_generator(test_samples, generator_id)
        for generator_id in range(GENERATOR_COUNT)
    }

    model = npr_resnet50(num_classes=1).to(device)
    train_transform = build_train_transform()
    eval_transform = build_eval_transform()
    criterion = torch.nn.BCEWithLogitsLoss()
    matrix = np.full((GENERATOR_COUNT, GENERATOR_COUNT), np.nan, dtype=np.float64)
    log_lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    for experience_id in range(GENERATOR_COUNT):
        training_data = train_by_generator[experience_id]
        training_dataset = NprManifestDataset(training_data, train_transform)
        training_loader = DataLoader(
            training_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.9
        )

        best_val = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        log(f"[npr-sequential] experience {experience_id}: {len(training_data)} train images")

        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0
            total_samples = 0
            for images, labels in training_loader:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images).flatten()
                loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite NPR loss at experience {experience_id}, epoch {epoch}"
                    )
                loss.backward()
                if args.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if not torch.isfinite(grad_norm):
                        raise FloatingPointError(
                            f"Non-finite NPR gradient at experience {experience_id}, epoch {epoch}"
                        )
                optimizer.step()
                total_loss += float(loss.item()) * int(labels.numel())
                total_samples += int(labels.numel())
            scheduler.step()
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise FloatingPointError(
                    f"Non-finite NPR parameter at experience {experience_id}, epoch {epoch}"
                )
            train_loss = total_loss / max(total_samples, 1)

            should_validate = (
                (epoch + 1) % args.val_every == 0
                or epoch == args.epochs - 1
            )
            if should_validate:
                val_scores = evaluate_generators(
                    model,
                    val_by_generator,
                    range(experience_id + 1),
                    eval_transform,
                    device,
                )
                val_macro = float(np.mean(list(val_scores.values())))
                if val_macro > best_val:
                    best_val = val_macro
                    best_state = copy.deepcopy(model.state_dict())
                log(
                    f"[npr-sequential] exp={experience_id} epoch={epoch + 1}/"
                    f"{args.epochs} loss={train_loss:.4f} val_macro={val_macro:.4f}"
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        test_scores = evaluate_generators(
            model,
            test_by_generator,
            range(GENERATOR_COUNT),
            eval_transform,
            device,
        )
        for generator_id, value in test_scores.items():
            matrix[experience_id, generator_id] = value
        torch.save(
            model.state_dict(),
            checkpoint_dir / f"model_npr_time{experience_id:02d}.pth",
        )
        log(
            f"[npr-sequential] row {experience_id}: "
            + " ".join(f"{matrix[experience_id, j]:.4f}" for j in range(GENERATOR_COUNT))
        )

    if not np.isfinite(matrix).all():
        raise RuntimeError("NPR sequential training did not produce a complete 9x9 matrix")

    metrics = matrix_metrics(matrix)
    write_matrix_csv(output_dir / "matrix.csv", matrix)
    (output_dir / "training_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    result = {
        "method": "npr_sequential",
        "metrics": metrics,
        "matrix": matrix.tolist(),
        "config": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "optimizer": "Adam",
            "scheduler": "StepLR(step_size=10, gamma=0.9)",
            "training_transform": "Resize(256)+RandomCrop(224)+RandomHorizontalFlip",
            "eval_transform": "no_resize+no_crop+ImageNet normalize",
        },
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
