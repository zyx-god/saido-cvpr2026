from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from comparison.run_internal import matrix_metrics, write_matrix_csv
from rita_fusion.data import SampleSpec, load_split_manifest

from .tang_model import (
    RelaxTripletLoss,
    TangViT,
    configure_tang_trainable,
    load_google_vit_npz,
    tang_trainable_state_dict,
    vit_adapter_patch16_224,
)


GENERATOR_COUNT = 9
COSINE_LOSS_WEIGHT = 0.1
CENTER_LOSS_WEIGHT = 0.001
TRIPLET_LOSS_WEIGHT = 0.1
KD_LOSS_WEIGHT = 1.0
RKD_LOSS_WEIGHT = 5.0
KD_TEMPERATURE = 2.0
RKD_TEMPERATURE = 1.0
RESIZE_SIZE = 224


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TangResizeCrop:
    def __init__(self, size: int = RESIZE_SIZE, *, train: bool) -> None:
        self.size = size
        self.train = train
        self.center_crop = T.CenterCrop(size)
        self.random_crop = T.RandomCrop(size)
        self.resize = T.Resize((size, size))

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if width < self.size or height < self.size:
            side = min(width, height)
            image = T.CenterCrop(side)(image)
            return self.resize(image)
        return self.random_crop(image) if self.train else self.center_crop(image)


def build_train_transform() -> T.Compose:
    return T.Compose(
        [
            TangResizeCrop(RESIZE_SIZE, train=True),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_eval_transform() -> T.Compose:
    return T.Compose(
        [
            TangResizeCrop(RESIZE_SIZE, train=False),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


class TangManifestDataset(Dataset):
    def __init__(self, samples: Sequence[SampleSpec], transform: T.Compose) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        with Image.open(sample.full_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return (
            tensor,
            torch.tensor(int(sample.is_fake), dtype=torch.long),
            torch.tensor(int(sample.generator_id), dtype=torch.long),
        )


def filter_generator(samples: Sequence[SampleSpec], generator_id: int) -> list[SampleSpec]:
    selected = [sample for sample in samples if sample.generator_id == generator_id]
    if not selected:
        raise ValueError(f"No samples found for generator {generator_id}")
    return selected


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def select_rehearsal_memory(
    train_by_generator: dict[int, list[SampleSpec]],
    seen_generators: Iterable[int],
    memory_size: int,
    seed: int,
) -> list[SampleSpec]:
    """Build the balanced real/fake memory used by Tang's replay protocol."""
    seen = list(seen_generators)
    if memory_size < 0:
        raise ValueError("memory_size must be non-negative")
    if not seen or memory_size == 0:
        return []
    per_domain = memory_size // len(seen)
    per_side = per_domain // 2
    if per_side <= 0:
        return []

    selected: list[SampleSpec] = []
    for generator_id in seen:
        samples = train_by_generator[generator_id]
        for label in (0, 1):
            candidates = [sample for sample in samples if sample.is_fake == label]
            if not candidates:
                continue
            take = min(per_side, len(candidates))
            rng = np.random.default_rng(seed + generator_id * 1009 + len(seen) * 17 + label)
            indices = np.sort(rng.choice(len(candidates), size=take, replace=False))
            selected.extend(candidates[int(index)] for index in indices)
    return selected


@torch.no_grad()
def evaluate_accuracy(
    model: torch.nn.Module,
    samples: Sequence[SampleSpec],
    transform: T.Compose,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> float:
    model.eval()
    loader = DataLoader(
        TangManifestDataset(samples, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    correct = 0
    total = 0
    for images, labels, _ in loader:
        images = images.to(device)
        logits, _ = model(images)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Tang produced non-finite logits during evaluation")
        predictions = logits.argmax(dim=1).cpu()
        targets = labels.cpu()
        correct += int((predictions == targets).sum().item())
        total += int(targets.numel())
    return float(correct / max(total, 1))


def evaluate_generators(
    model: torch.nn.Module,
    manifests: dict[int, list[SampleSpec]],
    generator_ids: Iterable[int],
    transform: T.Compose,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict[int, float]:
    return {
        generator_id: evaluate_accuracy(
            model,
            manifests[generator_id],
            transform,
            device,
            batch_size,
            num_workers,
        )
        for generator_id in generator_ids
    }


def shuffle_consistency_loss(output: dict[str, object], batch_size: int) -> torch.Tensor:
    shuffle_net = output["shuffle_net"]
    assert isinstance(shuffle_net, dict)
    target = torch.ones(
        batch_size,
        device=shuffle_net["x_no_1"].device,
        dtype=shuffle_net["x_no_1"].dtype,
    )
    first = F.cosine_embedding_loss(
        shuffle_net["x_no_1"].reshape(batch_size, -1),
        shuffle_net["x_shuffle_1"].reshape(batch_size, -1),
        target,
    )
    second = F.cosine_embedding_loss(
        shuffle_net["x_no_2"].reshape(batch_size, -1),
        shuffle_net["x_shuffle_2"].reshape(batch_size, -1),
        target,
    )
    return first + second


def knowledge_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = KD_TEMPERATURE,
) -> torch.Tensor:
    log_student = F.log_softmax(student_logits / temperature, dim=1)
    teacher = F.softmax(teacher_logits / temperature, dim=1)
    return -(teacher * log_student).sum() / student_logits.shape[0]


def _squared_distances(
    features: torch.Tensor, centers: torch.Tensor
) -> torch.Tensor:
    distances = (
        features.pow(2).sum(dim=1, keepdim=True).expand(features.shape[0], centers.shape[0])
        + centers.pow(2).sum(dim=1, keepdim=True).expand(centers.shape[0], features.shape[0]).T
    )
    distances = distances.addmm(features, centers.T, beta=1.0, alpha=-2.0)
    return distances.clamp(min=1e-12, max=1e12)


def center_loss(
    features: torch.Tensor, labels: torch.Tensor, real_center: torch.Tensor
) -> torch.Tensor:
    real = features[labels == 0]
    fake = features[labels == 1]
    if real.numel() == 0 and fake.numel() == 0:
        return features.sum() * 0.0
    if real.numel() == 0:
        return _squared_distances(fake, real_center).sum() / features.shape[0]
    real_distance = _squared_distances(real, real_center)
    if fake.numel() == 0:
        return real_distance.sum() / features.shape[0]
    fake_distance = _squared_distances(fake, real_center)
    fake_to_real = torch.clamp(
        torch.max(real_distance) - fake_distance, min=0.0
    ).sum() / features.shape[0]
    return real_distance.sum() / features.shape[0] + fake_to_real


def progressive_update_center(
    center: torch.Tensor | None, current_center: torch.Tensor
) -> torch.Tensor:
    if center is None:
        return current_center
    similarity = (
        (F.cosine_similarity(center, current_center) + 1.0) / 2.0
    ).unsqueeze(1)
    return similarity.pow(2) * current_center + (1.0 - similarity.pow(2)) * center


def rkd_loss(
    features: torch.Tensor,
    old_features: torch.Tensor,
    centers: torch.Tensor,
    old_centers: torch.Tensor,
    temperature: float = RKD_TEMPERATURE,
) -> torch.Tensor:
    student = _squared_distances(features, centers)
    teacher = _squared_distances(old_features, old_centers)
    return F.kl_div(
        F.log_softmax(student / temperature, dim=0),
        F.softmax(teacher / temperature, dim=0),
        reduction="batchmean",
    )


@torch.no_grad()
def compute_real_center(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> torch.Tensor | None:
    was_training = model.training
    model.eval()
    total: torch.Tensor | None = None
    count = 0
    for images, labels, _ in loader:
        mask = labels == 0
        if not bool(mask.any()):
            continue
        real_images = images[mask].to(device)
        _, output = model(real_images)
        if not torch.isfinite(output["features"]).all():
            raise FloatingPointError("Tang produced non-finite features for class center")
        features = output["features"][:, 0].view(real_images.shape[0], -1)
        batch_sum = features.sum(dim=0)
        total = batch_sum if total is None else total + batch_sum
        count += int(features.shape[0])
    if was_training:
        model.train()
    if total is None or count == 0:
        return None
    return (total / count).unsqueeze(0)


def _grad_norm(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    norms = [
        parameter.grad.detach().norm()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0)
    return torch.linalg.vector_norm(torch.stack(norms))


def _restore_trainable_state(
    model: torch.nn.Module, state: dict[str, torch.Tensor]
) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in state:
                parameter.copy_(state[name].to(device=parameter.device))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Tang et al. sequentially over the same 9 SAIDO experiences."
    )
    parser.add_argument("--backbone-npz", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--captions-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--init-epochs", type=int, default=1)
    parser.add_argument("--update-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--memory-size", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--start-center", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.init_epochs <= 0 or args.update_epochs <= 0:
        raise ValueError("init-epochs and update-epochs must be positive")
    if args.batch_size <= 0 or args.val_every <= 0 or args.start_center <= 0:
        raise ValueError("batch-size, val-every and start-center must be positive")
    if args.memory_size < 0 or args.num_workers < 0:
        raise ValueError("memory-size and num-workers must be non-negative")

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

    model: TangViT = vit_adapter_patch16_224(num_classes=2)
    backbone_metadata = load_google_vit_npz(model, args.backbone_npz)
    model.to(device)
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise FloatingPointError("Non-finite parameter after loading Tang ViT backbone")

    train_transform = build_train_transform()
    eval_transform = build_eval_transform()
    triplet_loss = RelaxTripletLoss(margin=0.3)
    matrix = np.full((GENERATOR_COUNT, GENERATOR_COUNT), np.nan, dtype=np.float64)
    log_lines: list[str] = []
    gradient_lines: list[str] = []
    max_grad_norm_seen = 0.0
    memory: list[SampleSpec] = []
    old_model: torch.nn.Module | None = None

    def log(message: str) -> None:
        print(message, flush=True)
        log_lines.append(message)

    log(
        "[tang] backbone loaded: "
        f"blocks={backbone_metadata['blocks_loaded']} "
        f"head_loaded={backbone_metadata['head_loaded']}"
    )

    for experience_id in range(GENERATOR_COUNT):
        configure_tang_trainable(model, freeze_adapters=experience_id >= 1)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
        training_samples = list(train_by_generator[experience_id]) + list(memory)
        training_loader = DataLoader(
            TangManifestDataset(training_samples, train_transform),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        epochs = args.init_epochs if experience_id == 0 else args.update_epochs
        optimizer = torch.optim.Adam(
            trainable_parameters,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.5
        )
        best_val = -1.0
        best_state: dict[str, torch.Tensor] | None = None

        log(
            f"[tang] experience {experience_id}: train={len(training_samples)} "
            f"(current={len(train_by_generator[experience_id])}, replay={len(memory)}), "
            f"trainable_params={trainable_count}, epochs={epochs}, "
            f"adapters_frozen={experience_id >= 1}"
        )

        for epoch in range(epochs):
            model.train()
            apply_center = (epoch + 1) >= args.start_center
            epoch_center: torch.Tensor | None = None
            old_epoch_center: torch.Tensor | None = None
            if apply_center:
                epoch_center = compute_real_center(model, training_loader, device)
                if old_model is not None:
                    old_epoch_center = compute_real_center(
                        old_model, training_loader, device
                    )
                model.train()

            batch_centers: list[torch.Tensor] = []
            old_batch_centers: list[torch.Tensor] = []
            sums = {
                "loss": 0.0,
                "cls": 0.0,
                "cos": 0.0,
                "tri": 0.0,
                "center": 0.0,
                "kd": 0.0,
                "rkd": 0.0,
            }
            total_samples = 0
            epoch_max_grad = 0.0

            for images, labels, domains in training_loader:
                images = images.to(device)
                labels = labels.to(device)
                domains = domains.to(device)
                batch_size = images.shape[0]

                logits, output = model(images)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(
                        f"Non-finite Tang logits at experience {experience_id}, "
                        f"epoch {epoch}"
                    )
                features = output["features"][:, 0].view(batch_size, -1)
                cls = F.cross_entropy(logits, labels)
                cosine = shuffle_consistency_loss(output, batch_size)
                triplet_targets = torch.where(
                    labels == 0,
                    torch.zeros_like(domains),
                    domains + 1,
                )
                triplet = triplet_loss(features, triplet_targets)

                center_value = features.sum() * 0.0
                kd_value = logits.sum() * 0.0
                rkd_value = logits.sum() * 0.0

                old_logits: torch.Tensor | None = None
                old_features: torch.Tensor | None = None
                if old_model is not None:
                    with torch.no_grad():
                        old_logits, old_output = old_model(images)
                    if not torch.isfinite(old_logits).all():
                        raise FloatingPointError("Old Tang model produced non-finite logits")
                    kd_value = knowledge_distillation_loss(logits, old_logits)
                    old_features = old_output["features"][:, 0].view(batch_size, -1)

                if apply_center and epoch_center is not None:
                    real_mask = labels == 0
                    fake_mask = labels == 1
                    if bool(real_mask.any()):
                        batch_center = (
                            features[real_mask].mean(dim=0, keepdim=True).detach()
                        )
                        batch_centers.append(batch_center)
                        cumulative_center = torch.cat(batch_centers, dim=0).mean(
                            dim=0, keepdim=True
                        )
                        epoch_center = progressive_update_center(
                            epoch_center, cumulative_center
                        )
                    if bool(fake_mask.any()):
                        center_value = center_loss(
                            features, labels, epoch_center
                        )
                    if (
                        old_model is not None
                        and old_features is not None
                        and old_epoch_center is not None
                    ):
                        old_real_mask = labels == 0
                        if bool(old_real_mask.any()):
                            old_batch_center = (
                                old_features[old_real_mask]
                                .mean(dim=0, keepdim=True)
                                .detach()
                            )
                            old_batch_centers.append(old_batch_center)
                            old_cumulative = torch.cat(
                                old_batch_centers, dim=0
                            ).mean(dim=0, keepdim=True)
                            old_epoch_center = progressive_update_center(
                                old_epoch_center, old_cumulative
                            )
                        rkd_value = rkd_loss(
                            features,
                            old_features,
                            epoch_center,
                            old_epoch_center,
                        )

                loss = (
                    cls
                    + cosine * COSINE_LOSS_WEIGHT
                    + triplet * TRIPLET_LOSS_WEIGHT
                    + center_value * CENTER_LOSS_WEIGHT
                    + kd_value * KD_LOSS_WEIGHT
                    + rkd_value * RKD_LOSS_WEIGHT
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite Tang loss at experience {experience_id}, "
                        f"epoch {epoch}"
                    )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                        trainable_parameters, args.grad_clip
                    )
                else:
                    grad_norm_tensor = _grad_norm(trainable_parameters)
                if not torch.isfinite(grad_norm_tensor):
                    raise FloatingPointError(
                        f"Non-finite Tang gradient at experience {experience_id}, "
                        f"epoch {epoch}"
                    )
                grad_norm = float(grad_norm_tensor.item())
                epoch_max_grad = max(epoch_max_grad, grad_norm)
                max_grad_norm_seen = max(max_grad_norm_seen, grad_norm)
                optimizer.step()

                if any(
                    not torch.isfinite(parameter).all()
                    for parameter in trainable_parameters
                ):
                    raise FloatingPointError(
                        f"Non-finite Tang parameter at experience {experience_id}, "
                        f"epoch {epoch}"
                    )
                for key, value in (
                    ("loss", loss),
                    ("cls", cls),
                    ("cos", cosine),
                    ("tri", triplet),
                    ("center", center_value),
                    ("kd", kd_value),
                    ("rkd", rkd_value),
                ):
                    sums[key] += float(value.item()) * batch_size
                total_samples += batch_size

            scheduler.step()
            should_validate = (
                (epoch + 1) % args.val_every == 0 or epoch == epochs - 1
            )
            val_macro = float("nan")
            if should_validate:
                val_scores = evaluate_generators(
                    model,
                    val_by_generator,
                    range(experience_id + 1),
                    eval_transform,
                    device,
                    args.batch_size,
                    args.num_workers,
                )
                val_macro = float(np.mean(list(val_scores.values())))
                if val_macro > best_val:
                    best_val = val_macro
                    best_state = tang_trainable_state_dict(model)

            denominator = max(total_samples, 1)
            averaged = {key: value / denominator for key, value in sums.items()}
            message = (
                f"[tang] exp={experience_id} epoch={epoch + 1}/{epochs} "
                f"loss={averaged['loss']:.4f} cls={averaged['cls']:.4f} "
                f"cos={averaged['cos']:.4f} tri={averaged['tri']:.4f} "
                f"center={averaged['center']:.4f} kd={averaged['kd']:.4f} "
                f"rkd={averaged['rkd']:.4f}"
            )
            if should_validate:
                message += f" val_macro={val_macro:.4f}"
            log(message)
            gradient_lines.append(
                f"experience={experience_id} epoch={epoch + 1} "
                f"max_grad_norm={epoch_max_grad:.6f}"
            )

        if best_state is None:
            raise RuntimeError("Tang validation did not produce a checkpoint state")
        _restore_trainable_state(model, best_state)
        model.eval()
        test_scores = evaluate_generators(
            model,
            test_by_generator,
            range(GENERATOR_COUNT),
            eval_transform,
            device,
            args.batch_size,
            args.num_workers,
        )
        for generator_id, value in test_scores.items():
            matrix[experience_id, generator_id] = value
        torch.save(
            tang_trainable_state_dict(model),
            checkpoint_dir / f"model_tang_time{experience_id:02d}.pth",
        )
        log(
            f"[tang] row {experience_id}: "
            + " ".join(
                f"{matrix[experience_id, j]:.4f}" for j in range(GENERATOR_COUNT)
            )
        )

        memory = select_rehearsal_memory(
            train_by_generator,
            range(experience_id + 1),
            args.memory_size,
            args.seed,
        )
        if old_model is not None:
            del old_model
            old_model = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if experience_id + 1 < GENERATOR_COUNT:
            old_model = copy.deepcopy(model)
            old_model.eval()
            for parameter in old_model.parameters():
                parameter.requires_grad_(False)

    if not np.isfinite(matrix).all():
        raise RuntimeError("Tang sequential training did not produce a complete 9x9 matrix")

    metrics = matrix_metrics(matrix)
    write_matrix_csv(output_dir / "matrix.csv", matrix)
    (output_dir / "training_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    (output_dir / "gradient_norms.txt").write_text(
        "\n".join(gradient_lines) + "\n", encoding="utf-8"
    )
    result = {
        "method": "tang_sequential",
        "metrics": metrics,
        "matrix": matrix.tolist(),
        "config": {
            "backbone": "ViT-B/16 ImageNet-2012 Google Flax npz (frozen)",
            "backbone_path": str(Path(args.backbone_npz)),
            "backbone_metadata": backbone_metadata,
            "trainable_modules": ["adapter", "shuffle", "head"],
            "adapters_frozen_after_experience_0": True,
            "seed": args.seed,
            "init_epochs": args.init_epochs,
            "update_epochs": args.update_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "max_grad_norm": max_grad_norm_seen,
            "memory_size": args.memory_size,
            "optimizer": "Adam",
            "scheduler": "StepLR(step_size=10, gamma=0.5)",
            "losses": {
                "cross_entropy": 1.0,
                "shuffle_cosine": COSINE_LOSS_WEIGHT,
                "relaxed_triplet": TRIPLET_LOSS_WEIGHT,
                "center": CENTER_LOSS_WEIGHT,
                "kd": KD_LOSS_WEIGHT,
                "rkd": RKD_LOSS_WEIGHT,
                "start_center_epoch": args.start_center,
            },
            "train_transform": "Tang resize/crop to 224 + ToTensor + Normalize(0.5,0.5)",
            "eval_transform": "Tang deterministic center resize/crop to 224 + Normalize(0.5,0.5)",
        },
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
