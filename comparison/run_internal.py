from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import torch
import yaml


INTERNAL_METHODS = ("clip_lora", "ewc", "rego", "saido")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_yaml_namespace(path: str | Path) -> SimpleNamespace:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    flattened: dict[str, object] = {}
    for section in config.values():
        flattened.update(section)
    return SimpleNamespace(**flattened)


def get_scene_ids(train_txt: str | Path) -> list[str]:
    scene_ids: set[str] = set()
    with Path(train_txt).open("r", encoding="utf-8-sig") as handle:
        header = handle.readline()
        del header
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                scene_ids.add(str(int(fields[2])))
    return sorted(scene_ids, key=int)


def matrix_metrics(matrix: np.ndarray) -> dict[str, float]:
    array = np.asarray(matrix, dtype=np.float64)
    n = array.shape[0]
    lower = [array[i, j] for i in range(n) for j in range(i + 1)]
    forgetting = [array[j, j] - array[n - 1, j] for j in range(n)]
    return {
        "average_accuracy": float(np.mean(lower)),
        "forgetting": float(np.mean(forgetting)),
    }


def write_matrix_csv(path: Path, matrix: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["checkpoint_row"] + [str(i) for i in range(matrix.shape[1])])
        for row_index, row in enumerate(matrix):
            writer.writerow([row_index] + [f"{float(value):.8f}" for value in row])


def _stream_accuracy(result: dict[str, object], task_id: int) -> float:
    exact = f"Top1_Acc_Stream/eval_phase/test_stream/Task{task_id:03d}"
    if exact in result:
        return float(result[exact])
    matches = [
        value
        for key, value in result.items()
        if "Top1_Acc_Stream" in key
        and "test_stream" in key
        and key.endswith(f"Task{task_id:03d}")
    ]
    if not matches:
        available = [key for key in result if "Top1_Acc_Stream" in key]
        raise KeyError(
            f"Could not find stream accuracy for task {task_id}; available={available}"
        )
    return float(matches[0])


def _filtered_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    markers = ("lora_", "visual_projection", "fc.", "refine.", "step_embed.")
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if any(marker in key for marker in markers)
    }


def _build_strategy(method: str, model, optimizer, criterion, evaluator, args):
    from avalanche.training.plugins.lr_scheduling import LRSchedulerPlugin
    from avalanche.training.plugins.load_best import LoadBestPlugin
    from avalanche.training.strategies.SceneBaseStrategy import SceneBaseStrategy
    from avalanche.training.strategies.strategy_wrappers import SAIDO

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(args.step_schedular_decay),
        gamma=float(args.schedular_step),
    )
    base_plugins = [LRSchedulerPlugin(scheduler), LoadBestPlugin("train_stream")]

    common_kwargs = {
        "model": model,
        "optimizer": optimizer,
        "criterion": criterion,
        "train_mb_size": int(args.batch_size),
        "train_epochs": int(args.nepoch),
        "eval_mb_size": int(args.batch_size),
        "evaluator": evaluator,
        "device": args.device,
    }

    if method == "clip_lora":
        return SceneBaseStrategy(
            **common_kwargs,
            plugins=list(base_plugins),
        )

    if method == "ewc":
        from comparison.plugins import SceneEWCPlugin

        plugins = list(base_plugins) + [SceneEWCPlugin(ewc_lambda=0.4, decay_factor=0.1)]
        return SceneBaseStrategy(**common_kwargs, plugins=plugins)

    if method == "rego":
        from comparison.plugins import SceneRegOPlugin

        plugins = list(base_plugins) + [
            SceneRegOPlugin(ef_thresh=0.1, importance_thresh=0.75)
        ]
        return SceneBaseStrategy(**common_kwargs, plugins=plugins)

    if method == "saido":
        return SAIDO(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            alpha=np.linspace(0, 2, num=int(args.timestamp)).tolist(),
            temperature=1,
            ef_thresh=0.1,
            importnat_thresh=0.75,
            train_mb_size=int(args.batch_size),
            train_epochs=int(args.nepoch),
            eval_mb_size=int(args.batch_size),
            evaluator=evaluator,
            device=args.device,
            plugins=list(base_plugins),
        )

    raise ValueError(f"Unknown internal method: {method}")


def _run_method(method: str, base_args: SimpleNamespace, output_dir: Path) -> dict[str, object]:
    from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
    from avalanche.logging import InteractiveLogger, TextLogger
    from avalanche.models.SAIDO_CLIP import SAIDO_MultiScene
    from avalanche.training.plugins import EvaluationPlugin
    from load_dataset import get_lora_scene_scenario

    method_dir = output_dir / method
    method_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = method_dir / "model"
    checkpoint_dir.mkdir(exist_ok=True)

    set_seed(int(base_args.seed))
    scenario = get_lora_scene_scenario(base_args)

    model = SAIDO_MultiScene(
        model_name=str(getattr(base_args, "clip_model", "./CLIP14")),
        last_k=0,
    )
    model.init_all_scenes(get_scene_ids(base_args.train_txt))
    model = model.to(base_args.device)

    trainable = [
        parameter
        for name, parameter in model.named_parameters()
        if "lora_" in name or parameter.requires_grad
    ]
    optimizer = torch.optim.SGD(
        trainable,
        lr=float(base_args.start_lr),
        weight_decay=float(base_args.weight_decay),
        momentum=float(base_args.momentum),
    )
    criterion = torch.nn.CrossEntropyLoss()

    log_path = method_dir / "training_log.txt"
    log_handle = log_path.open("w", encoding="utf-8")
    try:
        evaluator = EvaluationPlugin(
            accuracy_metrics(
                minibatch=False,
                epoch=True,
                experience=True,
                stream=True,
                trained_experience=False,
            ),
            loss_metrics(
                minibatch=False,
                epoch=True,
                experience=True,
                stream=True,
            ),
            loggers=[InteractiveLogger(), TextLogger(log_handle)],
        )
        strategy = _build_strategy(
            method, model, optimizer, criterion, evaluator, base_args
        )

        from comparison.plugins import SceneStabilityPlugin
        strategy.plugins.append(
            SceneStabilityPlugin(max_grad_norm=float(getattr(base_args, "grad_clip", 1.0)))
        )

        matrix = np.full((9, 9), np.nan, dtype=np.float64)
        train_stream = list(scenario.train_stream)
        test_stream = list(scenario.test_stream)
        if len(train_stream) < 9 or len(test_stream) < 9:
            raise RuntimeError("The comparison scenario must contain 9 experiences")
        val_streams = getattr(scenario, "val_stream", None)
        for row, experience in enumerate(train_stream[:9]):
            if val_streams is not None and len(val_streams) > row:
                current_val = val_streams[row]
            elif val_streams is not None:
                current_val = val_streams
            else:
                current_val = None
            print(f"[{method}] training experience {row}", flush=True)
            strategy.train(experience, val_streams=current_val)
            result = strategy.eval(test_stream[:9])
            for task_id in range(9):
                matrix[row, task_id] = _stream_accuracy(result, task_id)
            torch.save(
                _filtered_state_dict(strategy.model),
                checkpoint_dir / f"model_{method}_time{row:02d}.pth",
            )
            print(
                f"[{method}] row {row}: "
                + " ".join(f"{value:.4f}" for value in matrix[row]),
                flush=True,
            )
    finally:
        log_handle.close()

    if not np.isfinite(matrix).all():
        raise RuntimeError(f"{method} did not produce a complete 9x9 matrix")
    metrics = matrix_metrics(matrix)
    write_matrix_csv(method_dir / "matrix.csv", matrix)
    with (method_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "method": method,
                "metrics": metrics,
                "matrix": matrix.tolist(),
                "config": {
                    "seed": int(base_args.seed),
                    "epochs": int(base_args.nepoch),
                    "batch_size": int(base_args.batch_size),
                    "lr": float(base_args.start_lr),
                    "momentum": float(base_args.momentum),
                    "weight_decay": float(base_args.weight_decay),
                },
            },
            handle,
            indent=2,
        )
    print(
        f"[{method}] average_accuracy={metrics['average_accuracy']:.4f} "
        f"forgetting={metrics['forgetting']:.4f}",
        flush=True,
    )
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train scene-aware continual-learning baselines with one shared protocol."
    )
    parser.add_argument("--yaml", default="mytrain_v2.yaml")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=INTERNAL_METHODS,
        default=["clip_lora"],
    )
    parser.add_argument("--output-dir", default="comparison_runs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-model", default="./CLIP14")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    return parser.parse_args(argv)


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return name


def main(argv: Sequence[str] | None = None) -> int:
    cli = parse_args(argv)
    os.environ["SAIDO_ITER_STEPS"] = "0"

    base_args = load_yaml_namespace(cli.yaml)
    base_args.device = resolve_device(cli.device)
    base_args.clip_model = cli.clip_model
    base_args.grad_clip = float(cli.grad_clip)
    if cli.epochs is not None:
        base_args.nepoch = int(cli.epochs)
    if cli.lr is not None:
        base_args.start_lr = float(cli.lr)
    if cli.seed is not None:
        base_args.seed = int(cli.seed)

    output_dir = Path(cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, float]] = {}
    for method in cli.methods:
        summary[method] = _run_method(method, base_args, output_dir)

    with (output_dir / "comparison_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
