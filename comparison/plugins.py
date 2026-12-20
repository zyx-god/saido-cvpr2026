from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import fsolve

from avalanche.models.utils import avalanche_forward
from avalanche.training.plugins.strategy_plugin import StrategyPlugin


def _split_real_fake(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    labels = labels.long()
    return (labels == 0).nonzero(as_tuple=False).view(-1), (
        labels == 1
    ).nonzero(as_tuple=False).view(-1)


def _scene_batch(batch, device):
    if not isinstance(batch, (list, tuple)) or len(batch) < 5:
        raise ValueError(
            "Comparison loaders must emit (images, labels, task_id, scene_id, prompts)"
        )
    images, labels, task_id, scene_id, prompts = batch[:5]
    images = images.to(device)
    labels = labels.to(device)
    task_id = (
        task_id.to(device) if isinstance(task_id, torch.Tensor) else task_id
    )
    scene_id = scene_id.to(device)
    prompts = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in prompts.items()
    }
    return images, labels, task_id, scene_id, prompts


class SceneEWCPlugin(StrategyPlugin):
    """Online EWC adapted to the scene-aware batch and forward signature."""

    def __init__(
        self,
        ewc_lambda: float = 0.4,
        decay_factor: float = 0.1,
    ) -> None:
        super().__init__()
        self.ewc_lambda = float(ewc_lambda)
        self.decay_factor = float(decay_factor)
        self.saved_params: dict[str, torch.Tensor] = {}
        self.importances: dict[str, torch.Tensor] = {}

    def before_backward(self, strategy, **kwargs):
        if strategy.clock.train_exp_counter == 0 or not self.importances:
            return
        penalty = torch.zeros((), device=strategy.device, dtype=torch.float32)
        for name, param in strategy.model.named_parameters():
            if not param.requires_grad:
                continue
            importance = self.importances.get(name)
            saved = self.saved_params.get(name)
            if importance is None or saved is None:
                continue
            importance = importance.to(device=param.device, dtype=torch.float32)
            saved = saved.to(device=param.device, dtype=torch.float32)
            penalty = penalty + (
                importance * (param.float() - saved).pow(2)
            ).sum()
        strategy.loss = strategy.loss + self.ewc_lambda * penalty

    def _compute_importances(self, strategy) -> dict[str, torch.Tensor]:
        from avalanche.benchmarks.utils.data_loader import (
            SceneGroupedTaskBalancedDataLoader,
        )

        model = strategy.model
        model.eval()
        loader = SceneGroupedTaskBalancedDataLoader(
            strategy.experience.dataset,
            batch_size=strategy.train_mb_size,
            shuffle=False,
            num_workers=0,
        )
        accumulated: dict[str, torch.Tensor] = {}
        batch_count = 0
        for batch in loader:
            images, labels, task_id, scene_id, prompts = _scene_batch(
                batch, strategy.device
            )
            strategy.optimizer.zero_grad(set_to_none=True)
            outputs = avalanche_forward(
                model,
                images,
                task_id,
                scene_id=scene_id,
                batch_prompts=prompts,
            )
            loss = strategy.criterion(outputs, labels.long())
            loss.backward()
            batch_count += 1
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    grad_sq = param.grad.detach().float().pow(2)
                    if name in accumulated:
                        accumulated[name] = accumulated[name] + grad_sq
                    else:
                        accumulated[name] = grad_sq
        strategy.optimizer.zero_grad(set_to_none=True)
        if batch_count == 0:
            return {}
        return {
            name: (value / float(batch_count)).detach().cpu()
            for name, value in accumulated.items()
        }

    def after_training_exp(self, strategy, **kwargs):
        current = self._compute_importances(strategy)
        all_names = set(self.importances) | set(current)
        updated: dict[str, torch.Tensor] = {}
        for name in all_names:
            old = self.importances.get(name)
            cur = current.get(name)
            if old is None:
                merged = cur
            elif cur is None:
                merged = self.decay_factor * old
            else:
                merged = self.decay_factor * old + cur
            if merged is not None:
                updated[name] = merged
        self.importances = updated

        for name, param in strategy.model.named_parameters():
            if name in current:
                self.saved_params[name] = param.detach().cpu().clone()


class SceneRegOPlugin(StrategyPlugin):
    """Repository-style RegO gradient constraints for the scene-aware model."""

    def __init__(
        self,
        ef_thresh: float = 0.1,
        importance_thresh: float = 0.75,
        use_ebbinghaus: bool = True,
    ) -> None:
        super().__init__()
        self.ef_thresh = float(ef_thresh)
        self.importance_thresh = float(importance_thresh)
        self.use_ebbinghaus = bool(use_ebbinghaus)
        self.real_importances: dict[int, dict[str, torch.Tensor]] = {}
        self.fake_importances: dict[int, dict[str, torch.Tensor]] = {}
        self.real_masks: dict[int, dict[str, torch.Tensor]] = {}
        self.fake_masks: dict[int, dict[str, torch.Tensor]] = {}
        self.old_gradient: dict[str, torch.Tensor] = {}

    def _ebbinghaus_weights(self, task_num: int) -> list[float]:
        if not self.use_ebbinghaus or task_num <= 1:
            return [1.0] * task_num

        def equation(x: np.ndarray, count: int) -> float:
            value = 0.0
            for index in range(1, count + 1):
                value += np.exp(-index / x[0])
            return value - 1.0

        solution = fsolve(equation, np.asarray([1.0]), args=(task_num,))[0]
        return list(
            reversed(
                [float(np.exp(-index / solution)) for index in range(1, task_num + 1)]
            )
        )

    @staticmethod
    def _quantize_masks(
        importances: dict[str, torch.Tensor],
        quantile: float,
        scale: int,
    ) -> dict[str, torch.Tensor]:
        masks: dict[str, torch.Tensor] = {}
        for name, tensor in importances.items():
            flat = tensor.flatten().float()
            if flat.numel() == 0:
                continue
            threshold = torch.quantile(flat, quantile)
            masks[name] = (tensor > threshold).to(torch.int8) * int(scale)
        return masks

    def _compute_importances(
        self, strategy
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        from avalanche.benchmarks.utils.data_loader import (
            SceneGroupedTaskBalancedDataLoader,
        )

        model = strategy.model
        model.eval()
        loader = SceneGroupedTaskBalancedDataLoader(
            strategy.experience.dataset,
            batch_size=strategy.train_mb_size,
            shuffle=False,
            num_workers=0,
        )
        real_sum: dict[str, torch.Tensor] = {}
        fake_sum: dict[str, torch.Tensor] = {}
        real_count = 0
        fake_count = 0

        for batch in loader:
            images, labels, task_id, scene_id, prompts = _scene_batch(
                batch, strategy.device
            )
            real_idx, fake_idx = _split_real_fake(labels)
            for indices, bucket, is_real in (
                (real_idx, real_sum, True),
                (fake_idx, fake_sum, False),
            ):
                if indices.numel() == 0:
                    continue
                x = images.index_select(0, indices)
                y = labels.index_select(0, indices)
                p = {
                    key: value.index_select(0, indices)
                    if isinstance(value, torch.Tensor)
                    else value
                    for key, value in prompts.items()
                }
                strategy.optimizer.zero_grad(set_to_none=True)
                outputs = avalanche_forward(
                    model,
                    x,
                    task_id,
                    scene_id=scene_id,
                    batch_prompts=p,
                )
                loss = strategy.criterion(outputs, y.long())
                loss.backward()
                if is_real:
                    real_count += int(indices.numel())
                else:
                    fake_count += int(indices.numel())
                for name, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        grad_sq = param.grad.detach().float().pow(2)
                        if name in bucket:
                            bucket[name] = bucket[name] + grad_sq
                        else:
                            bucket[name] = grad_sq

        strategy.optimizer.zero_grad(set_to_none=True)
        real_cpu = {
            name: (value / max(real_count, 1)).detach().cpu()
            for name, value in real_sum.items()
        }
        fake_cpu = {
            name: (value / max(fake_count, 1)).detach().cpu()
            for name, value in fake_sum.items()
        }
        return real_cpu, fake_cpu

    def after_training_exp(self, strategy, **kwargs):
        real_imp, fake_imp = self._compute_importances(strategy)
        exp_id = int(strategy.experience.current_experience)
        self.real_importances[exp_id] = real_imp
        self.fake_importances[exp_id] = fake_imp
        self.real_masks[exp_id] = self._quantize_masks(
            real_imp, self.importance_thresh, scale=1
        )
        self.fake_masks[exp_id] = self._quantize_masks(
            fake_imp, self.importance_thresh, scale=2
        )

    @staticmethod
    def _zone(value: torch.Tensor, target: int) -> torch.Tensor:
        return (value == target).to(torch.float32)

    def before_update(self, strategy, **kwargs):
        current_exp = int(strategy.experience.current_experience)
        labels = strategy.mb_y.long()
        real_num = int((labels == 0).sum().item())
        fake_num = int((labels == 1).sum().item())

        aggregate_masks: dict[str, torch.Tensor] = {}
        previous_real_masks: dict[str, torch.Tensor] = {}
        previous_fake_masks: dict[str, torch.Tensor] = {}

        if current_exp > 0:
            ebbinghaus = self._ebbinghaus_weights(current_exp)
            for exp_id in range(current_exp):
                weight = float(ebbinghaus[exp_id])
                real_masks = self.real_masks.get(exp_id, {})
                fake_masks = self.fake_masks.get(exp_id, {})
                for name in sorted(set(real_masks) | set(fake_masks)):
                    reference = real_masks.get(name, fake_masks.get(name))
                    real_mask = real_masks.get(name, torch.zeros_like(reference))
                    fake_mask = fake_masks.get(name, torch.zeros_like(reference))
                    combined = real_mask | (fake_mask // 2).to(real_mask.dtype)
                    aggregate_masks[name] = aggregate_masks.get(
                        name, torch.zeros_like(real_mask, dtype=torch.float32)
                    ) + combined.float() * weight
                    previous_real_masks[name] = previous_real_masks.get(
                        name, torch.zeros_like(real_mask)
                    ) | real_mask
                    previous_fake_masks[name] = previous_fake_masks.get(
                        name, torch.zeros_like(fake_mask)
                    ) | fake_mask

        with torch.no_grad():
            for name, param in strategy.model.named_parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                current_grad = param.grad.clone()
                if current_exp > 0 and name in aggregate_masks:
                    gate = (aggregate_masks[name].to(param.device) > self.ef_thresh).to(
                        torch.int64
                    )
                    real_gate = previous_real_masks[name].to(param.device)
                    fake_gate = previous_fake_masks[name].to(param.device)
                    grad_filter = (real_gate + fake_gate).to(torch.int64) * gate
                    zero_zone = self._zone(grad_filter, 0)
                    one_zone = self._zone(grad_filter, 1)
                    two_zone = self._zone(grad_filter, 2)
                    three_zone = self._zone(grad_filter, 3)
                    old_grad = self.old_gradient.get(name)
                    if old_grad is None:
                        old_grad = torch.zeros_like(current_grad)
                    else:
                        old_grad = old_grad.to(param.device)
                    old_norm = old_grad.norm()
                    if old_norm > 0:
                        projection = (
                            torch.dot(current_grad.flatten(), old_grad.flatten())
                            * old_grad
                            / (old_norm ** 2)
                        )
                        orthogonal = current_grad - projection
                    else:
                        projection = torch.zeros_like(current_grad)
                        orthogonal = current_grad
                    if current_grad.ndim == 0:
                        projection = projection.view_as(current_grad)
                        orthogonal = orthogonal.view_as(current_grad)
                    real_ratio = real_num / max(int(labels.numel()), 1)
                    fake_ratio = fake_num / max(int(labels.numel()), 1)
                    new_grad = (
                        current_grad * zero_zone
                        + projection * one_zone
                        + orthogonal * two_zone
                        + (real_ratio * projection + fake_ratio * orthogonal)
                        * three_zone
                    )
                    param.grad.copy_(new_grad)
                self.old_gradient[name] = param.grad.detach().clone()


class SceneStabilityPlugin(StrategyPlugin):
    """Finite checks and shared gradient clipping for fair comparisons."""

    def __init__(self, max_grad_norm: float = 1.0) -> None:
        super().__init__()
        self.max_grad_norm = float(max_grad_norm)
        self.max_observed_norm = 0.0

    def before_training_exp(self, strategy, **kwargs):
        self.max_observed_norm = 0.0

    def before_update(self, strategy, **kwargs):
        grads: list[torch.Tensor] = []
        for name, param in strategy.model.named_parameters():
            if param.grad is None:
                continue
            if not torch.isfinite(param.grad).all():
                raise RuntimeError(f"Non-finite gradient before update: {name}")
            grads.append(param.grad)
        if not grads:
            return
        params = [param for _, param in strategy.model.named_parameters() if param.grad is not None]
        if self.max_grad_norm > 0:
            total_norm = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        else:
            total_norm = torch.sqrt(sum((grad.detach().float().pow(2).sum() for grad in grads), torch.zeros((), device=grads[0].device)))
        self.max_observed_norm = max(self.max_observed_norm, float(total_norm.item()))

    def after_update(self, strategy, **kwargs):
        for name, param in strategy.model.named_parameters():
            if not torch.isfinite(param).all():
                raise RuntimeError(f"Non-finite parameter after update: {name}")

    def after_training_exp(self, strategy, **kwargs):
        print(
            f"[stability] exp={int(strategy.experience.current_experience)} "
            f"max_preclip_grad_norm={self.max_observed_norm:.6f} "
            f"clip={self.max_grad_norm:.6f}",
            flush=True,
        )
