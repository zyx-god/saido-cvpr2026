from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .srm_filters import ALL_NORMALIZED_HPF_LIST


AIDE_FROZEN_PREFIXES = ("openclip_convnext_xxl.", "convnext_proj.", "hpf.")


class HPF(nn.Module):
    """High-pass SRM filter expert used by AIDE."""

    def __init__(self) -> None:
        super().__init__()
        filters = []
        for item in ALL_NORMALIZED_HPF_LIST:
            if item.shape == (3, 3):
                item = np.pad(item, ((1, 1), (1, 1)), mode="constant")
            filters.append(item)
        weight = torch.tensor(np.stack(filters), dtype=torch.float32).view(
            30, 1, 5, 5
        )
        weight = weight.repeat(1, 3, 1, 1)
        self.hpf = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        self.hpf.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hpf(x)


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=1, stride=stride, bias=False
    )


class AidResNetBottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = _conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class AidResNetFeatures(nn.Module):
    """AIDE ResNet-50 branch: 30-channel input and 2048-d pooled features."""

    def __init__(
        self,
        layers: tuple[int, int, int, int] = (3, 4, 6, 3),
        zero_init_residual: bool = True,
    ) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(30, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
        if zero_init_residual:
            for module in self.modules():
                if isinstance(module, AidResNetBottleneck):
                    nn.init.constant_(module.bn3.weight, 0)

    def _make_layer(
        self, planes: int, blocks: int, stride: int = 1
    ) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * AidResNetBottleneck.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * AidResNetBottleneck.expansion, stride),
                nn.BatchNorm2d(planes * AidResNetBottleneck.expansion),
            )
        layers = [AidResNetBottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * AidResNetBottleneck.expansion
        for _ in range(1, blocks):
            layers.append(AidResNetBottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return x.flatten(1)


class AideMlp(nn.Module):
    def __init__(
        self, in_features: int, hidden_features: int, out_features: int
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ChannelLayerNorm(nn.LayerNorm):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class _ConvNeXtMlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _ConvNeXtBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        layer_scale_init: float = 1e-6,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.conv_dw = nn.Conv2d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=True,
        )
        self.norm = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = _ConvNeXtMlp(dim, dim * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)
        x = self.mlp(self.norm(x))
        x = x.permute(0, 3, 1, 2)
        x = x * self.gamma.view(1, -1, 1, 1)
        return residual + x


class _ConvNeXtStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int,
        stride: int,
        norm_eps: float,
    ) -> None:
        super().__init__()
        if stride != 1 or in_channels != out_channels:
            self.downsample: nn.Module = nn.Sequential(
                ChannelLayerNorm(in_channels, eps=norm_eps),
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=2,
                    stride=2,
                    bias=True,
                ),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(
            *[
                _ConvNeXtBlock(out_channels, norm_eps=norm_eps)
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


class _ConvNeXtHead(nn.Module):
    def __init__(self, dim: int, norm_eps: float) -> None:
        super().__init__()
        self.norm = ChannelLayerNorm(dim, eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class ConvNeXtXXLargeTrunk(nn.Module):
    """Frozen OpenCLIP convnext_xxlarge trunk returning a 3072x8x8 feature map."""

    def __init__(self, norm_eps: float = 1e-6) -> None:
        super().__init__()
        dims = (384, 768, 1536, 3072)
        depths = (3, 4, 30, 3)
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4, bias=True),
            ChannelLayerNorm(dims[0], eps=norm_eps),
        )
        stages: list[nn.Module] = []
        in_channels = dims[0]
        for stage_index, (out_channels, depth) in enumerate(zip(dims, depths)):
            stride = 1 if stage_index == 0 else 2
            stages.append(
                _ConvNeXtStage(
                    in_channels,
                    out_channels,
                    depth,
                    stride,
                    norm_eps,
                )
            )
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.head = _ConvNeXtHead(dims[-1], norm_eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


class AIDEModel(nn.Module):
    def __init__(
        self,
        *,
        num_classes: int = 2,
        convnext_dim: int = 3072,
        convnext_proj_dim: int = 256,
        resnet_dim: int = 2048,
        convnext_trunk: nn.Module | None = None,
        model_min: nn.Module | None = None,
        model_max: nn.Module | None = None,
        resnet_layers: tuple[int, int, int, int] = (3, 4, 6, 3),
    ) -> None:
        super().__init__()
        self.convnext_dim = convnext_dim
        self.convnext_proj_dim = convnext_proj_dim
        self.hpf = HPF()
        self.model_min = (
            model_min
            if model_min is not None
            else AidResNetFeatures(resnet_layers)
        )
        self.model_max = (
            model_max
            if model_max is not None
            else AidResNetFeatures(resnet_layers)
        )
        self.openclip_convnext_xxl = (
            convnext_trunk
            if convnext_trunk is not None
            else ConvNeXtXXLargeTrunk()
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.convnext_proj = nn.Linear(convnext_dim, convnext_proj_dim)
        self.fc = AideMlp(resnet_dim + convnext_proj_dim, 1024, num_classes)
        self.register_buffer(
            "clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1), persistent=False
        )
        self.register_buffer(
            "clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1), persistent=False
        )
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False
        )
        for parameter in self.openclip_convnext_xxl.parameters():
            parameter.requires_grad_(False)
        self.openclip_convnext_xxl.eval()
        for parameter in self.convnext_proj.parameters():
            parameter.requires_grad_(False)
        self.hpf.hpf.weight.requires_grad_(False)

    @torch.no_grad()
    def project_convnext(self, tokens: torch.Tensor) -> torch.Tensor:
        clip_mean = self.clip_mean.to(device=tokens.device, dtype=tokens.dtype)
        clip_std = self.clip_std.to(device=tokens.device, dtype=tokens.dtype)
        image_mean = self.image_mean.to(device=tokens.device, dtype=tokens.dtype)
        image_std = self.image_std.to(device=tokens.device, dtype=tokens.dtype)
        normalized = tokens * (image_std / clip_std) + (image_mean - clip_mean) / clip_std
        features = self.openclip_convnext_xxl(normalized)
        expected = (tokens.shape[0], self.convnext_dim, 8, 8)
        if tuple(features.shape) != expected:
            raise RuntimeError(
                f"Unexpected AIDE ConvNeXt feature shape {tuple(features.shape)}; "
                f"expected {expected}"
            )
        pooled = self.avgpool(features).flatten(1)
        return self.convnext_proj(pooled)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        cached_projected: torch.Tensor | None = None,
        use_cached: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs.ndim != 5 or inputs.shape[1] != 5:
            raise ValueError("AIDE expects inputs shaped [B, 5, 3, H, W]")
        batch = inputs.shape[0]
        tokens = inputs[:, 4]
        if cached_projected is None:
            x_convnext = self.project_convnext(tokens)
        else:
            if cached_projected.ndim != 2 or cached_projected.shape != (
                batch,
                self.convnext_proj_dim,
            ):
                raise ValueError(
                    "cached_projected must have shape "
                    f"[{batch}, {self.convnext_proj_dim}]"
                )
            if use_cached is None:
                use_cached = torch.ones(batch, dtype=torch.bool)
            use_cached = use_cached.to(device=inputs.device, dtype=torch.bool)
            if use_cached.shape != (batch,):
                raise ValueError("use_cached must have one value per batch item")
            x_convnext = cached_projected.to(device=inputs.device)
            recompute = ~use_cached
            if bool(recompute.any()):
                x_convnext = x_convnext.clone()
                recomputed = self.project_convnext(tokens[recompute])
                if recomputed.dtype != x_convnext.dtype:
                    recomputed = recomputed.to(dtype=x_convnext.dtype)
                x_convnext[recompute] = recomputed

        x_min = self.model_min(self.hpf(inputs[:, 0]))
        x_max = self.model_max(self.hpf(inputs[:, 1]))
        x_min_1 = self.model_min(self.hpf(inputs[:, 2]))
        x_max_1 = self.model_max(self.hpf(inputs[:, 3]))
        x_resnet = (x_min + x_max + x_min_1 + x_max_1) / 4.0
        if x_convnext.dtype != x_resnet.dtype:
            x_convnext = x_convnext.to(dtype=x_resnet.dtype)
        return self.fc(torch.cat([x_convnext, x_resnet], dim=1))


def aide_model(num_classes: int = 2) -> AIDEModel:
    return AIDEModel(num_classes=num_classes)


def configure_aide_trainable(model: AIDEModel) -> int:
    trainable = 0
    for name, parameter in model.named_parameters():
        enabled = not name.startswith(AIDE_FROZEN_PREFIXES)
        parameter.requires_grad_(enabled)
        trainable += int(enabled)
    return trainable


def aide_checkpoint_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("openclip_convnext_xxl.")
    }


def _load_torch_payload(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _load_state_file(path: str | Path) -> dict[str, torch.Tensor]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Weight file not found: {source}")
    if source.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("safetensors is required for .safetensors weights") from exc
        return load_file(str(source), device="cpu")
    payload = _load_torch_payload(source)
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported weight payload in {source}")
    if isinstance(payload.get("state_dict"), dict):
        payload = payload["state_dict"]
    elif isinstance(payload.get("model"), dict):
        payload = payload["model"]
    return payload


def _flatten_tensor_dict(
    value: dict[str, Any], prefix: str = ""
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for key, item in value.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, torch.Tensor):
            result[full_key] = item
        elif isinstance(item, dict):
            result.update(_flatten_tensor_dict(item, full_key))
    return result


def _strip_module_prefix(key: str) -> str:
    while key.startswith("module."):
        key = key[len("module.") :]
    return key


def load_resnet50_backbone(model: AIDEModel, checkpoint_path: str | Path) -> dict[str, Any]:
    raw = _flatten_tensor_dict(_load_state_file(checkpoint_path))
    state = {_strip_module_prefix(key): value for key, value in raw.items()}
    branch_state = model.model_min.state_dict()
    missing = [
        key
        for key in branch_state
        if key != "conv1.weight"
        and not key.endswith(".num_batches_tracked")
        and key not in state
    ]
    mismatched = [
        key
        for key, target in branch_state.items()
        if key != "conv1.weight"
        and key in state
        and tuple(state[key].shape) != tuple(target.shape)
    ]
    if missing or mismatched:
        raise ValueError(
            f"Standard ResNet-50 backbone mismatch in {checkpoint_path}: "
            f"missing={missing[:6]}, mismatched={mismatched[:6]}"
        )
    matched = {
        key: value
        for key, value in state.items()
        if key in branch_state and tuple(value.shape) == tuple(branch_state[key].shape)
    }
    model.model_min.load_state_dict(matched, strict=False)
    model.model_max.load_state_dict(matched, strict=False)
    return {
        "path": str(Path(checkpoint_path)),
        "loaded_keys": len(matched),
        "skipped_conv1_input_channels": 30,
    }


def load_convnext_xxlarge_backbone(
    model: AIDEModel, checkpoint_path: str | Path
) -> dict[str, Any]:
    raw = _flatten_tensor_dict(_load_state_file(checkpoint_path))
    trunk = model.openclip_convnext_xxl
    expected = trunk.state_dict()
    mapped: dict[str, torch.Tensor] = {}
    ignored = 0
    for raw_key, value in raw.items():
        key = _strip_module_prefix(raw_key)
        if "visual.trunk." in key:
            key = key.split("visual.trunk.", 1)[1]
        elif key.startswith("visual."):
            ignored += 1
            continue
        elif key.startswith("trunk."):
            key = key[len("trunk.") :]
        if key not in expected:
            ignored += 1
            continue
        if tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(
                f"ConvNeXt-XXLarge shape mismatch for {key}: "
                f"checkpoint {tuple(value.shape)} vs model {tuple(expected[key].shape)}"
            )
        mapped[key] = value
    missing = sorted(set(expected) - set(mapped))
    if missing:
        raise ValueError(
            f"ConvNeXt-XXLarge checkpoint {checkpoint_path} is missing trunk keys: "
            f"{missing[:8]}"
        )
    trunk.load_state_dict(mapped, strict=True)
    return {
        "path": str(Path(checkpoint_path)),
        "loaded_keys": len(mapped),
        "ignored_keys": ignored,
    }


def load_aide_checkpoint(model: nn.Module, checkpoint_path: str | Path) -> None:
    source = Path(checkpoint_path)
    payload = _load_state_file(source)
    state = {_strip_module_prefix(key): value for key, value in payload.items()}
    model_state = model.state_dict()
    expected = {
        name
        for name in model_state
        if not name.startswith("openclip_convnext_xxl.")
    }
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(
            f"AIDE checkpoint {source.name} is missing keys: {missing[:8]}"
        )
    unknown = sorted(set(state) - set(model_state))
    if unknown:
        raise ValueError(
            f"AIDE checkpoint {source.name} has unexpected keys: {unknown[:8]}"
        )
    model.load_state_dict(state, strict=False)
