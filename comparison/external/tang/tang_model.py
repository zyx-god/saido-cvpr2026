from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TANG_TRAINABLE_MARKERS = ("adapter", "shuffle", "head")


def _trunc_normal_(tensor: torch.Tensor, std: float = 0.02) -> None:
    nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv.unbind(0)
        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        attention = self.attn_drop(attention)
        x = (attention @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            padding,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.conv1(x))


class XceptionBlock(nn.Module):
    def __init__(self, channels: int, reps: int = 2) -> None:
        super().__init__()
        layers = [
            SeparableConv2d(channels, channels, 3, stride=1, padding=1, bias=False)
            for _ in range(reps - 1)
        ]
        self.rep = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rep(x)


def _init_separable_convs(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            fan = child.kernel_size[0] * child.kernel_size[1] * child.out_channels
            child.weight.data.normal_(0.0, math.sqrt(2.0 / fan))


class Adapter(nn.Module):
    def __init__(
        self, dim: int = 64, embed_dim: int = 768, grid_side: int = 14
    ) -> None:
        super().__init__()
        self.dim = dim
        self.grid_side = grid_side
        self.adapter_down = nn.Linear(embed_dim, dim)
        self.adapter_conv = XceptionBlock(dim, reps=2)
        self.adapter_up = nn.Linear(dim, embed_dim)
        self.relu = nn.ReLU(inplace=True)
        _init_separable_convs(self.adapter_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, _ = x.shape
        x = self.relu(self.adapter_down(x))
        grid = self.grid_side
        patches = x[:, 1:].reshape(batch, grid, grid, self.dim).permute(0, 3, 1, 2)
        patches = self.adapter_conv(patches)
        patches = patches.permute(0, 2, 3, 1).reshape(batch, grid * grid, self.dim)
        cls = x[:, :1].reshape(batch, 1, 1, self.dim).permute(0, 3, 1, 2)
        cls = self.adapter_conv(cls).permute(0, 2, 3, 1).reshape(batch, 1, self.dim)
        return self.adapter_up(torch.cat([cls, patches], dim=1))



class Gate(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())

    def forward(self, source: torch.Tensor, variant: torch.Tensor) -> torch.Tensor:
        return source + self.gate(variant) * source


def _build_shuffle_index() -> np.ndarray:
    order = np.arange(196).reshape(14, 14)
    shuffle = np.zeros(order.shape, dtype=np.int64)
    for i in range(7):
        for j in range(7):
            row_begin = 0 + j * 2
            row_end = row_begin + 2
            col_begin = 0 + i * 2
            col_end = col_begin + 2
            values = np.array(
                (
                    order[i, j],
                    order[i, j + 7],
                    order[i + 7, j],
                    order[i + 7, j + 7],
                ),
                dtype=np.int64,
            ).reshape(2, 2)
            shuffle[row_begin:row_end, col_begin:col_end] = values
    return shuffle


class Shuffle(nn.Module):
    def __init__(
        self, dim: int = 64, embed_dim: int = 768, grid_side: int = 14
    ) -> None:
        super().__init__()
        if grid_side != 14:
            raise ValueError("Tang shuffle module is defined for a 14x14 token grid")
        self.dim = dim
        self.grid_side = grid_side
        self.shuffle_down = nn.Linear(embed_dim, dim)
        self.shuffle_conv = XceptionBlock(dim, reps=2)
        self.shuffle_up = nn.Linear(dim, embed_dim)
        self.shuffle_down_re = nn.Linear(embed_dim, dim)
        self.shuffle_conv_re = XceptionBlock(dim, reps=2)
        self.shuffle_up_re = nn.Linear(dim, embed_dim)
        self.shuffle_gate = Gate(embed_dim)
        self.relu = nn.ReLU(inplace=True)
        self.register_buffer(
            "shuffle_index",
            torch.from_numpy(_build_shuffle_index()),
            persistent=False,
        )
        _init_separable_convs(self.shuffle_conv)
        _init_separable_convs(self.shuffle_conv_re)

    def _branch(
        self,
        x: torch.Tensor,
        down: nn.Linear,
        conv: nn.Module,
        up: nn.Linear,
        rearrange: bool,
    ) -> torch.Tensor:
        batch, _, _ = x.shape
        x = self.relu(down(x))
        patches = (
            x[:, 1:]
            .reshape(batch, self.grid_side, self.grid_side, self.dim)
            .permute(0, 3, 1, 2)
        )
        if rearrange:
            patches = patches.reshape(batch, self.dim, -1)
            patches = patches[:, :, self.shuffle_index].reshape(
                batch, self.dim, self.grid_side, self.grid_side
            )
        patches = conv(patches)
        patches = patches.permute(0, 2, 3, 1).reshape(
            batch, self.grid_side * self.grid_side, self.dim
        )
        cls = x[:, :1].reshape(batch, 1, 1, self.dim).permute(0, 3, 1, 2)
        cls = conv(cls).permute(0, 2, 3, 1).reshape(batch, 1, self.dim)
        return up(torch.cat([cls, patches], dim=1))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_shuffle = self._branch(
            x,
            self.shuffle_down_re,
            self.shuffle_conv_re,
            self.shuffle_up_re,
            rearrange=True,
        )
        x_no = self._branch(
            x,
            self.shuffle_down,
            self.shuffle_conv,
            self.shuffle_up,
            rearrange=False,
        )
        return self.shuffle_gate(x_no, x_shuffle), x_no, x_shuffle


class TransformerBlockBase(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        drop: float,
        attn_drop: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )


class BlockWithAdapter(TransformerBlockBase):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        adapter_dim: int = 64,
        grid_side: int = 14,
    ) -> None:
        super().__init__(dim, num_heads, mlp_ratio, qkv_bias, drop, attn_drop)
        self.adapter_mlp = Adapter(adapter_dim, dim, grid_side)
        self.s = 0.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        adapted = self.adapter_mlp(self.norm2(x))
        return x + self.mlp(self.norm2(x)) + adapted * self.s


class BlockWithShuffle(TransformerBlockBase):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        shuffle_dim: int = 64,
        grid_side: int = 14,
    ) -> None:
        super().__init__(dim, num_heads, mlp_ratio, qkv_bias, drop, attn_drop)
        self.shuffle_mlp = Shuffle(shuffle_dim, dim, grid_side)
        self.s = 0.1

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.norm1(x))
        shuffled, x_no, x_shuffle = self.shuffle_mlp(self.norm2(x))
        x = x + self.mlp(self.norm2(x)) + shuffled * self.s
        return x, x_no, x_shuffle


class TangViT(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_classes: int = 2,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        adapter_dim: int = 64,
        shuffle_dim: int = 64,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("TangViT requires depth >= 2 for adapter and shuffle blocks")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.empty(1, self.patch_embed.num_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(drop_rate)
        grid_side = self.patch_embed.grid_size
        if grid_side != 14:
            raise ValueError("TangViT expects 224x224 input and a 14x14 token grid")
        blocks: list[nn.Module] = []
        for _ in range(depth - 2):
            blocks.append(
                BlockWithAdapter(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias,
                    drop_rate,
                    attn_drop_rate,
                    adapter_dim,
                    grid_side,
                )
            )
        for _ in range(2):
            blocks.append(
                BlockWithShuffle(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias,
                    drop_rate,
                    attn_drop_rate,
                    shuffle_dim,
                    grid_side,
                )
            )
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        _trunc_normal_(self.pos_embed, 0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                _trunc_normal_(module.weight, 0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> dict[str, Any]:
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.pos_drop(x)
        for block in self.blocks[:-2]:
            x = block(x)
        x1, x_no_1, x_shuffle_1 = self.blocks[-2](x)
        x2, x_no_2, x_shuffle_2 = self.blocks[-1](x1)
        features = self.norm(x2)
        return {
            "features": features,
            "shuffle_net": {
                "x_1": x1,
                "x_2": x2,
                "x_no_1": x_no_1,
                "x_no_2": x_no_2,
                "x_shuffle_1": x_shuffle_1,
                "x_shuffle_2": x_shuffle_2,
            },
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        output = self.forward_features(x)
        logits = self.head(output["features"][:, 0])
        return logits, output


def vit_adapter_patch16_224(num_classes: int = 2) -> TangViT:
    return TangViT(
        img_size=224,
        patch_size=16,
        num_classes=num_classes,
        embed_dim=768,
        depth=12,
        num_heads=12,
    )


def is_tang_trainable_name(name: str) -> bool:
    return any(marker in name for marker in TANG_TRAINABLE_MARKERS)


def configure_tang_trainable(
    model: TangViT, *, freeze_adapters: bool = False
) -> int:
    trainable = 0
    for name, parameter in model.named_parameters():
        enabled = is_tang_trainable_name(name)
        if freeze_adapters and "adapter" in name:
            enabled = False
        parameter.requires_grad_(enabled)
        trainable += int(enabled)
    return trainable


def tang_trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if is_tang_trainable_name(name)
    }


def load_tang_checkpoint(model: nn.Module, checkpoint_path: str | Path) -> None:
    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported Tang checkpoint payload in {path}")

    expected = tang_trainable_state_dict(model)
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(
            f"Tang checkpoint {path.name} is missing trainable keys: {missing[:8]}"
        )
    model_state = model.state_dict()
    unknown = sorted(set(state) - set(model_state))
    if unknown:
        raise ValueError(
            f"Tang checkpoint {path.name} has unexpected keys: {unknown[:8]}"
        )
    model.load_state_dict(state, strict=False)


def _to_tensor(value: np.ndarray, *, transpose: bool) -> torch.Tensor:
    array = np.array(value, copy=True)
    if array.ndim == 4 and array.shape[0] == array.shape[1] == array.shape[2] == 1:
        array = array.flatten()
    if transpose:
        if array.ndim == 4:
            array = array.transpose(3, 2, 0, 1)
        elif array.ndim == 3:
            array = array.transpose(2, 0, 1)
        elif array.ndim == 2:
            array = array.transpose(1, 0)
    return torch.from_numpy(array)


def _copy_parameter(parameter: nn.Parameter, value: torch.Tensor, key: str) -> None:
    if tuple(parameter.shape) != tuple(value.shape):
        raise ValueError(
            f"Shape mismatch for {key}: checkpoint {tuple(value.shape)} "
            f"vs model {tuple(parameter.shape)}"
        )
    parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


@torch.no_grad()
def load_google_vit_npz(model: TangViT, checkpoint_path: str | Path) -> dict[str, Any]:
    """Load Google Flax ViT-B/16 ImageNet weights into the frozen Tang backbone."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Tang ViT backbone not found: {path}")

    with np.load(path, allow_pickle=False) as weights:
        keys = set(weights.files)
        prefix = ""
        if "embedding/kernel" not in keys and "opt/target/embedding/kernel" in keys:
            prefix = "opt/target/"

        def require(name: str) -> np.ndarray:
            key = f"{prefix}{name}"
            if key not in keys:
                raise KeyError(f"Missing Tang ViT backbone key: {key}")
            return weights[key]

        _copy_parameter(
            model.patch_embed.proj.weight,
            _to_tensor(require("embedding/kernel"), transpose=True),
            f"{prefix}embedding/kernel",
        )
        _copy_parameter(
            model.patch_embed.proj.bias,
            _to_tensor(require("embedding/bias"), transpose=False),
            f"{prefix}embedding/bias",
        )
        _copy_parameter(
            model.cls_token.data,
            _to_tensor(require("cls"), transpose=False),
            f"{prefix}cls",
        )
        _copy_parameter(
            model.pos_embed.data,
            _to_tensor(require("Transformer/posembed_input/pos_embedding"), transpose=False),
            f"{prefix}Transformer/posembed_input/pos_embedding",
        )
        _copy_parameter(
            model.norm.weight,
            _to_tensor(require("Transformer/encoder_norm/scale"), transpose=False),
            f"{prefix}Transformer/encoder_norm/scale",
        )
        _copy_parameter(
            model.norm.bias,
            _to_tensor(require("Transformer/encoder_norm/bias"), transpose=False),
            f"{prefix}Transformer/encoder_norm/bias",
        )

        for index, block in enumerate(model.blocks):
            block_prefix = f"Transformer/encoderblock_{index}/"
            norm1_scale = require(f"{block_prefix}LayerNorm_0/scale")
            norm1_bias = require(f"{block_prefix}LayerNorm_0/bias")
            norm2_scale = require(f"{block_prefix}LayerNorm_2/scale")
            norm2_bias = require(f"{block_prefix}LayerNorm_2/bias")

            mha_prefix = (
                f"{prefix}{block_prefix}MultiHeadDotProductAttention_1/"
            )
            qkv_weights = []
            qkv_biases = []
            for projection in ("query", "key", "value"):
                key = f"{mha_prefix}{projection}/kernel"
                if key not in keys:
                    raise KeyError(f"Missing Tang ViT backbone key: {key}")
                qkv_weights.append(
                    _to_tensor(weights[key], transpose=False).flatten(1).T
                )
                bias_key = f"{mha_prefix}{projection}/bias"
                if bias_key not in keys:
                    raise KeyError(f"Missing Tang ViT backbone key: {bias_key}")
                qkv_biases.append(
                    _to_tensor(weights[bias_key], transpose=False).reshape(-1)
                )

            _copy_parameter(
                block.norm1.weight,
                _to_tensor(norm1_scale, transpose=False),
                f"{prefix}{block_prefix}LayerNorm_0/scale",
            )
            _copy_parameter(
                block.norm1.bias,
                _to_tensor(norm1_bias, transpose=False),
                f"{prefix}{block_prefix}LayerNorm_0/bias",
            )
            _copy_parameter(
                block.attn.qkv.weight,
                torch.cat(qkv_weights, dim=0),
                f"{mha_prefix}{{query,key,value}}/kernel",
            )
            _copy_parameter(
                block.attn.qkv.bias,
                torch.cat(qkv_biases, dim=0),
                f"{mha_prefix}{{query,key,value}}/bias",
            )
            projection_key = f"{mha_prefix}out/kernel"
            if projection_key not in keys:
                raise KeyError(f"Missing Tang ViT backbone key: {projection_key}")
            _copy_parameter(
                block.attn.proj.weight,
                _to_tensor(weights[projection_key], transpose=True).flatten(1),
                projection_key,
            )
            out_bias_key = f"{mha_prefix}out/bias"
            if out_bias_key not in keys:
                raise KeyError(f"Missing Tang ViT backbone key: {out_bias_key}")
            _copy_parameter(
                block.attn.proj.bias,
                _to_tensor(weights[out_bias_key], transpose=False),
                out_bias_key,
            )

            dense0_key = f"{prefix}{block_prefix}MlpBlock_3/Dense_0/kernel"
            dense0_bias_key = f"{prefix}{block_prefix}MlpBlock_3/Dense_0/bias"
            dense1_key = f"{prefix}{block_prefix}MlpBlock_3/Dense_1/kernel"
            dense1_bias_key = f"{prefix}{block_prefix}MlpBlock_3/Dense_1/bias"
            for key in (dense0_key, dense0_bias_key, dense1_key, dense1_bias_key):
                if key not in keys:
                    raise KeyError(f"Missing Tang ViT backbone key: {key}")
            _copy_parameter(
                block.mlp.fc1.weight,
                _to_tensor(weights[dense0_key], transpose=True),
                dense0_key,
            )
            _copy_parameter(
                block.mlp.fc1.bias,
                _to_tensor(weights[dense0_bias_key], transpose=False),
                dense0_bias_key,
            )
            _copy_parameter(
                block.mlp.fc2.weight,
                _to_tensor(weights[dense1_key], transpose=True),
                dense1_key,
            )
            _copy_parameter(
                block.mlp.fc2.bias,
                _to_tensor(weights[dense1_bias_key], transpose=False),
                dense1_bias_key,
            )
            _copy_parameter(
                block.norm2.weight,
                _to_tensor(norm2_scale, transpose=False),
                f"{prefix}{block_prefix}LayerNorm_2/scale",
            )
            _copy_parameter(
                block.norm2.bias,
                _to_tensor(norm2_bias, transpose=False),
                f"{prefix}{block_prefix}LayerNorm_2/bias",
            )

    return {
        "path": str(path),
        "prefix": prefix,
        "blocks_loaded": len(model.blocks),
        "head_loaded": False,
    }


class RelaxTripletLoss(nn.Module):
    """Tang domain-aware relaxed triplet loss with robust batch handling."""

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        count = features.shape[0]
        if count < 2:
            return features.sum() * 0.0
        distances = torch.cdist(features, features, p=2)
        same = targets[:, None].eq(targets[None, :])
        different = ~same
        allowed_negative = different & (
            (targets[:, None] == 0) | (targets[None, :] == 0)
        )
        valid = (same.sum(dim=1) > 1) & allowed_negative.any(dim=1)
        if not bool(valid.any()):
            return features.sum() * 0.0
        positive = distances.masked_fill(~same, -torch.inf).max(dim=1).values
        negative = distances.masked_fill(~allowed_negative, torch.inf).min(dim=1).values
        positive = positive[valid]
        negative = negative[valid]
        return self.ranking_loss(negative, positive, torch.ones_like(negative))
