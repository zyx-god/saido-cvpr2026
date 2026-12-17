from __future__ import annotations

import math
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return (value, value)


def trunc_normal_(
    tensor: torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> torch.Tensor:
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        sr_ratio: int = 1,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(
                2, 0, 3, 1, 4
            )
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(
                2, 0, 3, 1, 4
            )
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.float().softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return self.proj_drop(x)


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        sr_ratio: int = 1,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 7,
        stride: int = 4,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=(patch_size[0] // 2, patch_size[1] // 2),
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class TransitionGatedFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate_from_mask = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.gate_from_image = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.kaiming_uniform_(self.gate_from_mask.weight, a=1)
        nn.init.kaiming_uniform_(self.gate_from_image.weight, a=1)
        nn.init.constant_(self.gate_from_mask.bias, 0.0)
        nn.init.constant_(self.gate_from_image.bias, 0.0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        a = self.sigmoid(self.gate_from_mask(g))
        b = self.sigmoid(self.gate_from_image(x))
        return x * a + g * b


def copy_conv_weights(source: OverlapPatchEmbed, target: OverlapPatchEmbed) -> None:
    if (
        source.proj.weight.shape == target.proj.weight.shape
        and source.proj.bias.shape == target.proj.bias.shape
    ):
        target.proj.weight.data.copy_(source.proj.weight.data)
        target.proj.bias.data.copy_(source.proj.bias.data)
    else:
        raise ValueError("Convolution weight shapes do not match")


class MixVisionTransformer(nn.Module):
    def __init__(
        self,
        pretrain_path: str | None = None,
        img_size: int = 512,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dims: list[int] | tuple[int, ...] = (64, 128, 320, 512),
        num_heads: list[int] | tuple[int, ...] = (1, 2, 5, 8),
        mlp_ratios: list[int] | tuple[int, ...] = (4, 4, 4, 4),
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer: type[nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        depths: list[int] | tuple[int, ...] = (3, 4, 18, 3),
        sr_ratios: list[int] | tuple[int, ...] = (8, 4, 2, 1),
    ) -> None:
        super().__init__()
        self.depths = depths
        self.patch_embed1 = OverlapPatchEmbed(
            img_size=img_size,
            patch_size=7,
            stride=4,
            in_chans=in_chans,
            embed_dim=embed_dims[0],
        )
        self.patch_embed2 = OverlapPatchEmbed(
            img_size=img_size // 4,
            patch_size=3,
            stride=2,
            in_chans=embed_dims[0],
            embed_dim=embed_dims[1],
        )
        self.patch_embed3 = OverlapPatchEmbed(
            img_size=img_size // 8,
            patch_size=3,
            stride=2,
            in_chans=embed_dims[1],
            embed_dim=embed_dims[2],
        )
        self.patch_embed4 = OverlapPatchEmbed(
            img_size=img_size // 16,
            patch_size=3,
            stride=2,
            in_chans=embed_dims[2],
            embed_dim=embed_dims[3],
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        self.block1 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[0],
                    num_heads=num_heads[0],
                    mlp_ratio=mlp_ratios[0],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[0],
                )
                for i in range(depths[0])
            ]
        )
        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]
        self.block2 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[1],
                    num_heads=num_heads[1],
                    mlp_ratio=mlp_ratios[1],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[1],
                )
                for i in range(depths[1])
            ]
        )
        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]
        self.block3 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[2],
                    num_heads=num_heads[2],
                    mlp_ratio=mlp_ratios[2],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[2],
                )
                for i in range(depths[2])
            ]
        )
        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]
        self.block4 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[3],
                    num_heads=num_heads[3],
                    mlp_ratio=mlp_ratios[3],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[3],
                )
                for i in range(depths[3])
            ]
        )
        self.norm4 = norm_layer(embed_dims[3])
        if pretrain_path is not None:
            self.load_state_dict(torch.load(pretrain_path), strict=False)

        self.patch_embed5 = OverlapPatchEmbed(
            img_size=img_size,
            patch_size=7,
            stride=4,
            in_chans=1,
            embed_dim=embed_dims[0],
        )
        self.patch_embed6 = OverlapPatchEmbed(
            img_size=img_size // 4,
            patch_size=3,
            stride=2,
            in_chans=embed_dims[0],
            embed_dim=embed_dims[1],
        )
        copy_conv_weights(self.patch_embed2, self.patch_embed6)
        self.patch_embed7 = OverlapPatchEmbed(
            img_size=img_size // 8,
            patch_size=3,
            stride=2,
            in_chans=embed_dims[1],
            embed_dim=embed_dims[2],
        )
        copy_conv_weights(self.patch_embed3, self.patch_embed7)
        self.patch_embed8 = OverlapPatchEmbed(
            img_size=img_size // 16,
            patch_size=3,
            stride=2,
            in_chans=embed_dims[2],
            embed_dim=embed_dims[3],
        )
        copy_conv_weights(self.patch_embed4, self.patch_embed8)

    def forward_features(
        self, x: torch.Tensor, iter_embed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        B = x.shape[0]
        gray_x = x[:, 3:4, :, :]
        x = x[:, :3, :, :]
        outs: list[torch.Tensor] = []

        x, H, W = self.patch_embed1(x)
        gray_x, H, W = self.patch_embed5(gray_x)
        gray_x = gray_x + iter_embed
        x = torch.cat([x, gray_x], dim=1)
        for block in self.block1:
            x = block(x, H * 2, W)
        x = self.norm1(x).reshape(B, 2 * H, W, -1).permute(0, 3, 1, 2).contiguous()
        gray_x = x[:, :, 128:, :]
        x = x[:, :, :128, :]
        outs.extend([x, gray_x])

        x, H, W = self.patch_embed2(x)
        gray_x, H, W = self.patch_embed6(gray_x)
        x = torch.cat([x, gray_x], dim=1)
        for block in self.block2:
            x = block(x, 2 * H, W)
        x = self.norm2(x).reshape(B, 2 * H, W, -1).permute(0, 3, 1, 2).contiguous()
        gray_x = x[:, :, 64:, :]
        x = x[:, :, :64, :]
        outs.extend([x, gray_x])

        x, H, W = self.patch_embed3(x)
        gray_x, H, W = self.patch_embed7(gray_x)
        x = torch.cat([x, gray_x], dim=1)
        for block in self.block3:
            x = block(x, 2 * H, W)
        x = self.norm3(x).reshape(B, 2 * H, W, -1).permute(0, 3, 1, 2).contiguous()
        gray_x = x[:, :, 32:, :]
        x = x[:, :, :32, :]
        outs.extend([x, gray_x])

        x, H, W = self.patch_embed4(x)
        gray_x, H, W = self.patch_embed8(gray_x)
        x = torch.cat([x, gray_x], dim=1)
        for block in self.block4:
            x = block(x, 2 * H, W)
        x = self.norm4(x).reshape(B, 2 * H, W, -1).permute(0, 3, 1, 2).contiguous()
        gray_x = x[:, :, 16:, :]
        x = x[:, :, :16, :]
        outs.extend([x, gray_x])
        return x, gray_x, outs

    def forward(
        self, x: torch.Tensor, iter_embed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        return self.forward_features(x, iter_embed)


class DWConv(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class UpsampleConcatSegformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.upsample1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(320, 128, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        )
        self.upsample3 = nn.Sequential(
            nn.ConvTranspose2d(512, 320, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(320, 128, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        )
        self.upsample4 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.upsample5 = nn.Sequential(
            nn.ConvTranspose2d(320, 128, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        )
        self.upsample6 = nn.Sequential(
            nn.ConvTranspose2d(512, 320, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(320, 128, kernel_size=4, stride=2, padding=1),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        )
        self.cgf1 = TransitionGatedFusion(64)
        self.cgf2 = TransitionGatedFusion(128)
        self.cgf3 = TransitionGatedFusion(320)
        self.cgf4 = TransitionGatedFusion(512)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        x1, g1, x2, g2, x3, g3, x4, g4 = inputs
        fused1 = self.cgf1(x1, g1)
        fused2 = self.cgf2(x2, g2)
        fused3 = self.cgf3(x3, g3)
        fused4 = self.cgf4(x4, g4)
        up2 = self.upsample1(fused2)
        up3 = self.upsample2(fused3)
        up4 = self.upsample3(fused4)
        gup2 = self.upsample4(g2)
        gup3 = self.upsample5(g3)
        gup4 = self.upsample6(g4)
        return torch.cat([fused1, up2, up3, up4, g1, gup2, gup3, gup4], dim=1)


class RITA(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.segformer = MixVisionTransformer(pretrain_path=None)
        self.loss_fn = nn.CrossEntropyLoss()
        self.updown = UpsampleConcatSegformer()
        self.conv1 = nn.Conv2d(512, num_classes, 1)
        self.iter_embed = nn.Embedding(256, 64)
        self.num_classes = num_classes
        self.eos_token_id = self.num_classes - 2
        self.resize = nn.Upsample(size=(512, 512), mode="bilinear", align_corners=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        iter_values = x[:, 4:, 0, 0].squeeze(1).long()
        iter_embed = self.iter_embed(iter_values).unsqueeze(1)
        inputs = x[:, :4, :, :]
        _, _, outs = self.segformer(inputs, iter_embed)
        pred_mask = self.updown(outs)
        pred_mask = self.conv1(pred_mask)
        return self.resize(pred_mask)


def unwrap_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        checkpoint = checkpoint["state_dict"]
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        while key.startswith("module."):
            key = key[len("module.") :]
        if key in cleaned:
            raise ValueError(f"Duplicate checkpoint key after prefix removal: {key}")
        cleaned[key] = value
    if not cleaned:
        raise ValueError("No tensor parameters found in checkpoint")
    return cleaned


def load_state_dict_strict(model: nn.Module, state_dict: dict[str, Any]) -> None:
    cleaned = unwrap_state_dict(state_dict)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(cleaned))
    unexpected = sorted(set(cleaned) - set(expected))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing={missing[:5]}")
        if unexpected:
            details.append(f"unexpected={unexpected[:5]}")
        raise ValueError("RITA checkpoint mismatch: " + ", ".join(details))
    shape_errors = [
        f"{key}: checkpoint {tuple(cleaned[key].shape)} != model {tuple(expected[key].shape)}"
        for key in expected
        if tuple(cleaned[key].shape) != tuple(expected[key].shape)
    ]
    if shape_errors:
        raise ValueError("RITA checkpoint shape mismatch: " + "; ".join(shape_errors[:5]))
    model.load_state_dict(cleaned, strict=True)


def load_rita_model(checkpoint_path: str | Path, device: torch.device) -> RITA:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu")
    model = RITA(num_classes=4)
    load_state_dict_strict(model, checkpoint)
    return model.to(device).eval()


@torch.no_grad()
def rita_step0_stats(
    model: RITA,
    images: torch.Tensor,
    *,
    amp: bool = True,
) -> dict[str, torch.Tensor]:
    model.eval()
    batch, _, height, width = images.shape
    pad_id = model.num_classes - 1
    current_mask = torch.full(
        (batch, height, width), pad_id, dtype=torch.float32, device=images.device
    )
    iter_channel = torch.zeros_like(current_mask)
    packed = torch.cat(
        [images, current_mask.unsqueeze(1), iter_channel.unsqueeze(1)], dim=1
    )
    use_amp = amp and images.device.type == "cuda"
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=use_amp):
        logits = model(packed)
    logits = logits.float()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("RITA produced non-finite logits")
    if logits.ndim != 4 or logits.shape[1] != model.num_classes:
        raise ValueError(f"Unexpected RITA logits shape: {tuple(logits.shape)}")
    probabilities = torch.softmax(logits, dim=1)
    p_tamper = probabilities[:, 0]
    p_mean = p_tamper.mean(dim=(1, 2)).cpu()
    p_p95 = torch.quantile(p_tamper.flatten(1), 0.95, dim=1).cpu()
    tamper_ratio = (logits.argmax(dim=1) == 0).float().mean(dim=(1, 2)).cpu()
    if not (
        torch.isfinite(p_mean).all()
        and torch.isfinite(p_p95).all()
        and torch.isfinite(tamper_ratio).all()
    ):
        raise FloatingPointError("RITA produced non-finite summary scores")
    return {
        "p_tamper_mean": p_mean,
        "p_tamper_p95": p_p95,
        "tamper_ratio": tamper_ratio,
    }
