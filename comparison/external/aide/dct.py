from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _dct_matrix(size: int) -> list[list[float]]:
    return [
        [
            (np.sqrt(1.0 / size) if i == 0 else np.sqrt(2.0 / size))
            * np.cos((j + 0.5) * np.pi * i / size)
            for j in range(size)
        ]
        for i in range(size)
    ]


def _generate_filter(start: float, end: float, size: int) -> list[list[float]]:
    return [
        [0.0 if i + j > end or i + j < start else 1.0 for j in range(size)]
        for i in range(size)
    ]


class _Filter(nn.Module):
    def __init__(
        self,
        size: int,
        band_start: float,
        band_end: float,
        *,
        norm: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "base",
            torch.tensor(_generate_filter(band_start, band_end, size)),
            persistent=False,
        )
        self.norm = norm
        if norm:
            self.register_buffer(
                "ft_num",
                torch.tensor(_generate_filter(band_start, band_end, size)).sum(),
                persistent=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm:
            return x * self.base / self.ft_num
        return x * self.base


class DCTBaseRecModule(nn.Module):
    """AIDE DCT reconstruction module copied from the official implementation."""

    def __init__(
        self,
        window_size: int = 32,
        stride: int = 16,
        output: int = 256,
        grade_n: int = 6,
    ) -> None:
        super().__init__()
        if output % window_size != 0:
            raise ValueError("output must be divisible by window_size")
        self.window_size = window_size
        self.grade_n = grade_n
        selected_patches = (output // window_size) ** 2
        self.length_selected = selected_patches
        dct = torch.tensor(_dct_matrix(window_size)).float()
        self.register_buffer("dct_patch", dct, persistent=False)
        self.register_buffer("dct_patch_t", dct.transpose(0, 1), persistent=False)
        self.unfold = nn.Unfold(
            kernel_size=(window_size, window_size), stride=stride
        )
        self.fold = nn.Fold(
            output_size=(window_size, window_size),
            kernel_size=(window_size, window_size),
            stride=window_size,
        )
        self.level_filters = nn.ModuleList([_Filter(window_size, 0, window_size * 2)])
        self.grade_filters = nn.ModuleList(
            [
                _Filter(
                    window_size,
                    window_size * 2.0 / grade_n * index,
                    window_size * 2.0 / grade_n * (index + 1),
                    norm=True,
                )
                for index in range(grade_n)
            ]
        )

    def _select_patch(
        self, level_features: torch.Tensor, index: torch.Tensor
    ) -> torch.Tensor:
        selected = torch.index_select(level_features, 0, index)
        selected = selected.reshape(1, -1).transpose(0, 1)
        return self.fold(selected)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        channels, height, width = x.shape
        window = self.window_size
        unfolded = self.unfold(x.unsqueeze(0)).squeeze(0)
        _, patches = unfolded.shape
        unfolded = unfolded.transpose(0, 1).reshape(
            patches, channels, window, window
        )
        transformed = self.dct_patch @ unfolded @ self.dct_patch_t
        reconstructed = self.dct_patch_t @ self.level_filters[0](transformed) @ self.dct_patch

        grade = torch.zeros(patches, device=x.device)
        weight = 1
        for scale in range(self.grade_n):
            score = torch.log(torch.abs(transformed) + 1)
            score = self.grade_filters[scale](score)
            score = torch.sum(score, dim=[1, 2, 3])
            grade = grade + weight * score
            weight *= 2

        _, indices = torch.sort(grade)
        selected_count = self.length_selected
        max_indices = torch.flip(indices, dims=[0])[:selected_count]
        min_indices = indices[:selected_count]
        max_first = max_indices[0]
        max_second = max_indices[1] if selected_count > 1 else max_indices[0]
        min_first = min_indices[0]
        min_second = min_indices[1] if selected_count > 1 else min_indices[0]

        return (
            self._select_patch(reconstructed, min_first),
            self._select_patch(reconstructed, max_first),
            self._select_patch(reconstructed, min_second),
            self._select_patch(reconstructed, max_second),
        )
