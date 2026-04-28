"""Morphology-aware EEG tokenizer."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d


class DeformConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_h = self.kernel_w = kernel_size
        padding = kernel_size // 2

        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * self.kernel_h * self.kernel_w,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.mask_conv = nn.Conv2d(
            in_channels,
            self.kernel_h * self.kernel_w,
            kernel_size=kernel_size,
            padding=padding,
        )
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, self.kernel_h, self.kernel_w))
        self.bias = nn.Parameter(torch.zeros(out_channels))

        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        nn.init.zeros_(self.offset_conv.bias)
        nn.init.zeros_(self.mask_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        mask = torch.sigmoid(self.mask_conv(x))
        return deform_conv2d(x, offset, self.weight, self.bias, mask=mask, padding=self.kernel_h // 2)


class MorphologyTokenizer(nn.Module):
    def __init__(self, in_ch: int = 1, branch_out: int = 16, embed_dim: int = 32):
        super().__init__()

        fused_channels = branch_out * 2

        self.branch_small = nn.Sequential(
            nn.Conv2d(in_ch, branch_out, kernel_size=(3, 3), padding="same", bias=False),
            nn.BatchNorm2d(branch_out),
            nn.GELU(),
        )
        self.branch_large = nn.Sequential(
            nn.Conv2d(in_ch, branch_out, kernel_size=(15, 9), padding="same", bias=False),
            nn.BatchNorm2d(branch_out),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            DeformConv2d(fused_channels, fused_channels, kernel_size=3),
            nn.BatchNorm2d(fused_channels),
            nn.GELU(),
        )

        self.max_pool = nn.AdaptiveMaxPool2d((30, 64))
        self.avg_pool = nn.AdaptiveAvgPool2d((30, 64))
        self.freq_proj = nn.Sequential(
            nn.Conv2d(fused_channels * 2, embed_dim, kernel_size=(30, 1), bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: [B, C, 30, T]. Output: [B, C, 32, 64]."""
        batch_size, num_channels, freq_bins, time_steps = x.shape

        x = x.view(batch_size * num_channels, 1, freq_bins, time_steps)
        small = self.branch_small(x)
        large = self.branch_large(x)
        feat = torch.cat([small, large], dim=1)
        feat = self.fusion(feat)

        feat = torch.cat([self.max_pool(feat), self.avg_pool(feat)], dim=1)
        feat = self.freq_proj(feat)
        return feat.squeeze(2).view(batch_size, num_channels, -1, 64)


EEG_MorphoTokenizer = MorphologyTokenizer
