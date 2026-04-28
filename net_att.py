"""SAEHAT model with channel-wise tokenization and attention."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import MorphologyTokenizer


class SpatialAggregator(nn.Module):
    def __init__(self, num_channels: int, embed_dim: int):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, tokens: torch.Tensor, electrode_coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        channel_mean = tokens.mean(dim=2)
        channel_max = tokens.max(dim=2).values
        scores = self.score_net(torch.cat([channel_mean, channel_max], dim=-1))
        weights = self.softmax(scores)
        center = torch.sum(weights * electrode_coords.unsqueeze(0), dim=1)
        features = torch.sum(weights * channel_mean, dim=1)
        return features, center, weights.squeeze(-1)


class RbfSpatialEncoding(nn.Module):
    def __init__(self, num_channels: int, embed_dim: int, num_kernels: int = 128, gamma: float = 0.3):
        super().__init__()
        self.num_channels = num_channels
        self.embed_dim = embed_dim
        self.gamma = gamma
        self.register_buffer("rbf_kernels", torch.randn(num_kernels, 3))
        self.projection = nn.Linear(num_kernels, embed_dim)

    def forward(self, electrode_coords: torch.Tensor) -> torch.Tensor:
        assert electrode_coords.shape == (self.num_channels, 3)
        distances = torch.sum((electrode_coords.unsqueeze(1) - self.rbf_kernels.unsqueeze(0)) ** 2, dim=-1)
        features = torch.exp(-self.gamma * distances)
        return self.projection(features)


class LinearAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.to_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.to_out = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.reshape(batch_size, num_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3) for t in (q, k, v)]
        q = (F.elu(q) + 1) ** 2.0
        k = (F.elu(k) + 1) ** 2.0
        context = torch.matmul(k.transpose(-2, -1), v)
        out = torch.matmul(q, context)
        out = out.permute(0, 2, 1, 3).reshape(batch_size, num_tokens, -1)
        return self.dropout(self.to_out(out))


class FeedForwardBlock(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.1, kernel_size: int = 3):
        super().__init__()
        hidden_dim = dim * mult
        self.linear1 = nn.Linear(dim, hidden_dim * 2)
        self.glu = nn.GLU(dim=-1)
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding="same", groups=hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.glu(x)
        x = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.activation(x)
        x = self.dropout(x)
        return self.linear2(x)


class EncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_kernel_size: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = LinearAttention(embed_dim, num_heads, dropout)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForwardBlock(dim=embed_dim, kernel_size=ffn_kernel_size, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class SAEHATNet(nn.Module):
    def __init__(
        self,
        num_channels: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
        time_freq_img_size: int = 1024,
        ffn_kernel_size: int = 5,
        use_conv_stem: bool = True,
    ):
        super().__init__()
        self.num_channels = num_channels

        if use_conv_stem:
            self.tokenizer = MorphologyTokenizer(in_ch=1, embed_dim=32)
            token_input_dim = 32 * 64
        else:
            self.tokenizer = None
            token_input_dim = time_freq_img_size

        self.token_projection = nn.Linear(token_input_dim, embed_dim)
        self.token_norm = nn.LayerNorm(embed_dim)
        self.spatial_encoding = RbfSpatialEncoding(num_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.encoder = nn.Sequential(*[EncoderBlock(embed_dim, num_heads, ffn_kernel_size) for _ in range(num_layers)])
        self.aggregator = SpatialAggregator(num_channels, embed_dim)
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Dropout(0.2), nn.Linear(embed_dim, num_classes))

    def forward(self, x: torch.Tensor, electrode_coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]

        if self.tokenizer is not None:
            tokens = self.tokenizer(x).view(batch_size, self.num_channels, -1)
            tokens = self.token_projection(tokens)
        else:
            tokens = self.token_projection(x)

        tokens = self.token_norm(tokens)
        tokens = tokens + self.spatial_encoding(electrode_coords).unsqueeze(0).expand(batch_size, -1, -1)

        if self.training:
            drop_prob = 0.15
            mask = (torch.rand(batch_size, self.num_channels, 1, device=x.device) > drop_prob).float()
            tokens = tokens * mask / (1.0 - drop_prob)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        encoded = self.encoder(torch.cat((cls_tokens, tokens), dim=1))
        channel_tokens = encoded[:, 1:, :].unsqueeze(2)
        features, center, weights = self.aggregator(channel_tokens, electrode_coords)
        logits = self.head(features)
        return logits, center, weights


STAT_former = SAEHATNet
