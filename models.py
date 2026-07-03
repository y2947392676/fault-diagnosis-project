from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class MultiScaleConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        kernel_sizes: Sequence[int] = (3, 5, 7),
        branch_channels: int = 16,
        pool_size: int = 4,
        fusion_out_channels: int = 32,
        fusion_kernel_size: int = 3,
        fusion_pool_size: int = 2,
    ):
        super().__init__()

        self.branches = nn.ModuleList()
        for k in kernel_sizes:
            padding = k // 2
            branch = nn.Sequential(
                nn.Conv1d(in_channels, branch_channels, kernel_size=k, padding=padding),
                nn.BatchNorm1d(branch_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=pool_size),
            )
            self.branches.append(branch)

        fusion_in_channels = branch_channels * len(kernel_sizes)
        fusion_padding = fusion_kernel_size // 2

        self.fusion = nn.Sequential(
            nn.Conv1d(
                fusion_in_channels,
                fusion_out_channels,
                kernel_size=fusion_kernel_size,
                padding=fusion_padding,
            ),
            nn.BatchNorm1d(fusion_out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=fusion_pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = [branch(x) for branch in self.branches]
        x = torch.cat(branch_outputs, dim=1)
        x = self.fusion(x)
        return x


class AttentionPooling(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Tanh(),
            nn.Linear(input_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        # x: [B, T, D]
        scores = self.attn(x).squeeze(-1)          # [B, T]
        weights = torch.softmax(scores, dim=1)     # [B, T]
        context = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return context, weights


class BearingFaultNet(nn.Module):
    """
    ablation_mode:
        full          : Multi-scale Conv + LSTM + Attention
        no_lstm       : Multi-scale Conv + Attention, without LSTM
        no_attention  : Multi-scale Conv + LSTM + mean pooling, without Attention
    """

    def __init__(
        self,
        n_classes: int = 10,
        kernel_sizes: Sequence[int] = (3, 5, 7),
        branch_channels: int = 16,
        pool_size: int = 4,
        fusion_out_channels: int = 32,
        fusion_kernel_size: int = 3,
        fusion_pool_size: int = 2,
        lstm_hidden_size: int = 32,
        lstm_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.2,
        embedding_dim: int = 64,
        ablation_mode: str = "full",
    ):
        super().__init__()

        self.ablation_mode = ablation_mode

        self.feature_extractor = MultiScaleConvBlock(
            in_channels=1,
            kernel_sizes=kernel_sizes,
            branch_channels=branch_channels,
            pool_size=pool_size,
            fusion_out_channels=fusion_out_channels,
            fusion_kernel_size=fusion_kernel_size,
            fusion_pool_size=fusion_pool_size,
        )

        self.use_lstm = ablation_mode != "no_lstm"
        self.use_attention = ablation_mode != "no_attention"

        if self.use_lstm:
            self.lstm = nn.LSTM(
                input_size=fusion_out_channels,
                hidden_size=lstm_hidden_size,
                num_layers=lstm_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=dropout if lstm_layers > 1 else 0.0,
            )
            temporal_dim = lstm_hidden_size * (2 if bidirectional else 1)
        else:
            self.lstm = None
            temporal_dim = fusion_out_channels

        if self.use_attention:
            self.attention = AttentionPooling(temporal_dim)
        else:
            self.attention = None

        self.embedding = nn.Sequential(
            nn.Linear(temporal_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x: torch.Tensor):
        # Input from dataset: [B, L, 1]
        x = x.transpose(1, 2)  # [B, 1, L]

        feat = self.feature_extractor(x)  # [B, C, T]
        feat = feat.transpose(1, 2)       # [B, T, C]

        if self.use_lstm:
            seq_out, _ = self.lstm(feat)  # [B, T, H]
        else:
            seq_out = feat                # [B, T, C]

        if self.use_attention:
            pooled, attn_weights = self.attention(seq_out)
        else:
            pooled = torch.mean(seq_out, dim=1)
            attn_weights = None

        embedding = self.embedding(pooled)
        logits = self.classifier(embedding)

        return logits, embedding, attn_weights