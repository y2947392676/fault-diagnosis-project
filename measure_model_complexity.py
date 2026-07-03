from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import Config


# =========================================================
# 1. Basic baseline models
# =========================================================
class BaselineCNN(nn.Module):
    """
    1D-CNN baseline:
    Conv1D -> BN -> ReLU -> MaxPool
    Conv1D -> BN -> ReLU -> Global Average Pooling
    FC classifier
    """

    def __init__(self, n_classes: int = 10, embedding_dim: int = 64, dropout: float = 0.2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool1d(1),
        )

        self.embedding = nn.Sequential(
            nn.Linear(64, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):
        # x: [B, L, 1]
        x = x.transpose(1, 2)  # [B, 1, L]
        feat = self.features(x).squeeze(-1)
        embedding = self.embedding(feat)
        logits = self.classifier(embedding)
        return logits


class BaselineCNNLSTM(nn.Module):
    """
    CNN-LSTM baseline:
    Single-scale Conv1D -> LSTM -> FC classifier
    """

    def __init__(
        self,
        n_classes: int = 10,
        conv_channels: int = 64,
        lstm_hidden: int = 32,
        embedding_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4),

            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )

        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.embedding = nn.Sequential(
            nn.Linear(lstm_hidden, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):
        # x: [B, L, 1]
        x = x.transpose(1, 2)       # [B, 1, L]
        feat = self.conv(x)         # [B, C, T]
        seq = feat.transpose(1, 2)  # [B, T, C]

        out, _ = self.lstm(seq)
        pooled = out[:, -1, :]

        embedding = self.embedding(pooled)
        logits = self.classifier(embedding)
        return logits


# =========================================================
# 2. Proposed model loader
# =========================================================
def create_proposed_model(cfg, ablation_mode: str, device):
    """
    Create proposed model from your existing project.

    ablation_mode='no_lstm' -> Proposed model
    ablation_mode='full'    -> Proposed model + LSTM
    """
    cfg = copy.deepcopy(cfg)
    cfg.ablation_mode = ablation_mode

    if hasattr(cfg, "n_classes"):
        cfg.n_classes = int(getattr(cfg, "n_classes", 10))
    else:
        cfg.n_classes = 10

    # Try trainer.create_model first
    try:
        from trainer import create_model

        try:
            model = create_model(cfg, device)
        except TypeError:
            model = create_model(cfg)
            model = model.to(device)

        return model

    except Exception as e1:
        # Try models.create_model as fallback
        try:
            from models import create_model

            try:
                model = create_model(cfg, device)
            except TypeError:
                model = create_model(cfg)
                model = model.to(device)

            return model

        except Exception as e2:
            raise RuntimeError(
                "Cannot create the proposed model. Please check whether "
                "trainer.py or models.py contains create_model(cfg). "
                f"\ntrainer.create_model error: {e1}"
                f"\nmodels.create_model error: {e2}"
            )


# =========================================================
# 3. Complexity measurement
# =========================================================
def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(num_params: int) -> float:
    # float32 parameters, 4 bytes each
    return num_params * 4 / (1024 ** 2)


def forward_once(model, x):
    out = model(x)

    # Some project models return tuple: logits, embedding, attention
    if isinstance(out, tuple):
        return out[0]

    return out


def measure_inference_time(
    model: nn.Module,
    input_length: int,
    batch_size: int,
    device,
    warmup: int = 20,
    runs: int = 100,
):
    model.eval()

    x = torch.randn(batch_size, input_length, 1, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = forward_once(model, x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        for _ in range(runs):
            _ = forward_once(model, x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end = time.perf_counter()

    total_time = end - start
    time_per_batch_ms = total_time / runs * 1000
    time_per_sample_ms = time_per_batch_ms / batch_size

    return time_per_batch_ms, time_per_sample_ms


def build_all_models(cfg, device):
    n_classes = int(getattr(cfg, "n_classes", 10))
    embedding_dim = int(getattr(cfg, "embedding_dim", 64))
    dropout = float(getattr(cfg, "dropout", 0.2))

    models = []

    # Proposed model
    proposed = create_proposed_model(cfg, ablation_mode="no_lstm", device=device)
    models.append(("Proposed model", proposed))

    # Proposed + LSTM
    proposed_lstm = create_proposed_model(cfg, ablation_mode="full", device=device)
    models.append(("Proposed model + LSTM", proposed_lstm))

    # 1D-CNN
    cnn = BaselineCNN(
        n_classes=n_classes,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    models.append(("1D-CNN", cnn))

    # CNN-LSTM
    cnn_lstm = BaselineCNNLSTM(
        n_classes=n_classes,
        conv_channels=64,
        lstm_hidden=32,
        embedding_dim=embedding_dim,
        dropout=dropout,
    ).to(device)
    models.append(("CNN-LSTM", cnn_lstm))

    return models


# =========================================================
# 4. Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_length",
        type=int,
        default=6000,
        help="Input sequence length. Tianchi uses 6000.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size used for inference-time measurement.",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Number of timed inference runs.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Number of warmup runs before timing.",
    )

    args = parser.parse_args()

    cfg = Config()

    # Ensure class number
    if hasattr(cfg, "n_classes"):
        cfg.n_classes = int(getattr(cfg, "n_classes", 10))
    else:
        cfg.n_classes = 10

    for attr in ["input_length", "seq_len", "sequence_length", "sample_length", "window_size"]:
        if hasattr(cfg, attr):
            setattr(cfg, attr, args.input_length)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_dir = Path("outputs") / "model_complexity"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    models = build_all_models(cfg, device)

    for model_name, model in models:
        num_params = count_trainable_parameters(model)
        size_mb = model_size_mb(num_params)

        batch_ms, sample_ms = measure_inference_time(
            model=model,
            input_length=args.input_length,
            batch_size=args.batch_size,
            device=device,
            warmup=args.warmup,
            runs=args.runs,
        )

        rows.append({
            "model": model_name,
            "trainable_params": int(num_params),
            "params_k": num_params / 1e3,
            "model_size_mb_float32": size_mb,
            "batch_size": args.batch_size,
            "input_length": args.input_length,
            "inference_time_ms_per_batch": batch_ms,
            "inference_time_ms_per_sample": sample_ms,
        })

        print(
            f"{model_name:24s} | "
            f"Params={num_params / 1e3:.2f}K | "
            f"Size={size_mb:.3f} MB | "
            f"Time={sample_ms:.4f} ms/sample"
        )

    df = pd.DataFrame(rows)
    out_csv = out_dir / "model_complexity_summary.csv"
    df.to_csv(out_csv, index=False)

    print(f"\nSaved to: {out_csv}")


if __name__ == "__main__":
    main()