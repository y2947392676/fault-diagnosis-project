from __future__ import annotations

import argparse
import json
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import Config
from data_utils import (
    duplicate_report,
    extract_xy_id,
    fit_transform_standardizer,
    load_train_test_dataframe,
    maybe_drop_exact_duplicates,
    set_seed,
)


# =========================================================
# 1. Baseline variants
# =========================================================
BASELINE_VARIANTS = [
    "baseline_cnn",
    "baseline_cnn_lstm",
    "baseline_cnn_attention",
    "baseline_svm_stats",
]


# =========================================================
# 2. Dataset and augmentation
# =========================================================
class SignalDataset(Dataset):
    def __init__(self, X, y, cfg, train: bool = False):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.cfg = cfg
        self.train = train

    def __len__(self):
        return len(self.y)

    def _augment(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()

        noise_std = float(getattr(self.cfg, "aug_noise_std", 0.0))
        scale_std = float(getattr(self.cfg, "aug_scale_std", 0.0))
        shift_max = int(getattr(self.cfg, "aug_shift_max", 0))
        mask_prob = float(getattr(self.cfg, "aug_mask_prob", 0.0))
        mask_len = int(getattr(self.cfg, "aug_mask_len", 0))

        if noise_std > 0:
            x = x + np.random.normal(0.0, noise_std, size=x.shape).astype(np.float32)

        if scale_std > 0:
            scale = np.random.normal(1.0, scale_std)
            x = x * np.float32(scale)

        if shift_max > 0:
            shift = np.random.randint(-shift_max, shift_max + 1)
            x = np.roll(x, shift)

        if mask_prob > 0 and mask_len > 0 and np.random.rand() < mask_prob:
            if len(x) > mask_len:
                start = np.random.randint(0, len(x) - mask_len + 1)
                x[start:start + mask_len] = 0.0

        return x

    def __getitem__(self, idx):
        x = self.X[idx]

        if self.train:
            x = self._augment(x)

        # 模型输入保持为 [L, 1]，模型内部再转成 [B, 1, L]
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor(self.y[idx], dtype=torch.long)

        return x, y


def make_class_weights(y, power: float = 0.5):
    y = np.asarray(y, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    mean_count = counts.mean()

    weights = np.ones(int(classes.max()) + 1, dtype=np.float32)
    for cls, cnt in zip(classes, counts):
        weights[int(cls)] = (mean_count / cnt) ** power

    return weights


def make_loader(X, y, cfg, train: bool):
    dataset = SignalDataset(X, y, cfg, train=train)

    batch_size = int(getattr(cfg, "batch_size", 32))
    num_workers = int(getattr(cfg, "num_workers", 0))

    if train and bool(getattr(cfg, "use_weighted_sampler", False)):
        sampler_power = float(getattr(cfg, "sampler_power", 0.5))
        classes, counts = np.unique(y, return_counts=True)
        count_map = {cls: cnt for cls, cnt in zip(classes, counts)}
        sample_weights = np.array(
            [(len(y) / count_map[label]) ** sampler_power for label in y],
            dtype=np.float32,
        )

        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.float32),
            num_samples=len(sample_weights),
            replacement=True,
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return loader


# =========================================================
# 3. Baseline model definitions
# =========================================================
class AttentionPooling(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Tanh(),
            nn.Linear(input_dim, 1),
        )

    def forward(self, x):
        # x: [B, T, D]
        scores = self.attn(x).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return context, weights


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
        feat = self.features(x).squeeze(-1)  # [B, 64]
        embedding = self.embedding(feat)
        logits = self.classifier(embedding)
        return logits, embedding, None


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
        x = x.transpose(1, 2)  # [B, 1, L]
        feat = self.conv(x)    # [B, C, T]
        seq = feat.transpose(1, 2)  # [B, T, C]

        out, _ = self.lstm(seq)     # [B, T, H]
        pooled = out[:, -1, :]      # last hidden state

        embedding = self.embedding(pooled)
        logits = self.classifier(embedding)

        return logits, embedding, None


class BaselineCNNAttention(nn.Module):
    """
    CNN-Attention baseline:
    Single-scale Conv1D -> Attention Pooling -> FC classifier
    """

    def __init__(
        self,
        n_classes: int = 10,
        conv_channels: int = 64,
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

        self.attention = AttentionPooling(conv_channels)

        self.embedding = nn.Sequential(
            nn.Linear(conv_channels, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):
        # x: [B, L, 1]
        x = x.transpose(1, 2)      # [B, 1, L]
        feat = self.conv(x)        # [B, C, T]
        seq = feat.transpose(1, 2) # [B, T, C]

        pooled, weights = self.attention(seq)

        embedding = self.embedding(pooled)
        logits = self.classifier(embedding)

        return logits, embedding, weights


def create_baseline_model(variant: str, cfg, device):
    n_classes = int(getattr(cfg, "n_classes", 10))
    embedding_dim = int(getattr(cfg, "embedding_dim", 64))
    dropout = float(getattr(cfg, "dropout", 0.2))

    if variant == "baseline_cnn":
        model = BaselineCNN(
            n_classes=n_classes,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    elif variant == "baseline_cnn_lstm":
        model = BaselineCNNLSTM(
            n_classes=n_classes,
            conv_channels=64,
            lstm_hidden=32,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    elif variant == "baseline_cnn_attention":
        model = BaselineCNNAttention(
            n_classes=n_classes,
            conv_channels=64,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    else:
        raise ValueError(f"Unknown neural baseline: {variant}")

    return model.to(device)


# =========================================================
# 4. Training and evaluation
# =========================================================
def compute_scores(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return {
        "acc": float(acc),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def evaluate_model(model, loader, device):
    model.eval()

    all_preds = []
    all_true = []
    total_loss = 0.0
    n_samples = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits, _, _ = model(xb)
            loss = criterion(logits, yb)

            pred = logits.argmax(dim=1)

            all_preds.append(pred.cpu().numpy())
            all_true.append(yb.cpu().numpy())

            total_loss += loss.item() * len(yb)
            n_samples += len(yb)

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_preds)

    scores = compute_scores(y_true, y_pred)
    scores["loss"] = float(total_loss / max(n_samples, 1))

    return scores


def train_one_baseline_fold(
    variant: str,
    cfg,
    X_train,
    y_train,
    X_val,
    y_val,
    fold_dir: Path,
    device,
):
    fold_dir.mkdir(parents=True, exist_ok=True)

    model = create_baseline_model(variant, cfg, device)

    train_loader = make_loader(X_train, y_train, cfg, train=True)
    val_loader = make_loader(X_val, y_val, cfg, train=False)

    lr = float(getattr(cfg, "lr", getattr(cfg, "learning_rate", 8e-4)))
    weight_decay = float(getattr(cfg, "weight_decay", 1e-4))
    max_epochs = int(getattr(cfg, "epochs", getattr(cfg, "num_epochs", 24)))
    patience = int(getattr(cfg, "patience", 8))

    class_weight_power = float(getattr(cfg, "class_weight_power", 0.5))
    class_weights = make_class_weights(y_train, power=class_weight_power)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    label_smoothing = float(getattr(cfg, "label_smoothing", 0.0))

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=label_smoothing,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_state = None
    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()

        running_loss = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits, _, _ = model(xb)

            loss = criterion(logits, yb)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            running_loss += loss.item() * len(yb)
            n_samples += len(yb)

        train_loss = running_loss / max(n_samples, 1)
        val_scores = evaluate_model(model, val_loader, device)

        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": val_scores["loss"],
            "val_acc": val_scores["acc"],
            "val_precision_macro": val_scores["precision_macro"],
            "val_recall_macro": val_scores["recall_macro"],
            "val_f1_macro": val_scores["f1_macro"],
        }
        history.append(record)

        if val_scores["f1_macro"] > best_f1:
            best_f1 = val_scores["f1_macro"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} "
            f"| val_acc={val_scores['acc']:.4f} "
            f"| val_f1={val_scores['f1_macro']:.4f}"
        )

        if no_improve >= patience:
            break

    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)

    if best_state is not None:
        model.load_state_dict(best_state)

    val_scores = evaluate_model(model, val_loader, device)
    val_scores["best_epoch"] = int(best_epoch)
    val_scores["best_val_f1"] = float(best_f1)

    torch.save(model.state_dict(), fold_dir / "best_model.pt")

    return val_scores


# =========================================================
# 5. Statistical feature SVM baseline
# =========================================================
def extract_stat_features(X):
    X = np.asarray(X, dtype=np.float32)

    mean = np.mean(X, axis=1)
    std = np.std(X, axis=1) + 1e-8
    rms = np.sqrt(np.mean(X ** 2, axis=1))
    centered = X - mean[:, None]

    skewness = np.mean((centered / std[:, None]) ** 3, axis=1)
    kurtosis = np.mean((centered / std[:, None]) ** 4, axis=1)

    peak_to_peak = np.max(X, axis=1) - np.min(X, axis=1)
    peak_abs = np.max(np.abs(X), axis=1)
    crest_factor = peak_abs / (rms + 1e-8)

    features = np.stack(
        [
            mean,
            std,
            rms,
            kurtosis,
            skewness,
            peak_to_peak,
            crest_factor,
        ],
        axis=1,
    )

    return features.astype(np.float32)


def run_svm_stats_fold(
    cfg,
    X_train,
    y_train,
    X_val,
    y_val,
    fold_dir: Path,
):
    fold_dir.mkdir(parents=True, exist_ok=True)

    feat_train = extract_stat_features(X_train)
    feat_val = extract_stat_features(X_val)

    scaler = StandardScaler()
    feat_train = scaler.fit_transform(feat_train)
    feat_val = scaler.transform(feat_val)

    svm_c = float(getattr(cfg, "svm_c", 1.0))
    svm_gamma = getattr(cfg, "svm_gamma", "scale")

    svm = SVC(
        C=svm_c,
        gamma=svm_gamma,
        kernel="rbf",
    )

    svm.fit(feat_train, y_train)
    pred = svm.predict(feat_val)

    scores = compute_scores(y_val, pred)
    scores["best_epoch"] = 0
    scores["best_val_f1"] = scores["f1_macro"]

    pd.DataFrame([scores]).to_csv(fold_dir / "svm_stats_metrics.csv", index=False)

    return scores


# =========================================================
# 6. Run baseline CV
# =========================================================
def mean_std(values):
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return float(values.mean()), 0.0
    return float(values.mean()), float(values.std(ddof=1))


def run_one_baseline_variant(
    base_cfg,
    variant: str,
    X_raw,
    y,
    splits_list,
    out_root: Path,
    device,
):
    cfg = copy.deepcopy(base_cfg)
    cfg.project_name = f"{getattr(cfg, 'project_name', 'bearing')}_{variant}"

    variant_dir = out_root / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    records = []

    print("\n" + "=" * 80)
    print(f"Running baseline variant: {variant}")
    print("=" * 80)

    n_splits = int(getattr(cfg, "n_splits", 5))

    for split_idx, (train_idx, val_idx) in enumerate(splits_list):
        repeat_id = split_idx // n_splits + 1
        fold_id = split_idx % n_splits + 1

        print("-" * 80)
        print(f"Variant: {variant} | Repeat {repeat_id} | Fold {fold_id}")

        X_train_raw = X_raw[train_idx]
        y_train = y[train_idx]
        X_val_raw = X_raw[val_idx]
        y_val = y[val_idx]

        X_train, X_val, scaler = fit_transform_standardizer(X_train_raw, X_val_raw)

        fold_dir = variant_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        if variant == "baseline_svm_stats":
            scores = run_svm_stats_fold(
                cfg,
                X_train,
                y_train,
                X_val,
                y_val,
                fold_dir,
            )
        else:
            scores = train_one_baseline_fold(
                variant,
                cfg,
                X_train,
                y_train,
                X_val,
                y_val,
                fold_dir,
                device,
            )

        record = {
            "variant": variant,
            "repeat": repeat_id,
            "fold": fold_id,
            **scores,
        }

        records.append(record)

        pd.DataFrame(records).to_csv(variant_dir / "metrics.csv", index=False)

        print(
            f"Variant={variant} | Repeat={repeat_id} Fold={fold_id} "
            f"| acc={scores['acc']:.4f} | f1={scores['f1_macro']:.4f}"
        )

    metrics_df = pd.DataFrame(records)
    metrics_df.to_csv(variant_dir / "metrics.csv", index=False)

    summary = {"variant": variant}

    for col in [
        "acc",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "best_val_f1",
        "best_epoch",
    ]:
        if col in metrics_df.columns:
            m, s = mean_std(metrics_df[col].values)
            summary[f"{col}_mean"] = m
            summary[f"{col}_std"] = s

    with open(variant_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return metrics_df, summary


# =========================================================
# 7. Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variants",
        type=str,
        default="baseline_cnn,baseline_cnn_lstm,baseline_cnn_attention,baseline_svm_stats",
        help="Comma-separated baseline variants.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Override repeated_cv_repeats. For quick test, use --repeats 1.",
    )

    parser.add_argument(
        "--splits",
        type=int,
        default=None,
        help="Override n_splits.",
    )

    args = parser.parse_args()

    base_cfg = Config()

    if args.repeats is not None:
        base_cfg.repeated_cv_repeats = args.repeats
    if args.splits is not None:
        base_cfg.n_splits = args.splits

    set_seed(base_cfg.seed)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in BASELINE_VARIANTS:
            raise ValueError(f"Unknown baseline variant: {v}. Allowed: {BASELINE_VARIANTS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_root = base_cfg.output_path() / "baseline_results"
    out_root.mkdir(parents=True, exist_ok=True)

    # 读取 Tianchi 数据
    train_df, _ = load_train_test_dataframe(base_cfg)
    X_raw, y, ids = extract_xy_id(train_df, base_cfg, has_label=True)

    raw_report = duplicate_report(X_raw, y)
    print("Raw duplicate report:", raw_report)

    # 使用和主实验相同的去重策略
    X_raw, y, ids, keep_mask = maybe_drop_exact_duplicates(X_raw, y, ids)
    dedup_report = duplicate_report(X_raw, y)
    print("Deduplicated duplicate report:", dedup_report)

    with open(out_root / "duplicate_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "raw": raw_report,
                "deduplicated": dedup_report,
                "n_kept": int(len(X_raw)),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    n_splits = int(getattr(base_cfg, "n_splits", 5))
    n_repeats = int(getattr(base_cfg, "repeated_cv_repeats", 5))

    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=base_cfg.seed,
    )

    splits_list = list(rskf.split(X_raw, y))

    print(f"Total splits: {len(splits_list)} ({n_repeats} repeats x {n_splits} folds)")

    all_metrics = []
    all_summary = []

    for variant in variants:
        metrics_df, summary = run_one_baseline_variant(
            base_cfg=base_cfg,
            variant=variant,
            X_raw=X_raw,
            y=y,
            splits_list=splits_list,
            out_root=out_root,
            device=device,
        )

        all_metrics.append(metrics_df)
        all_summary.append(summary)

    all_metrics_df = pd.concat(all_metrics, ignore_index=True)
    all_metrics_df.to_csv(out_root / "baseline_all_metrics.csv", index=False)

    summary_df = pd.DataFrame(all_summary)
    summary_df = summary_df.sort_values("f1_macro_mean", ascending=False)
    summary_df.to_csv(out_root / "baseline_summary.csv", index=False)

    with open(out_root / "baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    print("\nBaseline summary:")
    show_cols = [
        "variant",
        "acc_mean",
        "acc_std",
        "f1_macro_mean",
        "f1_macro_std",
        "best_val_f1_mean",
        "best_val_f1_std",
    ]

    existing_show_cols = [c for c in show_cols if c in summary_df.columns]
    print(summary_df[existing_show_cols].to_string(index=False))

    print(f"\nSaved to: {out_root}")


if __name__ == "__main__":
    main()