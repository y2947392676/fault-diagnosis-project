from __future__ import annotations

import hashlib
import io
import json
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, WeightedRandomSampler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def read_table(path_or_bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(path_or_bytes)
    except Exception:
        if hasattr(path_or_bytes, "seek"):
            path_or_bytes.seek(0)
        try:
            return pd.read_excel(path_or_bytes, engine="openpyxl")
        except Exception:
            return pd.read_excel(path_or_bytes)


def read_table_from_zip(zip_path: str | Path, inner_name: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(inner_name) as f:
            raw = f.read()
    return read_table(io.BytesIO(raw))


def read_table_from_dir(data_dir: str | Path, filename: str) -> pd.DataFrame:
    path = Path(data_dir) / filename
    return read_table(path)


def load_train_test_dataframe(cfg) -> Tuple[pd.DataFrame, pd.DataFrame]:
    zip_path = cfg.resolve_zip_path()
    if zip_path.exists():
        train_df = read_table_from_zip(zip_path, cfg.train_file)
        test_df = read_table_from_zip(zip_path, cfg.test_file)
        return train_df, test_df

    data_dir = cfg.resolve_data_dir()
    train_df = read_table_from_dir(data_dir, cfg.train_file)
    test_df = read_table_from_dir(data_dir, cfg.test_file)
    return train_df, test_df


def extract_xy_id(df: pd.DataFrame, cfg, has_label: bool = True):
    feature_cols = [str(i) for i in range(1, cfg.sequence_length + 1)]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    ids = df[cfg.id_col].to_numpy()
    if has_label:
        y = df[cfg.label_col].to_numpy(dtype=np.int64)
        return X, y, ids
    return X, ids


def hash_rows(X: np.ndarray) -> np.ndarray:
    hashes = [hashlib.md5(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X]
    return np.array(hashes)


def make_group_ids_from_hashes(hashes: np.ndarray) -> np.ndarray:
    unique = {h: i for i, h in enumerate(pd.unique(hashes))}
    return np.array([unique[h] for h in hashes], dtype=np.int64)


def duplicate_report(X: np.ndarray, y: np.ndarray | None = None) -> dict:
    hashes = hash_rows(X)
    vc = pd.Series(hashes).value_counts()
    dup_hashes = vc[vc > 1]
    report = {
        "n_samples": int(len(X)),
        "n_unique_samples": int(vc.shape[0]),
        "n_duplicate_groups": int(dup_hashes.shape[0]),
        "n_duplicated_rows_total": int(int(dup_hashes.sum()) - int(dup_hashes.shape[0])),
    }
    if y is not None and dup_hashes.shape[0] > 0:
        label_consistent = True
        for h in dup_hashes.index:
            idx = np.where(hashes == h)[0]
            if len(set(y[idx].tolist())) > 1:
                label_consistent = False
                break
        report["duplicate_labels_consistent"] = bool(label_consistent)
    return report


def save_duplicate_report(X: np.ndarray, y: np.ndarray | None, output_path: Path) -> dict:
    report = duplicate_report(X, y)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def maybe_drop_exact_duplicates(X: np.ndarray, y: np.ndarray, ids: np.ndarray):
    hashes = hash_rows(X)
    keep_mask = ~pd.Series(hashes).duplicated().to_numpy()
    return X[keep_mask], y[keep_mask], ids[keep_mask], keep_mask


@dataclass
class FoldData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    scaler: StandardScaler


def fit_transform_standardizer(X_train: np.ndarray, X_val: np.ndarray):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled.astype(np.float32), X_val_scaled.astype(np.float32), scaler


def transform_standardizer(X: np.ndarray, scaler: StandardScaler):
    return scaler.transform(X).astype(np.float32)


class BearingDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        augment: bool = False,
        noise_std: float = 0.002,
        scale_std: float = 0.01,
        shift_max: int = 8,
        mask_prob: float = 0.08,
        mask_len: int = 24,
    ):
        self.X = X.astype(np.float32)
        self.y = None if y is None else y.astype(np.int64)
        self.augment = augment
        self.noise_std = noise_std
        self.scale_std = scale_std
        self.shift_max = shift_max
        self.mask_prob = mask_prob
        self.mask_len = mask_len

    def __len__(self):
        return len(self.X)

    def _augment(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()

        if self.noise_std > 0:
            noise = np.random.normal(0.0, self.noise_std, size=x.shape).astype(np.float32)
            x = x + noise

        if self.scale_std > 0:
            scale = np.random.normal(1.0, self.scale_std)
            x = x * np.float32(scale)

        if self.shift_max > 0:
            shift = np.random.randint(-self.shift_max, self.shift_max + 1)
            x = np.roll(x, shift)

        if self.mask_prob > 0 and self.mask_len > 0 and np.random.rand() < self.mask_prob:
            start = np.random.randint(0, max(1, len(x) - self.mask_len))
            end = min(len(x), start + self.mask_len)
            x[start:end] = 0.0

        return x

    def __getitem__(self, idx):
        x = self.X[idx]

        if self.augment:
            x = self._augment(x)

        x = torch.from_numpy(x).unsqueeze(-1)  # [L, 1]

        if self.y is None:
            return x

        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


def class_weight_tensor(
    y: np.ndarray,
    n_classes: int,
    device: torch.device,
    power: float = 1.0,
) -> torch.Tensor:
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.power(counts, power)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def make_weighted_sampler(y: np.ndarray, power: float = 0.5) -> WeightedRandomSampler:
    counts = np.bincount(y).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = 1.0 / np.power(counts, power)
    sample_weights = class_weights[y]
    sample_weights = torch.as_tensor(sample_weights, dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler