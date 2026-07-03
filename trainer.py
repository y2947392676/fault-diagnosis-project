from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from data_utils import BearingDataset, class_weight_tensor, make_weighted_sampler
from models import BearingFaultNet


def create_model(cfg, device: torch.device) -> BearingFaultNet:
    model = BearingFaultNet(
        n_classes=cfg.n_classes,
        kernel_sizes=cfg.ms_kernel_sizes,
        branch_channels=cfg.ms_branch_channels,
        pool_size=cfg.ms_pool_size,
        fusion_out_channels=cfg.fusion_out_channels,
        fusion_kernel_size=cfg.fusion_kernel_size,
        fusion_pool_size=cfg.fusion_pool_size,
        lstm_hidden_size=cfg.lstm_hidden_size,
        lstm_layers=cfg.lstm_layers,
        bidirectional=cfg.bidirectional,
        dropout=cfg.dropout,
        embedding_dim=cfg.embedding_dim,
        ablation_mode=getattr(cfg, "ablation_mode", "full"),
    )
    return model.to(device)


def create_loaders(cfg, X_train, y_train, X_val, y_val, device: torch.device):
    train_ds = BearingDataset(
        X_train,
        y_train,
        augment=True,
        noise_std=cfg.aug_noise_std,
        scale_std=cfg.aug_scale_std,
        shift_max=cfg.aug_shift_max,
        mask_prob=cfg.aug_mask_prob,
        mask_len=cfg.aug_mask_len,
    )

    val_ds = BearingDataset(
        X_val,
        y_val,
        augment=False,
    )

    pin_memory = device.type == "cuda"
    loader_kwargs = dict(num_workers=cfg.num_workers, pin_memory=pin_memory)
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    if cfg.use_weighted_sampler:
        sampler = make_weighted_sampler(y_train, power=cfg.sampler_power)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            sampler=sampler,
            **loader_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            **loader_kwargs,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


def metrics_from_logits(y_true, y_pred) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(acc),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


@torch.no_grad()
def evaluate_model(model, loader, device, criterion=None):
    model.eval()
    y_true, y_pred = [], []
    total_loss = 0.0

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    for batch in loader:
        x, y = batch
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits, _, _ = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)

        preds = torch.argmax(logits, dim=1)
        y_true.extend(y.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

    scores = metrics_from_logits(np.array(y_true), np.array(y_pred))
    scores["loss"] = total_loss / len(loader.dataset)
    return scores


def train_one_fold(cfg, X_train, y_train, X_val, y_val, fold_dir: Path, device: torch.device):
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = create_loaders(cfg, X_train, y_train, X_val, y_val, device)
    model = create_model(cfg, device)

    class_weights = class_weight_tensor(
        y_train,
        cfg.n_classes,
        device,
        power=cfg.class_weight_power,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.label_smoothing,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience,
    )

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_state = None
    best_score = -1.0
    best_epoch = -1
    patience_counter = 0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _, _ = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()

            if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_scores = evaluate_model(model, val_loader, device, criterion)
        val_scores["train_loss"] = train_loss
        val_scores["epoch"] = epoch
        val_scores["lr"] = optimizer.param_groups[0]["lr"]
        history.append(val_scores)

        monitor = val_scores["f1_macro"]
        scheduler.step(monitor)

        if monitor > best_score:
            best_score = monitor
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:03d} | lr={optimizer.param_groups[0]['lr']:.6f} "
            f"| train_loss={train_loss:.4f} | val_loss={val_scores['loss']:.4f} "
            f"| val_acc={val_scores['accuracy']:.4f} | val_f1={val_scores['f1_macro']:.4f}"
        )

        if patience_counter >= cfg.early_stop_patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    if best_state is None:
        best_state = model.state_dict()

    model.load_state_dict(best_state)
    torch.save(best_state, fold_dir / "best_model.pt")
    return model, history, best_epoch, best_score


@torch.no_grad()
def extract_deep_features(model, X, cfg, device):
    ds = BearingDataset(X, y=None, augment=False)

    pin_memory = device.type == "cuda"
    loader_kwargs = dict(num_workers=cfg.num_workers, pin_memory=pin_memory)
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, **loader_kwargs)

    model.eval()
    features = []

    for x in loader:
        x = x.to(device, non_blocking=True)
        _, feat, _ = model(x)
        features.append(feat.cpu().numpy())

    return np.concatenate(features, axis=0)