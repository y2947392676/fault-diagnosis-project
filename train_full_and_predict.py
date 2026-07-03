from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from config import Config
from data_utils import (
    BearingDataset,
    class_weight_tensor,
    duplicate_report,
    extract_xy_id,
    load_train_test_dataframe,
    make_weighted_sampler,
    maybe_drop_exact_duplicates,
    set_seed,
)
from trainer import create_model, extract_deep_features


def train_deep_full(cfg, X_train, y_train, device):
    import torch.nn as nn

    ds = BearingDataset(
        X_train,
        y_train,
        augment=True,
        noise_std=cfg.aug_noise_std,
        scale_std=cfg.aug_scale_std,
        shift_max=cfg.aug_shift_max,
        mask_prob=cfg.aug_mask_prob,
        mask_len=cfg.aug_mask_len,
    )

    pin_memory = device.type == "cuda"
    loader_kwargs = dict(num_workers=cfg.num_workers, pin_memory=pin_memory)
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    if cfg.use_weighted_sampler:
        sampler = make_weighted_sampler(y_train, power=cfg.sampler_power)
        loader = DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, **loader_kwargs)
    else:
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, **loader_kwargs)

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
        mode="min",
        factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience,
    )

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_state = None
    best_loss = float("inf")
    patience_counter = 0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in loader:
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

        epoch_loss = running_loss / len(loader.dataset)
        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "lr": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch:03d} | lr={optimizer.param_groups[0]['lr']:.6f} "
            f"| train_loss={epoch_loss:.4f}"
        )

        scheduler.step(epoch_loss)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.early_stop_patience:
            print(f"Early stopping at epoch {epoch}. Best loss={best_loss:.4f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_loss


def main():
    cfg = Config()
    set_seed(cfg.seed)

    out_dir = cfg.output_path() / "final_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, test_df = load_train_test_dataframe(cfg)
    X_train_raw, y_train, train_ids = extract_xy_id(train_df, cfg, has_label=True)
    X_test_raw, test_ids = extract_xy_id(test_df, cfg, has_label=False)

    raw_dup_report = duplicate_report(X_train_raw, y_train)

    if cfg.drop_exact_duplicates_for_full_training:
        X_train_raw, y_train, train_ids, _ = maybe_drop_exact_duplicates(X_train_raw, y_train, train_ids)
        print(f"Dropped exact duplicates for full training. Kept {len(X_train_raw)} samples.")

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    model, history, best_loss = train_deep_full(cfg, X_train, y_train, device)

    torch.save(model.state_dict(), out_dir / "deep_model.pt")
    pd.DataFrame(history).to_csv(out_dir / "deep_train_history.csv", index=False)

    train_feat = extract_deep_features(model, X_train, cfg, device)
    test_feat = extract_deep_features(model, X_test, cfg, device)

    n_components = min(cfg.lda_components, len(np.unique(y_train)) - 1)
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    train_feat_lda = lda.fit_transform(train_feat, y_train)
    test_feat_lda = lda.transform(test_feat)

    svm = SVC(C=cfg.svm_c, gamma=cfg.svm_gamma, kernel="rbf")
    svm.fit(train_feat_lda, y_train)
    test_pred = svm.predict(test_feat_lda)

    joblib.dump(scaler, out_dir / "standard_scaler.joblib")
    joblib.dump(lda, out_dir / "lda.joblib")
    joblib.dump(svm, out_dir / "svm.joblib")

    np.save(out_dir / "train_features.npy", train_feat)
    np.save(out_dir / "test_features.npy", test_feat)
    np.save(out_dir / "train_features_lda.npy", train_feat_lda)
    np.save(out_dir / "test_features_lda.npy", test_feat_lda)

    pred_df = pd.DataFrame({"id": test_ids, "label": test_pred})
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    info = {
        "device": str(device),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_components_lda": int(n_components),
        "prediction_file": str(out_dir / "test_predictions.csv"),
        "best_train_loss": float(best_loss),
        "raw_duplicate_report": raw_dup_report,
        "drop_exact_duplicates_for_full_training": cfg.drop_exact_duplicates_for_full_training,
        "model_name": cfg.project_name,
    }

    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print("Finished.")
    print(pred_df.head())
    print(f"Saved prediction file to: {out_dir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()