from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import RepeatedStratifiedKFold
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
from trainer import train_one_fold, extract_deep_features


# =========================
# 1. 消融模式设置
# =========================
ALL_VARIANTS = [
    "full",
    "no_multiscale",
    "no_lstm",
    "no_attention",
    "no_regularization",
]


def apply_ablation_config(cfg: Config, variant: str) -> Config:
    """
    只改变一个因素，其余设置尽量保持一致。
    """
    cfg = copy.deepcopy(cfg)
    cfg.ablation_mode = "full"
    cfg.project_name = f"{cfg.project_name}_{variant}"

    if variant == "full":
        pass

    elif variant == "no_multiscale":
        # 用单尺度卷积替代多尺度卷积。
        # 为了公平，把单分支通道数设为 48，接近 full model 三分支总通道数 16*3。
        cfg.ms_kernel_sizes = (5,)
        cfg.ms_branch_channels = 48
        cfg.ablation_mode = "full"

    elif variant == "no_lstm":
        # 去掉 LSTM，用卷积特征序列直接进入 Attention。
        cfg.ablation_mode = "no_lstm"

    elif variant == "no_attention":
        # 去掉 Attention，用平均池化替代 Attention 聚合。
        cfg.ablation_mode = "no_attention"

    elif variant == "no_regularization":
        # 保留完整网络结构，但关闭小样本训练策略中的主要正则项。
        # 注意：去重和 repeated CV 仍然保留，因为这是评价协议，不是普通训练技巧。
        cfg.ablation_mode = "full"

        cfg.aug_noise_std = 0.0
        cfg.aug_scale_std = 0.0
        cfg.aug_shift_max = 0
        cfg.aug_mask_prob = 0.0
        cfg.aug_mask_len = 0

        cfg.label_smoothing = 0.0

        if hasattr(cfg, "class_weight_power"):
            cfg.class_weight_power = 0.0
        if hasattr(cfg, "use_weighted_sampler"):
            cfg.use_weighted_sampler = False
        if hasattr(cfg, "sampler_power"):
            cfg.sampler_power = 0.0

    else:
        raise ValueError(f"Unknown ablation variant: {variant}")

    return cfg


def compute_metrics(y_true, y_pred) -> dict:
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


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


# =========================
# 2. 单个消融模型的 repeated CV
# =========================
def run_one_variant(
    base_cfg: Config,
    variant: str,
    X_raw: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    out_root: Path,
    device: torch.device,
) -> tuple[pd.DataFrame, dict]:

    cfg = apply_ablation_config(base_cfg, variant)
    variant_dir = out_root / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    records = []

    print("\n" + "=" * 80)
    print(f"Running ablation variant: {variant}")
    print("=" * 80)

    for split_idx, (train_idx, val_idx) in enumerate(splits):
        repeat_id = split_idx // cfg.n_splits + 1
        fold_id = split_idx % cfg.n_splits + 1

        print("-" * 80)
        print(f"Variant: {variant} | Repeat {repeat_id} | Fold {fold_id}")

        X_train_raw = X_raw[train_idx]
        y_train = y[train_idx]
        X_val_raw = X_raw[val_idx]
        y_val = y[val_idx]

        X_train, X_val, scaler = fit_transform_standardizer(X_train_raw, X_val_raw)

        fold_dir = variant_dir / f"repeat_{repeat_id}" / f"fold_{fold_id}"

        model, history, best_epoch, deep_best_f1 = train_one_fold(
            cfg,
            X_train,
            y_train,
            X_val,
            y_val,
            fold_dir,
            device,
        )

        pd.DataFrame(history).to_csv(fold_dir / "deep_history.csv", index=False)

        # 提取深度特征
        train_feat = extract_deep_features(model, X_train, cfg, device)
        val_feat = extract_deep_features(model, X_val, cfg, device)

        # LDA + SVM 后端保持不变
        n_components = min(
            cfg.lda_components,
            len(np.unique(y_train)) - 1,
            train_feat.shape[1],
        )

        lda = LinearDiscriminantAnalysis(n_components=n_components)
        train_feat_lda = lda.fit_transform(train_feat, y_train)
        val_feat_lda = lda.transform(val_feat)

        svm = SVC(C=cfg.svm_c, gamma=cfg.svm_gamma, kernel="rbf")
        svm.fit(train_feat_lda, y_train)
        val_pred = svm.predict(val_feat_lda)

        scores = compute_metrics(y_val, val_pred)

        record = {
            "variant": variant,
            "repeat": repeat_id,
            "fold": fold_id,
            "best_epoch": int(best_epoch),
            "deep_best_f1": float(deep_best_f1),
            "lda_components": int(n_components),
            **scores,
        }

        records.append(record)

        # 保存本 fold 的后端模型，方便检查
        joblib.dump(scaler, fold_dir / "standard_scaler.joblib")
        joblib.dump(lda, fold_dir / "lda.joblib")
        joblib.dump(svm, fold_dir / "svm.joblib")

        print(
            f"Variant={variant} | Repeat={repeat_id} Fold={fold_id} "
            f"| acc={scores['acc']:.4f} | f1={scores['f1_macro']:.4f} "
            f"| deep_best_f1={deep_best_f1:.4f}"
        )

    metrics_df = pd.DataFrame(records)
    metrics_df.to_csv(variant_dir / "metrics.csv", index=False)

    summary = {"variant": variant}

    for col in [
        "acc",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "deep_best_f1",
        "best_epoch",
    ]:
        m, s = mean_std(metrics_df[col].values)
        summary[f"{col}_mean"] = m
        summary[f"{col}_std"] = s

    with open(variant_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return metrics_df, summary


# =========================
# 3. 主函数
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        type=str,
        default="full,no_multiscale,no_lstm,no_attention,no_regularization",
        help="Comma-separated ablation variants.",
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
        if v not in ALL_VARIANTS:
            raise ValueError(f"Unknown variant: {v}. Allowed: {ALL_VARIANTS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    out_root = base_cfg.output_path() / "ablation_results"
    out_root.mkdir(parents=True, exist_ok=True)

    # 读取数据
    train_df, _ = load_train_test_dataframe(base_cfg)
    X_raw, y, ids = extract_xy_id(train_df, base_cfg, has_label=True)

    raw_report = duplicate_report(X_raw, y)
    print("Raw duplicate report:", raw_report)

    # 为了严格消融，先去除完全重复样本，再统一生成 splits。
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

    # 预先生成相同 splits，保证所有消融模型使用相同数据划分。
    rskf = RepeatedStratifiedKFold(
        n_splits=base_cfg.n_splits,
        n_repeats=base_cfg.repeated_cv_repeats,
        random_state=base_cfg.seed,
    )

    splits = list(rskf.split(X_raw, y))

    print(
        f"Total splits: {len(splits)} "
        f"({base_cfg.repeated_cv_repeats} repeats x {base_cfg.n_splits} folds)"
    )

    all_metrics = []
    all_summary = []

    for variant in variants:
        metrics_df, summary = run_one_variant(
            base_cfg=base_cfg,
            variant=variant,
            X_raw=X_raw,
            y=y,
            splits=splits,
            out_root=out_root,
            device=device,
        )
        all_metrics.append(metrics_df)
        all_summary.append(summary)

    all_metrics_df = pd.concat(all_metrics, ignore_index=True)
    all_metrics_df.to_csv(out_root / "ablation_all_metrics.csv", index=False)

    summary_df = pd.DataFrame(all_summary)

    # 按 Macro F1 从高到低排序，方便看结果
    summary_df = summary_df.sort_values("f1_macro_mean", ascending=False)
    summary_df.to_csv(out_root / "ablation_summary.csv", index=False)

    with open(out_root / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    print("\nAblation summary:")
    show_cols = [
        "variant",
        "acc_mean",
        "acc_std",
        "f1_macro_mean",
        "f1_macro_std",
        "deep_best_f1_mean",
        "deep_best_f1_std",
    ]
    print(summary_df[show_cols].to_string(index=False))

    print(f"\nSaved to: {out_root}")


if __name__ == "__main__":
    main()