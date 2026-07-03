from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from config import Config
from data_utils import (
    extract_xy_id,
    fit_transform_standardizer,
    load_train_test_dataframe,
    maybe_drop_exact_duplicates,
    duplicate_report,
    save_duplicate_report,
    set_seed,
)
from trainer import extract_deep_features, train_one_fold


def compute_metrics(y_true, y_pred):
    acc = float((y_pred == y_true).mean())
    p, r, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return {
        "acc": float(acc),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
    }


def main():
    cfg = Config()
    set_seed(cfg.seed)

    # 如果 config.py 里没有这个参数，就默认 5 次重复
    n_repeats = getattr(cfg, "repeated_cv_repeats", 5)

    out_dir = cfg.output_path() / "cv_runs_repeated_dedup"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Repeated CV: {n_repeats} repeats x {cfg.n_splits} folds")

    # =========================
    # 1. 读取数据
    # =========================
    train_df, _ = load_train_test_dataframe(cfg)
    X_raw, y_raw, ids_raw = extract_xy_id(train_df, cfg, has_label=True)

    # 原始重复情况
    raw_dup_report = save_duplicate_report(
        X_raw, y_raw, out_dir / "duplicate_report_before_dedup.json"
    )
    print("Duplicate report before dedup:", raw_dup_report)

    # =========================
    # 2. 先删除完全重复样本
    # =========================
    X, y, ids, keep_mask = maybe_drop_exact_duplicates(X_raw, y_raw, ids_raw)

    dedup_report = duplicate_report(X, y)
    with open(out_dir / "duplicate_report_after_dedup.json", "w", encoding="utf-8") as f:
        json.dump(dedup_report, f, ensure_ascii=False, indent=2)

    print(f"Samples before dedup: {len(X_raw)}")
    print(f"Samples after dedup:  {len(X)}")
    print("Duplicate report after dedup:", dedup_report)

    label_dist = pd.Series(y).value_counts().sort_index().to_dict()
    with open(out_dir / "label_distribution_after_dedup.json", "w", encoding="utf-8") as f:
        json.dump(label_dist, f, ensure_ascii=False, indent=2)

    # =========================
    # 3. 5×5 repeated CV
    # =========================
    all_fold_results = []
    all_val_true = []
    all_val_pred = []

    global_fold_id = 0

    for repeat_idx in range(n_repeats):
        print("=" * 100)
        print(f"Repeat {repeat_idx + 1}/{n_repeats}")

        repeat_dir = out_dir / f"repeat_{repeat_idx + 1}"
        repeat_dir.mkdir(parents=True, exist_ok=True)

        splitter = StratifiedKFold(
            n_splits=cfg.n_splits,
            shuffle=True,
            random_state=cfg.seed + repeat_idx,
        )

        repeat_results = []

        for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X, y), start=1):
            global_fold_id += 1
            print("-" * 100)
            print(f"Repeat {repeat_idx + 1}/{n_repeats} | Fold {fold_idx}/{cfg.n_splits}")

            fold_dir = repeat_dir / f"fold_{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)

            X_train_raw, y_train = X[train_idx], y[train_idx]
            X_val_raw, y_val = X[val_idx], y[val_idx]

            # 标准化：只在训练折上 fit
            X_train, X_val, scaler = fit_transform_standardizer(X_train_raw, X_val_raw)

            # =========================
            # 4. 深度模型训练
            # =========================
            model, history, best_epoch, best_score = train_one_fold(
                cfg=cfg,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                fold_dir=fold_dir,
                device=device,
            )

            pd.DataFrame(history).to_csv(fold_dir / "deep_history.csv", index=False)

            # =========================
            # 5. 提取深度特征
            # =========================
            train_feat = extract_deep_features(model, X_train, cfg, device)
            val_feat = extract_deep_features(model, X_val, cfg, device)

            np.save(fold_dir / "train_features.npy", train_feat)
            np.save(fold_dir / "val_features.npy", val_feat)

            # =========================
            # 6. LDA + SVM
            # =========================
            n_components = min(cfg.lda_components, len(np.unique(y_train)) - 1)
            lda = LinearDiscriminantAnalysis(n_components=n_components)
            train_feat_lda = lda.fit_transform(train_feat, y_train)
            val_feat_lda = lda.transform(val_feat)

            np.save(fold_dir / "train_features_lda.npy", train_feat_lda)
            np.save(fold_dir / "val_features_lda.npy", val_feat_lda)

            svm = SVC(C=cfg.svm_c, gamma=cfg.svm_gamma, kernel="rbf")
            svm.fit(train_feat_lda, y_train)
            val_pred = svm.predict(val_feat_lda)

            # =========================
            # 7. 指标
            # =========================
            metrics = compute_metrics(y_val, val_pred)
            result = {
                "repeat": repeat_idx + 1,
                "fold": fold_idx,
                "global_fold": global_fold_id,
                "best_epoch": int(best_epoch),
                "deep_best_f1": float(best_score),
                "acc": metrics["acc"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }

            repeat_results.append(result)
            all_fold_results.append(result)

            print("Fold result:", result)

            # 保存每折预测
            np.save(fold_dir / "val_true.npy", np.array(y_val, dtype=np.int64))
            np.save(fold_dir / "val_pred.npy", np.array(val_pred, dtype=np.int64))

            with open(fold_dir / "classification_report.json", "w", encoding="utf-8") as f:
                json.dump(
                    classification_report(y_val, val_pred, output_dict=True, zero_division=0),
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            all_val_true.extend(y_val.tolist())
            all_val_pred.extend(val_pred.tolist())

        # =========================
        # 8. 当前 repeat 汇总
        # =========================
        repeat_df = pd.DataFrame(repeat_results)
        repeat_df.to_csv(repeat_dir / "repeat_metrics.csv", index=False)

        repeat_summary = {
            "repeat": repeat_idx + 1,
            "acc_mean": float(repeat_df["acc"].mean()),
            "acc_std": float(repeat_df["acc"].std(ddof=1)),
            "precision_macro_mean": float(repeat_df["precision_macro"].mean()),
            "precision_macro_std": float(repeat_df["precision_macro"].std(ddof=1)),
            "recall_macro_mean": float(repeat_df["recall_macro"].mean()),
            "recall_macro_std": float(repeat_df["recall_macro"].std(ddof=1)),
            "f1_macro_mean": float(repeat_df["f1_macro"].mean()),
            "f1_macro_std": float(repeat_df["f1_macro"].std(ddof=1)),
            "deep_best_f1_mean": float(repeat_df["deep_best_f1"].mean()),
            "deep_best_f1_std": float(repeat_df["deep_best_f1"].std(ddof=1)),
            "best_epoch_mean": float(repeat_df["best_epoch"].mean()),
            "best_epoch_std": float(repeat_df["best_epoch"].std(ddof=1)),
        }

        with open(repeat_dir / "repeat_summary.json", "w", encoding="utf-8") as f:
            json.dump(repeat_summary, f, ensure_ascii=False, indent=2)

        print(f"Repeat {repeat_idx + 1} summary:", repeat_summary)

    # =========================
    # 9. 总体汇总
    # =========================
    results_df = pd.DataFrame(all_fold_results)
    results_df.to_csv(out_dir / "repeated_cv_metrics.csv", index=False)

    final_summary = {
        "dedup_before_cv": True,
        "repeated_cv": True,
        "n_repeats": int(n_repeats),
        "n_splits": int(cfg.n_splits),
        "n_total_runs": int(len(results_df)),
        "n_samples_before_dedup": int(len(X_raw)),
        "n_samples_after_dedup": int(len(X)),
        "acc_mean": float(results_df["acc"].mean()),
        "acc_std": float(results_df["acc"].std(ddof=1)),
        "precision_macro_mean": float(results_df["precision_macro"].mean()),
        "precision_macro_std": float(results_df["precision_macro"].std(ddof=1)),
        "recall_macro_mean": float(results_df["recall_macro"].mean()),
        "recall_macro_std": float(results_df["recall_macro"].std(ddof=1)),
        "f1_macro_mean": float(results_df["f1_macro"].mean()),
        "f1_macro_std": float(results_df["f1_macro"].std(ddof=1)),
        "deep_best_f1_mean": float(results_df["deep_best_f1"].mean()),
        "deep_best_f1_std": float(results_df["deep_best_f1"].std(ddof=1)),
        "best_epoch_mean": float(results_df["best_epoch"].mean()),
        "best_epoch_std": float(results_df["best_epoch"].std(ddof=1)),
    }

    with open(out_dir / "repeated_cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=2)

    # 总体分类报告
    with open(out_dir / "repeated_cv_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(
            classification_report(all_val_true, all_val_pred, output_dict=True, zero_division=0),
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 总体混淆矩阵
    cm = confusion_matrix(all_val_true, all_val_pred)
    np.save(out_dir / "repeated_cv_confusion_matrix.npy", cm)
    pd.DataFrame(cm).to_csv(out_dir / "repeated_cv_confusion_matrix.csv", index=False)

    print("=" * 100)
    print("Repeated cross-validation finished.")
    print(results_df)
    print("Final summary:")
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))
    print(f"Saved summary to: {out_dir / 'repeated_cv_summary.json'}")


if __name__ == "__main__":
    main()