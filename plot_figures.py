from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. 路径设置
# =========================================================
PROJECT_ROOT = Path(r"D:\pythonProject\bearing_fault_project")

# 消融实验结果目录
ABLATION_ROOT = PROJECT_ROOT / "outputs" / "ablation_results"

# 新论文中的 proposed model 实际对应 no_lstm 结果
VARIANT = "no_lstm"
VARIANT_DIR = ABLATION_ROOT / VARIANT

# 输出论文图片目录
OUT_DIR = ABLATION_ROOT / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIG4_PNG = OUT_DIR / "figure4_training_curves_proposed.png"
FIG4_PDF = OUT_DIR / "figure4_training_curves_proposed.pdf"
FIG5_PNG = OUT_DIR / "figure5_repeated_cv_distribution_proposed.png"
FIG5_PDF = OUT_DIR / "figure5_repeated_cv_distribution_proposed.pdf"


# =========================================================
# 2. 读取 no_lstm 的 repeated CV 指标
# =========================================================
metrics_file = VARIANT_DIR / "metrics.csv"

if not metrics_file.exists():
    raise FileNotFoundError(f"找不到指标文件: {metrics_file}")

metrics_df = pd.read_csv(metrics_file)

required_cols = ["repeat", "fold", "acc", "f1_macro"]
for col in required_cols:
    if col not in metrics_df.columns:
        raise ValueError(f"{metrics_file} 缺少必要列: {col}")

acc_mean = metrics_df["acc"].mean()
acc_std = metrics_df["acc"].std(ddof=1)
f1_mean = metrics_df["f1_macro"].mean()
f1_std = metrics_df["f1_macro"].std(ddof=1)


# =========================================================
# 3. 自动选择代表性 fold
#    选择 Macro F1 最接近总体平均值的 fold
# =========================================================
metrics_df["distance_to_mean"] = (metrics_df["f1_macro"] - f1_mean).abs()
rep_row = metrics_df.sort_values("distance_to_mean").iloc[0]

rep_repeat = int(rep_row["repeat"])
rep_fold = int(rep_row["fold"])

history_file = VARIANT_DIR / f"repeat_{rep_repeat}" / f"fold_{rep_fold}" / "deep_history.csv"

if not history_file.exists():
    raise FileNotFoundError(f"找不到训练历史文件: {history_file}")

history_df = pd.read_csv(history_file)

required_history_cols = ["epoch", "train_loss", "loss", "accuracy", "f1_macro"]
for col in required_history_cols:
    if col not in history_df.columns:
        raise ValueError(f"{history_file} 缺少必要列: {col}")

print(f"用于 Figure 4 的代表性 fold: Repeat {rep_repeat}, Fold {rep_fold}")
print(f"Accuracy = {acc_mean:.4f} ± {acc_std:.4f}")
print(f"Macro F1 = {f1_mean:.4f} ± {f1_std:.4f}")


# =========================================================
# 4. Figure 4：训练过程曲线
#    注意：图内不写 no_lstm，不写总标题
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

# -------------------------
# (a) Loss curves
# -------------------------
ax1 = axes[0]

ax1.plot(
    history_df["epoch"],
    history_df["train_loss"],
    linewidth=2.0,
    label="Train Loss"
)

ax1.plot(
    history_df["epoch"],
    history_df["loss"],
    linewidth=2.0,
    label="Validation Loss"
)

ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("(a) Loss curves")
ax1.grid(True, alpha=0.25)
ax1.legend(loc="upper right", frameon=True)

# -------------------------
# (b) Validation performance
# -------------------------
ax2 = axes[1]

ax2.plot(
    history_df["epoch"],
    history_df["accuracy"],
    linewidth=2.0,
    label="Validation Accuracy"
)

ax2.plot(
    history_df["epoch"],
    history_df["f1_macro"],
    linewidth=2.0,
    label="Validation Macro F1"
)

ax2.set_xlabel("Epoch")
ax2.set_ylabel("Score")
ax2.set_ylim(0.0, 1.02)
ax2.set_title("(b) Validation performance")
ax2.grid(True, alpha=0.25)
ax2.legend(loc="lower right", frameon=True)

plt.tight_layout()

plt.savefig(FIG4_PNG, dpi=300, bbox_inches="tight")
plt.savefig(FIG4_PDF, bbox_inches="tight")
plt.close()


# =========================================================
# 5. Figure 5：Repeated CV 分布
#    注意：图内不写 no_lstm，不写总标题
# =========================================================
fig, ax = plt.subplots(figsize=(6.2, 4.4))

acc_values = metrics_df["acc"].values
f1_values = metrics_df["f1_macro"].values

data_to_plot = [acc_values, f1_values]

try:
    box = ax.boxplot(
        data_to_plot,
        tick_labels=["Accuracy", "Macro F1"],
        patch_artist=True,
        widths=0.45,
        showfliers=False
    )
except TypeError:
    # 兼容旧版 matplotlib
    box = ax.boxplot(
        data_to_plot,
        labels=["Accuracy", "Macro F1"],
        patch_artist=True,
        widths=0.45,
        showfliers=False
    )

# 箱体样式
for patch in box["boxes"]:
    patch.set_alpha(0.45)

for median in box["medians"]:
    median.set_linewidth(2.0)

for whisker in box["whiskers"]:
    whisker.set_linewidth(1.5)

for cap in box["caps"]:
    cap.set_linewidth(1.5)

# 叠加每个 fold 的散点
rng = np.random.default_rng(42)

x_acc = np.ones_like(acc_values, dtype=float) + rng.normal(0, 0.035, size=len(acc_values))
x_f1 = np.ones_like(f1_values, dtype=float) * 2 + rng.normal(0, 0.035, size=len(f1_values))

scatter_runs = ax.scatter(
    x_acc,
    acc_values,
    s=28,
    alpha=0.75,
    label="Individual runs"
)

ax.scatter(
    x_f1,
    f1_values,
    s=28,
    alpha=0.75
)

# 均值点
mean_marker = ax.scatter(
    [1, 2],
    [acc_mean, f1_mean],
    marker="D",
    s=70,
    label="Mean"
)

# 均值 ± 标准差标注
ax.text(
    1.08,
    acc_mean,
    f"{acc_mean:.4f} ± {acc_std:.4f}",
    va="center",
    fontsize=9
)

ax.text(
    2.08,
    f1_mean,
    f"{f1_mean:.4f} ± {f1_std:.4f}",
    va="center",
    fontsize=9
)

# y 轴范围自动紧凑一点
y_min = min(acc_values.min(), f1_values.min())
y_max = max(acc_values.max(), f1_values.max())

ax.set_ylim(max(0.0, y_min - 0.01), min(1.02, y_max + 0.01))
ax.set_ylabel("Score")
ax.grid(True, axis="y", alpha=0.25)
ax.legend(handles=[scatter_runs, mean_marker], loc="lower left", frameon=True)

plt.tight_layout()

plt.savefig(FIG5_PNG, dpi=300, bbox_inches="tight")
plt.savefig(FIG5_PDF, bbox_inches="tight")
plt.close()


# =========================================================
# 6. 输出信息
# =========================================================
print("\n绘图完成，保存位置如下：")
print(f"Figure 4 PNG: {FIG4_PNG}")
print(f"Figure 4 PDF: {FIG4_PDF}")
print(f"Figure 5 PNG: {FIG5_PNG}")
print(f"Figure 5 PDF: {FIG5_PDF}")