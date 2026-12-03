"""绘图工具：训练曲线、混淆矩阵、每类准确率。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 优先使用系统中文字体，避免中文标题出现方框
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200


def plot_history(csv_path: str | Path, out_path: str | Path) -> None:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return

    epochs, train_loss, val_loss, train_acc, val_acc = [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                epochs.append(int(row["epoch"]))
                train_loss.append(float(row["train_loss"]))
                val_loss.append(float(row["val_loss"]))
                train_acc.append(float(row["train_acc"]))
                val_acc.append(float(row["val_acc"]))
            except (KeyError, TypeError, ValueError):
                continue

    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, label="训练集", linewidth=1.8)
    axes[0].plot(epochs, val_loss, label="验证集", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("损失曲线")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="训练集", linewidth=1.8)
    axes[1].plot(epochs, val_acc, label="验证集", linewidth=1.8)
    best_epoch = epochs[int(np.argmax(val_acc))]
    best_acc = max(val_acc)
    axes[1].scatter([best_epoch], [best_acc], color="tab:red", zorder=5)
    axes[1].annotate(
        f"best {best_acc:.4f}",
        xy=(best_epoch, best_acc),
        xytext=(5, -15),
        textcoords="offset points",
        fontsize=9,
        color="tab:red",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("准确率曲线")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
    title: str = "混淆矩阵（按真实类别归一化）",
) -> None:
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    )

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=40, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ratio = cm_norm[i, j]
            color = "white" if ratio > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{value}\n{ratio:.1%}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("占真实类别的比例")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_class_accuracy(
    per_class_accuracy: dict[str, float],
    out_path: str | Path,
    title: str = "测试集每类准确率",
) -> None:
    names = list(per_class_accuracy.keys())
    values = [per_class_accuracy[n] for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(names, values, color="tab:blue", alpha=0.85)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
