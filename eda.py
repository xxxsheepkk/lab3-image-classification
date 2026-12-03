"""数据探索：类别分布、样例网格、通道均值/方差。

用法：
    python eda.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from utils.config import load_config
from utils.data import dataset_channel_stats, load_raw_datasets
from utils.plot import plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 数据探索")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def plot_class_distribution(
    train_counts: np.ndarray,
    test_counts: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

    axes[0].bar(class_names, train_counts, color="tab:blue", alpha=0.85)
    axes[0].set_title(f"训练集类别分布（共 {int(train_counts.sum())} 张）")
    axes[0].set_ylabel("样本数")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(class_names, test_counts, color="tab:orange", alpha=0.85)
    axes[1].set_title(f"测试集类别分布（共 {int(test_counts.sum())} 张）")
    axes[1].set_ylabel("样本数")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(
    dataset,
    class_names: list[str],
    out_path: Path,
    per_class: int = 10,
    seed: int = 42,
) -> None:
    targets = np.asarray(dataset.targets)
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(
        len(class_names),
        per_class,
        figsize=(per_class * 1.25, len(class_names) * 1.35),
    )
    for row, class_id in enumerate(range(len(class_names))):
        indices = np.where(targets == class_id)[0]
        chosen = rng.choice(indices, size=per_class, replace=False)
        for col, idx in enumerate(chosen):
            image, _ = dataset[int(idx)]
            ax = axes[row, col]
            ax.imshow(image)
            ax.axis("off")
            if col == 0:
                ax.text(
                    -0.08,
                    0.5,
                    class_names[class_id],
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=9,
                )

    fig.suptitle("CIFAR-10 每类随机样例", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.output_dir or Path(cfg["output"]["dir"]) / "eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[eda] 加载 CIFAR-10（首次运行会自动下载到 ./data）...")
    train_raw, test_raw = load_raw_datasets(cfg)
    class_names = list(train_raw.classes)

    train_counts = np.bincount(np.asarray(train_raw.targets), minlength=len(class_names))
    test_counts = np.bincount(np.asarray(test_raw.targets), minlength=len(class_names))

    print(f"[eda] 训练集 {len(train_raw)} 张，测试集 {len(test_raw)} 张，类别数 {len(class_names)}")
    for name, tr, te in zip(class_names, train_counts, test_counts):
        print(f"  {name:<12s} train={tr:5d}  test={te:5d}")

    stats = dataset_channel_stats(train_raw)
    print(f"[eda] 通道均值（抽样 {stats['num_samples_used']} 张）= {stats['mean']}")
    print(f"[eda] 通道标准差 = {stats['std']}")

    plot_class_distribution(
        train_counts, test_counts, class_names, out_dir / "class_distribution.png"
    )
    plot_sample_grid(train_raw, class_names, out_dir / "sample_grid.png")

    summary = {
        "train_size": len(train_raw),
        "test_size": len(test_raw),
        "num_classes": len(class_names),
        "class_names": class_names,
        "train_class_counts": {
            name: int(count) for name, count in zip(class_names, train_counts)
        },
        "test_class_counts": {
            name: int(count) for name, count in zip(class_names, test_counts)
        },
        "channel_stats": stats,
        "image_shape": list(np.asarray(train_raw.data[0]).shape),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[eda] 结果已保存：{out_dir}")


if __name__ == "__main__":
    main()
