"""测试集误分类分析：混淆对统计、每类错误率、高置信度错例网格。

用法：
    python tools/error_analysis.py --checkpoint outputs/stage3_tuning/colorjitter50/best.pt
    python tools/error_analysis.py --checkpoint .../best.pt --num-examples 24
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import build_model
from utils.checkpoint import load_checkpoint
from utils.config import apply_overrides, load_config
from utils.data import get_datasets
from utils.engine import evaluate
from utils.metrics import compute_metrics
from utils.plot import plt
from utils.seed import set_seed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="误分类样本分析")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-examples", type=int, default=24, help="错例网格展示数量")
    parser.add_argument("--top-confusions", type=int, default=15)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def resolve_device(name: str | None) -> torch.device:
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境不可用。")
    return torch.device(name)


def plot_error_grid(dataset, indices, targets, preds, confidences, out_path: Path, cols: int = 6) -> None:
    count = len(indices)
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.9))
    axes = np.atleast_2d(axes)

    for k, idx in enumerate(indices):
        raw_index = dataset.indices[int(idx)]
        image, _ = dataset.dataset[raw_index]
        ax = axes[k // cols, k % cols]
        ax.imshow(image)
        ax.axis("off")
        true_name = dataset.dataset.classes[int(targets[idx])]
        pred_name = dataset.dataset.classes[int(preds[idx])]
        ax.set_title(
            f"{true_name} → {pred_name}\nconf={confidences[idx]:.2f}",
            fontsize=8,
            color="tab:red",
        )

    for k in range(count, rows * cols):
        axes[k // cols, k % cols].axis("off")

    fig.suptitle("高置信度误分类样本（真实 → 预测）", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_pairs(pairs, out_path: Path, class_names: list[str]) -> None:
    labels = [f"{class_names[t]} → {class_names[p]}" for t, p, _ in pairs][::-1]
    counts = [c for _, _, c in pairs][::-1]

    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(labels) + 1.5))
    ax.barh(labels, counts, color="tab:red", alpha=0.8)
    ax.set_xlabel("错误样本数")
    ax.set_title("最常见的混淆类别对")
    ax.grid(axis="x", alpha=0.3)
    for i, value in enumerate(counts):
        ax.text(value + 0.5, i, str(value), va="center", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    device = resolve_device(args.device)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    cfg = apply_overrides(ckpt["config"], {"data": {"batch_size": args.batch_size}})
    set_seed(int(cfg["seed"]), deterministic=True)

    train_set, val_set, test_set, class_names, _ = get_datasets(cfg)
    dataset = test_set if args.split == "test" else val_set
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = build_model(cfg["model"], num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    criterion = nn.CrossEntropyLoss()
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    print(f"[analysis] checkpoint={ckpt_path}  split={args.split}  samples={len(dataset)}")
    result = evaluate(model, loader, criterion, device, amp=amp)
    targets = result["targets"]
    preds = result["preds"]
    probs = result["probs"]
    metrics = compute_metrics(targets, preds, class_names, probs=probs)

    confidences = probs[np.arange(len(preds)), preds]
    wrong = np.where(targets != preds)[0]
    wrong_sorted = wrong[np.argsort(-confidences[wrong])]

    out_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent / f"analysis_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 高置信度错例网格
    selected = wrong_sorted[: args.num_examples]
    plot_error_grid(
        dataset,
        selected,
        targets,
        preds,
        confidences,
        out_dir / "misclassified_grid.png",
    )
    with open(out_dir / "misclassified.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["subset_index", "cifar_index", "true_label", "pred_label", "confidence"]
        )
        for idx in wrong_sorted:
            writer.writerow(
                [
                    int(idx),
                    int(dataset.indices[int(idx)]),
                    class_names[int(targets[idx])],
                    class_names[int(preds[idx])],
                    f"{confidences[idx]:.6f}",
                ]
            )

    # 2) 混淆对统计
    pair_counter = Counter(
        (int(targets[i]), int(preds[i])) for i in wrong
    )
    total_per_class = np.bincount(targets, minlength=len(class_names))
    top_pairs = [
        (int(true_id), int(pred_id), int(count))
        for (true_id, pred_id), count in pair_counter.most_common(args.top_confusions)
    ]
    plot_confusion_pairs(top_pairs, out_dir / "top_confusion_pairs.png", class_names)

    with open(out_dir / "confusion_pairs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["true_label", "pred_label", "count", "pct_of_true_class", "pct_of_class_errors"]
        )
        for true_id, pred_id, count in top_pairs:
            class_errors = total_per_class[true_id] - metrics["confusion_matrix"][true_id, true_id]
            writer.writerow(
                [
                    class_names[true_id],
                    class_names[pred_id],
                    count,
                    f"{count / total_per_class[true_id]:.6f}",
                    f"{count / max(class_errors, 1):.6f}",
                ]
            )

    # 3) 每类错误率与最容易被误判成的类别
    cm = metrics["confusion_matrix"]
    per_class_rows = []
    for class_id, name in enumerate(class_names):
        support = int(cm[class_id].sum())
        errors = int(support - cm[class_id, class_id])
        other = cm[class_id].copy()
        other[class_id] = 0
        confused_id = int(other.argmax()) if errors > 0 else -1
        per_class_rows.append(
            {
                "class": name,
                "support": support,
                "errors": errors,
                "error_rate": errors / max(support, 1),
                "top_confused_as": class_names[confused_id] if confused_id >= 0 else "-",
                "top_confused_count": int(other[confused_id]) if confused_id >= 0 else 0,
            }
        )

    with open(out_dir / "per_class_errors.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)

    summary = {
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "num_samples": metrics["num_samples"],
        "accuracy": metrics["accuracy"],
        "num_errors": int(len(wrong)),
        "error_rate": float(len(wrong) / len(targets)),
        "top3_accuracy": metrics.get("top3_accuracy"),
        "top5_accuracy": metrics.get("top5_accuracy"),
        "top_confusion_pairs": [
            {
                "true": class_names[t],
                "pred": class_names[p],
                "count": int(c),
            }
            for t, p, c in top_pairs
        ],
        "per_class_errors": per_class_rows,
        "output_dir": str(out_dir),
    }
    with open(out_dir / "error_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = [
        f"# {args.split} 误分类分析",
        "",
        f"- 样本数: {metrics['num_samples']}",
        f"- 正确数: {metrics['num_samples'] - len(wrong)}",
        f"- 错误数: {len(wrong)}（错误率 {len(wrong) / len(targets):.2%}）",
        f"- 总准确率: {metrics['accuracy']:.4f}",
        f"- Top-3 / Top-5: {metrics.get('top3_accuracy', 0):.4f} / {metrics.get('top5_accuracy', 0):.4f}",
        "",
        "## 最常见混淆对",
        "",
        "| 真实类别 | 预测类别 | 数量 | 占该类比例 | 占该类错误比例 |",
        "|---|---|---|---|---|",
    ]
    for true_id, pred_id, count in top_pairs:
        class_errors = total_per_class[true_id] - cm[true_id, true_id]
        lines.append(
            f"| {class_names[true_id]} | {class_names[pred_id]} | {count} | "
            f"{count / total_per_class[true_id]:.2%} | {count / max(class_errors, 1):.2%} |"
        )

    lines += [
        "",
        "## 每类错误率",
        "",
        "| 类别 | 样本数 | 错误数 | 错误率 | 最常误判为 | 数量 |",
        "|---|---|---|---|---|---|",
    ]
    for row in sorted(per_class_rows, key=lambda r: r["error_rate"], reverse=True):
        lines.append(
            f"| {row['class']} | {row['support']} | {row['errors']} | "
            f"{row['error_rate']:.2%} | {row['top_confused_as']} | {row['top_confused_count']} |"
        )

    lines += [
        "",
        "## 产物",
        "",
        "- `misclassified_grid.png`：高置信度错例网格",
        "- `misclassified.csv`：全部错例（按置信度降序）",
        "- `top_confusion_pairs.png` / `confusion_pairs.csv`",
        "- `per_class_errors.csv`：每类错误率与主要混淆方向",
        "- `error_summary.json`",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"[analysis] acc={metrics['accuracy']:.4f}  errors={len(wrong)}  "
        f"error_rate={len(wrong) / len(targets):.2%}"
    )
    print("[analysis] top confusion pairs:")
    for true_id, pred_id, count in top_pairs[:8]:
        print(f"  {class_names[true_id]:<12s} -> {class_names[pred_id]:<12s} {count}")
    print(f"[output] {out_dir}")


if __name__ == "__main__":
    main()
