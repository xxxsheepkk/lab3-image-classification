"""在验证集/测试集上评估 checkpoint，输出指标、混淆矩阵与图表。

用法：
    python evaluate.py --checkpoint outputs/baseline_cnn_run_xxx/best.pt
    python evaluate.py --checkpoint outputs/.../best.pt --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import build_model
from utils.checkpoint import load_checkpoint
from utils.config import apply_overrides, load_config
from utils.data import get_datasets
from utils.engine import evaluate
from utils.metrics import compute_metrics, report_to_rows
from utils.plot import plot_class_accuracy, plot_confusion_matrix
from utils.seed import set_seed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 模型评估")
    parser.add_argument("--checkpoint", required=True, help="best.pt / last.pt 路径")
    parser.add_argument("--config", default=None, help="可选：覆盖 checkpoint 中的配置")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--tta", default="none", choices=["none", "flip"], help="测试时增强")
    return parser.parse_args()


def resolve_device(name: str | None) -> torch.device:
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境不可用。")
    return torch.device(name)


def write_summary(
    out_dir: Path,
    overall: dict,
    metrics: dict,
    class_names: list[str],
    split_name: str,
) -> None:
    """写一份可直接用于报告的 Markdown 评估摘要。"""
    lines = [
        f"# {split_name}正式评估摘要",
        "",
        f"- checkpoint: `{overall['checkpoint']}`（epoch {overall['checkpoint_epoch']}）",
        f"- TTA: {overall.get('tta', 'none')}",
        f"- 样本数: {overall['num_samples']}",
        f"- 总准确率: {overall['accuracy']:.4f}",
        f"- Top-3 准确率: {metrics.get('top3_accuracy', float('nan')):.4f}",
        f"- Top-5 准确率: {metrics.get('top5_accuracy', float('nan')):.4f}",
        f"- Macro-F1: {overall['macro_f1']:.4f}",
        f"- Weighted-F1: {overall['weighted_f1']:.4f}",
        "",
        "## 每类指标",
        "",
        "| 类别 | Accuracy | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|---|",
    ]
    for name in class_names:
        item = metrics["report"][name]
        lines.append(
            f"| {name} | {metrics['per_class_accuracy'][name]:.4f} | "
            f"{item['precision']:.4f} | {item['recall']:.4f} | "
            f"{item['f1-score']:.4f} | {int(item['support'])} |"
        )

    lines += [
        "",
        "## 产物",
        "",
        "- `metrics.json`：完整指标与混淆矩阵",
        "- `classification_report.csv`：每类 precision/recall/F1",
        "- `confusion_matrix.csv` / `confusion_matrix_normalized.csv`",
        "- `confusion_matrix.png` / `class_accuracy.png`",
        "- `predictions.csv`：逐样本真实/预测标签与置信度",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint 不存在：{ckpt_path}")

    device = resolve_device(args.device)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    cfg = load_config(args.config) if args.config else ckpt["config"]
    cfg = apply_overrides(
        cfg,
        {"data": {"batch_size": args.batch_size}},
    )
    set_seed(int(cfg["seed"]), deterministic=True)

    _, val_set, test_set, class_names, split_info = get_datasets(cfg)
    dataset = test_set if args.split == "test" else val_set
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["data"].get("batch_size", 128)),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 0)),
        pin_memory=bool(cfg["data"].get("pin_memory", True)),
    )

    model = build_model(cfg["model"], num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg["train"].get("label_smoothing", 0.0)))
    amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    split_name = "测试集" if args.split == "test" else "验证集"
    print(
        f"[eval] checkpoint={ckpt_path}  epoch={ckpt.get('epoch')}  "
        f"split={args.split}  dataset={len(dataset)}  device={device}"
    )

    result = evaluate(
        model,
        loader,
        criterion,
        device,
        max_batches=args.limit_batches,
        amp=amp,
        tta=args.tta,
    )
    metrics = compute_metrics(
        result["targets"], result["preds"], class_names, probs=result["probs"]
    )

    out_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent / f"eval_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "split": args.split,
        "tta": args.tta,
        "num_samples": metrics["num_samples"],
        "accuracy": metrics["accuracy"],
        "top3_accuracy": metrics.get("top3_accuracy"),
        "top5_accuracy": metrics.get("top5_accuracy"),
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "per_class_accuracy": metrics["per_class_accuracy"],
        "per_class_precision": metrics["per_class_precision"],
        "per_class_recall": metrics["per_class_recall"],
        "per_class_f1": metrics["per_class_f1"],
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
        "class_names": class_names,
        "split_info": {
            "train_size": split_info["train_size"],
            "val_size": split_info["val_size"],
            "test_size": split_info["test_size"],
        },
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    with open(out_dir / "classification_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        writer.writerows(report_to_rows(metrics["report"], class_names))

    np.savetxt(
        out_dir / "confusion_matrix.csv",
        metrics["confusion_matrix"],
        delimiter=",",
        fmt="%d",
    )
    row_sums = metrics["confusion_matrix"].sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        metrics["confusion_matrix"],
        row_sums,
        out=np.zeros_like(metrics["confusion_matrix"], dtype=np.float64),
        where=row_sums > 0,
    )
    np.savetxt(out_dir / "confusion_matrix_normalized.csv", cm_norm, delimiter=",", fmt="%.6f")

    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "true_label", "pred_label", "confidence", "correct"])
        for i, (target, pred) in enumerate(zip(result["targets"], result["preds"])):
            confidence = float(result["probs"][i, pred])
            writer.writerow(
                [
                    i,
                    class_names[int(target)],
                    class_names[int(pred)],
                    f"{confidence:.6f}",
                    int(target == pred),
                ]
            )

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        out_dir / "confusion_matrix.png",
        title=f"{split_name}混淆矩阵（按真实类别归一化）",
    )
    plot_class_accuracy(
        metrics["per_class_accuracy"],
        out_dir / "class_accuracy.png",
        title=f"{split_name}每类准确率",
    )
    write_summary(out_dir, overall, metrics, class_names, split_name)

    print(f"[result] {split_name}样本数 = {metrics['num_samples']}")
    print(f"[result] {split_name} accuracy = {metrics['accuracy']:.4f}")
    print(
        f"[result] top-3 = {metrics.get('top3_accuracy', float('nan')):.4f}  "
        f"top-5 = {metrics.get('top5_accuracy', float('nan')):.4f}"
    )
    print(f"[result] macro-F1 = {metrics['macro_f1']:.4f}  weighted-F1 = {metrics['weighted_f1']:.4f}")
    for name in class_names:
        print(f"  {name:<12s} acc={metrics['per_class_accuracy'][name]:.4f}")
    print(f"[output] {out_dir}")


if __name__ == "__main__":
    main()
