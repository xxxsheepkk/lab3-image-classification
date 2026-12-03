"""汇总多个训练目录的 history.csv / resolved_config.yaml，生成对比表。

用法：
    python tools/summarize_runs.py outputs/stage3_tuning/* --output outputs/stage3_tuning/summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def describe_augmentation(cfg: dict) -> str:
    aug = cfg.get("data", {}).get("augmentation", {})
    parts = []
    if aug.get("random_crop", False):
        parts.append(f"crop{aug.get('crop_padding', 4)}")
    if aug.get("horizontal_flip", False):
        parts.append("flip")
    if aug.get("color_jitter", False):
        parts.append("jitter")
    if aug.get("rotation", False):
        parts.append(f"rot{aug.get('rotation_degrees', 10)}")
    if aug.get("random_erasing", False):
        parts.append("erase")
    return "+".join(parts) if parts else "none"


def read_params(model_summary: Path) -> str:
    if not model_summary.exists():
        return "-"
    text = model_summary.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"trainable parameters:\s*([\d,]+)", text)
    return match.group(1) if match else "-"


def read_eval_accuracy(run_dir: Path, eval_name: str) -> float | None:
    path = run_dir / eval_name / "metrics.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return float(json.load(f)["accuracy"])


def summarize_run(run_dir: Path) -> dict | None:
    history_path = run_dir / "history.csv"
    config_path = run_dir / "resolved_config.yaml"
    if not history_path.exists() or not config_path.exists():
        return None

    with open(history_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    best = max(rows, key=lambda r: float(r["val_acc"]))
    final = rows[-1]
    total_time = sum(float(r.get("epoch_time_sec", 0) or 0) for r in rows)
    train_cfg = cfg.get("train", {})

    return {
        "run": run_dir.name,
        "optimizer": train_cfg.get("optimizer", "-"),
        "lr": train_cfg.get("lr", "-"),
        "weight_decay": train_cfg.get("weight_decay", "-"),
        "batch_size": cfg.get("data", {}).get("batch_size", "-"),
        "augmentation": describe_augmentation(cfg),
        "epochs": len(rows),
        "best_epoch": int(best["epoch"]),
        "best_val_acc": float(best["val_acc"]),
        "final_val_acc": float(final["val_acc"]),
        "train_time_min": total_time / 60.0,
        "params": read_params(run_dir / "model_summary.txt"),
        "test_acc": read_eval_accuracy(run_dir, "eval_test"),
        "test_acc_tta": read_eval_accuracy(run_dir, "eval_test_tta"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总训练实验")
    parser.add_argument("runs", nargs="+", help="训练输出目录")
    parser.add_argument("--output", default=None, help="写出 markdown 汇总表")
    args = parser.parse_args()

    summaries = []
    for run in args.runs:
        item = summarize_run(Path(run))
        if item is None:
            print(f"[skip] {run}: 缺少 history.csv 或 resolved_config.yaml")
            continue
        summaries.append(item)

    if not summaries:
        raise SystemExit("没有可汇总的运行目录。")

    summaries.sort(key=lambda x: x["best_val_acc"], reverse=True)
    headers = [
        "run",
        "optimizer",
        "lr",
        "weight_decay",
        "batch_size",
        "augmentation",
        "epochs",
        "best_epoch",
        "best_val_acc",
        "final_val_acc",
        "train_time_min",
        "params",
        "test_acc",
        "test_acc_tta",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for item in summaries:
        values = []
        for h in headers:
            v = item[h]
            if h in {"best_val_acc", "final_val_acc"}:
                v = f"{v:.4f}"
            elif h == "train_time_min":
                v = f"{v:.1f}"
            elif h in {"test_acc", "test_acc_tta"}:
                v = "-" if v is None else f"{v:.4f}"
            values.append(str(v))
        lines.append("| " + " | ".join(values) + " |")

    table = "\n".join(lines)
    print(table)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n", encoding="utf-8")
        print(f"\n[output] {out}")


if __name__ == "__main__":
    main()
