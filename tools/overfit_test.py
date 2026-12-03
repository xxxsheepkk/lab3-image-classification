"""小样本过拟合自检：验证模型、损失函数与优化器是否能正常学习。

做法：从训练集中分层抽取 N 张图片（不触碰测试集），关闭数据增强，
在固定子集上训练若干 step。若实现正确，训练准确率应能接近 100%。

用法：
    python tools/overfit_test.py --config configs/baseline.yaml
    python tools/overfit_test.py --num-samples 1000 --steps 300 --lr 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import build_model
from models.baseline_cnn import count_parameters
from utils.config import load_config, save_config
from utils.data import TransformSubset, build_eval_transform, get_datasets
from utils.seed import set_seed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="小样本过拟合自检")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--num-samples", type=int, default=1000, help="抽样子集大小")
    parser.add_argument("--steps", type=int, default=500, help="优化器更新步数")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--min-acc", type=float, default=0.99, help="判定通过的最低训练准确率")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/overfit_sanity")
    return parser.parse_args()


def resolve_device(name: str | None) -> torch.device:
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境不可用。")
    return torch.device(name)


@torch.no_grad()
def evaluate_quiet(model, loader, criterion, device, amp: bool) -> dict:
    """在固定子集上评估（不打印进度条，避免自检日志被 tqdm 淹没）。"""
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        bs = targets.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (outputs.argmax(dim=1) == targets).sum().item()
    return {"loss": total_loss / max(total, 1), "acc": correct / max(total, 1)}


def stratified_subset(cfg: dict, num_samples: int, seed: int):
    """从训练集（不含验证集/测试集）中分层抽取 num_samples 张。"""
    train_set, _, _, class_names, _ = get_datasets(cfg)
    raw = train_set.dataset
    train_indices = np.asarray(train_set.indices)
    targets = np.asarray(raw.targets)[train_indices]

    if num_samples >= len(train_indices):
        chosen = train_indices
    else:
        chosen, _ = train_test_split(
            train_indices,
            train_size=num_samples,
            stratify=targets,
            random_state=seed,
            shuffle=True,
        )
    subset = TransformSubset(raw, chosen, build_eval_transform(cfg))
    return subset, list(class_names)


def plot_curves(history: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    steps = [row["step"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(steps, [row["train_loss"] for row in history], label="训练 loss")
    axes[0].plot(steps, [row["eval_loss"] for row in history], label="子集 eval loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("过拟合自检：损失")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, [row["eval_acc"] for row in history], label="子集准确率")
    axes[1].axhline(0.99, color="tab:red", linestyle="--", linewidth=1, label="99%")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("过拟合自检：准确率")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(args.seed)
    set_seed(seed, deterministic=True)
    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subset, class_names = stratified_subset(cfg, int(args.num_samples), seed)
    n = len(subset)
    if n < len(class_names):
        raise ValueError(f"子集太小（{n}），无法覆盖 {len(class_names)} 个类别。")

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        subset,
        batch_size=min(int(args.batch_size), n),
        shuffle=True,
        num_workers=0,
        drop_last=False,
        generator=generator,
    )
    eval_loader = DataLoader(
        subset,
        batch_size=min(int(args.batch_size), n),
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    model = build_model(cfg["model"], num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = SGD(
        model.parameters(),
        lr=float(args.lr),
        momentum=0.9,
        weight_decay=float(args.weight_decay),
        nesterov=True,
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp) if amp else None
    grad_clip = float(cfg.get("train", {}).get("grad_clip", 0.0))

    total_steps = int(args.steps)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return (step_idx + 1) / warmup_steps
        progress = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    print(f"[setup] device={device}  samples={n}  steps={args.steps}  "
          f"batch={train_loader.batch_size}  lr={args.lr}  params={count_parameters(model):,}")
    print(f"[setup] 子集仅来自训练划分，未使用验证集/测试集；已关闭数据增强。")

    history: list[dict] = []
    best_eval_acc = -1.0
    start = time.time()
    step = 0
    running_loss = 0.0
    running_total = 0
    running_correct = 0

    while step < int(args.steps):
        for inputs, targets in train_loader:
            if step >= int(args.steps):
                break
            model.train()
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            scheduler.step()

            step += 1
            bs = targets.size(0)
            running_loss += loss.item() * bs
            running_total += bs
            running_correct += (outputs.argmax(dim=1) == targets).sum().item()

            should_eval = step % max(1, int(args.eval_interval)) == 0 or step == int(args.steps)
            if should_eval:
                result = evaluate_quiet(model, eval_loader, criterion, device, amp=amp)
                best_eval_acc = max(best_eval_acc, result["acc"])
                row = {
                    "step": step,
                    "train_loss": running_loss / max(running_total, 1),
                    "train_acc": running_correct / max(running_total, 1),
                    "eval_loss": result["loss"],
                    "eval_acc": result["acc"],
                }
                history.append(row)
                print(
                    f"[step {step:04d}] train_loss={row['train_loss']:.4f}  "
                    f"train_acc={row['train_acc']:.4f}  "
                    f"eval_loss={row['eval_loss']:.4f}  eval_acc={row['eval_acc']:.4f}"
                )

    final = history[-1]
    passed = bool(final["eval_acc"] >= float(args.min_acc))
    elapsed = time.time() - start

    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "train_loss", "train_acc", "eval_loss", "eval_acc"]
        )
        writer.writeheader()
        writer.writerows(history)

    save_config(cfg, out_dir / "resolved_config.yaml")
    summary = {
        "purpose": "小样本过拟合自检（仅使用训练划分，关闭数据增强）",
        "device": str(device),
        "num_samples": n,
        "steps": int(args.steps),
        "batch_size": int(train_loader.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "seed": seed,
        "trainable_parameters": count_parameters(model),
        "final_train_acc": final["train_acc"],
        "final_eval_acc": final["eval_acc"],
        "best_eval_acc": best_eval_acc,
        "min_required_acc": float(args.min_acc),
        "passed": passed,
        "elapsed_sec": round(elapsed, 2),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    try:
        plot_curves(history, out_dir / "overfit_curves.png")
    except Exception as exc:  # 绘图失败不影响自检结论
        print(f"[warn] 曲线绘制失败：{exc}")

    print(f"[done] final_eval_acc={final['eval_acc']:.4f}  "
          f"best_eval_acc={best_eval_acc:.4f}  threshold={args.min_acc:.2f}  "
          f"elapsed={elapsed:.1f}s")
    print(f"[done] {'PASS' if passed else 'FAIL'}  output={out_dir}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
