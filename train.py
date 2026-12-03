"""训练入口：数据加载、训练/验证、日志、checkpoint、早停。

用法：
    python train.py --config configs/baseline.yaml
    python train.py --config configs/baseline.yaml --epochs 10 --lr 0.05
    python train.py --config configs/baseline.yaml --smoke-test
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR, MultiStepLR

from models import build_model
from models.baseline_cnn import count_parameters
from utils.checkpoint import CSVLogger, EarlyStopping, save_checkpoint
from utils.config import apply_overrides, load_config, save_config
from utils.data import get_dataloaders
from utils.engine import evaluate, train_one_epoch
from utils.seed import set_seed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CIFAR-10 图像分类训练")
    parser.add_argument("--config", default="configs/baseline.yaml", help="配置文件路径")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", default=None, choices=["sgd", "adamw", "adam"])
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--color-jitter", action="store_true", help="启用 ColorJitter 增强")
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None, help="指定输出目录（默认自动生成）")
    parser.add_argument("--limit-batches", type=int, default=0, help="每 epoch 仅训练前 N 个 batch")
    parser.add_argument("--limit-val-batches", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="1 epoch + 少量 batch，用于验证流程")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境不可用。")
    return torch.device(name)


def build_optimizer(model: nn.Module, train_cfg: dict):
    name = str(train_cfg.get("optimizer", "sgd")).lower()
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    if name == "sgd":
        return SGD(
            model.parameters(),
            lr=lr,
            momentum=float(train_cfg.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=True,
        )
    if name == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"未知优化器：{name}")


def build_scheduler(optimizer, train_cfg: dict, epochs: int):
    name = str(train_cfg.get("scheduler", "cosine")).lower()
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.0))

    if name == "none":
        return None

    if name == "cosine":
        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return LambdaLR(optimizer, lr_lambda=lr_lambda)

    if name == "step":
        milestones = train_cfg.get("milestones")
        if not milestones:
            milestones = [max(1, int(epochs * 0.5)), max(1, int(epochs * 0.75))]
        return MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    raise ValueError(f"未知学习率调度器：{name}")


def write_run_info(run_dir: Path, cfg: dict, device: torch.device, model: nn.Module) -> None:
    save_config(cfg, run_dir / "resolved_config.yaml")

    env_info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": str(device),
        "seed": int(cfg["seed"]),
        "split_seed": int(cfg.get("split_seed", cfg["seed"])),
    }
    with open(run_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)

    with open(run_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"trainable parameters: {count_parameters(model):,}\n\n")
        f.write(str(model))
        f.write("\n")


def print_class_distribution(train_set, class_names: list[str]) -> None:
    targets = np.asarray(train_set.dataset.targets)[train_set.indices]
    counts = np.bincount(targets, minlength=len(class_names))
    detail = ", ".join(f"{name}:{count}" for name, count in zip(class_names, counts))
    print(f"[data] 训练集类别分布（{len(targets)} 张）：{detail}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.smoke_test:
        args.epochs = 1 if args.epochs is None else args.epochs
        args.limit_batches = max(args.limit_batches, 10)
        args.limit_val_batches = max(args.limit_val_batches, 10)

    overrides = {
        "seed": args.seed,
        "device": args.device,
        "data": {"batch_size": args.batch_size},
        "model": {"dropout": args.dropout},
        "train": {
            "epochs": args.epochs,
            "lr": args.lr,
            "optimizer": args.optimizer,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
        },
    }
    if args.color_jitter:
        overrides["data"]["augmentation"] = {"color_jitter": True}
    cfg = apply_overrides(cfg, overrides)

    seed = int(cfg["seed"])
    set_seed(seed, deterministic=True)

    device = resolve_device(str(cfg.get("device", "auto")))
    epochs = int(cfg["train"]["epochs"])
    train_cfg = cfg["train"]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        run_dir = Path(args.output_dir)
    else:
        mode = "smoke" if args.smoke_test else "run"
        run_dir = Path(cfg["output"]["dir"]) / f"{cfg['experiment_name']}_{mode}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[env] device={device}  epochs={epochs}  seed={seed}")
    if device.type == "cuda":
        print(f"[env] GPU={torch.cuda.get_device_name(0)}  CUDA={torch.version.cuda}")

    train_loader, val_loader, _, class_names, split_info = get_dataloaders(cfg)
    print(
        f"[data] train={split_info['train_size']}  "
        f"val={split_info['val_size']}  test={split_info['test_size']}  "
        f"classes={class_names}"
    )
    print_class_distribution(train_loader.dataset, class_names)

    model = build_model(cfg["model"], num_classes=len(class_names)).to(device)
    write_run_info(run_dir, cfg, device, model)
    print(f"[model] {cfg['model']['name']}  params={count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0))
    )
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg, epochs)

    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp) if amp else None
    grad_clip = float(train_cfg.get("grad_clip", 0.0))

    logger = CSVLogger(run_dir / "history.csv")

    es_cfg = train_cfg.get("early_stopping", {}) or {}
    early_stopping = EarlyStopping(
        patience=int(es_cfg.get("patience", 0)) if es_cfg.get("enabled", False) else 0,
        min_delta=float(es_cfg.get("min_delta", 0.0)),
        mode="max",
    )

    best_val_acc = -1.0
    best_epoch = 0
    last_epoch = 0
    start_time = time.time()

    try:
        for epoch in range(1, epochs + 1):
            last_epoch = epoch
            epoch_start = time.time()
            lr_now = optimizer.param_groups[0]["lr"]

            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler=scaler,
                grad_clip=grad_clip,
                log_interval=int(train_cfg.get("log_interval", 100)),
                max_batches=args.limit_batches,
                epoch=epoch,
                epochs=epochs,
            )
            val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device,
                max_batches=args.limit_val_batches,
                amp=amp,
            )
            if scheduler is not None:
                scheduler.step()

            is_best = val_metrics["acc"] > best_val_acc
            if is_best:
                best_val_acc = val_metrics["acc"]
                best_epoch = epoch
                save_checkpoint(
                    run_dir / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    cfg,
                    class_names,
                    {"val_loss": val_metrics["loss"], "val_acc": val_metrics["acc"]},
                )

            save_checkpoint(
                run_dir / "last.pt",
                model,
                optimizer,
                epoch,
                cfg,
                class_names,
                {"val_loss": val_metrics["loss"], "val_acc": val_metrics["acc"]},
            )

            epoch_time = time.time() - epoch_start
            logger.log(
                {
                    "epoch": epoch,
                    "lr": f"{lr_now:.6g}",
                    "train_loss": f"{train_metrics['loss']:.6f}",
                    "train_acc": f"{train_metrics['acc']:.6f}",
                    "val_loss": f"{val_metrics['loss']:.6f}",
                    "val_acc": f"{val_metrics['acc']:.6f}",
                    "epoch_time_sec": f"{epoch_time:.2f}",
                    "is_best": int(is_best),
                }
            )
            print(
                f"[epoch {epoch:03d}/{epochs:03d}] "
                f"lr={lr_now:.4g}  "
                f"train_loss={train_metrics['loss']:.4f}  train_acc={train_metrics['acc']:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  val_acc={val_metrics['acc']:.4f}  "
                f"time={epoch_time:.1f}s"
            )

            if early_stopping.step(val_metrics["acc"]):
                print(
                    f"[early-stop] 验证准确率连续 {early_stopping.patience} 个 epoch 未提升，提前结束。"
                )
                break
    except KeyboardInterrupt:
        print("\n[interrupt] 训练被中断，已保存 last.pt。")
        save_checkpoint(
            run_dir / "last.pt",
            model,
            optimizer,
            last_epoch,
            cfg,
            class_names,
            {"val_loss": float("nan"), "val_acc": best_val_acc},
        )

    total_time = time.time() - start_time
    print(
        f"[done] best_val_acc={best_val_acc:.4f} @ epoch {best_epoch}  "
        f"total_time={total_time / 60:.1f} min"
    )
    print(f"[done] 输出目录：{run_dir}")

    try:
        from utils.plot import plot_history

        plot_history(run_dir / "history.csv", run_dir / "training_curves.png")
        print(f"[plot] 训练曲线已保存：{run_dir / 'training_curves.png'}")
    except Exception as exc:  # 绘图失败不应影响训练结果
        print(f"[warn] 训练曲线绘制失败：{exc}")


if __name__ == "__main__":
    main()
