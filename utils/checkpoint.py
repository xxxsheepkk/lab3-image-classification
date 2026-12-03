"""Checkpoint 保存/加载、CSV 日志与早停。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    cfg: dict[str, Any],
    class_names: list[str],
    metrics: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "config": cfg,
        "class_names": class_names,
        "metrics": metrics,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict[str, Any]:
    # weights_only=False：checkpoint 中包含普通 Python 配置字典
    return torch.load(path, map_location=map_location, weights_only=False)


class CSVLogger:
    """逐 epoch 追加写入 CSV，进程中断也不会丢失已完成的记录。"""

    FIELDS = [
        "epoch",
        "lr",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "epoch_time_sec",
        "is_best",
    ]

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDS)
                writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writerow({k: row.get(k, "") for k in self.FIELDS})


class EarlyStopping:
    """验证准确率不再提升时提前终止训练。"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = "max"):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best: float | None = None
        self.counter = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        if self.best is None:
            self.best = score
            return False

        improved = (
            score > self.best + self.min_delta
            if self.mode == "max"
            else score < self.best - self.min_delta
        )
        if improved:
            self.best = score
            self.counter = 0
        else:
            self.counter += 1
            if self.patience > 0 and self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
