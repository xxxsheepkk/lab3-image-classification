"""训练与评估的核心循环。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


def _autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int = 0,
    amp: bool = False,
    tta: str = "none",
) -> dict[str, Any]:
    """在给定 DataLoader 上评估，返回 loss、accuracy、预测与概率。

    tta="flip" 时对原图与水平翻转图分别预测并平均 softmax 概率。
    """
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    n_batches = len(loader)
    if max_batches and max_batches > 0:
        n_batches = min(n_batches, max_batches)

    pbar = tqdm(loader, total=n_batches, desc="eval", leave=False)
    for step, (inputs, targets) in enumerate(pbar, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with _autocast(device, amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            probs = torch.softmax(outputs.float(), dim=1)
            if tta == "flip":
                flipped = torch.flip(inputs, dims=[3])
                probs = 0.5 * (probs + torch.softmax(model(flipped).float(), dim=1))

        preds = probs.argmax(dim=1)

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (preds == targets).sum().item()

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

        if step >= n_batches:
            break

    if total == 0:
        raise RuntimeError("评估 DataLoader 为空。")

    return {
        "loss": total_loss / total,
        "acc": correct / total,
        "preds": np.concatenate(all_preds),
        "targets": np.concatenate(all_targets),
        "probs": np.concatenate(all_probs),
    }


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 0.0,
    log_interval: int = 100,
    max_batches: int = 0,
    epoch: int = 1,
    epochs: int = 1,
) -> dict[str, float]:
    """训练一个 epoch。max_batches>0 时只跑前若干个 batch（调试/冒烟测试用）。"""
    model.train()
    amp_enabled = scaler is not None and scaler.is_enabled()

    total_loss = 0.0
    total = 0
    correct = 0

    n_batches = len(loader)
    if max_batches and max_batches > 0:
        n_batches = min(n_batches, max_batches)

    pbar = tqdm(
        loader,
        total=n_batches,
        desc=f"train {epoch}/{epochs}",
        leave=False,
    )
    for step, (inputs, targets) in enumerate(pbar, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp_enabled):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (outputs.argmax(dim=1) == targets).sum().item()

        if step % max(1, log_interval) == 0 or step >= n_batches:
            pbar.set_postfix(
                loss=f"{total_loss / max(total, 1):.4f}",
                acc=f"{correct / max(total, 1):.4f}",
            )

        if step >= n_batches:
            break

    return {
        "loss": total_loss / max(total, 1),
        "acc": correct / max(total, 1),
    }
