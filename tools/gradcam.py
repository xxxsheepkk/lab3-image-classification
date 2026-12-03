"""Grad-CAM 可视化：展示模型在正确/错误样本上的关注区域。

用法：
    python tools/gradcam.py --checkpoint outputs/stage3_tuning/colorjitter50/best.pt
    python tools/gradcam.py --checkpoint .../best.pt --num-correct 3 --num-errors 3
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import build_model
from utils.checkpoint import load_checkpoint
from utils.config import apply_overrides
from utils.data import get_datasets
from utils.engine import evaluate
from utils.plot import plt
from utils.seed import set_seed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class GradCAM:
    """对指定卷积层计算 Grad-CAM。"""

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.layer = layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def __call__(self, image: torch.Tensor, class_id: int):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        score = logits[0, class_id]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("未捕获到梯度，请检查目标层。")

        act = self.activations[0]
        grad = self.gradients[0]
        weights = grad.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * act).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(
            cam[None, None], size=(32, 32), mode="bilinear", align_corners=False
        )[0, 0]
        return cam.detach().cpu().numpy(), logits.detach()

    def close(self):
        self._handle.remove()


def find_last_conv(model: nn.Module) -> nn.Conv2d:
    last = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last = module
    if last is None:
        raise RuntimeError("模型中未找到卷积层。")
    return last


def pick_diverse(indices, scores, labels, k: int) -> list[int]:
    """按置信度降序挑选，并尽量保证类别多样。"""
    if k <= 0 or len(indices) == 0:
        return []
    order = indices[np.argsort(-scores[indices])]
    chosen: list[int] = []
    seen: set[int] = set()
    for idx in order:
        class_id = int(labels[int(idx)])
        if class_id in seen:
            continue
        chosen.append(int(idx))
        seen.add(class_id)
        if len(chosen) == k:
            return chosen
    for idx in order:
        if int(idx) not in chosen:
            chosen.append(int(idx))
        if len(chosen) == k:
            break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM 可视化")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-correct", type=int, default=3)
    parser.add_argument("--num-errors", type=int, default=3)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 cuda，但当前环境不可用。")

    ckpt_path = Path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    cfg = apply_overrides(ckpt["config"], {"data": {"batch_size": 256}})
    set_seed(int(cfg["seed"]), deterministic=True)

    _, val_set, test_set, class_names, _ = get_datasets(cfg)
    dataset = test_set if args.split == "test" else val_set
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

    model = build_model(cfg["model"], num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    criterion = nn.CrossEntropyLoss()

    result = evaluate(model, loader, criterion, device, amp=False)
    targets, preds, probs = result["targets"], result["preds"], result["probs"]
    confidences = probs[np.arange(len(preds)), preds]

    correct_idx = np.where(preds == targets)[0]
    wrong_idx = np.where(preds != targets)[0]

    correct_sel = pick_diverse(correct_idx, confidences, targets, args.num_correct)
    wrong_sel = pick_diverse(wrong_idx, confidences, targets, args.num_errors)
    selected = [(idx, True) for idx in correct_sel] + [(idx, False) for idx in wrong_sel]

    cam = GradCAM(model, find_last_conv(model))
    rows = []
    for idx, is_correct in selected:
        image, _ = dataset[int(idx)]
        image = image.unsqueeze(0).to(device)
        pred_id = int(preds[int(idx)])
        cam_map, _ = cam(image, pred_id)
        rows.append(
            {
                "index": int(idx),
                "cifar_index": int(dataset.indices[int(idx)]),
                "true": class_names[int(targets[int(idx)])],
                "pred": class_names[pred_id],
                "confidence": float(confidences[int(idx)]),
                "correct": bool(is_correct),
                "cam": cam_map,
            }
        )
    cam.close()

    out_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent / f"gradcam_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(rows)
    per_row = 2
    grid_rows = (n + per_row - 1) // per_row
    fig, axes = plt.subplots(
        grid_rows, per_row * 2, figsize=(12.0, max(3.0 * grid_rows, 3.2))
    )
    axes = np.atleast_2d(axes)
    for k, item in enumerate(rows):
        row = k // per_row
        col = (k % per_row) * 2
        idx = item["index"]
        raw_image, _ = dataset.dataset[dataset.indices[idx]]
        raw_image = np.asarray(raw_image)

        ax_orig, ax_cam = axes[row, col], axes[row, col + 1]
        ax_orig.imshow(raw_image)
        ax_orig.axis("off")
        ax_orig.set_title(
            f"{'正确' if item['correct'] else '错误'}: "
            f"{item['true']} → {item['pred']} ({item['confidence']:.2f})",
            fontsize=8,
            color="tab:green" if item["correct"] else "tab:red",
        )

        ax_cam.imshow(raw_image)
        ax_cam.imshow(item["cam"], cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
        ax_cam.axis("off")
        if k == 0:
            ax_orig.text(
                0.5, -0.08, "原图", transform=ax_orig.transAxes,
                ha="center", va="top", fontsize=10,
            )
            ax_cam.text(
                0.5, -0.08, "Grad-CAM", transform=ax_cam.transAxes,
                ha="center", va="top", fontsize=10,
            )

    for k in range(n, grid_rows * per_row):
        row = k // per_row
        col = (k % per_row) * 2
        axes[row, col].axis("off")
        axes[row, col + 1].axis("off")

    fig.suptitle("Grad-CAM：模型关注区域", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_dir / "gradcam_grid.png", bbox_inches="tight")
    plt.close(fig)

    with open(out_dir / "gradcam_metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["index", "cifar_index", "true", "pred", "confidence", "correct"]
        )
        writer.writeheader()
        for item in rows:
            writer.writerow({k: item[k] for k in writer.fieldnames})

    print(f"[gradcam] 目标层: {find_last_conv(model).__class__.__name__} 样本数={n}")
    for item in rows:
        print(
            f"  {'✓' if item['correct'] else '✗'} {item['true']:<12s} -> "
            f"{item['pred']:<12s} conf={item['confidence']:.3f} idx={item['index']}"
        )
    print(f"[output] {out_dir}")


if __name__ == "__main__":
    main()
