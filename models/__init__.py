"""模型工厂。后续对比实验可在此注册 resnet18 / mobilenet_v3 等。"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .baseline_cnn import BaselineCNN
from .resnet_cifar import ResNetCIFAR


def build_model(model_cfg: dict[str, Any], num_classes: int) -> nn.Module:
    name = str(model_cfg.get("name", "baseline_cnn")).lower()

    if name in {"baseline_cnn", "baseline", "simple_cnn"}:
        return BaselineCNN(
            num_classes=num_classes,
            width=float(model_cfg.get("width", 1.0)),
            dropout=float(model_cfg.get("dropout", 0.3)),
        )

    if name in {"resnet18", "resnet18_cifar", "resnet_cifar"}:
        return ResNetCIFAR(
            num_classes=num_classes,
            pretrained=bool(model_cfg.get("pretrained", False)),
        )

    raise ValueError(f"未知模型：{name}（已实现 baseline_cnn / resnet18）")
