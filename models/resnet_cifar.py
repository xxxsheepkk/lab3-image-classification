"""适配 CIFAR-10 32x32 输入的 ResNet18。

改动：
- 首层 7x7 stride 2 卷积 → 3x3 stride 1 卷积（padding=1）
- 去掉 maxpool，保留 32x32 空间分辨率更久
- 分类头替换为 num_classes
- 可选加载 ImageNet 预训练权重（会重新初始化新的 conv1 与 fc）
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNetCIFAR(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        # CIFAR 适配：小卷积核、无 maxpool
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        in_features = net.fc.in_features
        net.fc = nn.Linear(in_features, num_classes)

        # 新初始化的层：conv1 与 fc
        nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(net.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(net.fc.bias)

        self.net = net

    def forward(self, x):
        return self.net(x)
