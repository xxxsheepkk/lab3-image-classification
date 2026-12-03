"""CIFAR-10 数据加载、训练/验证划分与 DataLoader 构建。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .seed import seed_worker

CIFAR10_MEAN = (0.5, 0.5, 0.5)
CIFAR10_STD = (0.5, 0.5, 0.5)


class TransformSubset(Dataset):
    """在原始数据集上按索引取子集，并对图像施加指定 transform。

    原始 CIFAR10 以 transform=None 加载，返回 PIL.Image；
    这样训练集和验证集可以共用同一份内存数据，但使用不同的增强策略。
    """

    def __init__(self, dataset: Dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        image, label = self.dataset[self.indices[index]]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_raw_datasets(cfg: dict[str, Any]) -> tuple[datasets.CIFAR10, datasets.CIFAR10]:
    """下载/加载未做变换的 CIFAR-10 训练集与测试集。"""
    root = cfg["data"]["root"]
    train_raw = datasets.CIFAR10(root=root, train=True, download=True, transform=None)
    test_raw = datasets.CIFAR10(root=root, train=False, download=True, transform=None)
    return train_raw, test_raw


def build_train_transform(cfg: dict[str, Any]) -> transforms.Compose:
    data_cfg = cfg["data"]
    aug = data_cfg.get("augmentation", {})
    mean = data_cfg.get("mean", CIFAR10_MEAN)
    std = data_cfg.get("std", CIFAR10_STD)

    ops: list = []
    if aug.get("random_crop", True):
        ops.append(transforms.RandomCrop(32, padding=int(aug.get("crop_padding", 4))))
    if aug.get("horizontal_flip", True):
        ops.append(transforms.RandomHorizontalFlip())
    if aug.get("color_jitter", False):
        ops.append(
            transforms.ColorJitter(
                brightness=float(aug.get("jitter_brightness", 0.2)),
                contrast=float(aug.get("jitter_contrast", 0.2)),
                saturation=float(aug.get("jitter_saturation", 0.2)),
            )
        )
    if aug.get("rotation", False):
        ops.append(transforms.RandomRotation(int(aug.get("rotation_degrees", 10))))
    if aug.get("randaugment", False):
        ops.append(
            transforms.RandAugment(
                num_ops=int(aug.get("randaugment_num_ops", 2)),
                magnitude=int(aug.get("randaugment_magnitude", 9)),
            )
        )

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])

    if aug.get("random_erasing", False):
        ops.append(transforms.RandomErasing(p=0.5))
    return transforms.Compose(ops)


def build_eval_transform(cfg: dict[str, Any]) -> transforms.Compose:
    data_cfg = cfg["data"]
    mean = data_cfg.get("mean", CIFAR10_MEAN)
    std = data_cfg.get("std", CIFAR10_STD)
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def split_indices(cfg: dict[str, Any], targets) -> tuple[np.ndarray, np.ndarray]:
    """分层划分训练集与验证集。

    数据划分由 ``split_seed`` 控制；多种子实验时固定它，仅改变训练种子。
    若未配置 ``split_seed``，退回使用 ``seed``。
    """
    targets = np.asarray(targets)
    indices = np.arange(len(targets))
    val_size = int(cfg["data"]["val_size"])
    split_seed = int(cfg.get("split_seed", cfg["seed"]))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        stratify=targets,
        random_state=split_seed,
        shuffle=True,
    )
    return train_idx, val_idx


def get_datasets(cfg: dict[str, Any]):
    """返回 (train_set, val_set, test_set, class_names, split_info)。"""
    train_raw, test_raw = load_raw_datasets(cfg)
    train_idx, val_idx = split_indices(cfg, train_raw.targets)

    train_set = TransformSubset(train_raw, train_idx, build_train_transform(cfg))
    val_set = TransformSubset(train_raw, val_idx, build_eval_transform(cfg))
    test_set = TransformSubset(
        test_raw, np.arange(len(test_raw)), build_eval_transform(cfg)
    )

    split_info = {
        "train_size": len(train_set),
        "val_size": len(val_set),
        "test_size": len(test_set),
        "val_indices": val_idx.tolist(),
    }
    return train_set, val_set, test_set, list(train_raw.classes), split_info


def get_dataloaders(cfg: dict[str, Any]):
    data_cfg = cfg["data"]
    train_set, val_set, test_set, class_names, split_info = get_datasets(cfg)

    num_workers = int(data_cfg.get("num_workers", 0))
    common = {
        "batch_size": int(data_cfg.get("batch_size", 128)),
        "num_workers": num_workers,
        "pin_memory": bool(data_cfg.get("pin_memory", True)),
        "worker_init_fn": seed_worker,
        "persistent_workers": num_workers > 0,
    }
    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))

    train_loader = DataLoader(
        train_set, shuffle=True, drop_last=True, generator=generator, **common
    )
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader, test_loader, class_names, split_info


def dataset_channel_stats(dataset: datasets.CIFAR10, max_samples: int = 5000) -> dict:
    """估计数据集的逐通道均值/标准差（默认随机抽 5000 张，避免大内存分配）。"""
    data = np.asarray(dataset.data, dtype=np.uint8)
    rng = np.random.default_rng(42)
    n = min(int(max_samples), len(data))
    idx = rng.choice(len(data), size=n, replace=False)
    sample = data[idx].astype(np.float32) / 255.0
    mean = sample.mean(axis=(0, 1, 2))
    std = sample.std(axis=(0, 1, 2))
    return {
        "num_samples_used": n,
        "mean": [round(float(x), 4) for x in mean],
        "std": [round(float(x), 4) for x in std],
    }
