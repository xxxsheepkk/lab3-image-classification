"""分类指标：总体/每类准确率、混淆矩阵、classification report。"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def topk_accuracy(probs: np.ndarray, targets: np.ndarray, k: int) -> float:
    """Top-k 准确率：真实类别出现在概率最高的 k 个预测中。"""
    probs = np.asarray(probs)
    targets = np.asarray(targets)
    k = min(int(k), probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    hits = [int(target) in row for target, row in zip(targets, topk)]
    return float(np.mean(hits))


def compute_metrics(
    targets: np.ndarray,
    preds: np.ndarray,
    class_names: list[str],
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    num_classes = len(class_names)
    labels = list(range(num_classes))

    cm = confusion_matrix(targets, preds, labels=labels)
    row_sums = cm.sum(axis=1)
    per_class_acc = np.divide(
        np.diag(cm),
        row_sums,
        out=np.zeros(num_classes, dtype=np.float64),
        where=row_sums > 0,
    )

    report = classification_report(
        targets,
        preds,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
        digits=4,
    )

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(targets, preds)),
        "per_class_accuracy": {
            name: float(per_class_acc[i]) for i, name in enumerate(class_names)
        },
        "per_class_precision": {
            name: float(report[name]["precision"]) for name in class_names
        },
        "per_class_recall": {
            name: float(report[name]["recall"]) for name in class_names
        },
        "per_class_f1": {
            name: float(report[name]["f1-score"]) for name in class_names
        },
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "confusion_matrix": cm,
        "report": report,
        "num_samples": int(len(targets)),
        "num_classes": num_classes,
    }

    if probs is not None:
        metrics["top3_accuracy"] = topk_accuracy(probs, targets, 3)
        metrics["top5_accuracy"] = topk_accuracy(probs, targets, 5)
    return metrics


def report_to_rows(report: dict[str, Any], class_names: list[str]) -> list[list]:
    """把 classification_report 转为可写 CSV 的行。"""
    rows = []
    for name in class_names:
        item = report[name]
        rows.append(
            [
                name,
                item["precision"],
                item["recall"],
                item["f1-score"],
                int(item["support"]),
            ]
        )
    for key in ("macro avg", "weighted avg"):
        item = report[key]
        rows.append(
            [
                key,
                item["precision"],
                item["recall"],
                item["f1-score"],
                int(item["support"]),
            ]
        )
    return rows
