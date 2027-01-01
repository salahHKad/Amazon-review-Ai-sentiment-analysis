"""Metrics and plots implemented without scikit-learn."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CLASSES = ["negative", "neutral", "positive"]


def confusion_matrix(true: list[int], pred: list[int], num_classes: int = 3) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for actual, guessed in zip(true, pred):
        matrix[int(actual), int(guessed)] += 1
    return matrix


def scores(matrix: np.ndarray) -> dict:
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    per_class = []
    for index in range(matrix.shape[0]):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "precision": precision, "recall": recall, "f1": f1,
            "support": int(matrix[index, :].sum()),
        })
    return {
        "accuracy": accuracy,
        "macro_precision": sum(x["precision"] for x in per_class) / len(per_class),
        "macro_recall": sum(x["recall"] for x in per_class) / len(per_class),
        "macro_f1": sum(x["f1"] for x in per_class) / len(per_class),
        "per_class": per_class,
    }


def report(title: str, matrix: np.ndarray) -> str:
    result = scores(matrix)
    lines = [
        f"=== {title} ===",
        f"Accuracy:       {result['accuracy']:.4f}",
        f"Macro precision: {result['macro_precision']:.4f}",
        f"Macro recall:    {result['macro_recall']:.4f}",
        f"Macro F1:        {result['macro_f1']:.4f}",
        "",
        f"{'Class':<12}{'Precision':>12}{'Recall':>12}{'F1':>10}{'Support':>11}",
    ]
    for name, item in zip(CLASSES, result["per_class"]):
        lines.append(
            f"{name:<12}{item['precision']:>12.4f}{item['recall']:>12.4f}"
            f"{item['f1']:>10.4f}{item['support']:>11}"
        )
    lines += ["", "Confusion matrix (rows = true, columns = predicted):",
              "             " + " ".join(f"{name:>10}" for name in CLASSES)]
    for name, row in zip(CLASSES, matrix):
        lines.append(f"{name:>12} " + " ".join(f"{int(value):>10}" for value in row))
    return "\n".join(lines)


def plot_confusion(matrix: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(3), yticks=range(3),
        xticklabels=CLASSES, yticklabels=CLASSES,
        xlabel="Predicted", ylabel="Actual", title=title,
    )
    for row in range(3):
        for col in range(3):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(history: list[dict], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [r["train_loss"] for r in history], label="Training")
    axes[0].plot(epochs, [r["val_loss"] for r in history], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Weighted cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, [r["train_macro_f1"] for r in history], label="Training")
    axes[1].plot(epochs, [r["val_macro_f1"] for r in history], label="Validation")
    axes[1].set(title="Macro F1", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
