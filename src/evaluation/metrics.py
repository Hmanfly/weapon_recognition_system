from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Explicit allowlist keeps paths and every filename-derived field out of training.
METADATA = ["sample_id", "path", "label", "distance", "direction"]


def scores(truth, predicted, labels=None):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def write_matrix(truth, predicted, labels, directory: Path, key: str):
    directory.mkdir(parents=True, exist_ok=True)
    labels = list(labels)
    matrix = confusion_matrix(truth, predicted, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        directory / f"{key}.csv", index_label="true_label"
    )
    plot_matrix(matrix, labels, directory / f"{key}.png")
    return matrix


def plot_matrix(matrix, labels, output: Path):
    """Rows are true classes. Show raw mistake counts even for large label sets."""
    matrix = np.asarray(matrix)
    n = len(labels)
    total, correct = int(matrix.sum()), int(matrix.trace())
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((name for name in ("Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC",
                                      "Droid Sans Fallback", "SimHei", "Arial Unicode MS")
                    if name in fonts), None)
    family = ["DejaVu Sans", chinese] if chinese else ["DejaVu Sans"]
    names = {
        "beats": "BEATs 冻结版" if chinese else "BEATs Frozen",
        "beats_partial": "BEATs 部分微调" if chinese else "BEATs Partial",
        "beats_full": "BEATs 全参数微调" if chinese else "BEATs Full",
        "beats_optimized": "BEATs 优化版" if chinese else "BEATs Optimized",
    }
    model = names.get(output.stem, output.stem.removesuffix("_confusion").upper().replace("_", " "))
    title = "混淆矩阵" if chinese else "Confusion matrix"
    accuracy = f"{correct / total:.2%}" if total else "—"
    summary = [
        (f"共 {total} 条" if chinese else f"{total} samples", "#495E77"),
        (f"■  正确 {correct}" if chinese else f"■  Correct {correct}", "#17669F"),
        (f"■  误判 {total - correct}" if chinese else f"■  Errors {total - correct}", "#BC400C"),
        (accuracy, "#172842"),
    ]
    ink, muted = "#172842", "#495E77"
    large = n > 12
    # Give rare mistakes their own colour scale, independent of class imbalance.
    colors = np.full((n, n, 4), to_rgba("#F0F4F9"))
    diagonal = np.diag(matrix)
    hit = np.flatnonzero(diagonal)
    strength = np.sqrt(diagonal[hit] / max(1, diagonal.max()))
    colors[hit, hit] = plt.cm.Blues(.35 + .57 * strength)
    misses = (matrix > 0) & ~np.eye(n, dtype=bool)
    for count, color in ((1, "#FFD4A3"), (2, "#FFAB62"), (3, "#CD480F"), (5, "#A22A11")):
        colors[misses & (matrix >= count)] = to_rgba(color)

    figure = plt.figure(figsize=(11, 11.55), facecolor="white")
    try:
        axis = figure.add_axes([.096, .09, .884, .884 / 1.05])
        axis.imshow(colors, interpolation="nearest", origin="upper")
        axis.set_xticks(range(n), labels, rotation=90 if large else 0)
        axis.set_yticks(range(n), labels)
        axis.tick_params(length=0, pad=5, labelsize=11 if large else 13, colors=ink)
        bounds = np.arange(n + 1) - .5
        axis.set_xticks(bounds, minor=True)
        axis.set_yticks(bounds, minor=True)
        axis.tick_params(which="minor", length=0)
        axis.grid(which="minor", color="white", linewidth=1.05)
        axis.spines[:].set_visible(False)
        axis.set_xlabel("预测类别" if chinese else "Predicted class", fontfamily=family,
                        fontsize=14, color=muted, labelpad=7)
        axis.set_ylabel("真实类别" if chinese else "True class", fontfamily=family,
                        fontsize=14, color=muted, labelpad=7)
        for row, col in zip(*np.nonzero(matrix)):
            count = int(matrix[row, col])
            if row == col:
                if large:
                    continue
                color = "white" if colors[row, col, 0] < .45 else ink
            else:
                color = "white" if count >= 3 else "#772602"
            size = min(13, 625 / n / max(1.25, .76 * len(str(count)))) if large else 15
            axis.text(col, row, str(count), ha="center", va="center", color=color,
                      fontsize=size, fontweight="bold")
        figure.text(.096, .967, f"{model}   /   {title}", color=ink, fontsize=18,
                    va="center", fontfamily=family, weight="bold")
        for x, (text, color) in zip((.578, .73, .864, .98), summary):
            figure.text(x, .967, text, ha="right", va="center", fontfamily=family,
                        color=color, fontsize=13, weight="bold" if text == accuracy else "normal")
        figure.savefig(output, dpi=180)
    finally:
        plt.close(figure)


def write_class_report(truth, predicted, labels, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        truth, predicted, labels=list(labels), output_dict=True, zero_division=0
    )
    pd.DataFrame.from_dict({label: report[label] for label in labels}, orient="index").to_csv(
        output, index_label="label"
    )


def load_split(root, name):
    return pd.read_csv(
        root / "data" / "splits" / f"{name}.csv",
        dtype=str,
        keep_default_na=False,
    )
