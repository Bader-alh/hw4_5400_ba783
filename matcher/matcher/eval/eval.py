"""Classification metrics and training threshold selection."""

import numpy as np
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support


def metrics(results):
    """Return precision, recall and F1 from a (labels, predictions) pair."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        *results, average="binary", zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(results, metric):
    """Return one metric given a (labels, predictions) pair and its name."""
    key = metric.lower().replace("-", "")
    if key not in {"precision", "recall", "f1"}:
        raise ValueError("metric must be precision, recall or F-1")
    return metrics(results)[key]


def threshold_curve(labels, scores):
    """Find the training F1 maximum, using the higher threshold for ties."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    #the last precision/recall point doesn't have an actual threshold
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total != 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return thresholds, precision, recall, thresholds[best]


def save_threshold_plot(algorithm, curve, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    thresholds, precision, recall, best = curve
    fig = Figure(figsize=(7, 4))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot(thresholds, precision, label="Precision", color="#175f9a")
    ax.plot(thresholds, recall, label="Recall", color="#b53f26")
    ax.axvline(best, linestyle="--", color="#4c525a", label=f"Selected threshold ({best:.4f})")
    ax.set(
        xlim=(-0.01, 1.01), ylim=(-0.02, 1.02), xlabel="Similarity threshold", ylabel="Score",
        title=f"{algorithm} precision and recall on training pairs",
    )
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
