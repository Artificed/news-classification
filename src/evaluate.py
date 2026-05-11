"""Evaluate BBC news classification models.

Usage:
    python src/evaluate.py --model bilstm
    python src/evaluate.py --model distilbert
    python src/evaluate.py --compare
"""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "fontconfig"))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from baseline import run_baseline
from dataset import make_loaders, prepare_data
from models import get_device, load_checkpoint, require_torch


MODEL_NAMES = ("bilstm", "distilbert")
SEEDS = (42, 43, 44)


def model_dirs(results_dir, model_name, create=False):
    """Return standard artifact directories for one model."""
    root = Path(results_dir) / "models" / model_name
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "tuning": root / "tuning",
        "logs": root / "logs",
        "plots": root / "plots",
        "metrics": root / "metrics",
    }
    if create:
        for path in dirs.values():
            path.mkdir(parents=True, exist_ok=True)
    return dirs


def comparison_dir(results_dir, create=False):
    """Return the comparison artifact directory."""
    path = Path(results_dir) / "comparisons"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def batch_to_device(batch, device):
    """Move tensor values in a batch dict to device."""
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def get_logits(model_name, model, batch):
    """Run a model and return logits regardless of wrapper type."""
    if model_name == "bilstm":
        return model(batch["input_ids"], batch.get("length"))

    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    return output.logits


def label_names_from_map(label_map):
    """Return label names ordered by encoded id."""
    return [label for label, _ in sorted(label_map.items(), key=lambda item: item[1])]


def compute_metrics(y_true, y_pred):
    """Compute shared multiclass metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def aggregate_metric_dicts(metric_dicts):
    """Aggregate a list of metric dictionaries as mean and std."""
    keys = metric_dicts[0].keys()
    return {
        key: {
            "mean": float(np.mean([m[key] for m in metric_dicts])),
            "std": float(np.std([m[key] for m in metric_dicts])),
        }
        for key in keys
    }


def majority_vote(seed_predictions):
    """Majority vote predictions across seed runs."""
    stacked = np.asarray(seed_predictions)
    voted = []
    for col in stacked.T:
        voted.append(Counter(col.tolist()).most_common(1)[0][0])
    return np.asarray(voted, dtype=int)


def get_predictions(model_name, model, loader, device):
    """Run inference for one checkpoint."""
    import torch

    model.eval()
    preds = []
    targets = []
    source_indices = []

    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            logits = get_logits(model_name, model, batch)
            preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
            targets.extend(batch["label"].detach().cpu().tolist())
            source_indices.extend(batch["source_index"].detach().cpu().tolist())

    return np.asarray(targets), np.asarray(preds), source_indices


def add_confusion_matrix_labels(ax, cm):
    """Draw confusion matrix counts explicitly on every heatmap cell."""
    threshold = cm.max() / 2.0 if cm.size else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            value = int(cm[row, col])
            color = "white" if value > threshold else "#222222"
            ax.text(
                col + 0.5,
                row + 0.5,
                f"{value:d}",
                ha="center",
                va="center",
                color=color,
            )


def plot_confusion_matrix(cm, labels, path, title):
    """Save a confusion matrix heatmap."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    add_confusion_matrix_labels(ax, cm)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(history, path, title):
    """Plot loss and validation macro-F1 curves."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, history.get("train_loss", []), label="Train Loss", color="steelblue")
    ax1.plot(epochs, history.get("val_loss", []), label="Val Loss", color="tomato")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history.get("val_macro_f1", []), label="Val Macro-F1", color="tomato")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro-F1")
    ax2.set_title("Validation Macro-F1")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrices(model_results, labels, path):
    """Save side-by-side confusion matrices for both DL models."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, model_name in zip(axes, MODEL_NAMES):
        cm = np.asarray(model_results[model_name]["confusion_matrix"], dtype=int)
        sns.heatmap(
            cm,
            annot=False,
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        add_confusion_matrix_labels(ax, cm)
        ax.set_title(model_name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_f1(model_results, labels, path):
    """Save side-by-side per-class F1 bars for both DL models."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c", "#9b59b6"]

    for ax, model_name in zip(axes, MODEL_NAMES):
        f1_scores = model_results[model_name]["per_class_f1"]
        bars = ax.bar(labels, f1_scores, color=colors[:len(labels)])
        ax.set_ylabel("F1")
        ax.set_title(f"{model_name} - Per-Class F1")
        ax.set_ylim(0, 1.05)
        for bar, score in zip(bars, f1_scores):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{score:.2%}",
                ha="center",
                va="bottom",
                fontsize=11,
            )
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def write_classification_report(path, y_true, y_pred, labels):
    """Write a sklearn classification report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=labels, zero_division=0)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    return report


def load_seed_history(dirs, seed):
    """Load a seed history file when present."""
    path = dirs["logs"] / f"seed_{seed}_history.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_model(model_name, csv_path, results_dir, device, seeds=SEEDS):
    """Evaluate all available seed checkpoints for one model."""
    dirs = model_dirs(results_dir, model_name, create=True)
    checkpoint_paths = [dirs["checkpoints"] / f"seed_{seed}.pth" for seed in seeds]
    missing = [str(path) for path in checkpoint_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing checkpoint(s). Run tune.py --retrain-best first:\n"
            + "\n".join(missing)
        )

    first_model, first_checkpoint = load_checkpoint(checkpoint_paths[0], device=device)
    config = first_checkpoint.get("config", {})
    params = first_checkpoint.get("params", {})
    batch_size = 32 if model_name == "bilstm" else 8
    if model_name == "bilstm":
        max_len = params.get("max_len", 600)
        vocab_size = config.get("vocab_size", 20000)
    else:
        max_len = 512
        vocab_size = 20000

    _, _, test_loader, metadata = make_loaders(
        model_name,
        batch_size=batch_size,
        csv_path=csv_path,
        results_dir=results_dir,
        max_len=max_len,
        vocab_size=vocab_size,
    )
    labels = label_names_from_map(metadata["label_map"])

    seed_metrics = []
    seed_predictions = []
    y_true = None
    source_indices = None

    for idx, (seed, checkpoint_path) in enumerate(zip(seeds, checkpoint_paths)):
        if idx == 0:
            model = first_model
        else:
            model, _ = load_checkpoint(checkpoint_path, device=device)
        model.to(device)

        targets, preds, source_indices = get_predictions(model_name, model, test_loader, device)
        y_true = targets
        seed_predictions.append(preds)
        seed_metrics.append({"seed": seed, **compute_metrics(targets, preds)})

    voted_preds = majority_vote(seed_predictions)
    voted_metrics = compute_metrics(y_true, voted_preds)
    aggregated = aggregate_metric_dicts([{k: v for k, v in m.items() if k != "seed"} for m in seed_metrics])

    cm = confusion_matrix(y_true, voted_preds, labels=list(range(len(labels))))
    per_class = precision_recall_fscore_support(
        y_true,
        voted_preds,
        labels=list(range(len(labels))),
        zero_division=0,
    )
    per_class_metrics = {
        label: {
            "precision": float(per_class[0][i]),
            "recall": float(per_class[1][i]),
            "f1": float(per_class[2][i]),
            "support": int(per_class[3][i]),
        }
        for i, label in enumerate(labels)
    }

    metrics_payload = {
        "per_seed": seed_metrics,
        "aggregated": aggregated,
        "majority_vote": voted_metrics,
        "per_class": per_class_metrics,
    }
    with open(dirs["metrics"] / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    write_classification_report(
        dirs["metrics"] / "classification_report.txt",
        y_true,
        voted_preds,
        labels,
    )
    plot_confusion_matrix(cm, labels, dirs["plots"] / "confusion_matrix.png", f"{model_name} Confusion Matrix")

    history = load_seed_history(dirs, seeds[0])
    if history:
        plot_training_curves(history, dirs["plots"] / "training_curves.png", f"{model_name} Training Curves")

    return {
        "labels": labels,
        "source_indices": source_indices,
        "y_true": y_true,
        "preds": voted_preds,
        "seed_metrics": seed_metrics,
        "aggregated": aggregated,
        "majority_vote": voted_metrics,
        "confusion_matrix": cm,
        "per_class_f1": [per_class_metrics[label]["f1"] for label in labels],
    }


def metric_display(value):
    """Format a mean/std metric for CSV display."""
    if isinstance(value, dict) and "mean" in value:
        return f"{value['mean']:.4f} +/- {value['std']:.4f}"
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


def write_metrics_comparison(model_results, baseline_metrics, path):
    """Write one comparison CSV row per model."""
    rows = []
    for model_name in MODEL_NAMES:
        rows.append({
            "model": model_name,
            "accuracy": metric_display(model_results[model_name]["aggregated"]["accuracy"]),
            "macro_f1": metric_display(model_results[model_name]["aggregated"]["macro_f1"]),
            "weighted_f1": metric_display(model_results[model_name]["aggregated"]["weighted_f1"]),
        })

    if baseline_metrics:
        rows.append({
            "model": "tfidf_logreg",
            "accuracy": metric_display(baseline_metrics["accuracy"]),
            "macro_f1": metric_display(baseline_metrics["macro_f1"]),
            "weighted_f1": metric_display(baseline_metrics["weighted_f1"]),
        })

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def write_pairwise_confusion_delta(model_results, labels, path):
    """Write Bi-LSTM minus DistilBERT confusion count deltas."""
    bilstm_cm = model_results["bilstm"]["confusion_matrix"]
    distilbert_cm = model_results["distilbert"]["confusion_matrix"]
    rows = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i == j:
                continue
            rows.append({
                "true": true_label,
                "predicted": pred_label,
                "bilstm_count": int(bilstm_cm[i, j]),
                "distilbert_count": int(distilbert_cm[i, j]),
                "bilstm_minus_distilbert": int(bilstm_cm[i, j] - distilbert_cm[i, j]),
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def write_disagreements(model_results, csv_path, path):
    """Write test examples where the two DL models disagree."""
    df, label_map, _, _, _ = prepare_data(csv_path=csv_path, results_dir=path.parent.parent)
    labels = label_names_from_map(label_map)
    bilstm = model_results["bilstm"]
    distilbert = model_results["distilbert"]

    rows = []
    for pos, source_idx in enumerate(bilstm["source_indices"]):
        b_pred = int(bilstm["preds"][pos])
        d_pred = int(distilbert["preds"][pos])
        if b_pred == d_pred:
            continue

        true_id = int(bilstm["y_true"][pos])
        text = df.iloc[source_idx]["data"]
        rows.append({
            "source_index": int(source_idx),
            "true": labels[true_id],
            "bilstm_pred": labels[b_pred],
            "distilbert_pred": labels[d_pred],
            "snippet": " ".join(str(text).split()[:80]),
        })

    pd.DataFrame(rows).to_csv(path, index=False)


def compare_models(csv_path, results_dir, device):
    """Evaluate both DL models and write comparison artifacts."""
    out_dir = comparison_dir(results_dir, create=True)
    model_results = {}

    for model_name in MODEL_NAMES:
        print(f"\nEvaluating {model_name}")
        model_results[model_name] = evaluate_model(model_name, csv_path, results_dir, device)

    labels = model_results["bilstm"]["labels"]
    baseline_metrics = None
    try:
        baseline_metrics, _, _ = run_baseline(csv_path=csv_path, results_dir=results_dir)
    except Exception as exc:
        print(f"Skipping TF-IDF baseline comparison: {exc}")

    write_metrics_comparison(model_results, baseline_metrics, out_dir / "metrics_comparison.csv")
    plot_confusion_matrices(model_results, labels, out_dir / "confusion_matrices.png")
    plot_per_class_f1(model_results, labels, out_dir / "per_class_f1_bar.png")
    write_pairwise_confusion_delta(model_results, labels, out_dir / "pairwise_confusion_delta.csv")
    write_disagreements(model_results, csv_path, out_dir / "disagreement.csv")

    print(f"\nWrote comparison artifacts to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate BBC news classifiers")
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--csv-path", default=str(Path(__file__).parent.parent / "dataset" / "bbc_data.csv"))
    parser.add_argument("--results-dir", default=str(Path(__file__).parent.parent / "results"))
    args = parser.parse_args()

    if not args.compare and not args.model:
        parser.error("Provide --model or --compare.")

    try:
        require_torch()
    except ModuleNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    device = get_device()
    print(f"Using device: {device}")

    if args.compare:
        compare_models(args.csv_path, args.results_dir, device)
    else:
        result = evaluate_model(args.model, args.csv_path, args.results_dir, device)
        print(f"\n{args.model} majority-vote test metrics:")
        for key, value in result["majority_vote"].items():
            print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
