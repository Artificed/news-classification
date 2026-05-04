"""TF-IDF + Logistic Regression reference baseline for BBC classification."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from dataset import prepare_data


def build_baseline(max_features=20000):
    """Build the non-deep reference baseline pipeline."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                sublinear_tf=True,
                lowercase=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                random_state=42,
            ),
        ),
    ])


def compute_metrics(y_true, y_pred):
    """Compute the shared top-level classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def write_metrics_row(metrics, output_path):
    """Write or replace the TF-IDF baseline row in the comparison CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row = {"model": "tfidf_logreg", **metrics}
    if output_path.exists():
        existing = pd.read_csv(output_path)
        existing = existing[existing["model"] != row["model"]]
        out = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    else:
        out = pd.DataFrame([row])

    out.to_csv(output_path, index=False)


def run_baseline(csv_path="dataset/bbc_data.csv", results_dir="results", seed=42):
    """Train and evaluate the TF-IDF baseline on the canonical split."""
    df, label_map, train_idx, _, test_idx = prepare_data(
        csv_path=csv_path,
        results_dir=results_dir,
        seed=seed,
    )

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]

    model = build_baseline()
    model.fit(train_df["data"], train_df["label_id"])

    preds = model.predict(test_df["data"])
    metrics = compute_metrics(test_df["label_id"], preds)
    metrics["num_train"] = len(train_df)
    metrics["num_test"] = len(test_df)

    output_path = Path(results_dir) / "comparisons" / "metrics_comparison.csv"
    write_metrics_row(metrics, output_path)
    return metrics, label_map, output_path


def main():
    metrics, label_map, output_path = run_baseline()
    print(f"Labels: {label_map}")
    print(f"Wrote metrics: {output_path}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
