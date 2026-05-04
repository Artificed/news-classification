# BBC News Topic Classification

Multi-class classification of BBC news articles into five topics using deep
learning.

**Dataset**: BBC full text news dataset in `dataset/bbc_data.csv`, with columns
`data` and `labels`. After empty-row and duplicate cleanup, the current pipeline
uses 2,126 articles across `business`, `entertainment`, `politics`, `sport`, and
`tech`.

**Models compared**:

- **Bi-LSTM**: word-level recurrent classifier with trainable GloVe-100d
  initialization
- **DistilBERT**: pretrained transformer sequence classifier with 512-token head
  truncation

A **TF-IDF + Logistic Regression** model is included as a non-deep reference
baseline only. The main assignment comparison is Bi-LSTM vs DistilBERT.

## Project Structure

```
DL_ASG_2/
├── dataset/
│   ├── bbc_data.csv
│   └── glove.6B.100d.txt       # local only, gitignored
├── src/
│   ├── dataset.py              # CSV cleaning, label encoding, splits, tokenization
│   ├── models.py               # Bi-LSTM, DistilBERT, checkpoint utils
│   ├── baseline.py             # TF-IDF + Logistic Regression reference baseline
│   ├── tune.py                 # Optuna tuning and best-param retraining
│   └── evaluate.py             # Metrics, plots, and comparison artifacts
├── docs/
│   ├── ASSIGNMENT.md
│   ├── THEORY_NOTES.md
│   └── PLAN.md
├── results/
│   ├── models/
│   │   └── <model>/
│   │       ├── checkpoints/
│   │       ├── tuning/
│   │       ├── logs/
│   │       ├── plots/
│   │       └── metrics/
│   └── comparisons/
├── README.md
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Download `glove.6B.100d.txt` into `dataset/` before running Bi-LSTM tuning or
retraining with GloVe initialization.

## Data Check

```bash
python src/dataset.py
```

This cleans the CSV, writes the label map and canonical split indices, and
prints split sizes/class balance.

## Baseline

```bash
python src/baseline.py
```

This trains the TF-IDF + Logistic Regression reference model on the same train
split and writes its metrics to `results/comparisons/metrics_comparison.csv`.

## Hyperparameter Tuning

```bash
# Tune Bi-LSTM
python src/tune.py --model bilstm --n-trials 30

# Tune DistilBERT
python src/tune.py --model distilbert --n-trials 15

# Retrain best params with seeds 42, 43, and 44
python src/tune.py --model bilstm --retrain-best
python src/tune.py --model distilbert --retrain-best
```

Optuna studies are stored under `results/models/<model>/tuning/study.db`.

## Evaluation

```bash
# Evaluate one deep learning model
python src/evaluate.py --model bilstm
python src/evaluate.py --model distilbert

# Evaluate both deep learning models and include the TF-IDF baseline row
python src/evaluate.py --compare
```

`--compare` writes to `results/comparisons/`:

- `metrics_comparison.csv`
- `confusion_matrices.png`
- `per_class_f1_bar.png`
- `pairwise_confusion_delta.csv`
- `disagreement.csv`

## Results

Model-specific artifacts are saved under `results/models/<model>/`, split into
`checkpoints/`, `tuning/`, `logs/`, `plots/`, and `metrics/`.

Comparison artifacts are saved under `results/comparisons/`.
