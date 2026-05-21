# Experiment Results: BBC News Topic Classification

This project compares two deep learning models for five-class BBC news topic classification:

- **Bi-LSTM** with word-level tokenization and trainable GloVe-100d initialization.
- **DistilBERT** fine-tuned as a Transformer sequence classifier with 512-token truncation.

## Dataset

The raw dataset contains **2,225** BBC articles. After removing empty and duplicate rows, the experiment uses **2,126** articles.

| Split | Total | business | entertainment | politics | sport | tech |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,488 | 352 | 258 | 282 | 354 | 242 |
| Validation | 318 | 75 | 56 | 60 | 75 | 52 |
| Test | 320 | 76 | 55 | 61 | 76 | 52 |

The same persisted stratified split is used for both models.

## Best Hyperparameters

| Parameter | Bi-LSTM |
|---|---:|
| hidden size | 128 |
| layers | 1 |
| dropout | 0.3521 |
| learning rate | 0.00453 |
| batch size | 32 |
| max length | 800 |
| vocabulary size | 30,000 |
| max epochs | 30 |
| early stopping patience | 3 |

| Parameter | DistilBERT |
|---|---:|
| learning rate | 0.0000511 |
| batch size | 16 |
| weight decay | 0.0832 |
| warmup ratio | 0.0212 |
| epochs | 5 |
| dropout | 0.2050 |
| early stopping patience | 3 |

## Overall Test Performance

Each model was retrained with seeds **42, 43, and 44**. The table reports mean +/- standard deviation across those three runs.

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Bi-LSTM | 0.9385 +/- 0.0121 | 0.9374 +/- 0.0110 | 0.9388 +/- 0.0117 |
| DistilBERT | 0.9792 +/- 0.0029 | 0.9785 +/- 0.0035 | 0.9792 +/- 0.0029 |

DistilBERT performs better overall, improving over Bi-LSTM by about **4.06 percentage points in accuracy** and **4.10 percentage points in macro-F1**. It is also more stable across seeds.

## Per-Seed Results

| Model | Seed | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Bi-LSTM | 42 | 0.9500 | 0.9479 | 0.9498 |
| Bi-LSTM | 43 | 0.9219 | 0.9223 | 0.9227 |
| Bi-LSTM | 44 | 0.9438 | 0.9421 | 0.9438 |
| DistilBERT | 42 | 0.9750 | 0.9735 | 0.9750 |
| DistilBERT | 43 | 0.9812 | 0.9809 | 0.9813 |
| DistilBERT | 44 | 0.9812 | 0.9810 | 0.9813 |

## Majority-Vote Test Results

The evaluation script also computes majority-vote predictions across the three seed checkpoints.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Test Errors |
|---|---:|---:|---:|---:|
| Bi-LSTM | 0.9531 | 0.9507 | 0.9532 | 15 |
| DistilBERT | 0.9844 | 0.9842 | 0.9844 | 5 |

## Per-Class Majority-Vote F1

| Class | Bi-LSTM F1 | DistilBERT F1 |
|---|---:|---:|
| business | 0.9375 | 0.9737 |
| entertainment | 0.9333 | 0.9908 |
| politics | 0.9492 | 0.9756 |
| sport | 1.0000 | 1.0000 |
| tech | 0.9333 | 0.9808 |

Both models classify **sport** perfectly. DistilBERT improves every other class, with the largest gains on **entertainment** and **tech**.

## Error Pattern Summary

The largest Bi-LSTM error counts relative to DistilBERT are:

| True class | Predicted class | Bi-LSTM errors | DistilBERT errors |
|---|---|---:|---:|
| entertainment | business | 3 | 0 |
| entertainment | tech | 2 | 0 |
| politics | business | 3 | 1 |
| tech | business | 3 | 1 |
| politics | tech | 1 | 0 |

The disagreement file contains **13** test articles where the two models predicted different labels. Most disagreements involve mixed-topic articles, especially entertainment articles with business, legal, political, or technology vocabulary.

## Conclusion

DistilBERT is the better model for this experiment. It achieves higher mean test performance, lower seed variance, stronger majority-vote results, and better per-class F1 on every non-sport class.

Bi-LSTM is still competitive and reaches strong performance above 0.93 macro-F1, but it is less stable across seeds and makes more mistakes on articles with overlapping topic signals.

## Generated Artifacts

- `results/comparisons/metrics_comparison.csv`
- `results/comparisons/confusion_matrices.png`
- `results/comparisons/per_class_f1_bar.png`
- `results/comparisons/pairwise_confusion_delta.csv`
- `results/comparisons/disagreement.csv`
- `results/models/bilstm/metrics/metrics.json`
- `results/models/bilstm/metrics/classification_report.txt`
- `results/models/distilbert/metrics/metrics.json`
- `results/models/distilbert/metrics/classification_report.txt`
