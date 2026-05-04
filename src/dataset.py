"""Dataset utilities for BBC news topic classification.

Handles CSV cleaning, label encoding, canonical stratified splits, word-level
tokenization for the Bi-LSTM, DistilBERT tokenization, and GloVe loading.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError:
    torch = None
    DataLoader = None
    Dataset = object


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def set_seed(seed=42):
    """Set random seeds used by splitting and DataLoader shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
    if torch is not None and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_torch():
    """Raise a clear error when PyTorch-only dataset paths are used."""
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for DataLoader datasets. Install requirements.txt first.")


def tokenize_words(text):
    """Lowercase word tokenizer for the Bi-LSTM path."""
    return TOKEN_PATTERN.findall(str(text).lower())


def load_bbc(csv_path):
    """Load and clean BBC articles from a CSV with data and labels columns."""
    df = pd.read_csv(csv_path)
    required = {"data", "labels"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.loc[:, ["data", "labels"]].copy()
    df["data"] = df["data"].astype(str).str.strip()
    df["labels"] = df["labels"].astype(str).str.strip()
    df = df[(df["data"] != "") & (df["labels"] != "")]
    df = df.drop_duplicates(subset=["data", "labels"]).reset_index(drop=True)
    return df


def encode_labels(df, results_dir="results"):
    """Encode string labels to integers and persist the label map."""
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(df["labels"])
    label_map = {label: int(idx) for idx, label in enumerate(encoder.classes_)}

    comparison_dir = Path(results_dir) / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    with open(comparison_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, sort_keys=True)

    out = df.copy()
    out["label_id"] = encoded
    return out, label_map


def create_splits(df, train_ratio=0.70, val_ratio=0.15, seed=42, results_dir="results"):
    """Create or load one canonical stratified train/val/test split."""
    split_path = Path(results_dir) / "comparisons" / "split_indices.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)

    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            splits = json.load(f)
        return splits["train"], splits["val"], splits["test"]

    indices = np.arange(len(df))
    labels = df["label_id"].to_numpy()

    train_idx, valtest_idx, _, valtest_labels = train_test_split(
        indices,
        labels,
        train_size=train_ratio,
        stratify=labels,
        random_state=seed,
    )

    val_idx, test_idx = train_test_split(
        valtest_idx,
        train_size=val_ratio / (1 - train_ratio),
        stratify=valtest_labels,
        random_state=seed,
    )

    splits = {
        "seed": seed,
        "train": sorted(int(i) for i in train_idx),
        "val": sorted(int(i) for i in val_idx),
        "test": sorted(int(i) for i in test_idx),
    }
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)

    return splits["train"], splits["val"], splits["test"]


def build_vocab(texts, max_size=20000, min_freq=1):
    """Build a word vocabulary from training texts only."""
    counts = Counter()
    for text in texts:
        counts.update(tokenize_words(text))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, count in counts.most_common():
        if count < min_freq:
            continue
        if len(vocab) >= max_size:
            break
        vocab[token] = len(vocab)
    return vocab


def encode_text(text, vocab, max_len=600):
    """Convert text to padded/truncated word ids."""
    token_ids = [vocab.get(tok, vocab[UNK_TOKEN]) for tok in tokenize_words(text)]
    token_ids = token_ids[:max_len]
    length = len(token_ids)
    if length < max_len:
        token_ids.extend([vocab[PAD_TOKEN]] * (max_len - length))
    return token_ids, length


class BiLSTMTextDataset(Dataset):
    """Word-id dataset for the Bi-LSTM classifier."""

    def __init__(self, df, indices, vocab, max_len=600):
        self.df = df.iloc[indices].reset_index(drop=False).rename(columns={"index": "source_index"})
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        require_torch()
        row = self.df.iloc[idx]
        input_ids, length = encode_text(row["data"], self.vocab, self.max_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "length": torch.tensor(length, dtype=torch.long),
            "label": torch.tensor(int(row["label_id"]), dtype=torch.long),
            "source_index": int(row["source_index"]),
        }


class DistilBertTextDataset(Dataset):
    """Tokenized text dataset for DistilBERT."""

    def __init__(self, df, indices, tokenizer, max_length=512):
        self.df = df.iloc[indices].reset_index(drop=False).rename(columns={"index": "source_index"})
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        require_torch()
        row = self.df.iloc[idx]
        encoded = self.tokenizer(
            row["data"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(int(row["label_id"]), dtype=torch.long),
            "source_index": int(row["source_index"]),
        }


def load_glove(path, vocab, dim=100, seed=42):
    """Load GloVe vectors into a tensor aligned with vocab ids."""
    require_torch()
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(0.0, 0.05, size=(len(vocab), dim)).astype(np.float32)
    embeddings[vocab[PAD_TOKEN]] = np.zeros(dim, dtype=np.float32)

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {path}")

    wanted = set(vocab)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            token = parts[0]
            if token not in wanted:
                continue
            values = parts[1:]
            if len(values) != dim:
                continue
            embeddings[vocab[token]] = np.asarray(values, dtype=np.float32)

    return torch.tensor(embeddings, dtype=torch.float32)


def prepare_data(csv_path="dataset/bbc_data.csv", results_dir="results", seed=42):
    """Load, encode, and split the BBC dataset."""
    set_seed(seed)
    df = load_bbc(csv_path)
    df, label_map = encode_labels(df, results_dir=results_dir)
    train_idx, val_idx, test_idx = create_splits(df, seed=seed, results_dir=results_dir)
    return df, label_map, train_idx, val_idx, test_idx


def make_loaders(
    model_name,
    batch_size,
    csv_path="dataset/bbc_data.csv",
    results_dir="results",
    seed=42,
    max_len=600,
    vocab_size=20000,
    num_workers=0,
    tokenizer_name="distilbert-base-uncased",
):
    """Build train/validation/test DataLoaders for one model family."""
    require_torch()
    df, label_map, train_idx, val_idx, test_idx = prepare_data(
        csv_path=csv_path,
        results_dir=results_dir,
        seed=seed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    if model_name == "bilstm":
        vocab = build_vocab(df.iloc[train_idx]["data"], max_size=vocab_size)
        train_ds = BiLSTMTextDataset(df, train_idx, vocab, max_len=max_len)
        val_ds = BiLSTMTextDataset(df, val_idx, vocab, max_len=max_len)
        test_ds = BiLSTMTextDataset(df, test_idx, vocab, max_len=max_len)
        metadata = {"label_map": label_map, "vocab": vocab}
    elif model_name == "distilbert":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        train_ds = DistilBertTextDataset(df, train_idx, tokenizer, max_length=512)
        val_ds = DistilBertTextDataset(df, val_idx, tokenizer, max_length=512)
        test_ds = DistilBertTextDataset(df, test_idx, tokenizer, max_length=512)
        metadata = {"label_map": label_map, "tokenizer_name": tokenizer_name}
    else:
        raise ValueError("model_name must be 'bilstm' or 'distilbert'")

    loaders = (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=generator),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )
    return (*loaders, metadata)


if __name__ == "__main__":
    df, label_map, train_idx, val_idx, test_idx = prepare_data()
    print(f"Total documents: {len(df)}")
    print(f"Labels: {label_map}")
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    for name, indices in {"train": train_idx, "val": val_idx, "test": test_idx}.items():
        counts = df.iloc[indices]["labels"].value_counts().sort_index().to_dict()
        print(f"{name}: {counts}")
