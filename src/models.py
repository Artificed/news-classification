"""Model definitions for BBC news topic classification.

Supports a GloVe-initialized Bi-LSTM and a DistilBERT sequence classifier.
"""

from pathlib import Path

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:
    torch = None
    nn = None


MODEL_NAMES = ("bilstm", "distilbert")


def require_torch():
    """Raise a clear error when PyTorch-only model paths are used."""
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for model definitions. Install requirements.txt first.")


if nn is None:
    ModuleBase = object
else:
    ModuleBase = nn.Module


class BiLSTMClassifier(ModuleBase):
    """Bidirectional LSTM classifier with masked mean pooling."""

    def __init__(
        self,
        vocab_size,
        embed_dim=100,
        hidden_size=128,
        num_layers=1,
        dropout=0.3,
        num_classes=5,
        pretrained_embeddings=None,
        padding_idx=0,
    ):
        require_torch()
        super().__init__()
        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        if pretrained_embeddings is not None:
            if pretrained_embeddings.shape != self.embedding.weight.shape:
                raise ValueError(
                    "pretrained_embeddings shape must match "
                    f"{tuple(self.embedding.weight.shape)}, got {tuple(pretrained_embeddings.shape)}"
                )
            self.embedding.weight.data.copy_(pretrained_embeddings)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids, lengths=None):
        mask = input_ids.ne(self.padding_idx)
        embedded = self.embedding(input_ids)
        outputs, _ = self.lstm(embedded)

        mask = mask.unsqueeze(-1).to(outputs.dtype)
        summed = (outputs * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = summed / denom

        return self.classifier(self.dropout(pooled))


class DistilBertClassifier(ModuleBase):
    """DistilBERT sequence classifier wrapper."""

    def __init__(
        self,
        num_classes=5,
        dropout=0.2,
        model_name="distilbert-base-uncased",
        pretrained=True,
    ):
        require_torch()
        super().__init__()
        try:
            from transformers import AutoConfig, DistilBertForSequenceClassification
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("transformers is required for DistilBERT. Install requirements.txt first.") from exc

        config = AutoConfig.from_pretrained(model_name, num_labels=num_classes)
        config.seq_classif_dropout = dropout
        if pretrained:
            self.model = DistilBertForSequenceClassification.from_pretrained(model_name, config=config)
        else:
            self.model = DistilBertForSequenceClassification(config)

    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def build_model(name, **cfg):
    """Build a classifier by canonical model name."""
    if name == "bilstm":
        required = ["vocab_size"]
        missing = [key for key in required if key not in cfg]
        if missing:
            raise ValueError(f"Missing Bi-LSTM config keys: {missing}")
        return BiLSTMClassifier(**cfg)
    if name == "distilbert":
        return DistilBertClassifier(**cfg)
    raise ValueError(f"Unknown model '{name}'. Expected one of: {MODEL_NAMES}")


def get_device():
    """Get the best available device."""
    require_torch()
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(model, path, model_name, config=None, extra=None):
    """Save model weights and metadata."""
    require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "config": config or {},
    }
    if extra:
        data.update(extra)
    torch.save(data, path)


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint and rebuild its model."""
    require_torch()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    config = checkpoint.get("config", {})
    model = build_model(model_name, **config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint


if __name__ == "__main__":
    if torch is None:
        raise SystemExit("PyTorch is not installed. Install requirements.txt before running model smoke tests.")

    model = build_model("bilstm", vocab_size=1000, embed_dim=100, hidden_size=64, num_classes=5)
    batch = torch.randint(0, 1000, (4, 32))
    logits = model(batch)
    total = sum(p.numel() for p in model.parameters())
    print(f"bilstm: {total:,} params, logits={tuple(logits.shape)}")
