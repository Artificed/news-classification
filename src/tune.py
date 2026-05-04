"""Hyperparameter tuning with Optuna.

    python src/tune.py --model bilstm --n-trials 30
    python src/tune.py --model distilbert --n-trials 15

After tuning, retrain best params with three seeds:
    python src/tune.py --model bilstm --retrain-best
    python src/tune.py --model distilbert --retrain-best
"""

import argparse
import json
from pathlib import Path

from sklearn.metrics import f1_score
from tqdm import tqdm

from dataset import load_glove, make_loaders, set_seed
from models import build_model, get_device, require_torch, save_checkpoint

try:
    import optuna
    from optuna.exceptions import TrialPruned
except ModuleNotFoundError:
    optuna = None
    TrialPruned = RuntimeError


MODEL_NAMES = ("bilstm", "distilbert")
NUM_CLASSES = 5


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


def require_optuna():
    """Raise a clear error when Optuna tuning paths are used."""
    if optuna is None:
        raise ModuleNotFoundError("Optuna is required for tuning. Install requirements.txt first.")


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


def train_one_epoch(model_name, model, loader, criterion, optimizer, device):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    total = 0

    for batch in tqdm(loader, desc="  Train", leave=False):
        batch = batch_to_device(batch, device)
        labels = batch["label"]

        optimizer.zero_grad()
        logits = get_logits(model_name, model, batch)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

    return total_loss / total


def validate(model_name, model, loader, criterion, device):
    """Run validation and return loss plus macro-F1."""
    import torch

    model.eval()
    total_loss = 0.0
    total = 0
    preds = []
    targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="  Val", leave=False):
            batch = batch_to_device(batch, device)
            labels = batch["label"]

            logits = get_logits(model_name, model, batch)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
            targets.extend(labels.detach().cpu().tolist())

    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    return total_loss / total, macro_f1


def make_optimizer_and_scheduler(model_name, model, params, train_loader, epochs):
    """Build optimizer and optional learning-rate scheduler."""
    import torch

    if model_name == "bilstm":
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
        return optimizer, None

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )

    try:
        from transformers import get_linear_schedule_with_warmup
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("transformers is required for DistilBERT tuning.") from exc

    total_steps = epochs * len(train_loader)
    warmup_steps = int(params["warmup_ratio"] * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    return optimizer, scheduler


def train_with_early_stopping(model_name, model, train_loader, val_loader, params, device, trial=None):
    """Train with early stopping on validation macro-F1."""
    import torch

    criterion = torch.nn.CrossEntropyLoss()
    epochs = params["epochs"]
    patience = params.get("patience", 3)
    optimizer, scheduler = make_optimizer_and_scheduler(model_name, model, params, train_loader, epochs)

    best_state = None
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    for epoch in range(epochs):
        train_loss = train_one_epoch(model_name, model, train_loader, criterion, optimizer, device)
        if scheduler is not None:
            scheduler.step()

        val_loss, val_f1 = validate(model_name, model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)

        if trial is not None:
            trial.report(val_f1, epoch + 1)
            if trial.should_prune():
                raise TrialPruned()

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val_f1, best_epoch, history


def suggest_params(trial, model_name):
    """Sample one Optuna parameter set."""
    if model_name == "bilstm":
        return {
            "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
            "num_layers": trial.suggest_categorical("num_layers", [1, 2]),
            "dropout": trial.suggest_float("dropout", 0.2, 0.6),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            "max_len": trial.suggest_categorical("max_len", [400, 600, 800]),
            "vocab_size": trial.suggest_categorical("vocab_size", [10000, 20000, 30000]),
            "epochs": 30,
            "patience": 3,
        }

    return {
        "lr": trial.suggest_float("lr", 1e-5, 1e-4, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.1),
        "epochs": trial.suggest_categorical("epochs", [3, 4, 5]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.3),
        "patience": 3,
    }


def build_trial_model(model_name, params, metadata, glove_path, device):
    """Build the model for one trial."""
    if model_name == "bilstm":
        pretrained_embeddings = None
        if glove_path and Path(glove_path).exists():
            pretrained_embeddings = load_glove(glove_path, metadata["vocab"], dim=100)

        return build_model(
            "bilstm",
            vocab_size=len(metadata["vocab"]),
            embed_dim=100,
            hidden_size=params["hidden_size"],
            num_layers=params["num_layers"],
            dropout=params["dropout"],
            num_classes=NUM_CLASSES,
            pretrained_embeddings=pretrained_embeddings,
        ).to(device)

    return build_model(
        "distilbert",
        num_classes=NUM_CLASSES,
        dropout=params["dropout"],
    ).to(device)


def objective(trial, model_name, csv_path, results_dir, glove_path, device):
    """Optuna objective: maximize validation macro-F1."""
    params = suggest_params(trial, model_name)
    train_loader, val_loader, _, metadata = make_loaders(
        model_name,
        batch_size=params["batch_size"],
        csv_path=csv_path,
        results_dir=results_dir,
        max_len=params.get("max_len", 600),
        vocab_size=params.get("vocab_size", 20000),
    )
    model = build_trial_model(model_name, params, metadata, glove_path, device)
    best_val_f1, _, _ = train_with_early_stopping(
        model_name,
        model,
        train_loader,
        val_loader,
        params,
        device,
        trial=trial,
    )
    return best_val_f1


def model_config_for_checkpoint(model_name, params, metadata):
    """Return the config needed to rebuild a checkpointed model."""
    if model_name == "bilstm":
        return {
            "vocab_size": len(metadata["vocab"]),
            "embed_dim": 100,
            "hidden_size": params["hidden_size"],
            "num_layers": params["num_layers"],
            "dropout": params["dropout"],
            "num_classes": NUM_CLASSES,
        }
    return {
        "num_classes": NUM_CLASSES,
        "dropout": params["dropout"],
    }


def retrain_best(model_name, csv_path, results_dir, glove_path, device):
    """Retrain the best Optuna params using seeds 42, 43, and 44."""
    dirs = model_dirs(results_dir, model_name, create=True)
    study_path = dirs["tuning"] / "study.db"
    if not study_path.exists():
        raise FileNotFoundError(f"No Optuna study found: {study_path}")

    study = optuna.load_study(
        study_name=f"{model_name}_tune",
        storage=f"sqlite:///{study_path}",
    )
    params = dict(study.best_params)
    if model_name == "bilstm":
        params["epochs"] = 30
    params["patience"] = 3

    with open(dirs["tuning"] / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    for seed in [42, 43, 44]:
        print(f"\nRetraining {model_name} with seed {seed}")
        set_seed(seed)
        train_loader, val_loader, _, metadata = make_loaders(
            model_name,
            batch_size=params["batch_size"],
            csv_path=csv_path,
            results_dir=results_dir,
            seed=seed,
            max_len=params.get("max_len", 600),
            vocab_size=params.get("vocab_size", 20000),
        )
        model = build_trial_model(model_name, params, metadata, glove_path, device)
        best_val_f1, best_epoch, history = train_with_early_stopping(
            model_name,
            model,
            train_loader,
            val_loader,
            params,
            device,
        )

        config = model_config_for_checkpoint(model_name, params, metadata)
        ckpt_path = dirs["checkpoints"] / f"seed_{seed}.pth"
        save_checkpoint(
            model,
            ckpt_path,
            model_name=model_name,
            config=config,
            extra={
                "seed": seed,
                "params": params,
                "best_val_macro_f1": best_val_f1,
                "best_epoch": best_epoch,
                "label_map": metadata["label_map"],
            },
        )
        with open(dirs["logs"] / f"seed_{seed}_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"Saved {ckpt_path} (val_macro_f1={best_val_f1:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter tuning")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--retrain-best", action="store_true")
    parser.add_argument("--csv-path", default=str(Path(__file__).parent.parent / "dataset" / "bbc_data.csv"))
    parser.add_argument("--results-dir", default=str(Path(__file__).parent.parent / "results"))
    parser.add_argument("--glove-path", default=str(Path(__file__).parent.parent / "dataset" / "glove.6B.100d.txt"))
    args = parser.parse_args()

    try:
        require_torch()
        require_optuna()
    except ModuleNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    import torch

    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    if args.retrain_best:
        retrain_best(args.model, args.csv_path, args.results_dir, args.glove_path, device)
        return

    n_trials = args.n_trials
    if n_trials is None:
        n_trials = 30 if args.model == "bilstm" else 15

    dirs = model_dirs(args.results_dir, args.model, create=True)
    study = optuna.create_study(
        study_name=f"{args.model}_tune",
        storage=f"sqlite:///{dirs['tuning'] / 'study.db'}",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    study.optimize(
        lambda trial: objective(
            trial,
            args.model,
            args.csv_path,
            args.results_dir,
            args.glove_path,
            device,
        ),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_path = dirs["tuning"] / "best_params.json"
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(study.best_params, f, indent=2)
    print(f"Best val macro-F1: {study.best_value:.4f}")
    print(f"Saved best params: {best_path}")

    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
