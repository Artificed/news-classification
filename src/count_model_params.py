"""Count model parameters from saved experiment checkpoints.

This reads the checkpoint `model_state_dict` directly, so the count comes from
the actual saved model artifacts rather than from a manually typed estimate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    raise SystemExit("PyTorch is required to read the saved checkpoints.") from exc


DEFAULT_CHECKPOINTS = (
    "results/models/bilstm/checkpoints/seed_42.pth",
    "results/models/distilbert/checkpoints/seed_42.pth",
)


def count_checkpoint_params(checkpoint_path: Path) -> tuple[str, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = checkpoint.get("model_name", checkpoint_path.parent.parent.name)
    state_dict = checkpoint["model_state_dict"]
    total_params = sum(tensor.numel() for tensor in state_dict.values() if torch.is_tensor(tensor))
    return model_name, total_params


def format_millions(count: int) -> str:
    return f"{count / 1_000_000:.2f}M"


def main() -> None:
    parser = argparse.ArgumentParser(description="Count parameters from saved model checkpoints.")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Path to the results directory, relative to the current working directory.",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=Path,
        help="Specific checkpoint path to count. Can be passed multiple times.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    checkpoint_paths = args.checkpoint
    if checkpoint_paths is None:
        checkpoint_paths = [Path(path.replace("results", str(results_dir), 1)) for path in DEFAULT_CHECKPOINTS]

    print("model,checkpoint,parameters,parameters_millions")
    for checkpoint_path in checkpoint_paths:
        model_name, total_params = count_checkpoint_params(checkpoint_path)
        print(f"{model_name},{checkpoint_path},{total_params},{format_millions(total_params)}")


if __name__ == "__main__":
    main()
