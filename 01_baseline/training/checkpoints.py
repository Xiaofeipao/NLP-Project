"""Load, validate and export checkpoints for training-based comparisons."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .recipe import MODELS, workflow_io

LEGACY_WEIGHTS = "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"


# Copy verified checkpoints into the evaluation layout.
# Put each chosen checkpoint where the evaluation code expects it.
# Check the copied weights, tokenizer, and config so a stale or partial export cannot be scored.
def export_models(work, models):
    """Install immutable, reloadable checkpoints at the paths used by the prediction CLI."""
    root = work / "models/expanded"
    # Create the output directory if it is missing.
    root.mkdir(parents=True, exist_ok=True)
    # Run the same procedure for each model family.
    for family, (source, weights) in models.items():
        dest = root / family
        # Build the file only if it is not already present.
        if not dest.exists():
            # Stage files here until the full checkpoint or comparison is ready.
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "model"
                # Create the output directory if it is missing.
                stage.mkdir()
                for item in source.iterdir():
                    if item.is_file():
                        # Try the next operation and handle a failure below.
                        try:
                            os.link(item, stage / item.name)
                        # Handle the failure raised by the preceding operation.
                        except OSError:
                            shutil.copy2(item, stage / item.name)
                # Stop if the file no longer matches the frozen version.
                if workflow_io.digest(stage / "model.safetensors") != weights:
                    raise ValueError("Checkpoint changed during export")
                stage.rename(dest)
        if (
            workflow_io.digest(dest / "model.safetensors") != weights
            or workflow_io.digest(dest / "tokenizer.json") != MODELS[family][3]
            or workflow_io.digest(dest / "config.json") != workflow_io.digest(source / "config.json")
        ):
            raise ValueError(f"Invalid exported model at {dest}")


# Load a checkpoint and verify where it came from.
# Reuse the archived Flan run only when its data and base model match the frozen record.
# Otherwise train or resume the requested family, then verify its final update count and weight hash.
def get_checkpoint(work, bases, family, history, protocol):
    legacy = history is not None and family == "flan_t5_base"
    if legacy:
        root = history / "runs/uniform"
        folder = root / "epoch3/model"
        config = workflow_io.read(root / "settings.json")
        receipt = workflow_io.read(root / "train_done.json")
        weights = receipt["model_sha256"]
        if (
            weights != LEGACY_WEIGHTS
            or config["base_sha256"] != MODELS[family][2]
            or workflow_io.digest(history / "data/train.jsonl") != protocol["training_sources"]["full"]
        ):
            raise ValueError("The archived uniform checkpoint or its original corpus changed")
    else:
        root = work / "runs/expanded" / family
        if not (root / "train_done.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "01_baseline.training.train",
                    "--work",
                    str(work),
                    "--family",
                    family,
                    "--base",
                    str(bases / family),
                ],
                check=True,
            )
        config = workflow_io.read(root / "settings.json")
        receipt = workflow_io.read(root / "train_done.json")
        weights = receipt["weights"]
        folder = root / "epoch3/model"
        if (
            config["rows"] != 36800
            or config["training_sha256"] != protocol["training_sources"]["full"]
            or config["pretrained_sha256"] != MODELS[family][2]
        ):
            raise ValueError("The candidate was trained with a different corpus or base checkpoint")
    # Stop if the file no longer matches the frozen version.
    if receipt["updates"] != 375 or workflow_io.digest(folder / "model.safetensors") != weights:
        # Reject a missing, incomplete, or mismatched model checkpoint.
        raise ValueError("Invalid third checkpoint")
    return folder, weights
