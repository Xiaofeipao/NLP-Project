# Checkpoint provenance verification, training dispatch and export.

"""Load, validate and export checkpoints for training-based comparisons."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .recipe import MODELS, workflow_io

# Store the expected fingerprint of the reusable archived Flan checkpoint.
LEGACY_WEIGHTS = "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"


# Install reloadable checkpoints in the evaluation directory and validate their fingerprints.
def export_models(work, models):
    """Install immutable, reloadable checkpoints at the paths used by the prediction CLI."""
    root = work / "models/expanded"
    root.mkdir(parents=True, exist_ok=True)
    for family, (source, weights) in models.items():
        dest = root / family
        if not dest.exists():
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "model"
                stage.mkdir()
                for item in source.iterdir():
                    if item.is_file():
                        try:
                            # Create a hard link to reuse the model file without duplicating its disk contents.
                            os.link(item, stage / item.name)
                        except OSError:
                            shutil.copy2(item, stage / item.name)
                if workflow_io.digest(stage / "model.safetensors") != weights:
                    raise ValueError("Checkpoint changed during export")
                stage.rename(dest)
        if (
            workflow_io.digest(dest / "model.safetensors") != weights
            or workflow_io.digest(dest / "tokenizer.json") != MODELS[family][3]
            or workflow_io.digest(dest / "config.json") != workflow_io.digest(source / "config.json")
        ):
            raise ValueError(f"Invalid exported model at {dest}")


# Obtain a historical or newly trained checkpoint and verify its training provenance.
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
    if receipt["updates"] != 375 or workflow_io.digest(folder / "model.safetensors") != weights:
        raise ValueError("Invalid third checkpoint")
    return folder, weights
