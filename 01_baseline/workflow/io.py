# Shared paths, prompts, labels and deterministic JSON artifact helpers.

"""Shared prompt, path and artifact helpers for baseline inference."""

import hashlib
import json
from pathlib import Path

# Resolve the repository root relative to this module so paths do not depend on the shell directory.
ROOT = Path(__file__).resolve().parents[2]
# Locate the directory holding the fixed G, C and V prompt templates.
PROMPTS = ROOT / "01_baseline/prompts"
# Define the five allowed V labels in the order used for class indices and prediction.
LABELS = ("valid", "obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
# Define the four allowed movement words in their stable ranking/tie order.
MOVES = ("up", "down", "left", "right")
# Name the two candidate-error splits used by the evaluators.
ERROR_SETS = ("single_error", "double_error")
SOURCES = {
    "single_error": ROOT / "04_evaluation/data/single_error_200.jsonl",
    "double_error": ROOT / "04_evaluation/data/double_error_200.jsonl",
}


# Load one JSON document and return its decoded Python value.
def read(path):
    # Decode the entire JSON file into its corresponding Python value.
    return json.loads(path.read_bytes())


# Load nonempty JSONL lines as a list of example dictionaries.
def rows_at(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


# Return the SHA-256 fingerprint of the exact file bytes.
def digest(path):
    with path.open("rb") as f:
        # Compute a hexadecimal SHA-256 digest from the file's binary contents.
        return hashlib.file_digest(f, "sha256").hexdigest()


# Write JSON or JSONL through a temporary sibling file before replacing the destination.
def write_json_artifact(path, value, lines=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        if lines:
            for row in value:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
    # Atomically replace the destination with the fully written temporary file.
    tmp.replace(path)


# Read the three G/C/V template files and remove only trailing newline characters.
def templates():
    return {t: (PROMPTS / (t + ".txt")).read_text(encoding="utf-8").rstrip("\r\n") for t in "GCV"}


# Format a coordinate pair as a compact (row,column) string.
def point(x):
    # Format the row and column without spaces to match the prompt coordinate syntax.
    return f"({x[0]},{x[1]})"
