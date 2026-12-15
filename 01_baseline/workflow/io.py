"""Shared prompt, path and artifact helpers for baseline inference."""

import hashlib
import json
from pathlib import Path

# Locate files relative to this repository.
ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "01_baseline/prompts"
LABELS = ("valid", "obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
MOVES = ("up", "down", "left", "right")
# Name the one-error and two-error test splits.
ERROR_SETS = ("single_error", "double_error")
SOURCES = {
    # Keep the logical split keys stable: hashes and result columns use these names.
    # The double-error filename explicitly identifies its held-out test role.
    # Iterating ERROR_SETS above loads the 200 single-error candidates first.
    "single_error": ROOT / "04_evaluation/data/single_error_200.jsonl",
    "double_error": ROOT / "04_evaluation/data/double_error_test_200.jsonl",
}


# Read a JSON file.
def read(path):
    return json.loads(path.read_bytes())


# Read the non-empty JSONL rows in a file.
# Read one JSON object per non-empty line.
# This is how the fixed training and evaluation examples are loaded.
def rows_at(path):
    # Close this file automatically after the block finishes.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


# Compute a file hash so the run can detect changes.
def digest(path):
    # Close this file automatically after the block finishes.
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Write a JSON result safely through a temporary file.
# Write to a temporary sibling file before replacing the final path.
# A stopped run therefore does not leave a half-written result at the expected path.
def write_json_artifact(path, value, lines=False):
    # Create the output directory if it is missing.
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".pending")
    # Close this file automatically after the block finishes.
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        if lines:
            for row in value:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        else:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
    tmp.replace(path)


# Load the fixed G, C, and V prompts.
# Load the exact G, C, and V prompt text from disk.
# Removing only trailing newlines keeps the prompt bytes used at inference stable.
def templates():
    return {t: (PROMPTS / (t + ".txt")).read_text(encoding="utf-8").rstrip("\r\n") for t in "GCV"}


# Format a grid position as text for a prompt.
def point(x):
    return f"({x[0]},{x[1]})"
