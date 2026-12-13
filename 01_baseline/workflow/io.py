"""Shared prompt, path and artifact helpers for baseline inference."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "01_baseline/prompts"
LABELS = ("valid", "obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
MOVES = ("up", "down", "left", "right")
ERROR_SETS = ("single_error", "double_error")
SOURCES = {
    **{s: ROOT / "04_evaluation/data" / (s + "_200.jsonl") for s in ERROR_SETS},
}


def read(path):
    return json.loads(path.read_bytes())


def rows_at(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
    tmp.replace(path)


def templates():
    return {t: (PROMPTS / (t + ".txt")).read_text(encoding="utf-8").rstrip("\r\n") for t in "GCV"}


def point(x):
    return f"({x[0]},{x[1]})"
