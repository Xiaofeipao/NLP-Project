"""Freeze the Part 1 comparison using the original coordinates, prompts and PPNL cases."""

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "01_baseline/prompts"
LABELS = ("valid", "obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
MOVES = ("up", "down", "left", "right")
ERROR_SETS = ("single_error", "double_error")
SPLIT_ROLES = {"dev": "model_selection", "single_error": "test", "double_error": "validation"}
SOURCES = {
    "dev": ROOT / "data/derived/dev.jsonl",
    **{s: ROOT / "04_evaluation/data" / (s + "_200.jsonl") for s in ERROR_SETS},
}
DATASET_REVISION = "d88f85b872560f9313ac4319cdd5fa86151c0780"
REPLACEMENT = SOURCES["single_error"].with_name("illegal_word_replacement_20261126.json")
METRIC = "exact_line_by_gold_supported_type_v1"
SEED = 42
UPDATES = 125
MODELS = {
    "flan_t5_base": (
        "google/flan-t5-base",
        "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
        "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
        "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    ),
    "bart_base": (
        "facebook/bart-base",
        "aadd2ab0ae0c8268c7c9693540e9904811f36177",
        "1bd3ac8e5b3ac71c77cf18fbcd8b113e0bfceced94c5cfbbb9a2b4bb4781190b",
        "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    ),
}


def read(path):
    return json.loads(path.read_bytes())


def rows_at(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, value, lines=False):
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


def gold_rows(split):
    return [r for r in rows_at(SOURCES[split]) if r.get("task", "verification") == "verification"]


def prepare(out):
    """Install the frozen selection inputs from the original experiment."""
    import shutil
    source = ROOT / "01_baseline/model_selection/data"
    shutil.copytree(source, out, dirs_exist_ok=True)
    return read(out / "protocol.json")


def schedule(rows):
    groups = {s: defaultdict(list) for s in ("C", "GV")}
    actions = {}
    for i, r in enumerate(rows):
        groups["C" if r["task"] == "C" else "GV"][r["case"]].append(i)
        if r["task"] == "C":
            actions[r["id"][:-2]] = r["text"].splitlines()[1].removeprefix("Action: ")
    cases = sorted(groups["C"])
    assert set(cases) == set(groups["GV"]) and len(cases) >= UPDATES
    cells = Counter((r["answers"][0], actions[r["id"]]) for r in rows if r["task"] == "V")
    words = Counter(label for label, action in cells)
    assert set(words) == set(LABELS)
    weights = []
    for r in rows:
        if r["task"] == "C":
            w = Fraction(len(cases), len(actions))
        elif r["task"] == "G":
            w = Fraction(1, 2)
        else:
            label = r["answers"][0]
            w = Fraction(len(cases), 10 * words[label] * cells[label, actions[r["id"]]])
        weights.append(float(w))
    streams = {}
    for name, passes in (("C", 1), ("GV", 2)):
        stream = []
        for cycle in range(passes):
            rng = random.Random(SEED + (0 if name == "C" else 100) + cycle)
            order = cases.copy()
            rng.shuffle(order)
            for j in range(UPDATES):
                batch = [
                    i
                    for case in order[j * len(cases) // UPDATES : (j + 1) * len(cases) // UPDATES]
                    for i in groups[name][case]
                ]
                rng.shuffle(batch)
                stream.append(batch)
        streams[name] = stream
    batches = []
    for j in range(UPDATES):
        batches.extend(
            [
                ("C", j, streams["C"][j]),
                ("GV", 2 * j, streams["GV"][2 * j]),
                ("GV", 2 * j + 1, streams["GV"][2 * j + 1]),
            ]
        )
    return batches, weights, len(cases) / UPDATES


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/part1_baseline/data")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out), indent=2))
