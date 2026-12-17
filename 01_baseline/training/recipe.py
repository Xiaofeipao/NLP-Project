# Frozen model identities, data preparation and weighted source-state scheduling.

"""Freeze the inputs and training schedule for the historical model comparison."""

from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import random


from ..workflow import io as workflow_io
# Resolve the repository root relative to this module so paths do not depend on the shell directory.
ROOT = workflow_io.ROOT
# Define the five allowed V labels in the order used for class indices and prediction.
LABELS = workflow_io.LABELS
# Fix the random seed used by the registered training schedule.
SEED = 42
# Set the number of optimizer updates between saved checkpoint intervals.
UPDATES = 125
# Record the allowed backbone names, upstream revisions, and base/tokenizer file hashes.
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


# Copy the archived blind input files and protocol into a working directory.
def prepare(out):
    """Install the frozen selection inputs from the original experiment."""
    import shutil
    source = ROOT / "05_experiments/model_selection/data"
    shutil.copytree(source, out, dirs_exist_ok=True)
    return workflow_io.read(out / "protocol.json")


# Group examples by source state and return the fixed update order, weights and normalization.
def schedule(rows):
    # Create independent source-state groups for coordinate updates and joint action/verdict updates.
    groups = {s: defaultdict(list) for s in ("C", "GV")}
    actions = {}
    for i, r in enumerate(rows):
        # Associate each row index with its source state and appropriate training stream.
        groups["C" if r["task"] == "C" else "GV"][r["case"]].append(i)
        if r["task"] == "C":
            actions[r["id"][:-2]] = r["text"].splitlines()[1].removeprefix("Action: ")
    # Use a stable source-state order before the seeded shuffle.
    cases = sorted(groups["C"])
    assert set(cases) == set(groups["GV"]) and len(cases) >= UPDATES
    # Count V examples for each label/action pair to support balanced weighting.
    cells = Counter((r["answers"][0], actions[r["id"]]) for r in rows if r["task"] == "V")
    # Count distinct action groups represented within each V label.
    words = Counter(label for label, action in cells)
    assert set(words) == set(LABELS)
    weights = []
    for r in rows:
        if r["task"] == "C":
            # Normalize C examples so their aggregate contribution equals the source-state count.
            w = Fraction(len(cases), len(actions))
        elif r["task"] == "G":
            # Assign one half of each source state's joint G/V weight to its G example.
            w = Fraction(1, 2)
        else:
            label = r["answers"][0]
            # Balance V labels and distinct action groups while giving V half of the joint G/V weight.
            w = Fraction(len(cases), 10 * words[label] * cells[label, actions[r["id"]]])
        # Convert the exact rational sample weight into a floating-point value for training.
        weights.append(float(w))
    streams = {}
    # Schedule one pass over C examples and two passes over G/V examples.
    for name, passes in (("C", 1), ("GV", 2)):
        stream = []
        for cycle in range(passes):
            rng = random.Random(SEED + (0 if name == "C" else 100) + cycle)
            order = cases.copy()
            # Shuffle source states using the stream-specific deterministic random generator.
            rng.shuffle(order)
            for j in range(UPDATES):
                batch = [
                    i
                    for case in order[j * len(cases) // UPDATES : (j + 1) * len(cases) // UPDATES]
                    for i in groups[name][case]
                ]
                # Shuffle examples inside this update without mixing in states from other updates.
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
    # Return 375 interleaved updates, sample weights and source states per update.
    return batches, weights, len(cases) / UPDATES


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/part1_baseline/data")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out), indent=2))
