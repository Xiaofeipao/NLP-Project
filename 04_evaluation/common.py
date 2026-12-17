# Frozen candidate loading, true execution scoring and report-table validation.

"""Shared inputs, scoring and result-table checks for evaluation."""

import csv
import hashlib
from importlib import import_module
import json

import torch

from .grid_rules import Grid, execute

workflow_io = import_module("01_baseline.workflow.io")
policy = import_module("01_baseline.workflow.policy")
Network = import_module("01_baseline.workflow.model").Network

# Set the expected number of cases in each frozen error split.
CASES_PER_SPLIT = 200
# Calculate the combined number of single-error and double-error cases.
CASE_COUNT = len(workflow_io.ERROR_SETS) * CASES_PER_SPLIT
# Use a stable label for the baseline output directory and result records.
BASELINE_NAME = "baseline"
# Store the expected SHA-256 of the selected baseline model file.
BASELINE_WEIGHTS = "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"


# Load the two frozen invalid-candidate splits and remove gold fields before inference.
def load_cases():
    hashes = workflow_io.read(workflow_io.ROOT / "04_evaluation/data/hashes.json")
    cases = []
    for split in workflow_io.ERROR_SETS:
        raw = workflow_io.SOURCES[split].read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[split]
        cases.extend(
            {key: row[key] for key in ("id", "grid", "candidate")}
            for row in map(json.loads, raw.splitlines())
        )
    grids = [Grid.from_dict(case["grid"]) for case in cases]
    assert len(cases) == CASE_COUNT
    assert all(not execute(grid, case["candidate"]).valid for grid, case in zip(grids, cases, strict=True))
    return cases, grids


# Validate the frozen Flan checkpoint, load it on CUDA and enable evaluation behavior.
def load_baseline():
    # Limit PyTorch CPU computation to two threads for the recorded evaluation/training setup.
    torch.set_num_threads(2)
    # Use the configured high-precision float32 matrix multiplication policy.
    torch.set_float32_matmul_precision("high")
    print(torch.cuda.get_device_name(), flush=True)
    checkpoint = workflow_io.ROOT / "01_baseline/checkpoint"
    assert workflow_io.digest(checkpoint / "model.safetensors") == BASELINE_WEIGHTS
    network = Network(checkpoint, "cuda")
    # Disable training-only behavior such as dropout for this evaluation.
    network.model.eval()
    return network


# Run candidate repairs and score delivered routes with the actual grid executor.
def repair_cases(cases, prompts, predict, *, soft_revisit=False, endpoint=False, cache=None):
    episodes = [
        policy.repair(case, prompts, soft_revisit=soft_revisit, endpoint=endpoint)
        for case in cases
    ]
    results = policy.run_model_requests(episodes, predict, cache)
    for case, result in zip(cases, results, strict=True):
        assert result["id"] == case["id"]
        result["success"] = result["repair_status"] in policy.DELIVERED and execute(
            Grid.from_dict(case["grid"]), result["repaired_path"]
        ).valid
    # Return outputs in the same order as the original inputs.
    return results


# Convert success counts into the four percentage columns used by the report.
def result_row(method, repair, end_to_end, *, erased=False, loop_removal_only=False):
    # Choose original or cycle-removed shortest-path counts for this result row.
    optimal_key = "erased_optimal" if erased or loop_removal_only else "optimal"
    # Collect the two repair counts, end-to-end arrival count and selected shortest-path count.
    counts = (repair["single"], repair["double"], end_to_end["end"], end_to_end[optimal_key])
    # Use 200 for each candidate split and 400 for each end-to-end metric.
    denominators = (CASES_PER_SPLIT, CASES_PER_SPLIT, CASE_COUNT, CASE_COUNT)
    values = [f"{100 * count / size:g}%" for count, size in zip(counts, denominators, strict=True)]
    if loop_removal_only:
        # Mark candidate-repair columns inapplicable for the standalone output-only loop-removal arm.
        values[:2] = ["N/A", "N/A"]
    return [method, *values]


# Write the measured CSV and compare its rows with the committed reference table.
def check_results(output, rows, *, baseline_only=False):
    # Locate the committed result table used to verify a reproduction run.
    reference = workflow_io.ROOT / "04_evaluation/results.csv"
    with reference.open(newline="") as stream:
        header, *expected = csv.reader(stream)
    results = output / "results.csv"
    with results.open("w", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    if rows != (expected[:1] if baseline_only else expected):
        raise SystemExit(
            f"Metrics differ. Compare {results.relative_to(workflow_io.ROOT)} "
            f"with {reference.relative_to(workflow_io.ROOT)}."
        )
