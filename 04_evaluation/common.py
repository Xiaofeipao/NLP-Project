"""Shared inputs, scoring and result-table checks for evaluation."""

import csv
import hashlib
from importlib import import_module
import json

import torch

from ppnl.core import Grid, execute

workflow_io = import_module("01_baseline.workflow.io")
policy = import_module("01_baseline.workflow.policy")
Network = import_module("01_baseline.workflow.model").Network

CASES_PER_SPLIT = 200
CASE_COUNT = len(workflow_io.ERROR_SETS) * CASES_PER_SPLIT
BASELINE_NAME = "baseline"
BASELINE_WEIGHTS = "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"


# Load the frozen test cases and check their hashes.
# Read the fixed one-error and two-error files and verify their hashes.
# Reject a case set that has the wrong size or contains a route that is already valid.
def load_cases():
    hashes = workflow_io.read(workflow_io.ROOT / "04_evaluation/data/hashes.json")
    cases = []
    # Evaluate the one-error and two-error splits separately.
    for split in workflow_io.ERROR_SETS:
        raw = workflow_io.SOURCES[split].read_bytes()
        # Confirm that the checkpoint still matches its recorded hash.
        assert hashlib.sha256(raw).hexdigest() == hashes[split]
        cases.extend(
            {key: row[key] for key in ("id", "grid", "candidate")}
            for row in map(json.loads, raw.splitlines())
        )
    grids = [Grid.from_dict(case["grid"]) for case in cases]
    assert len(cases) == CASE_COUNT
    # Keep predictions aligned with the cases they came from.
    assert all(not execute(grid, case["candidate"]).valid for grid, case in zip(grids, cases, strict=True))
    return cases, grids


# Check the saved model hash and load the baseline.
# Verify the frozen Flan checkpoint hash before opening it on CUDA.
# All six reported methods use this same model.
def load_baseline():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    # Show progress so the run can be checked while it is working.
    print(torch.cuda.get_device_name(), flush=True)
    checkpoint = workflow_io.ROOT / "01_baseline/checkpoint"
    # Confirm that the checkpoint still matches its recorded hash.
    assert workflow_io.digest(checkpoint / "model.safetensors") == BASELINE_WEIGHTS
    network = Network(checkpoint, "cuda")
    # Switch the model to inference mode.
    network.model.eval()
    return network


# Repair a batch of routes and check them against the real grid.
# Run the policy on a batch, then use the exact grid executor to score each returned route.
# A model delivery status alone does not count as real success.
def repair_cases(cases, prompts, predict, *, soft_revisit=False, endpoint=False, cache=None):
    episodes = [
        policy.repair(case, prompts, soft_revisit=soft_revisit, endpoint=endpoint)
        # Process each test case separately before counting results.
        for case in cases
    ]
    results = policy.run_model_requests(episodes, predict, cache)
    # Process each test case separately before counting results.
    for case, result in zip(cases, results, strict=True):
        # Keep predictions aligned with the cases they came from.
        assert result["id"] == case["id"]
        result["success"] = result["repair_status"] in policy.DELIVERED and execute(
            Grid.from_dict(case["grid"]), result["repaired_path"]
        ).valid
    return results


# Turn raw counts into the percentages shown in the results table.
# Convert successful-case counts to percentages with the correct split denominators.
# Loop removal changes optimality after success, not the number of repaired candidates.
def result_row(method, repair, end_to_end, *, erased=False, loop_removal_only=False):
    optimal_key = "erased_optimal" if erased or loop_removal_only else "optimal"
    counts = (repair["single"], repair["double"], end_to_end["end"], end_to_end[optimal_key])
    denominators = (CASES_PER_SPLIT, CASES_PER_SPLIT, CASE_COUNT, CASE_COUNT)
    values = [f"{100 * count / size:g}%" for count, size in zip(counts, denominators, strict=True)]
    if loop_removal_only:
        values[:2] = ["N/A", "N/A"]
    return [method, *values]


# Compare the new results with the published CSV.
# Write the newly measured table and compare it with the committed reference CSV.
# Fail loudly if a code or environment change alters any published row.
def check_results(output, rows, *, baseline_only=False):
    reference = workflow_io.ROOT / "04_evaluation/results.csv"
    # Close this file automatically after the block finishes.
    with reference.open(newline="") as stream:
        header, *expected = csv.reader(stream)
    results = output / "results.csv"
    # Close this file automatically after the block finishes.
    with results.open("w", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    if rows != (expected[:1] if baseline_only else expected):
        raise SystemExit(
            f"Metrics differ. Compare {results.relative_to(workflow_io.ROOT)} "
            f"with {reference.relative_to(workflow_io.ROOT)}."
        )
