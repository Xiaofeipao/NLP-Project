"""Replay blind Hope2 inference or independently score a directory of prediction files."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ppnl.core import Grid, OfficialOracle, shortest_path

from .evaluate import env_key, grade
from .hope2 import MODES, RELEASE, load_runtime, solve
from .policy import DELIVERED
from .protocol import ERROR_SETS, ROOT, SOURCES, digest, gold_rows, put, read, rows_at

SPLITS = ("dev", *ERROR_SETS)


def blind_inputs(split, manifest):
    source = ROOT / "artifacts/part1_baseline/data" / f"{split}.jsonl"
    if digest(source) != manifest["inputs"][split]:
        raise ValueError(f"Blind input SHA-256 mismatch for {split}.")
    cases = rows_at(source)
    if any(set(case) != {"id", "grid", "candidate"} for case in cases):
        raise ValueError("Expected blind input fields id, grid and candidate.")
    unique = {}
    for case in cases:
        unique.setdefault(env_key(case), case)
    environments = list(unique.values()) if split == "dev" else [unique[key] for key in sorted(unique)]
    return cases, environments


def score(split, manifest, inputs, environments, directory):
    if digest(SOURCES[split]) != manifest["source_splits"][split]:
        raise ValueError(f"Gold source SHA-256 mismatch for {split}.")
    official = OfficialOracle(ROOT / "vendor/ppnl/executor-point-sg.py")
    if official.sha256 != manifest["official_executor"]:
        raise ValueError("Official executor SHA-256 mismatch.")
    gold = gold_rows(split)
    if any(
        any(blind[key] != row[key] for key in ("id", "grid", "candidate"))
        for blind, row in zip(inputs, gold, strict=True)
    ):
        raise ValueError("The blind cases and grading records differ.")
    candidate_rows = rows_at(directory / "candidates.jsonl")
    environment_rows = rows_at(directory / "environments.jsonl")
    metrics, candidate_scores, _, _ = grade(official, gold, candidate_rows, [], False)
    environment_scores = []
    for case, result in zip(environments, environment_rows, strict=True):
        if case["id"] != result["id"]:
            raise ValueError("Generated results are out of environment order.")
        grid = Grid.from_dict(case["grid"])
        text = result["repaired_path"]
        verdict = official.check(grid, text)
        delivered = result["repair_status"] in DELIVERED
        success = delivered and verdict.valid
        environment_scores.append(dict(
            id=case["id"],
            success=success,
            feasible=delivered and verdict.feasible,
            optimal=success and len(text.split()) == len(shortest_path(grid)),
            delivered=delivered,
            actual_verdict=verdict.label(),
        ))
    counts = {
        key: sum(row[key] for row in environment_scores)
        for key in ("success", "feasible", "optimal", "delivered")
    }
    summary = {
        key: metrics[key]
        for key in ("verification", "invalid_count", "step_correct", "reason_correct", "joint",
                    "candidate_repair", "by_reason", "repair_stops")
    }
    summary.update(
        environment=dict(n=len(environments), counts=counts),
        environment_stops=dict(Counter(row["repair_status"] for row in environment_rows)),
    )
    return summary, candidate_scores, environment_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="staged")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    manifest = read(RELEASE / "protocol.json")
    cases, environments = blind_inputs(args.split, manifest)
    if args.action == "predict":
        if args.checkpoint is None:
            parser.error("predict requires --checkpoint.")
        prompts, predict = load_runtime(args.checkpoint, args.device)
        cache = {}
        candidates = solve(cases, prompts, predict, args.mode, task="repair", generation_cache=cache)
        episodes = solve(
            environments, prompts, predict, args.mode, task="generate",
            generation_cache=cache if args.split == "dev" else None,
        )
        put(args.directory / "candidates.jsonl", candidates, True)
        put(args.directory / "environments.jsonl", episodes, True)
    else:
        metrics, candidates, episodes = score(args.split, manifest, cases, environments, args.directory)
        put(args.directory / "metrics.json", metrics)
        put(args.directory / "candidate_scores.jsonl", candidates, True)
        put(args.directory / "environment_scores.jsonl", episodes, True)
        print(json.dumps({"split": args.split, "environment": metrics["environment"],
                          "candidate_repair": metrics["candidate_repair"], "first_joint": metrics["joint"]}))


if __name__ == "__main__":
    main()
