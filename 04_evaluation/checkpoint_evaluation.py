"""Predict on frozen inputs, score the results and save reproducible evaluation receipts."""

from collections import Counter, defaultdict
import gc
from importlib import import_module
import json
import time

import torch

from ppnl.core import Grid, parse_verdict, shortest_path

from .executor_adapter import ExecutorFeedback, OfficialOracle

workflow_io = import_module("01_baseline.workflow.io")
policy = import_module("01_baseline.workflow.policy")
Network = import_module("01_baseline.workflow.model").Network
ERROR_SETS, LABELS, ROOT = workflow_io.ERROR_SETS, workflow_io.LABELS, workflow_io.ROOT

SOURCES = {"dev": ROOT / "data/derived/dev.jsonl", **workflow_io.SOURCES}
METRIC = "exact_line_by_gold_supported_type_v1"


# Load the reference answers for evaluation.
def gold_rows(split):
    return [r for r in workflow_io.rows_at(SOURCES[split]) if r.get("task", "verification") == "verification"]


# Give equivalent maps a shared evaluation key.
def env_key(case):
    grid = case["grid"]
    return (
        grid["rows"],
        grid["cols"],
        tuple(sorted(map(tuple, grid["obstacles"]))),
        tuple(grid["start"]),
        tuple(grid["goal"]),
    )


# Get model outputs for the requested task.
# Generate the model outputs needed for direct planning, verification, and repair.
# Use the same drafts for feedback comparisons so the methods face matching cases.
def predictions(blind, predict, full, separate_generation_batch=False, *, feedback=None):
    if any(set(r) != {"id", "grid", "candidate"} for r in blind):
        raise ValueError("Model input files must contain only blind fields")
    ps, cache = workflow_io.templates(), {}
    start = time.perf_counter()
    candidate = policy.run_model_requests([policy.repair(c, ps) for c in blind], predict, cache)
    unique = {}
    for c in blind:
        unique.setdefault(env_key(c), c)
    # Score each environment once, with a stable independent batch for the generation arms.
    envs = [unique[key] for key in sorted(unique)] if separate_generation_batch else list(unique.values())
    env_cache = {} if separate_generation_batch else cache
    generated = policy.run_model_requests([policy.generate(c, ps) for c in envs], predict, env_cache)
    if full:
        pending = [
            dict(id=c["id"], grid=c["grid"], candidate=g["plan"])
            for c, g in zip(envs, generated, strict=True)
        ]
        self_fix = policy.run_model_requests([policy.repair(c, ps) for c in pending], predict, env_cache)
        for draft, repair in zip(generated, self_fix, strict=True):
            # Keep predictions aligned with the cases they came from.
            assert draft["id"] == repair["id"]
            draft["self_repair"] = repair
        # Use the executor's answer for the control experiment when one is supplied.
        if feedback is not None:
            executor_repairs = policy.run_model_requests(
                [policy.repair(case, ps, feedback=feedback) for case in pending], predict, env_cache
            )
            for draft, repair in zip(generated, executor_repairs, strict=True):
                # Keep predictions aligned with the cases they came from.
                assert draft["id"] == repair["id"]
                draft["executor_repair"] = repair
    runtime = dict(
        inference_wall_s=time.perf_counter() - start,
        distinct_model_prompts=len(cache.keys() | env_cache.keys()),
        model_inputs_evaluated=len(cache) + (len(env_cache) if separate_generation_batch else 0),
    )
    # Use the executor's answer for the control experiment when one is supplied.
    if feedback is not None:
        runtime.update(executor_feedback_cpu_wall_s=feedback.seconds, executor_feedback_calls=feedback.calls)
    return candidate, generated, runtime


# Convert a verdict into the standard label set.
def canonical_verdict(text):
    parsed = parse_verdict(text)
    if parsed is None:
        return None
    valid, step, reason = parsed
    expected = "valid" if valid else f"invalid | step={step} | reason={reason}"
    return parsed if text == expected else None


# Check whether the predicted first error matches the reference.
# Compare a predicted diagnosis with the true first error and error type.
# Return separate counts for detection and fully correct structured feedback.
def structured_verification(gold, lines):
    """A type earns a true positive only for its complete canonical verdict, including the index."""
    support, predicted, matches = Counter(), Counter(), Counter()
    for row, output in zip(gold, lines, strict=True):
        expected = row["reason"] or "valid"
        parsed = canonical_verdict(output)
        kind = "malformed" if parsed is None else ("valid" if parsed[0] else parsed[2])
        support[expected] += 1
        predicted[kind] += 1
        if output == row["label"]:
            matches[expected] += 1
    per_type = {}
    for kind in LABELS:
        n, p, tp = support[kind], predicted[kind], matches[kind]
        per_type[kind] = dict(
            gold=n, predicted=p, tp=tp, fp=p - tp, fn=n - tp, f1=2 * tp / (n + p) if n else None
        )
    supported = [s["f1"] for s in per_type.values() if s["gold"]]
    exact = sum(matches.values())
    return dict(
        metric=METRIC,
        n=len(gold),
        exact=exact,
        exact_accuracy=exact / len(gold),
        structured_macro_f1=sum(supported) / len(supported),
        supported_types=len(supported),
        false_valid=predicted["valid"] - matches["valid"],
        malformed=predicted["malformed"],
        per_type=per_type,
    )


# Score predictions against the grid and reference labels.
# Use the executor to judge whether generated or repaired routes truly reach the goal.
# Keep feasibility, success, and shortest-path counts separate.
def grade(official, gold, candidate, generated, full, *, executor_feedback=False):
    begin = time.perf_counter()
    if [r["id"] for r in gold] != [r["id"] for r in candidate]:
        raise ValueError("Gold ID order mismatch")
    records = {r["id"]: r for r in gold}
    lines = [policy.format_verdict(a["verification"]) for a in candidate]
    verification = structured_verification(gold, lines)

    # Score one proposed route.
    def plan(source, text, delivered):
        # Turn the stored map into a grid object for exact checks.
        grid = Grid.from_dict(source["grid"])
        result = official.check(grid, text)
        # Use the exact shortest route to judge optimality.
        best = shortest_path(grid)
        return dict(
            success=bool(delivered and result.valid),
            feasible=bool(delivered and result.feasible),
            optimal=bool(delivered and result.valid and len(text.split()) == len(best)),
            delivered=delivered,
            actual_verdict=result.label(),
        )

    # Combine per-case scores into summary counts.
    def aggregate(vals):
        n = len(vals)
        counts = {k: sum(x[k] for x in vals) for k in ("success", "feasible", "optimal", "delivered")}
        return dict(n=n, counts=counts, **{k: v / n if n else None for k, v in counts.items()})

    by = defaultdict(list)
    scored = []
    matrix = Counter()
    for r, a, raw in zip(gold, candidate, lines, strict=True):
        # Turn the stored map into a grid object for exact checks.
        true = official.check(Grid.from_dict(r["grid"]), r["candidate"])
        assert true.label() == r["label"]
        result = canonical_verdict(raw)
        pred = "malformed" if result is None else ("valid" if result[0] else result[2])
        family = r["reason"] or "valid"
        matrix[family, pred] += 1
        z = dict(
            id=r["id"],
            gold=r["label"],
            prediction=raw,
            first_step_correct=False,
            reason_correct=False,
            joint=False,
            repair=plan(r, a["repaired_path"], a["repair_status"] in policy.DELIVERED),
        )
        if not r["valid"]:
            z.update(
                first_step_correct=result is not None and not result[0] and result[1] == r["step"],
                reason_correct=result is not None and not result[0] and result[2] == r["reason"],
                joint=raw == r["label"],
            )
        by[family].append(z)
        scored.append(z)
    invalid = [z for label, items in by.items() if label != "valid" for z in items]
    by_reason = {}
    for label, items in sorted(by.items()):
        predicted = {p: n for (y, p), n in matrix.items() if y == label}
        by_reason[label] = dict(
            n=len(items), prediction_counts=predicted, exact=sum(s["prediction"] == s["gold"] for s in items)
        )
        if label != "valid":
            by_reason[label].update(
                step_correct=sum(s["first_step_correct"] for s in items),
                reason_correct=sum(s["reason_correct"] for s in items),
                joint=sum(s["joint"] for s in items),
                repair=aggregate([s["repair"] for s in items]),
            )
    repair_arms = ("self_repair",) if full else ()
    if executor_feedback:
        repair_arms += ("executor_repair",)
    env_rows = []
    for g in generated:
        r = records[g["id"]]
        q = dict(id=g["id"], direct=plan(r, g["plan"], g["status"] != "malformed_C"))
        for arm in repair_arms:
            repair = g[arm]
            q[arm] = plan(r, repair["repaired_path"], repair["repair_status"] in policy.DELIVERED)
        env_rows.append(q)
    names = ("direct", *repair_arms)
    pipeline = {name: aggregate([r[name] for r in env_rows]) for name in names}
    metrics = dict(
        verification=verification,
        candidate_repair=aggregate([r["repair"] for r in invalid]),
        invalid_count=len(invalid),
        step_correct=sum(s["first_step_correct"] for s in invalid),
        reason_correct=sum(s["reason_correct"] for s in invalid),
        joint=sum(s["joint"] for s in invalid),
        valid_count=len(by["valid"]),
        valid_correct=sum(z["prediction"] == "valid" for z in by["valid"]),
        repair_stops=dict(Counter(a["repair_status"] for a in candidate)),
        by_reason=by_reason,
        pipeline=pipeline,
    )
    return metrics, scored, env_rows, time.perf_counter() - begin


# Run one evaluation split and save predictions and scores.
# Run one frozen split, save its predictions, and compute its metrics.
# Receipts and hashes let later runs detect changed inputs or outputs.
def evaluate(net, work, split, family, model_hash, full=False, *, executor_feedback=False):
    if executor_feedback and not full:
        raise ValueError("Executor feedback requires end-to-end evaluation")
    freeze = workflow_io.read(work / "data/protocol.json")
    blind_path = work / "data" / (split + ".jsonl")
    source = SOURCES[split]
    if freeze["metric"] != METRIC:
        raise ValueError("Scoring protocol differs from the frozen specification")
    # Store the file hash in protocol_hash so changes can be detected.
    protocol_hash = workflow_io.digest(work / "data/protocol.json")
    selection_hash = None
    if split in ERROR_SETS:
        selection_path = work / "selection.json"
        selection = workflow_io.read(selection_path)
        if (
            selection["protocol"] != protocol_hash
            or selection["primary_model"] != family
            or selection["scores"][family]["weights"] != model_hash
        ):
            # Reject a missing, incomplete, or mismatched model checkpoint.
            raise ValueError("Only the checkpoint selected on development may open the test inputs")
        # Store the file hash in selection_hash so changes can be detected.
        selection_hash = workflow_io.digest(selection_path)
    # Stop if the file no longer matches the frozen version.
    if workflow_io.digest(blind_path) != freeze["inputs"][split] or workflow_io.digest(source) != freeze["source_splits"][split]:
        raise ValueError("Evaluation split changed")
    official = OfficialOracle(ROOT / "vendor/ppnl/executor-point-sg.py")
    # The protocol pins the upstream file byte for byte, including comments. Document it here.
    assert official.sha256 == freeze["official_executor"]
    out = work / "scores" / family / split
    if (out / "done.json").exists():
        old = workflow_io.read(out / "done.json")
        if (
            old["protocol"] != protocol_hash
            or old["selection"] != selection_hash
            or old["weights"] != model_hash
            or old["full"] != full
            or old["inputs"] != workflow_io.digest(blind_path)
            or any(workflow_io.digest(out / name) != h for name, h in old["files"].items())
        ):
            raise ValueError("Evaluation receipt mismatch")
        recorded_control = old.get("executor_feedback", full and "executor_feedback_calls" in old)
        if recorded_control == executor_feedback:
            return workflow_io.read(out / "metrics.json")
    started = time.time()
    blind = workflow_io.rows_at(blind_path)
    candidate, generated, runtime = predictions(
        blind, net.predict, full, separate_generation_batch=split != "dev",
        feedback=ExecutorFeedback(official) if executor_feedback else None,
    )
    # Save each case's prediction and verdict for later error analysis.
    workflow_io.write_json_artifact(out / "candidate_predictions.jsonl", candidate, True)
    # Save each case's prediction and verdict for later error analysis.
    workflow_io.write_json_artifact(out / "generated_predictions.jsonl", generated, True)
    gold = gold_rows(split)
    metrics, details, env, elapsed = grade(
        official, gold, candidate, generated, full, executor_feedback=executor_feedback
    )
    # Save each case's prediction and verdict for later error analysis.
    workflow_io.write_json_artifact(out / "candidate_scores.jsonl", details, True)
    # Save each case's prediction and verdict for later error analysis.
    workflow_io.write_json_artifact(out / "generated_scores.jsonl", env, True)
    # Save the measured counts used to build the final table.
    workflow_io.write_json_artifact(out / "metrics.json", metrics)
    files = [
        "metrics.json",
        "candidate_predictions.jsonl",
        "generated_predictions.jsonl",
        "candidate_scores.jsonl",
        "generated_scores.jsonl",
    ]
    workflow_io.write_json_artifact(
        out / "done.json",
        dict(
            protocol=protocol_hash,
            selection=selection_hash,
            metric=METRIC,
            device=str(net.device),
            started_unix=started,
            completed_unix=time.time(),
            weights=model_hash,
            # Store the file hash in inputs so changes can be detected.
            inputs=workflow_io.digest(blind_path),
            full=full,
            executor_feedback=executor_feedback,
            **runtime,
            grading_cpu_wall_s=elapsed,
            files={f: workflow_io.digest(out / f) for f in files},
        ),
    )
    print(
        json.dumps(
            dict(
                split=split,
                model=model_hash[:10],
                full=full,
                exact=metrics["verification"]["exact"],
                structured_macro_f1=metrics["verification"]["structured_macro_f1"],
                repair=metrics["candidate_repair"]["success"],
                direct=metrics["pipeline"]["direct"]["success"],
            ),
            ensure_ascii=True,
        ),
        flush=True,
    )
    # Return the metrics for this run.
    return metrics


# Evaluate each requested split for one checkpoint.
# Load a checkpoint once, evaluate the requested splits, and release GPU memory afterward.
# This keeps the same model weights across all splits in a comparison.
def assess(work, folder, weights, family, splits, *, executor_feedback=False):
    # Load the saved model for this run.
    net = Network(folder)
    # Switch the model to inference mode.
    net.model.eval()
    result = {
        split: evaluate(net, work, split, family, weights, full, executor_feedback=executor_feedback)
        for split, full in splits
    }
    # Drop this reference so its memory can be reused.
    del net
    gc.collect()
    # Free unused GPU memory before the next evaluation.
    torch.cuda.empty_cache()
    return result
