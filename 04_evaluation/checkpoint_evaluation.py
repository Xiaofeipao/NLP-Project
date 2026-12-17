# Blind inference, structured diagnosis metrics and evaluation receipts.

"""Predict on frozen inputs, score the results and save reproducible evaluation receipts."""

from collections import Counter, defaultdict
import gc
from importlib import import_module
import json
import time

import torch

from .grid_rules import Grid, parse_verdict, shortest_path

from .executor_adapter import ExecutorFeedback, OfficialOracle

workflow_io = import_module("01_baseline.workflow.io")
policy = import_module("01_baseline.workflow.policy")
Network = import_module("01_baseline.workflow.model").Network
ERROR_SETS, LABELS, ROOT = workflow_io.ERROR_SETS, workflow_io.LABELS, workflow_io.ROOT

SOURCES = {"dev": ROOT / "04_evaluation/data/dev_gold.jsonl", **workflow_io.SOURCES}
# Identify the frozen exact-diagnosis scoring definition used by evaluation receipts.
METRIC = "exact_line_by_gold_supported_type_v1"


# Load the reference verification examples for a named data split.
def gold_rows(split):
    return [r for r in workflow_io.rows_at(SOURCES[split]) if r.get("task", "verification") == "verification"]


# Create a hashable key including map size, walls, start and goal for environment deduplication.
def env_key(case):
    grid = case["grid"]
    return (
        grid["rows"],
        grid["cols"],
        tuple(sorted(map(tuple, grid["obstacles"]))),
        tuple(grid["start"]),
        tuple(grid["goal"]),
    )


# Run blind candidate repair and unique-map generation, with optional self/executor repairs.
def predictions(blind, predict, full, separate_generation_batch=False, *, feedback=None):
    if any(set(r) != {"id", "grid", "candidate"} for r in blind):
        raise ValueError("Model input files must contain only blind fields")
    ps, cache = workflow_io.templates(), {}
    start = time.perf_counter()
    # Run repair on the supplied invalid or valid candidates using the shared scheduler.
    candidate = policy.run_model_requests([policy.repair(c, ps) for c in blind], predict, cache)
    unique = {}
    for c in blind:
        unique.setdefault(env_key(c), c)
    # Score each environment once, with a stable independent batch for the generation arms.
    # Deduplicate maps and choose the recorded ordering for the generation batch.
    envs = [unique[key] for key in sorted(unique)] if separate_generation_batch else list(unique.values())
    # Use an independent generation cache when the split protocol requires separate batches.
    env_cache = {} if separate_generation_batch else cache
    # Build the collection of generated drafts or map/candidate records used in end-to-end evaluation.
    generated = policy.run_model_requests([policy.generate(c, ps) for c in envs], predict, env_cache)
    if full:
        # Attach each generated draft to its original map as the candidate for subsequent repair.
        pending = [
            dict(id=c["id"], grid=c["grid"], candidate=g["plan"])
            for c, g in zip(envs, generated, strict=True)
        ]
        # Apply model-based verification and repair to the generated draft batch.
        self_fix = policy.run_model_requests([policy.repair(c, ps) for c in pending], predict, env_cache)
        for draft, repair in zip(generated, self_fix, strict=True):
            assert draft["id"] == repair["id"]
            draft["self_repair"] = repair
        if feedback is not None:
            # Repair the same generated drafts using exact executor feedback.
            executor_repairs = policy.run_model_requests(
                [policy.repair(case, ps, feedback=feedback) for case in pending], predict, env_cache
            )
            for draft, repair in zip(generated, executor_repairs, strict=True):
                assert draft["id"] == repair["id"]
                draft["executor_repair"] = repair
    # Collect prediction time and model-request counts for the evaluation receipt.
    runtime = dict(
        inference_wall_s=time.perf_counter() - start,
        distinct_model_prompts=len(cache.keys() | env_cache.keys()),
        model_inputs_evaluated=len(cache) + (len(env_cache) if separate_generation_batch else 0),
    )
    if feedback is not None:
        runtime.update(executor_feedback_cpu_wall_s=feedback.seconds, executor_feedback_calls=feedback.calls)
    return candidate, generated, runtime


# Parse a verdict and reject spelling or spacing that differs from its canonical form.
def canonical_verdict(text):
    parsed = parse_verdict(text)
    if parsed is None:
        # Return no result when no valid value or reachable route was found.
        return None
    valid, step, reason = parsed
    expected = "valid" if valid else f"invalid | step={step} | reason={reason}"
    return parsed if text == expected else None


# Measure exact diagnostic-line matches and macro F1 over supported gold error types.
def structured_verification(gold, lines):
    """A type earns a true positive only for its complete canonical verdict, including the index."""
    support, predicted, matches = Counter(), Counter(), Counter()
    for row, output in zip(gold, lines, strict=True):
        # Use the gold error reason as the class, or valid when the reference has no error.
        expected = row["reason"] or "valid"
        parsed = canonical_verdict(output)
        kind = "malformed" if parsed is None else ("valid" if parsed[0] else parsed[2])
        support[expected] += 1
        predicted[kind] += 1
        # Count a true positive only for the complete canonical diagnostic line, including its index.
        if output == row["label"]:
            matches[expected] += 1
    per_type = {}
    for kind in LABELS:
        n, p, tp = support[kind], predicted[kind], matches[kind]
        per_type[kind] = dict(
            gold=n, predicted=p, tp=tp, fp=p - tp, fn=n - tp, f1=2 * tp / (n + p) if n else None
        )
    # Exclude absent gold classes from the structured macro-F1 average.
    supported = [s["f1"] for s in per_type.values() if s["gold"]]
    # Count complete diagnostic-line matches across all supported classes.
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


# Score diagnoses and routes against reference answers, actual execution and BFS shortest lengths.
def grade(official, gold, candidate, generated, full, *, executor_feedback=False):
    # Start timing actual execution and metric aggregation.
    begin = time.perf_counter()
    if [r["id"] for r in gold] != [r["id"] for r in candidate]:
        raise ValueError("Gold ID order mismatch")
    # Index gold examples by their identifiers so generated routes recover the correct grid.
    records = {r["id"]: r for r in gold}
    # Serialize candidate diagnoses into the exact text format used by the scoring protocol.
    lines = [policy.format_verdict(a["verification"]) for a in candidate]
    # Score error diagnosis independently of whether the later repair succeeds.
    verification = structured_verification(gold, lines)

    # Score one route, requiring delivery before feasibility, success or optimality can count.
    def plan(source, text, delivered):
        grid = Grid.from_dict(source["grid"])
        result = official.check(grid, text)
        # Find the actual BFS-shortest route used to judge optimality.
        best = shortest_path(grid)
        return dict(
            success=bool(delivered and result.valid),
            feasible=bool(delivered and result.feasible),
            optimal=bool(delivered and result.valid and len(text.split()) == len(best)),
            delivered=delivered,
            actual_verdict=result.label(),
        )

    # Sum per-case Boolean outcomes and divide each total by the case count.
    def aggregate(vals):
        n = len(vals)
        counts = {k: sum(x[k] for x in vals) for k in ("success", "feasible", "optimal", "delivered")}
        return dict(n=n, counts=counts, **{k: v / n if n else None for k, v in counts.items()})

    by = defaultdict(list)
    scored = []
    # Count each gold-label/predicted-label pair for the diagnosis breakdown.
    matrix = Counter()
    for r, a, raw in zip(gold, candidate, lines, strict=True):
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
    # Restrict candidate-repair and localization metrics to originally invalid candidates.
    invalid = [z for label, items in by.items() if label != "valid" for z in items]
    # Collect diagnostic and repair statistics grouped by the original failure type.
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
    # Select which generated-route repair variants are included in this evaluation.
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
    # Aggregate the per-environment outcomes for each requested planning pipeline.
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


# Validate one frozen split, run or reuse verified outputs, and write predictions and a receipt.
def evaluate(net, work, split, family, model_hash, full=False, *, executor_feedback=False):
    if executor_feedback and not full:
        raise ValueError("Executor feedback requires end-to-end evaluation")
    # Load the frozen data hashes, training budget and evaluation rules for this run.
    freeze = workflow_io.read(work / "data/protocol.json")
    # Locate the model-input file containing only permitted blind fields.
    blind_path = work / "data" / (split + ".jsonl")
    source = SOURCES[split]
    if freeze["metric"] != METRIC:
        raise ValueError("Scoring protocol differs from the frozen specification")
    # Fingerprint the current experiment protocol for selection and evaluation receipts.
    protocol_hash = workflow_io.digest(work / "data/protocol.json")
    # Track the model-selection record used to authorize held-out evaluation.
    selection_hash = None
    if split in ERROR_SETS:
        # Locate the recorded development decision required before held-out scoring.
        selection_path = work / "selection.json"
        selection = workflow_io.read(selection_path)
        if (
            selection["protocol"] != protocol_hash
            or selection["primary_model"] != family
            or selection["scores"][family]["weights"] != model_hash
        ):
            raise ValueError("Only the checkpoint selected on development may open the test inputs")
        # Track the model-selection record used to authorize held-out evaluation.
        selection_hash = workflow_io.digest(selection_path)
    if workflow_io.digest(blind_path) != freeze["inputs"][split] or workflow_io.digest(source) != freeze["source_splits"][split]:
        raise ValueError("Evaluation split changed")
    # Construct the actual grid oracle and its upstream consistency check.
    official = OfficialOracle(ROOT / "04_evaluation/vendor/ppnl/executor-point-sg.py")
    assert official.sha256 == freeze["official_executor"]
    out = work / "scores" / family / split
    # Check whether a prior completed evaluation can be reused after validating its receipt.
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
    # Read only the frozen blind model-input fields for the prediction stage.
    blind = workflow_io.rows_at(blind_path)
    candidate, generated, runtime = predictions(
        blind, net.predict, full, separate_generation_batch=split != "dev",
        feedback=ExecutorFeedback(official) if executor_feedback else None,
    )
    workflow_io.write_json_artifact(out / "candidate_predictions.jsonl", candidate, True)
    workflow_io.write_json_artifact(out / "generated_predictions.jsonl", generated, True)
    # Load reference diagnoses after prediction outputs have been written.
    gold = gold_rows(split)
    metrics, details, env, elapsed = grade(
        official, gold, candidate, generated, full, executor_feedback=executor_feedback
    )
    workflow_io.write_json_artifact(out / "candidate_scores.jsonl", details, True)
    workflow_io.write_json_artifact(out / "generated_scores.jsonl", env, True)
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
    return metrics


# Load one checkpoint, evaluate the requested splits, and release the model afterward.
def assess(work, folder, weights, family, splits, *, executor_feedback=False):
    net = Network(folder)
    # Disable training-only behavior such as dropout for this evaluation.
    net.model.eval()
    result = {
        split: evaluate(net, work, split, family, weights, full, executor_feedback=executor_feedback)
        for split, full in splits
    }
    del net
    # Collect unreachable Python objects before releasing unused GPU allocations.
    gc.collect()
    # Release unused allocator blocks after model references are removed.
    torch.cuda.empty_cache()
    return result
