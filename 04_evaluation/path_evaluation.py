from importlib import import_module

import torch

from ppnl.core import execute, shortest_path

from . import common


# Generate routes from maps and score the full planning pipeline.
# Make one draft from each map, then apply each repair method to the same drafts.
# Score true goal success and shortest paths with the grid executor, including optional loop removal.
def evaluate_end_to_end(output_root, arms, *, loop_metrics=True):
    out = output_root
    cases, grids = common.load_cases()
    if any(name == "wall_both" for name, _, _ in arms):
        wall = import_module("02_improvements.01_prompt_engineering.prompt").read_wall_prompt()
    network = common.load_baseline()
    prompts = common.workflow_io.templates()
    # Remember model answers so identical requests need no second run.
    cache = {}
    if loop_metrics:
        erase = import_module("02_improvements.04_loop_removal.loop_removal").erase

    environments = [dict(id=case["id"], grid=case["grid"]) for case in cases]
    drafts = common.policy.run_model_requests(
        [common.policy.generate(case, prompts) for case in environments], network.predict, cache
    )
    # Attach each model draft to its original map so all methods repair the same input.
    generated = [dict(case, candidate=draft["plan"]) for case, draft in zip(environments, drafts, strict=True)]
    # Save each case's prediction and verdict for later error analysis.
    common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / "draft.jsonl", drafts, True)

    metrics = []
    count = common.CASE_COUNT
    split = common.CASES_PER_SPLIT
    for arm, soft, gate in arms:
        score_loop_removal = loop_metrics and arm in ("plain", "wall_both")
        arm_prompts = dict(prompts, V=wall) if arm == "wall_both" else prompts
        results = common.repair_cases(
            cases + generated, arm_prompts, network.predict, soft_revisit=soft, endpoint=gate, cache=cache
        )
        optimal = 0
        erased_optimal = 0
        shortened = 0
        # Process each test case separately before counting results.
        for result, grid in zip(results[count:], grids, strict=True):
            # Only count path length for routes that actually reach the goal.
            if result["success"]:
                path = result["repaired_path"]
                # Use the exact shortest route to judge optimality.
                shortest_length = len(shortest_path(grid))
                optimal += len(path.split()) == shortest_length
                if score_loop_removal:
                    erased = erase(grid, path)
                    # Keep predictions aligned with the cases they came from.
                    assert execute(grid, erased).valid
                    result["erased"] = erased
                    erased_optimal += len(erased.split()) == shortest_length
                    shortened += path != erased

        common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / (arm + ".jsonl"), results, True)
        row = dict(
            model=common.BASELINE_NAME,
            arm=arm,
            single=sum(result["success"] for result in results[:split]),
            double=sum(result["success"] for result in results[split:count]),
            end=sum(result["success"] for result in results[count:]),
            optimal=optimal,
        )
        if score_loop_removal:
            row.update(erased_optimal=erased_optimal, shortened=shortened)
        metrics.append(row)
        # Save the measured counts used to build the final table.
        common.workflow_io.write_json_artifact(out / "metrics.json", metrics)
        # Show progress so the run can be checked while it is working.
        print(row, flush=True)

    # Drop this reference so its memory can be reused.
    del network
    # Free unused GPU memory before the next evaluation.
    torch.cuda.empty_cache()
    # Return the metrics for this run.
    return metrics


# Score repairs of the provided one-error and two-error routes.
# Apply each repair method separately to the frozen one-error and two-error routes.
# Separate batches keep the two reported repair rates easy to audit.
def evaluate_supplied_candidates(output_root, arms):
    out = output_root / "separate"
    cases, _ = common.load_cases()
    if any(name == "wall_both" for name, _, _ in arms):
        wall = import_module("02_improvements.01_prompt_engineering.prompt").read_wall_prompt()
    network = common.load_baseline()
    prompts = common.workflow_io.templates()

    metrics = []
    split = common.CASES_PER_SPLIT
    for arm, soft, gate in arms:
        arm_prompts = dict(prompts, V=wall) if arm == "wall_both" else prompts
        results = []
        # Process each test case separately before counting results.
        for batch in (cases[:split], cases[split:]):
            results.extend(
                common.repair_cases(batch, arm_prompts, network.predict, soft_revisit=soft, endpoint=gate)
            )

        common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / (arm + ".jsonl"), results, True)
        row = dict(
            model=common.BASELINE_NAME,
            arm=arm,
            single=sum(result["success"] for result in results[:split]),
            double=sum(result["success"] for result in results[split:]),
        )
        metrics.append(row)
        # Save the measured counts used to build the final table.
        common.workflow_io.write_json_artifact(out / "metrics.json", metrics)
        # Show progress so the run can be checked while it is working.
        print(row, flush=True)

    # Drop this reference so its memory can be reused.
    del network
    # Free unused GPU memory before the next evaluation.
    torch.cuda.empty_cache()
    # Return the metrics for this run.
    return metrics
