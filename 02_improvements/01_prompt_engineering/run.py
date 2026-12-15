from importlib import import_module

from ppnl.core import Grid, shortest_path

common = import_module("04_evaluation.common")
from . import prompt


# Run this experiment and save its results.
# Score the alternate V prompt on supplied routes and on model-generated drafts.
# Keep the same checkpoint and cases so this run isolates the prompt change.
def run(out=common.workflow_io.ROOT / "outputs"):
    cases, _ = common.load_cases()
    wall = prompt.read_wall_prompt()
    # Confirm that the checkpoint still matches its recorded hash.
    assert common.workflow_io.digest(prompt.WALL_PROMPT) == "ec4b2daf97f69886c1ee19637495a602382b1e8f13b3b99389d467f8ce5f23bd"
    network = common.load_baseline()
    prompts = common.workflow_io.templates()
    assert prompts["V"] != wall
    prompts["V"] = wall

    drafts = common.workflow_io.rows_at(out / common.BASELINE_NAME / "draft.jsonl")
    # Keep predictions aligned with the cases they came from.
    assert [draft["id"] for draft in drafts] == [case["id"] for case in cases]
    generated = [
        dict(id=case["id"], grid=case["grid"], candidate=draft["plan"])
        # Process each test case separately before counting results.
        for case, draft in zip(cases, drafts, strict=True)
    ]

    metrics = {}
    split = common.CASES_PER_SPLIT
    # Process each test case separately before counting results.
    for key, batch in (("single", cases[:split]), ("double", cases[split:]), ("end", generated)):
        results = common.repair_cases(batch, prompts, network.predict)
        # Process each test case separately before counting results.
        for result, case in zip(results, batch, strict=True):
            result["optimal"] = result["success"] and len(result["repaired_path"].split()) == len(
                # Use the exact shortest route to judge optimality.
                shortest_path(Grid.from_dict(case["grid"]))
            )
        metrics[key] = sum(result["success"] for result in results)
        if key == "end":
            metrics["optimal"] = sum(result["optimal"] for result in results)
        common.workflow_io.write_json_artifact(out / "wall_only" / (key + ".jsonl"), results, True)
        # Show progress so the run can be checked while it is working.
        print(metrics, flush=True)
    # Save the measured counts used to build the final table.
    common.workflow_io.write_json_artifact(out / "wall_only/metrics.json", metrics)
    # Return the metrics for this run.
    return metrics


if __name__ == "__main__":
    run()
