# Command-line orchestration of the frozen experiment and its recorded outputs.

from importlib import import_module

from . import prompt

common = import_module("04_evaluation.common")
grid_rules = import_module("04_evaluation.grid_rules")


# Evaluate the alternative wall prompt using the frozen model and saved baseline drafts.
def run(out=common.workflow_io.ROOT / "outputs", *, draft_path=None):
    # The full ablation always supplies a shared draft directory.
    if draft_path is None:
        draft_path = out / common.BASELINE_NAME / "draft.jsonl"
    if not draft_path.is_file():
        raise FileNotFoundError(f"Missing drafts at {draft_path}. Run the baseline or ablations command first.")
    cases, _ = common.load_cases()
    wall = prompt.read_wall_prompt()
    assert common.workflow_io.digest(prompt.WALL_PROMPT) == "ec4b2daf97f69886c1ee19637495a602382b1e8f13b3b99389d467f8ce5f23bd"
    network = common.load_baseline()
    prompts = common.workflow_io.templates()
    assert prompts["V"] != wall
    prompts["V"] = wall

    drafts = common.workflow_io.rows_at(draft_path)
    assert [draft["id"] for draft in drafts] == [case["id"] for case in cases]
    # Build the collection of generated drafts or map/candidate records used in end-to-end evaluation.
    generated = [
        dict(id=case["id"], grid=case["grid"], candidate=draft["plan"])
        for case, draft in zip(cases, drafts, strict=True)
    ]

    metrics = {}
    # Use the fixed split boundary to separate single-error and double-error result blocks.
    split = common.CASES_PER_SPLIT
    for key, batch in (("single", cases[:split]), ("double", cases[split:]), ("end", generated)):
        results = common.repair_cases(batch, prompts, network.predict)
        for result, case in zip(results, batch, strict=True):
            result["optimal"] = result["success"] and len(result["repaired_path"].split()) == len(
                grid_rules.shortest_path(grid_rules.Grid.from_dict(case["grid"]))
            )
        metrics[key] = sum(result["success"] for result in results)
        if key == "end":
            metrics["optimal"] = sum(result["optimal"] for result in results)
        common.workflow_io.write_json_artifact(out / "wall_only" / (key + ".jsonl"), results, True)
        print(metrics, flush=True)
    common.workflow_io.write_json_artifact(out / "wall_only/metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    # A standalone baseline run writes into its own output directory.
    output = common.workflow_io.ROOT / "outputs"
    standalone_drafts = output / "baseline_only" / common.BASELINE_NAME / "draft.jsonl"
    run(output, draft_path=standalone_drafts if standalone_drafts.is_file() else None)
