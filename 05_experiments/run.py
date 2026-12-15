"""Run the report's baseline, ablations, model selection and executor comparison."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

workflow_io = import_module("01_baseline.workflow.io")
ROOT, ERROR_SETS = workflow_io.ROOT, workflow_io.ERROR_SETS

# Name the three pipelines used in the paired feedback study.
CONTROL_ARMS = ("direct", "self_repair", "executor_repair")
# Track validity, goal success, and shortest-path success.
CONTROL_METRICS = ("feasible", "success", "optimal")


# Run both map-only planning and repair of supplied routes.
def _run_evaluations(output, arms, *, loop_metrics=True):
    evaluation = import_module("04_evaluation.path_evaluation")
    # Score planning from maps without a supplied route.
    end = evaluation.evaluate_end_to_end(output, arms, loop_metrics=loop_metrics)
    # Score repair of routes that already contain an error.
    repair = evaluation.evaluate_supplied_candidates(output, arms)
    return end, repair


# Run just the frozen baseline.
# Run only the unmodified repair policy on the frozen Flan checkpoint.
# Check its row against the reference table without running the other methods.
def run_baseline():
    common = import_module("04_evaluation.common")
    output = ROOT / "outputs/baseline_only"
    (end,), (repair,) = _run_evaluations(output, (("plain", False, False),), loop_metrics=False)
    # Fail if the measured numbers differ from the published table.
    common.check_results(output, [common.result_row("Baseline", repair, end)], baseline_only=True)
    # Show progress so the run can be checked while it is working.
    print("Verified the baseline result row.")


# Run the six reported methods and check their numbers.
# Run the baseline, four individual changes, and the combined method.
# Use the same frozen cases and checkpoint, then check all six published rows.
def run_ablations():
    common = import_module("04_evaluation.common")
    wall_only = import_module("02_improvements.01_prompt_engineering.run")
    arms = import_module("03_combined_improvements.config").ARMS
    output = ROOT / "outputs"
    generated_rows, supplied_rows = _run_evaluations(output, arms)
    end = {row["arm"]: row for row in generated_rows}
    repair = {row["arm"]: row for row in supplied_rows}
    # Run the wall-prompt method as its own comparison.
    wall = wall_only.run(output)
    # Build the six result rows in report order.
    rows = [
        common.result_row("Baseline", repair["plain"], end["plain"]),
        common.result_row("Prompt engineering", wall, wall),
        common.result_row("Soft revisit penalty", repair["soft"], end["soft"]),
        common.result_row("Final goal check", repair["gate"], end["gate"]),
        common.result_row("Loop removal", repair["plain"], end["plain"], loop_removal_only=True),
        common.result_row("Combined improvements", repair["wall_both"], end["wall_both"], erased=True),
    ]
    # Fail if the measured numbers differ from the published table.
    common.check_results(output, rows)
    # Show progress so the run can be checked while it is working.
    print("Verified all six result rows.")


# Compare Flan-T5-base with BART-base on development data.
# Score both bundled model families on development data.
# Check their weight hashes and confirm that the recorded winner is still selected.
def compare_backbones(work):
    prepare = import_module("01_baseline.training.recipe").prepare

    folder = ROOT / "05_experiments/model_selection"
    expected = workflow_io.read(folder / "selection.json")
    prepare(work / "data")
    checkpoints = {
        "flan_t5_base": ROOT / "01_baseline/checkpoint",
        "bart_base": folder / "bart_base",
    }
    models = {}
    for family, checkpoint in checkpoints.items():
        weights = workflow_io.digest(checkpoint / "model.safetensors")
        # Confirm that the checkpoint still matches its recorded hash.
        assert weights == expected["scores"][family]["weights"]
        # Keep this model and its verified weight hash for comparison.
        models[family] = checkpoint, weights
    scores = score_development(work, models)
    chosen = winner(scores)
    # Show progress so the run can be checked while it is working.
    print(scores, chosen)
    assert chosen == expected["primary_model"]


# Compare model feedback with executor feedback on the same drafts.
# Compare direct drafts, model-feedback repair, and executor-feedback repair on the same cases.
# The executor control changes feedback, while G still proposes replacement actions.
def compare_executor_feedback(work):
    import torch

    prepare = import_module("01_baseline.training.recipe").prepare
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    selection = workflow_io.read(ROOT / "05_experiments/model_selection/selection.json")
    family = "flan_t5_base"
    checkpoint = ROOT / "01_baseline/checkpoint"
    weights = workflow_io.digest(checkpoint / "model.safetensors")
    if selection["primary_model"] != family or selection["scores"][family]["weights"] != weights:
        # Reject a missing, incomplete, or mismatched model checkpoint.
        raise ValueError("The paired comparison requires the frozen, selected Flan checkpoint")

    prepare(work / "data")
    selected = work / "selection.json"
    if selected.exists() and workflow_io.read(selected) != selection:
        raise ValueError(f"A different selection exists in {work}")
    workflow_io.write_json_artifact(selected, selection)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    scores = assess(
        work, checkpoint, weights, family,
        [("double_error", True), ("single_error", True)],
        executor_feedback=True,
    )
    counts = {
        split: {
            arm: {key: scores[split]["pipeline"][arm]["counts"][key] for key in CONTROL_METRICS}
            for arm in CONTROL_ARMS
        }
        # Evaluate the one-error and two-error splits separately.
        for split in ERROR_SETS
    }
    totals = {
        arm: {key: sum(split[arm][key] for split in counts.values()) for key in CONTROL_METRICS}
        for arm in CONTROL_ARMS
    }
    size = sum(score["pipeline"]["direct"]["n"] for score in scores.values())
    output = work / "summary.json"
    workflow_io.write_json_artifact(output, dict(n=size, counts=totals, splits=counts))
    # Show progress so the run can be checked while it is working.
    print(json.dumps(dict(n=size, **totals), indent=2))
    expected = workflow_io.read(Path(__file__).with_name("executor_control_reference.json"))
    if counts != expected:
        raise SystemExit(f"Paired comparison differs from the recorded Hope results. See {output}.")
    # Show progress so the run can be checked while it is working.
    print("Verified the paired executor-feedback comparison.")


# Average direct planning, structured verification, and candidate repair scores.
# This is the fixed rule used to select a model before held-out evaluation.
def development(metrics):
    f1 = metrics["verification"]["structured_macro_f1"]
    repair = metrics["candidate_repair"]["success"]
    direct = metrics["pipeline"]["direct"]["success"]
    return dict(score=(direct + f1 + repair) / 3, structured_macro_f1=f1, repair=repair, direct=direct)


# Choose the model with the best development score.
# Choose the highest development score with stable tie breakers.
# Held-out test results do not take part in this choice.
def winner(scores):
    return max(
        scores,
        key=lambda name: (
            scores[name]["score"],
            scores[name]["structured_macro_f1"],
            scores[name]["repair"],
            name == "flan_t5_base",
        ),
    )


# Train both model families and compare their results.
# Train or resume both model families under the 4,000-source-state protocol.
# Export verified checkpoints before development selection and held-out scoring.
def train_and_compare(work, bases, history=None):
    checkpoints = import_module("01_baseline.training.checkpoints")
    models_config = import_module("01_baseline.training.recipe").MODELS

    frozen = workflow_io.read(work / "data/protocol.json")
    if frozen["quota"]["unit"] != "source state" or frozen["quota"]["states"] != 4000:
        raise ValueError("Part 1 uses the instructor-approved 4,000-state protocol")
    models = {f: checkpoints.get_checkpoint(work, bases, f, history, frozen) for f in models_config}
    checkpoints.export_models(work, models)
    compare_and_test(work, models, frozen)


# Score candidate models on development data.
def score_development(work, models):
    import torch

    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    scores = {}
    # Run the same procedure for each model family.
    for family, (folder, weights) in models.items():
        metrics = assess(work, folder, weights, family, [("dev", False)])["dev"]
        scores[family] = development(metrics)
    # Return the scores for this run.
    return scores


# Select a model on development data, then score held-out data.
def compare_and_test(work, models, frozen):
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    scores = score_development(work, models)
    for family, score in scores.items():
        score.update(
            weights=models[family][1],
            # Store the file hash in metrics_sha256 so changes can be detected.
            metrics_sha256=workflow_io.digest(work / "scores" / family / "dev/metrics.json"),
        )
    primary = winner(scores)
    decision = dict(
        # Store the file hash in protocol so changes can be detected.
        protocol=workflow_io.digest(work / "data/protocol.json"),
        dev_inputs=frozen["inputs"]["dev"],
        train_states=4000,
        train_rows=36800,
        rule=frozen["dev_selection"],
        scores=scores,
        primary_model=primary,
    )
    path = work / "selection.json"
    if path.exists() and workflow_io.read(path) != decision:
        raise ValueError("A different formal selection already exists in this directory")
    workflow_io.write_json_artifact(path, decision)
    # Show progress so the run can be checked while it is working.
    print(json.dumps(decision), flush=True)
    folder, weights = models[primary]
    assess(work, folder, weights, primary, [(split, True) for split in ("double_error", "single_error")])
    workflow_io.write_json_artifact(
        work / "study_done.json",
        dict(
            # Store the file hash in selection_sha256 so changes can be detected.
            selection_sha256=workflow_io.digest(path),
            held_out_receipts={
                split: workflow_io.digest(work / "scores" / primary / split / "done.json") for split in ERROR_SETS
            },
        ),
    )
    # Show progress so the run can be checked while it is working.
    print(json.dumps(dict(done=True, primary_model=primary)), flush=True)


# Repeat a completed study and compare its saved files.
# Repeat a finished study in a fresh temporary directory.
# Compare saved predictions and score files byte-for-byte with the first run.
def recheck(work):
    """Cold inference in an empty directory. Compare the actual prediction and score files."""
    import torch

    models_config = import_module("01_baseline.training.recipe").MODELS

    started = time.time()
    frozen = workflow_io.read(work / "data/protocol.json")
    models = {}
    # Run the same procedure for each model family.
    for family in models_config:
        model = work / "models/expanded" / family
        weights = workflow_io.digest(model / "model.safetensors")
        # Stop if the file no longer matches the frozen version.
        if workflow_io.digest(model / "tokenizer.json") != models_config[family][3]:
            raise ValueError("Tokenizer differs from the frozen model")
        # Keep this model and its verified weight hash for comparison.
        models[family] = model, weights
    # Stage files here until the full checkpoint or comparison is ready.
    with TemporaryDirectory(prefix="confirmation-", dir=work) as folder:
        fresh = Path(folder)
        # Create the output directory if it is missing.
        (fresh / "data").mkdir()
        for name in ["protocol.json", *(s + ".jsonl" for s in frozen["inputs"])]:
            shutil.copyfile(work / "data" / name, fresh / "data" / name)
        compare_and_test(fresh, models, frozen)
        runs = {}
        # Store the file hash in same so changes can be detected.
        same = workflow_io.digest(work / "selection.json") == workflow_io.digest(fresh / "selection.json")
        for done in sorted((fresh / "scores").glob("*/*/done.json")):
            directory = done.parent.relative_to(fresh)
            receipt = workflow_io.read(done)
            checks = {
                f: workflow_io.digest(fresh / directory / f) == workflow_io.digest(work / directory / f) for f in receipt["files"]
            }
            same = same and all(checks.values())
            runs[directory.relative_to("scores").as_posix()] = dict(same_files=checks, **receipt)
        report = dict(
            identical=same,
            gpu=torch.cuda.get_device_name(),
            started_unix=started,
            completed_unix=time.time(),
            # Store the file hash in selection so changes can be detected.
            selection=workflow_io.digest(fresh / "selection.json"),
            runs=runs,
        )
        if not same:
            shutil.copytree(fresh, work / (fresh.name + "-differences"))
        # Save rerun_confirmation.json so the result can be checked or reused.
        workflow_io.write_json_artifact(work / "rerun_confirmation.json", report)
        if not same:
            raise ValueError("Independent run differs. Both sets of predictions have been preserved.")
        # Show progress so the run can be checked while it is working.
        print(
            json.dumps(dict(identical=True, checked_files=sum(len(r["same_files"]) for r in runs.values()))),
            flush=True,
        )


# Read the command-line options and start the requested experiment.
# Map each command-line subcommand to one experiment function.
# This is the public entry point used by the README run commands.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    commands.add_parser("baseline", help="Evaluate the frozen Flan baseline").set_defaults(action=run_baseline)
    commands.add_parser("ablations", help="Run all six methods").set_defaults(action=run_ablations)

    selection = commands.add_parser("select-model", help="Compare the bundled Flan and BART checkpoints")
    selection.add_argument("--work", type=Path, default=ROOT / "outputs/model_selection")
    selection.set_defaults(action=compare_backbones)

    control = commands.add_parser("executor-control", help="Run the paired executor-feedback control")
    control.add_argument("--work", type=Path, default=ROOT / "outputs/executor_control")
    control.set_defaults(action=compare_executor_feedback)

    study = commands.add_parser("study", help="Train or reuse checkpoints, then select and evaluate the winner")
    study.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    study.add_argument("--bases", type=Path, required=True)
    study.add_argument("--history", type=Path, help="Reuse the original uniform Flan checkpoint")
    study.set_defaults(action=train_and_compare)

    repeat = commands.add_parser("recheck", help="Repeat a completed study in a clean directory")
    repeat.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    repeat.set_defaults(action=recheck)

    args = vars(parser.parse_args())
    action = args.pop("action")
    action(**{name: value.resolve() if isinstance(value, Path) else value for name, value in args.items()})


if __name__ == "__main__":
    main()
