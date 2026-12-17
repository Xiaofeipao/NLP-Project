# Command-line orchestration of the frozen experiment and its recorded outputs.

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

# Name the direct, model-feedback and executor-feedback pipelines compared on paired drafts.
CONTROL_ARMS = ("direct", "self_repair", "executor_repair")
# Select feasibility, goal success and shortest-path success for the paired comparison.
CONTROL_METRICS = ("feasible", "success", "optimal")


# Run both map-to-route evaluation and repair of supplied invalid candidates.
def _run_evaluations(output, arms, *, loop_metrics=True):
    evaluation = import_module("04_evaluation.path_evaluation")
    end = evaluation.evaluate_end_to_end(output, arms, loop_metrics=loop_metrics)
    repair = evaluation.evaluate_supplied_candidates(output, arms)
    return end, repair


# Evaluate only the baseline arm and verify its published result row.
def run_baseline():
    common = import_module("04_evaluation.common")
    output = ROOT / "outputs/baseline_only"
    (end,), (repair,) = _run_evaluations(output, (("plain", False, False),), loop_metrics=False)
    common.check_results(output, [common.result_row("Baseline", repair, end)], baseline_only=True)
    print("Verified the baseline result row.")


# Evaluate all six reported methods and compare the assembled table with the reference.
def run_ablations():
    common = import_module("04_evaluation.common")
    wall_only = import_module("02_improvements.01_prompt_engineering.run")
    arms = import_module("03_combined_improvements.config").ARMS
    output = ROOT / "outputs"
    generated_rows, supplied_rows = _run_evaluations(output, arms)
    end = {row["arm"]: row for row in generated_rows}
    repair = {row["arm"]: row for row in supplied_rows}
    wall = wall_only.run(output)
    rows = [
        common.result_row("Baseline", repair["plain"], end["plain"]),
        common.result_row("Prompt engineering", wall, wall),
        common.result_row("Soft revisit penalty", repair["soft"], end["soft"]),
        common.result_row("Final goal check", repair["gate"], end["gate"]),
        common.result_row("Loop removal", repair["plain"], end["plain"], loop_removal_only=True),
        common.result_row("Combined improvements", repair["wall_both"], end["wall_both"], erased=True),
    ]
    common.check_results(output, rows)
    print("Verified all six result rows.")


# Score the bundled Flan/BART checkpoints on development data and verify the selected family.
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
        assert weights == expected["scores"][family]["weights"]
        models[family] = checkpoint, weights
    scores = score_development(work, models)
    # Select the family with the highest registered development objective.
    chosen = winner(scores)
    print(scores, chosen)
    assert chosen == expected["primary_model"]


# Compare direct, model-feedback and executor-feedback routes using frozen paired inputs.
def compare_executor_feedback(work):
    import torch

    prepare = import_module("01_baseline.training.recipe").prepare
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    selection = workflow_io.read(ROOT / "05_experiments/model_selection/selection.json")
    family = "flan_t5_base"
    checkpoint = ROOT / "01_baseline/checkpoint"
    weights = workflow_io.digest(checkpoint / "model.safetensors")
    if selection["primary_model"] != family or selection["scores"][family]["weights"] != weights:
        raise ValueError("The paired comparison requires the frozen, selected Flan checkpoint")

    prepare(work / "data")
    # Locate the working-directory model-selection record for the paired control.
    selected = work / "selection.json"
    if selected.exists() and workflow_io.read(selected) != selection:
        raise ValueError(f"A different selection exists in {work}")
    workflow_io.write_json_artifact(selected, selection)
    # Limit PyTorch CPU computation to two threads for the recorded evaluation/training setup.
    torch.set_num_threads(2)
    # Use the configured high-precision float32 matrix multiplication policy.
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
        for split in ERROR_SETS
    }
    totals = {
        arm: {key: sum(split[arm][key] for split in counts.values()) for key in CONTROL_METRICS}
        for arm in CONTROL_ARMS
    }
    size = sum(score["pipeline"]["direct"]["n"] for score in scores.values())
    output = work / "summary.json"
    workflow_io.write_json_artifact(output, dict(n=size, counts=totals, splits=counts))
    print(json.dumps(dict(n=size, **totals), indent=2))
    expected = workflow_io.read(Path(__file__).with_name("executor_control_reference.json"))
    if counts != expected:
        raise SystemExit(f"Paired comparison differs from the recorded Hope results. See {output}.")
    print("Verified the paired executor-feedback comparison.")


# Average direct success, structured macro F1 and invalid-candidate repair success.
def development(metrics):
    # Read development structured diagnostic F1 as one third of the selection objective.
    f1 = metrics["verification"]["structured_macro_f1"]
    # Read development repair success on invalid candidates as another selection component.
    repair = metrics["candidate_repair"]["success"]
    # Read development map-only direct success as the final selection component.
    direct = metrics["pipeline"]["direct"]["success"]
    return dict(score=(direct + f1 + repair) / 3, structured_macro_f1=f1, repair=repair, direct=direct)


# Select the highest development score using the declared deterministic tie-break order.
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


# Obtain both model families under the frozen training protocol, then select and test.
def train_and_compare(work, bases, history=None):
    checkpoints = import_module("01_baseline.training.checkpoints")
    # Read the pinned model-family definitions shared by training and evaluation.
    models_config = import_module("01_baseline.training.recipe").MODELS

    # Load the registered protocol used to constrain input data and model selection.
    frozen = workflow_io.read(work / "data/protocol.json")
    if frozen["quota"]["unit"] != "source state" or frozen["quota"]["states"] != 4000:
        raise ValueError("Part 1 uses the instructor-approved 4,000-state protocol")
    models = {f: checkpoints.get_checkpoint(work, bases, f, history, frozen) for f in models_config}
    checkpoints.export_models(work, models)
    compare_and_test(work, models, frozen)


# Evaluate each candidate checkpoint on development data and extract its selection metrics.
def score_development(work, models):
    import torch

    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    # Limit PyTorch CPU computation to two threads for the recorded evaluation/training setup.
    torch.set_num_threads(2)
    # Use the configured high-precision float32 matrix multiplication policy.
    torch.set_float32_matmul_precision("high")
    scores = {}
    for family, (folder, weights) in models.items():
        metrics = assess(work, folder, weights, family, [("dev", False)])["dev"]
        scores[family] = development(metrics)
    # Return the model-family scores used by the development selection rule.
    return scores


# Record development selection before evaluating the selected checkpoint on held-out splits.
def compare_and_test(work, models, frozen):
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    scores = score_development(work, models)
    for family, score in scores.items():
        score.update(
            weights=models[family][1],
            metrics_sha256=workflow_io.digest(work / "scores" / family / "dev/metrics.json"),
        )
    # Choose the model family using development scores and the fixed tie-break rule.
    primary = winner(scores)
    # Record the development scores, chosen model and fingerprints before opening held-out tests.
    decision = dict(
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
    print(json.dumps(decision), flush=True)
    folder, weights = models[primary]
    assess(work, folder, weights, primary, [(split, True) for split in ("double_error", "single_error")])
    workflow_io.write_json_artifact(
        work / "study_done.json",
        dict(
            selection_sha256=workflow_io.digest(path),
            held_out_receipts={
                split: workflow_io.digest(work / "scores" / primary / split / "done.json") for split in ERROR_SETS
            },
        ),
    )
    print(json.dumps(dict(done=True, primary_model=primary)), flush=True)


# Recompute a completed study in a fresh directory and compare prediction/score file hashes.
def recheck(work):
    """Cold inference in an empty directory. Compare the actual prediction and score files."""
    import torch

    # Read the pinned model-family definitions shared by training and evaluation.
    models_config = import_module("01_baseline.training.recipe").MODELS

    started = time.time()
    # Load the registered protocol used to constrain input data and model selection.
    frozen = workflow_io.read(work / "data/protocol.json")
    models = {}
    for family in models_config:
        model = work / "models/expanded" / family
        weights = workflow_io.digest(model / "model.safetensors")
        if workflow_io.digest(model / "tokenizer.json") != models_config[family][3]:
            raise ValueError("Tokenizer differs from the frozen model")
        models[family] = model, weights
    with TemporaryDirectory(prefix="confirmation-", dir=work) as folder:
        fresh = Path(folder)
        (fresh / "data").mkdir()
        for name in ["protocol.json", *(s + ".jsonl" for s in frozen["inputs"])]:
            shutil.copyfile(work / "data" / name, fresh / "data" / name)
        compare_and_test(fresh, models, frozen)
        # Collect per-run confirmation results for the reproducibility report.
        runs = {}
        # Track whether the repeated run matches the original selection and saved result files.
        same = workflow_io.digest(work / "selection.json") == workflow_io.digest(fresh / "selection.json")
        for done in sorted((fresh / "scores").glob("*/*/done.json")):
            directory = done.parent.relative_to(fresh)
            receipt = workflow_io.read(done)
            # Compare each repeated prediction/metric file with the original file fingerprint.
            checks = {
                f: workflow_io.digest(fresh / directory / f) == workflow_io.digest(work / directory / f) for f in receipt["files"]
            }
            # Track whether the repeated run matches the original selection and saved result files.
            same = same and all(checks.values())
            runs[directory.relative_to("scores").as_posix()] = dict(same_files=checks, **receipt)
        # Record the independent rerun comparison, device and completion timestamps.
        report = dict(
            identical=same,
            gpu=torch.cuda.get_device_name(),
            started_unix=started,
            completed_unix=time.time(),
            selection=workflow_io.digest(fresh / "selection.json"),
            runs=runs,
        )
        if not same:
            shutil.copytree(fresh, work / (fresh.name + "-differences"))
        workflow_io.write_json_artifact(work / "rerun_confirmation.json", report)
        if not same:
            raise ValueError("Independent run differs. Both sets of predictions have been preserved.")
        print(
            json.dumps(dict(identical=True, checked_files=sum(len(r["same_files"]) for r in runs.values()))),
            flush=True,
        )


# Parse the requested experiment subcommand and dispatch its resolved arguments.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Require one named experiment subcommand and attach its parser.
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
