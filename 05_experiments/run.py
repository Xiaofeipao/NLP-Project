"""Run the report's baseline, ablations, model selection and executor comparison."""

# 导入 argparse，供后续代码调用。
import argparse
# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module
# 导入 json，供后续代码调用。
import json
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path
# 导入 shutil，供后续代码调用。
import shutil
# 从 tempfile 导入 TemporaryDirectory，供当前模块使用。
from tempfile import TemporaryDirectory
# 导入 time，供后续代码调用。
import time

# 将 workflow_io 设为 import_module("01_baseline.workflow.io")。
workflow_io = import_module("01_baseline.workflow.io")
# 执行或补充当前语句：ROOT, ERROR_SETS = workflow_io.ROOT, workflow_io.ERROR_SETS。
ROOT, ERROR_SETS = workflow_io.ROOT, workflow_io.ERROR_SETS

# 将 CONTROL_ARMS 设为 ("direct", "self_repair", "executor_repair")。
CONTROL_ARMS = ("direct", "self_repair", "executor_repair")
# 将 CONTROL_METRICS 设为 ("feasible", "success", "optimal")。
CONTROL_METRICS = ("feasible", "success", "optimal")


# 定义 _run_evaluations 函数：封装当前模块的一个处理步骤。
def _run_evaluations(output, arms, *, loop_metrics=True):
    # 将 evaluation 设为 import_module("04_evaluation.path_evaluation")。
    evaluation = import_module("04_evaluation.path_evaluation")
    # 将 end 设为 evaluation.evaluate_end_to_end(output, arms, loop_metrics=loop_metrics)。
    end = evaluation.evaluate_end_to_end(output, arms, loop_metrics=loop_metrics)
    # 将 repair 设为 evaluation.evaluate_supplied_candidates(output, arms)。
    repair = evaluation.evaluate_supplied_candidates(output, arms)
    # 把 end, repair 作为当前函数的结果返回。
    return end, repair


# 定义 run_baseline 函数：单独复现冻结基线。
def run_baseline():
    # 将 common 设为 import_module("04_evaluation.common")。
    common = import_module("04_evaluation.common")
    # 将 output 设为 ROOT / "outputs/baseline_only"。
    output = ROOT / "outputs/baseline_only"
    # 执行或补充当前语句：(end,), (repair,) = _run_evaluations(output, (("plain", False, False),), loop_metrics=False)。
    (end,), (repair,) = _run_evaluations(output, (("plain", False, False),), loop_metrics=False)
    # 执行或补充当前语句：common.check_results(output, [common.result_row("Baseline", repair, end)], baseline_only=True)。
    common.check_results(output, [common.result_row("Baseline", repair, end)], baseline_only=True)
    # 输出当前进度或计算结果，便于检查运行过程。
    print("Verified the baseline result row.")


# 定义 run_ablations 函数：复现六种方法并核对公开结果表。
def run_ablations():
    # 将 common 设为 import_module("04_evaluation.common")。
    common = import_module("04_evaluation.common")
    # 将 wall_only 设为 import_module("02_improvements.01_prompt_engineering.run")。
    wall_only = import_module("02_improvements.01_prompt_engineering.run")
    # 将 arms 设为 import_module("03_combined_improvements.config").ARMS。
    arms = import_module("03_combined_improvements.config").ARMS
    # 将 output 设为 ROOT / "outputs"。
    output = ROOT / "outputs"
    # 执行或补充当前语句：generated_rows, supplied_rows = _run_evaluations(output, arms)。
    generated_rows, supplied_rows = _run_evaluations(output, arms)
    # 将 end 设为 {row["arm"]: row for row in generated_rows}。
    end = {row["arm"]: row for row in generated_rows}
    # 将 repair 设为 {row["arm"]: row for row in supplied_rows}。
    repair = {row["arm"]: row for row in supplied_rows}
    # 将 wall 设为 wall_only.run(output)。
    wall = wall_only.run(output)
    # 将 rows 设为 [。
    rows = [
        # 给当前数据结构或函数调用补充 common.result_row("Baseline", repair["plain"], end["plain"]) 这一项。
        common.result_row("Baseline", repair["plain"], end["plain"]),
        # 给当前数据结构或函数调用补充 common.result_row("Prompt engineering", wall, wall) 这一项。
        common.result_row("Prompt engineering", wall, wall),
        # 给当前数据结构或函数调用补充 common.result_row("Soft revisit penalty", repair["soft"], end["soft"]) 这一项。
        common.result_row("Soft revisit penalty", repair["soft"], end["soft"]),
        # 给当前数据结构或函数调用补充 common.result_row("Final goal check", repair["gate"], end["gate"]) 这一项。
        common.result_row("Final goal check", repair["gate"], end["gate"]),
        # 给当前数据结构或函数调用补充 common.result_row("Loop removal", repair["plain"], end["plain"], loop_removal_only=True) 这一项。
        common.result_row("Loop removal", repair["plain"], end["plain"], loop_removal_only=True),
        # 给当前数据结构或函数调用补充 common.result_row("Combined improvements", repair["wall_both"], end["wall_both"], erased=True) 这一项。
        common.result_row("Combined improvements", repair["wall_both"], end["wall_both"], erased=True),
    ]
    # 执行或补充当前语句：common.check_results(output, rows)。
    common.check_results(output, rows)
    # 输出当前进度或计算结果，便于检查运行过程。
    print("Verified all six result rows.")


# 定义 compare_backbones 函数：比较 Flan-T5-base 和 BART-base 的开发集表现。
def compare_backbones(work):
    # 将 prepare 设为 import_module("01_baseline.training.recipe").prepare。
    prepare = import_module("01_baseline.training.recipe").prepare

    # 将 folder 设为 ROOT / "05_experiments/model_selection"。
    folder = ROOT / "05_experiments/model_selection"
    # 将 expected 设为 workflow_io.read(folder / "selection.json")。
    expected = workflow_io.read(folder / "selection.json")
    # 执行或补充当前语句：prepare(work / "data")。
    prepare(work / "data")
    # 将 checkpoints 设为 {。
    checkpoints = {
        # 给当前数据结构或函数调用补充 "flan_t5_base": ROOT / "01_baseline/checkpoint" 这一项。
        "flan_t5_base": ROOT / "01_baseline/checkpoint",
        # 给当前数据结构或函数调用补充 "bart_base": folder / "bart_base" 这一项。
        "bart_base": folder / "bart_base",
    }
    # 将 models 设为 {}。
    models = {}
    # 按 family, checkpoint in checkpoints.items() 遍历，逐项执行下面的代码。
    for family, checkpoint in checkpoints.items():
        # 将 weights 设为 workflow_io.digest(checkpoint / "model.safetensors")。
        weights = workflow_io.digest(checkpoint / "model.safetensors")
        # 断言 weights == expected["scores"][family]["weights"]；不成立时立即停止，防止使用不符条件的数据。
        assert weights == expected["scores"][family]["weights"]
        # 将 models[family] 设为 checkpoint, weights。
        models[family] = checkpoint, weights
    # 将 scores 设为 score_development(work, models)。
    scores = score_development(work, models)
    # 将 chosen 设为 winner(scores)。
    chosen = winner(scores)
    # 输出当前进度或计算结果，便于检查运行过程。
    print(scores, chosen)
    # 断言 chosen == expected["primary_model"]；不成立时立即停止，防止使用不符条件的数据。
    assert chosen == expected["primary_model"]


# 定义 compare_executor_feedback 函数：在同一批初稿上比较模型和执行器反馈。
def compare_executor_feedback(work):
    # 导入 torch，供后续代码调用。
    import torch

    # 将 prepare 设为 import_module("01_baseline.training.recipe").prepare。
    prepare = import_module("01_baseline.training.recipe").prepare
    # 将 assess 设为 import_module("04_evaluation.checkpoint_evaluation").assess。
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    # 将 selection 设为 workflow_io.read(ROOT / "05_experiments/model_selection/selection.json")。
    selection = workflow_io.read(ROOT / "05_experiments/model_selection/selection.json")
    # 将 family 设为 "flan_t5_base"。
    family = "flan_t5_base"
    # 将 checkpoint 设为 ROOT / "01_baseline/checkpoint"。
    checkpoint = ROOT / "01_baseline/checkpoint"
    # 将 weights 设为 workflow_io.digest(checkpoint / "model.safetensors")。
    weights = workflow_io.digest(checkpoint / "model.safetensors")
    # 检查条件 selection["primary_model"] != family or selection["scores"][family]["weights"] != weights，成立时进入下面的分支。
    if selection["primary_model"] != family or selection["scores"][family]["weights"] != weights:
        # 抛出 ValueError("The paired comparison requires the frozen, selected Flan checkpoint")，向调用方报告错误。
        raise ValueError("The paired comparison requires the frozen, selected Flan checkpoint")

    # 执行或补充当前语句：prepare(work / "data")。
    prepare(work / "data")
    # 将 selected 设为 work / "selection.json"。
    selected = work / "selection.json"
    # 检查条件 selected.exists() and workflow_io.read(selected) != selection，成立时进入下面的分支。
    if selected.exists() and workflow_io.read(selected) != selection:
        # 抛出 ValueError(f"A different selection exists in {work}")，向调用方报告错误。
        raise ValueError(f"A different selection exists in {work}")
    # 执行或补充当前语句：workflow_io.write_json_artifact(selected, selection)。
    workflow_io.write_json_artifact(selected, selection)
    # 执行或补充当前语句：torch.set_num_threads(2)。
    torch.set_num_threads(2)
    # 执行或补充当前语句：torch.set_float32_matmul_precision("high")。
    torch.set_float32_matmul_precision("high")
    # 将 scores 设为 assess(。
    scores = assess(
        # 给当前数据结构或函数调用补充 work, checkpoint, weights, family 这一项。
        work, checkpoint, weights, family,
        # 给当前数据结构或函数调用补充 [("double_error", True), ("single_error", True)] 这一项。
        [("double_error", True), ("single_error", True)],
        # 将 executor_feedback 设为 True,。
        executor_feedback=True,
    )
    # 将 counts 设为 {。
    counts = {
        # 执行或补充当前语句：split: {。
        split: {
            # 执行或补充当前语句：arm: {key: scores[split]["pipeline"][arm]["counts"][key] for key in CONTROL_METRICS}。
            arm: {key: scores[split]["pipeline"][arm]["counts"][key] for key in CONTROL_METRICS}
            # 按 arm in CONTROL_ARMS 遍历，逐项执行下面的代码。
            for arm in CONTROL_ARMS
        }
        # 按 split in ERROR_SETS 遍历，逐项执行下面的代码。
        for split in ERROR_SETS
    }
    # 将 totals 设为 {。
    totals = {
        # 执行或补充当前语句：arm: {key: sum(split[arm][key] for split in counts.values()) for key in CONTROL_METRICS}。
        arm: {key: sum(split[arm][key] for split in counts.values()) for key in CONTROL_METRICS}
        # 按 arm in CONTROL_ARMS 遍历，逐项执行下面的代码。
        for arm in CONTROL_ARMS
    }
    # 将 size 设为 sum(score["pipeline"]["direct"]["n"] for score in scores.values())。
    size = sum(score["pipeline"]["direct"]["n"] for score in scores.values())
    # 将 output 设为 work / "summary.json"。
    output = work / "summary.json"
    # 执行或补充当前语句：workflow_io.write_json_artifact(output, dict(n=size, counts=totals, splits=counts))。
    workflow_io.write_json_artifact(output, dict(n=size, counts=totals, splits=counts))
    # 输出当前进度或计算结果，便于检查运行过程。
    print(json.dumps(dict(n=size, **totals), indent=2))
    # 将 expected 设为 workflow_io.read(Path(__file__).with_name("executor_control_reference.json"))。
    expected = workflow_io.read(Path(__file__).with_name("executor_control_reference.json"))
    # 检查条件 counts != expected，成立时进入下面的分支。
    if counts != expected:
        # 抛出 SystemExit(f"Paired comparison differs from the recorded Hope results. See {output}.")，向调用方报告错误。
        raise SystemExit(f"Paired comparison differs from the recorded Hope results. See {output}.")
    # 输出当前进度或计算结果，便于检查运行过程。
    print("Verified the paired executor-feedback comparison.")


# 定义 development 函数：封装当前模块的一个处理步骤。
def development(metrics):
    # 将 f1 设为 metrics["verification"]["structured_macro_f1"]。
    f1 = metrics["verification"]["structured_macro_f1"]
    # 将 repair 设为 metrics["candidate_repair"]["success"]。
    repair = metrics["candidate_repair"]["success"]
    # 将 direct 设为 metrics["pipeline"]["direct"]["success"]。
    direct = metrics["pipeline"]["direct"]["success"]
    # 把 dict(score=(direct + f1 + repair) / 3, structured_macro_f1=f1, repair=repair, direct=direct) 作为当前函数的结果返回。
    return dict(score=(direct + f1 + repair) / 3, structured_macro_f1=f1, repair=repair, direct=direct)


# 定义 winner 函数：封装当前模块的一个处理步骤。
def winner(scores):
    # 把 max( 作为当前函数的结果返回。
    return max(
        # 给当前数据结构或函数调用补充 scores 这一项。
        scores,
        # 将 key 设为 lambda name: (。
        key=lambda name: (
            # 给当前数据结构或函数调用补充 scores[name]["score"] 这一项。
            scores[name]["score"],
            # 给当前数据结构或函数调用补充 scores[name]["structured_macro_f1"] 这一项。
            scores[name]["structured_macro_f1"],
            # 给当前数据结构或函数调用补充 scores[name]["repair"] 这一项。
            scores[name]["repair"],
            # 将 name 设为 = "flan_t5_base",。
            name == "flan_t5_base",
        ),
    )


# 定义 train_and_compare 函数：封装当前模块的一个处理步骤。
def train_and_compare(work, bases, history=None):
    # 将 checkpoints 设为 import_module("01_baseline.training.checkpoints")。
    checkpoints = import_module("01_baseline.training.checkpoints")
    # 将 models_config 设为 import_module("01_baseline.training.recipe").MODELS。
    models_config = import_module("01_baseline.training.recipe").MODELS

    # 将 frozen 设为 workflow_io.read(work / "data/protocol.json")。
    frozen = workflow_io.read(work / "data/protocol.json")
    # 检查条件 frozen["quota"]["unit"] != "source state" or frozen["quota"]["states"] != 4000，成立时进入下面的分支。
    if frozen["quota"]["unit"] != "source state" or frozen["quota"]["states"] != 4000:
        # 抛出 ValueError("Part 1 uses the instructor-approved 4,000-state protocol")，向调用方报告错误。
        raise ValueError("Part 1 uses the instructor-approved 4,000-state protocol")
    # 将 models 设为 {f: checkpoints.get_checkpoint(work, bases, f, history, frozen) for f in models_config}。
    models = {f: checkpoints.get_checkpoint(work, bases, f, history, frozen) for f in models_config}
    # 执行或补充当前语句：checkpoints.export_models(work, models)。
    checkpoints.export_models(work, models)
    # 执行或补充当前语句：compare_and_test(work, models, frozen)。
    compare_and_test(work, models, frozen)


# 定义 score_development 函数：封装当前模块的一个处理步骤。
def score_development(work, models):
    # 导入 torch，供后续代码调用。
    import torch

    # 将 assess 设为 import_module("04_evaluation.checkpoint_evaluation").assess。
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    # 执行或补充当前语句：torch.set_num_threads(2)。
    torch.set_num_threads(2)
    # 执行或补充当前语句：torch.set_float32_matmul_precision("high")。
    torch.set_float32_matmul_precision("high")
    # 将 scores 设为 {}。
    scores = {}
    # 按 family, (folder, weights) in models.items() 遍历，逐项执行下面的代码。
    for family, (folder, weights) in models.items():
        # 将 metrics 设为 assess(work, folder, weights, family, [("dev", False)])["dev"]。
        metrics = assess(work, folder, weights, family, [("dev", False)])["dev"]
        # 将 scores[family] 设为 development(metrics)。
        scores[family] = development(metrics)
    # 把 scores 作为当前函数的结果返回。
    return scores


# 定义 compare_and_test 函数：封装当前模块的一个处理步骤。
def compare_and_test(work, models, frozen):
    # 将 assess 设为 import_module("04_evaluation.checkpoint_evaluation").assess。
    assess = import_module("04_evaluation.checkpoint_evaluation").assess

    # 将 scores 设为 score_development(work, models)。
    scores = score_development(work, models)
    # 按 family, score in scores.items() 遍历，逐项执行下面的代码。
    for family, score in scores.items():
        # 开始调用或定义 score.update，参数在后续行给出。
        score.update(
            # 将 weights 设为 models[family][1],。
            weights=models[family][1],
            # 将 metrics_sha256 设为 workflow_io.digest(work / "scores" / family / "dev/metrics.json"),。
            metrics_sha256=workflow_io.digest(work / "scores" / family / "dev/metrics.json"),
        )
    # 将 primary 设为 winner(scores)。
    primary = winner(scores)
    # 将 decision 设为 dict(。
    decision = dict(
        # 将 protocol 设为 workflow_io.digest(work / "data/protocol.json"),。
        protocol=workflow_io.digest(work / "data/protocol.json"),
        # 将 dev_inputs 设为 frozen["inputs"]["dev"],。
        dev_inputs=frozen["inputs"]["dev"],
        # 将 train_states 设为 4000,。
        train_states=4000,
        # 将 train_rows 设为 36800,。
        train_rows=36800,
        # 将 rule 设为 frozen["dev_selection"],。
        rule=frozen["dev_selection"],
        # 将 scores 设为 scores,。
        scores=scores,
        # 将 primary_model 设为 primary,。
        primary_model=primary,
    )
    # 将 path 设为 work / "selection.json"。
    path = work / "selection.json"
    # 检查条件 path.exists() and workflow_io.read(path) != decision，成立时进入下面的分支。
    if path.exists() and workflow_io.read(path) != decision:
        # 抛出 ValueError("A different formal selection already exists in this directory")，向调用方报告错误。
        raise ValueError("A different formal selection already exists in this directory")
    # 执行或补充当前语句：workflow_io.write_json_artifact(path, decision)。
    workflow_io.write_json_artifact(path, decision)
    # 输出当前进度或计算结果，便于检查运行过程。
    print(json.dumps(decision), flush=True)
    # 执行或补充当前语句：folder, weights = models[primary]。
    folder, weights = models[primary]
    # 执行或补充当前语句：assess(work, folder, weights, primary, [(split, True) for split in ("double_error", "single_error")])。
    assess(work, folder, weights, primary, [(split, True) for split in ("double_error", "single_error")])
    # 开始调用或定义 workflow_io.write_json_artifact，参数在后续行给出。
    workflow_io.write_json_artifact(
        # 给当前数据结构或函数调用补充 work / "study_done.json" 这一项。
        work / "study_done.json",
        # 开始调用或定义 dict，参数在后续行给出。
        dict(
            # 将 selection_sha256 设为 workflow_io.digest(path),。
            selection_sha256=workflow_io.digest(path),
            # 将 held_out_receipts 设为 {。
            held_out_receipts={
                # 执行或补充当前语句：split: workflow_io.digest(work / "scores" / primary / split / "done.json") for split in ERROR_SETS。
                split: workflow_io.digest(work / "scores" / primary / split / "done.json") for split in ERROR_SETS
            },
        ),
    )
    # 输出当前进度或计算结果，便于检查运行过程。
    print(json.dumps(dict(done=True, primary_model=primary)), flush=True)


# 定义 recheck 函数：在独立目录重跑并逐文件比对结果。
def recheck(work):
    """Cold inference in an empty directory. Compare the actual prediction and score files."""
    # 导入 torch，供后续代码调用。
    import torch

    # 将 models_config 设为 import_module("01_baseline.training.recipe").MODELS。
    models_config = import_module("01_baseline.training.recipe").MODELS

    # 将 started 设为 time.time()。
    started = time.time()
    # 将 frozen 设为 workflow_io.read(work / "data/protocol.json")。
    frozen = workflow_io.read(work / "data/protocol.json")
    # 将 models 设为 {}。
    models = {}
    # 按 family in models_config 遍历，逐项执行下面的代码。
    for family in models_config:
        # 将 model 设为 work / "models/expanded" / family。
        model = work / "models/expanded" / family
        # 将 weights 设为 workflow_io.digest(model / "model.safetensors")。
        weights = workflow_io.digest(model / "model.safetensors")
        # 检查条件 workflow_io.digest(model / "tokenizer.json") != models_config[family][3]，成立时进入下面的分支。
        if workflow_io.digest(model / "tokenizer.json") != models_config[family][3]:
            # 抛出 ValueError("Tokenizer differs from the frozen model")，向调用方报告错误。
            raise ValueError("Tokenizer differs from the frozen model")
        # 将 models[family] 设为 model, weights。
        models[family] = model, weights
    # 在受管理的上下文中使用 TemporaryDirectory(prefix="confirmation-", dir=work) as folder，退出时自动清理。
    with TemporaryDirectory(prefix="confirmation-", dir=work) as folder:
        # 将 fresh 设为 Path(folder)。
        fresh = Path(folder)
        # 执行或补充当前语句：(fresh / "data").mkdir()。
        (fresh / "data").mkdir()
        # 按 name in ["protocol.json", *(s + ".jsonl" for s in frozen["inputs"])] 遍历，逐项执行下面的代码。
        for name in ["protocol.json", *(s + ".jsonl" for s in frozen["inputs"])]:
            # 执行或补充当前语句：shutil.copyfile(work / "data" / name, fresh / "data" / name)。
            shutil.copyfile(work / "data" / name, fresh / "data" / name)
        # 执行或补充当前语句：compare_and_test(fresh, models, frozen)。
        compare_and_test(fresh, models, frozen)
        # 将 runs 设为 {}。
        runs = {}
        # 将 same 设为 workflow_io.digest(work / "selection.json") == workflow_io.digest(fresh / "selection.json")。
        same = workflow_io.digest(work / "selection.json") == workflow_io.digest(fresh / "selection.json")
        # 按 done in sorted((fresh / "scores").glob("*/*/done.json")) 遍历，逐项执行下面的代码。
        for done in sorted((fresh / "scores").glob("*/*/done.json")):
            # 将 directory 设为 done.parent.relative_to(fresh)。
            directory = done.parent.relative_to(fresh)
            # 将 receipt 设为 workflow_io.read(done)。
            receipt = workflow_io.read(done)
            # 将 checks 设为 {。
            checks = {
                # 执行或补充当前语句：f: workflow_io.digest(fresh / directory / f) == workflow_io.digest(work / directory / f) for f in receipt["files"]。
                f: workflow_io.digest(fresh / directory / f) == workflow_io.digest(work / directory / f) for f in receipt["files"]
            }
            # 将 same 设为 same and all(checks.values())。
            same = same and all(checks.values())
            # 将 runs[directory.relative_to("scores").as_posix()] 设为 dict(same_files=checks, **receipt)。
            runs[directory.relative_to("scores").as_posix()] = dict(same_files=checks, **receipt)
        # 将 report 设为 dict(。
        report = dict(
            # 将 identical 设为 same,。
            identical=same,
            # 将 gpu 设为 torch.cuda.get_device_name(),。
            gpu=torch.cuda.get_device_name(),
            # 将 started_unix 设为 started,。
            started_unix=started,
            # 将 completed_unix 设为 time.time(),。
            completed_unix=time.time(),
            # 将 selection 设为 workflow_io.digest(fresh / "selection.json"),。
            selection=workflow_io.digest(fresh / "selection.json"),
            # 将 runs 设为 runs,。
            runs=runs,
        )
        # 检查条件 not same，成立时进入下面的分支。
        if not same:
            # 执行或补充当前语句：shutil.copytree(fresh, work / (fresh.name + "-differences"))。
            shutil.copytree(fresh, work / (fresh.name + "-differences"))
        # 执行或补充当前语句：workflow_io.write_json_artifact(work / "rerun_confirmation.json", report)。
        workflow_io.write_json_artifact(work / "rerun_confirmation.json", report)
        # 检查条件 not same，成立时进入下面的分支。
        if not same:
            # 抛出 ValueError("Independent run differs. Both sets of predictions have been preserved.")，向调用方报告错误。
            raise ValueError("Independent run differs. Both sets of predictions have been preserved.")
        # 开始调用或定义 print，参数在后续行给出。
        print(
            # 给当前数据结构或函数调用补充 json.dumps(dict(identical=True, checked_files=sum(len(r["same_files"]) for r in runs.values()))) 这一项。
            json.dumps(dict(identical=True, checked_files=sum(len(r["same_files"]) for r in runs.values()))),
            # 将 flush 设为 True,。
            flush=True,
        )


# 定义 main 函数：封装当前模块的一个处理步骤。
def main():
    # 将 parser 设为 argparse.ArgumentParser(description=__doc__)。
    parser = argparse.ArgumentParser(description=__doc__)
    # 将 commands 设为 parser.add_subparsers(required=True)。
    commands = parser.add_subparsers(required=True)
    # 执行或补充当前语句：commands.add_parser("baseline", help="Evaluate the frozen Flan baseline").set_defaults(action=run_baseline)。
    commands.add_parser("baseline", help="Evaluate the frozen Flan baseline").set_defaults(action=run_baseline)
    # 执行或补充当前语句：commands.add_parser("ablations", help="Run all six methods").set_defaults(action=run_ablations)。
    commands.add_parser("ablations", help="Run all six methods").set_defaults(action=run_ablations)

    # 将 selection 设为 commands.add_parser("select-model", help="Compare the bundled Flan and BART checkpoints")。
    selection = commands.add_parser("select-model", help="Compare the bundled Flan and BART checkpoints")
    # 执行或补充当前语句：selection.add_argument("--work", type=Path, default=ROOT / "outputs/model_selection")。
    selection.add_argument("--work", type=Path, default=ROOT / "outputs/model_selection")
    # 执行或补充当前语句：selection.set_defaults(action=compare_backbones)。
    selection.set_defaults(action=compare_backbones)

    # 将 control 设为 commands.add_parser("executor-control", help="Run the paired executor-feedback control")。
    control = commands.add_parser("executor-control", help="Run the paired executor-feedback control")
    # 执行或补充当前语句：control.add_argument("--work", type=Path, default=ROOT / "outputs/executor_control")。
    control.add_argument("--work", type=Path, default=ROOT / "outputs/executor_control")
    # 执行或补充当前语句：control.set_defaults(action=compare_executor_feedback)。
    control.set_defaults(action=compare_executor_feedback)

    # 将 study 设为 commands.add_parser("study", help="Train or reuse checkpoints, then select and evaluate the winner")。
    study = commands.add_parser("study", help="Train or reuse checkpoints, then select and evaluate the winner")
    # 执行或补充当前语句：study.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")。
    study.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    # 执行或补充当前语句：study.add_argument("--bases", type=Path, required=True)。
    study.add_argument("--bases", type=Path, required=True)
    # 执行或补充当前语句：study.add_argument("--history", type=Path, help="Reuse the original uniform Flan checkpoint")。
    study.add_argument("--history", type=Path, help="Reuse the original uniform Flan checkpoint")
    # 执行或补充当前语句：study.set_defaults(action=train_and_compare)。
    study.set_defaults(action=train_and_compare)

    # 将 repeat 设为 commands.add_parser("recheck", help="Repeat a completed study in a clean directory")。
    repeat = commands.add_parser("recheck", help="Repeat a completed study in a clean directory")
    # 执行或补充当前语句：repeat.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")。
    repeat.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    # 执行或补充当前语句：repeat.set_defaults(action=recheck)。
    repeat.set_defaults(action=recheck)

    # 将 args 设为 vars(parser.parse_args())。
    args = vars(parser.parse_args())
    # 将 action 设为 args.pop("action")。
    action = args.pop("action")
    # 执行或补充当前语句：action(**{name: value.resolve() if isinstance(value, Path) else value for name, value in args.items()})。
    action(**{name: value.resolve() if isinstance(value, Path) else value for name, value in args.items()})


# 检查条件 __name__ == "__main__"，成立时进入下面的分支。
if __name__ == "__main__":
    # 执行或补充当前语句：main()。
    main()
