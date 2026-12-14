"""Shared inputs, scoring and result-table checks for evaluation."""

# 导入 csv，供后续代码调用。
import csv
# 导入 hashlib，供后续代码调用。
import hashlib
# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module
# 导入 json，供后续代码调用。
import json

# 导入 torch，供后续代码调用。
import torch

# 从 ppnl.core 导入 Grid, execute，供当前模块使用。
from ppnl.core import Grid, execute

# 将 workflow_io 设为 import_module("01_baseline.workflow.io")。
workflow_io = import_module("01_baseline.workflow.io")
# 将 policy 设为 import_module("01_baseline.workflow.policy")。
policy = import_module("01_baseline.workflow.policy")
# 将 Network 设为 import_module("01_baseline.workflow.model").Network。
Network = import_module("01_baseline.workflow.model").Network

# 将 CASES_PER_SPLIT 设为 200。
CASES_PER_SPLIT = 200
# 将 CASE_COUNT 设为 len(workflow_io.ERROR_SETS) * CASES_PER_SPLIT。
CASE_COUNT = len(workflow_io.ERROR_SETS) * CASES_PER_SPLIT
# 将 BASELINE_NAME 设为 "baseline"。
BASELINE_NAME = "baseline"
# 将 BASELINE_WEIGHTS 设为 "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"。
BASELINE_WEIGHTS = "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"


# 定义 load_cases 函数：读取并校验冻结的单错和双错样本。
def load_cases():
    # 将 hashes 设为 workflow_io.read(workflow_io.ROOT / "04_evaluation/data/hashes.json")。
    hashes = workflow_io.read(workflow_io.ROOT / "04_evaluation/data/hashes.json")
    # 将 cases 设为 []。
    cases = []
    # 按 split in workflow_io.ERROR_SETS 遍历，逐项执行下面的代码。
    for split in workflow_io.ERROR_SETS:
        # 将 raw 设为 workflow_io.SOURCES[split].read_bytes()。
        raw = workflow_io.SOURCES[split].read_bytes()
        # 断言 hashlib.sha256(raw).hexdigest() == hashes[split]；不成立时立即停止，防止使用不符条件的数据。
        assert hashlib.sha256(raw).hexdigest() == hashes[split]
        # 开始调用或定义 cases.extend，参数在后续行给出。
        cases.extend(
            # 执行或补充当前语句：{key: row[key] for key in ("id", "grid", "candidate")}。
            {key: row[key] for key in ("id", "grid", "candidate")}
            # 按 row in map(json.loads, raw.splitlines()) 遍历，逐项执行下面的代码。
            for row in map(json.loads, raw.splitlines())
        )
    # 将 grids 设为 [Grid.from_dict(case["grid"]) for case in cases]。
    grids = [Grid.from_dict(case["grid"]) for case in cases]
    # 断言 len(cases) == CASE_COUNT；不成立时立即停止，防止使用不符条件的数据。
    assert len(cases) == CASE_COUNT
    # 断言 all(not execute(grid, case["candidate"]).valid for grid, case in zip(grids, cases, strict=True))；不成立时立即停止，防止使用不符条件的数据。
    assert all(not execute(grid, case["candidate"]).valid for grid, case in zip(grids, cases, strict=True))
    # 把 cases, grids 作为当前函数的结果返回。
    return cases, grids


# 定义 load_baseline 函数：核对权重哈希并载入冻结基线模型。
def load_baseline():
    # 执行或补充当前语句：torch.set_num_threads(2)。
    torch.set_num_threads(2)
    # 执行或补充当前语句：torch.set_float32_matmul_precision("high")。
    torch.set_float32_matmul_precision("high")
    # 输出当前进度或计算结果，便于检查运行过程。
    print(torch.cuda.get_device_name(), flush=True)
    # 将 checkpoint 设为 workflow_io.ROOT / "01_baseline/checkpoint"。
    checkpoint = workflow_io.ROOT / "01_baseline/checkpoint"
    # 断言 workflow_io.digest(checkpoint / "model.safetensors") == BASELINE_WEIGHTS；不成立时立即停止，防止使用不符条件的数据。
    assert workflow_io.digest(checkpoint / "model.safetensors") == BASELINE_WEIGHTS
    # 将 network 设为 Network(checkpoint, "cuda")。
    network = Network(checkpoint, "cuda")
    # 执行或补充当前语句：network.model.eval()。
    network.model.eval()
    # 把 network 作为当前函数的结果返回。
    return network


# 定义 repair_cases 函数：批量运行修复并用网格执行器判定成功。
def repair_cases(cases, prompts, predict, *, soft_revisit=False, endpoint=False, cache=None):
    # 将 episodes 设为 [。
    episodes = [
        # 执行或补充当前语句：policy.repair(case, prompts, soft_revisit=soft_revisit, endpoint=endpoint)。
        policy.repair(case, prompts, soft_revisit=soft_revisit, endpoint=endpoint)
        # 按 case in cases 遍历，逐项执行下面的代码。
        for case in cases
    ]
    # 将 results 设为 policy.run_model_requests(episodes, predict, cache)。
    results = policy.run_model_requests(episodes, predict, cache)
    # 按 case, result in zip(cases, results, strict=True) 遍历，逐项执行下面的代码。
    for case, result in zip(cases, results, strict=True):
        # 断言 result["id"] == case["id"]；不成立时立即停止，防止使用不符条件的数据。
        assert result["id"] == case["id"]
        # 将 result["success"] 设为 result["repair_status"] in policy.DELIVERED and execute(。
        result["success"] = result["repair_status"] in policy.DELIVERED and execute(
            # 执行或补充当前语句：Grid.from_dict(case["grid"]), result["repaired_path"]。
            Grid.from_dict(case["grid"]), result["repaired_path"]
        ).valid
    # 把 results 作为当前函数的结果返回。
    return results


# 定义 result_row 函数：把计数转换成结果表中的百分比。
def result_row(method, repair, end_to_end, *, erased=False, loop_removal_only=False):
    # 将 optimal_key 设为 "erased_optimal" if erased or loop_removal_only else "optimal"。
    optimal_key = "erased_optimal" if erased or loop_removal_only else "optimal"
    # 将 counts 设为 (repair["single"], repair["double"], end_to_end["end"], end_to_end[optimal_key])。
    counts = (repair["single"], repair["double"], end_to_end["end"], end_to_end[optimal_key])
    # 将 denominators 设为 (CASES_PER_SPLIT, CASES_PER_SPLIT, CASE_COUNT, CASE_COUNT)。
    denominators = (CASES_PER_SPLIT, CASES_PER_SPLIT, CASE_COUNT, CASE_COUNT)
    # 将 values 设为 [f"{100 * count / size:g}%" for count, size in zip(counts, denominators, strict=True)]。
    values = [f"{100 * count / size:g}%" for count, size in zip(counts, denominators, strict=True)]
    # 检查条件 loop_removal_only，成立时进入下面的分支。
    if loop_removal_only:
        # 将 values[:2] 设为 ["N/A", "N/A"]。
        values[:2] = ["N/A", "N/A"]
    # 把 [method, *values] 作为当前函数的结果返回。
    return [method, *values]


# 定义 check_results 函数：将新算出的指标和公开 CSV 对照。
def check_results(output, rows, *, baseline_only=False):
    # 将 reference 设为 workflow_io.ROOT / "04_evaluation/results.csv"。
    reference = workflow_io.ROOT / "04_evaluation/results.csv"
    # 在受管理的上下文中使用 reference.open(newline="") as stream，退出时自动清理。
    with reference.open(newline="") as stream:
        # 执行或补充当前语句：header, *expected = csv.reader(stream)。
        header, *expected = csv.reader(stream)
    # 将 results 设为 output / "results.csv"。
    results = output / "results.csv"
    # 在受管理的上下文中使用 results.open("w", newline="") as stream，退出时自动清理。
    with results.open("w", newline="") as stream:
        # 执行或补充当前语句：csv.writer(stream).writerows([header, *rows])。
        csv.writer(stream).writerows([header, *rows])
    # 检查条件 rows != (expected[:1] if baseline_only else expected)，成立时进入下面的分支。
    if rows != (expected[:1] if baseline_only else expected):
        # 抛出 SystemExit(，向调用方报告错误。
        raise SystemExit(
            # 执行或补充当前语句：f"Metrics differ. Compare {results.relative_to(workflow_io.ROOT)} "。
            f"Metrics differ. Compare {results.relative_to(workflow_io.ROOT)} "
            # 执行或补充当前语句：f"with {reference.relative_to(workflow_io.ROOT)}."。
            f"with {reference.relative_to(workflow_io.ROOT)}."
        )
