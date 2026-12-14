# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module

# 导入 torch，供后续代码调用。
import torch

# 从 ppnl.core 导入 execute, shortest_path，供当前模块使用。
from ppnl.core import execute, shortest_path

# 从 . 导入 common，供当前模块使用。
from . import common


# 定义 evaluate_end_to_end 函数：从地图生成初稿并统计完整规划指标。
def evaluate_end_to_end(output_root, arms, *, loop_metrics=True):
    # 将 out 设为 output_root。
    out = output_root
    # 执行或补充当前语句：cases, grids = common.load_cases()。
    cases, grids = common.load_cases()
    # 检查条件 any(name == "wall_both" for name, _, _ in arms)，成立时进入下面的分支。
    if any(name == "wall_both" for name, _, _ in arms):
        # 将 wall 设为 import_module("02_improvements.01_prompt_engineering.prompt").read_wall_prompt()。
        wall = import_module("02_improvements.01_prompt_engineering.prompt").read_wall_prompt()
    # 将 network 设为 common.load_baseline()。
    network = common.load_baseline()
    # 将 prompts 设为 common.workflow_io.templates()。
    prompts = common.workflow_io.templates()
    # 建立预测缓存，避免相同任务和提示词重复调用模型。
    cache = {}
    # 检查条件 loop_metrics，成立时进入下面的分支。
    if loop_metrics:
        # 将 erase 设为 import_module("02_improvements.04_loop_removal.loop_removal").erase。
        erase = import_module("02_improvements.04_loop_removal.loop_removal").erase

    # 将 environments 设为 [dict(id=case["id"], grid=case["grid"]) for case in cases]。
    environments = [dict(id=case["id"], grid=case["grid"]) for case in cases]
    # 将 drafts 设为 common.policy.run_model_requests(。
    drafts = common.policy.run_model_requests(
        # 执行或补充当前语句：[common.policy.generate(case, prompts) for case in environments], network.predict, cache。
        [common.policy.generate(case, prompts) for case in environments], network.predict, cache
    )
    # 将 generated 设为 [dict(case, candidate=draft["plan"]) for case, draft in zip(environments, drafts, strict=True)]。
    generated = [dict(case, candidate=draft["plan"]) for case, draft in zip(environments, drafts, strict=True)]
    # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / "draft.jsonl", drafts, True)。
    common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / "draft.jsonl", drafts, True)

    # 将 metrics 设为 []。
    metrics = []
    # 将 count 设为 common.CASE_COUNT。
    count = common.CASE_COUNT
    # 将 split 设为 common.CASES_PER_SPLIT。
    split = common.CASES_PER_SPLIT
    # 按 arm, soft, gate in arms 遍历，逐项执行下面的代码。
    for arm, soft, gate in arms:
        # 将 score_loop_removal 设为 loop_metrics and arm in ("plain", "wall_both")。
        score_loop_removal = loop_metrics and arm in ("plain", "wall_both")
        # 将 arm_prompts 设为 dict(prompts, V=wall) if arm == "wall_both" else prompts。
        arm_prompts = dict(prompts, V=wall) if arm == "wall_both" else prompts
        # 将 results 设为 common.repair_cases(。
        results = common.repair_cases(
            # 执行或补充当前语句：cases + generated, arm_prompts, network.predict, soft_revisit=soft, endpoint=gate, cache=cache。
            cases + generated, arm_prompts, network.predict, soft_revisit=soft, endpoint=gate, cache=cache
        )
        # 将 optimal 设为 0。
        optimal = 0
        # 将 erased_optimal 设为 0。
        erased_optimal = 0
        # 将 shortened 设为 0。
        shortened = 0
        # 按 result, grid in zip(results[count:], grids, strict=True) 遍历，逐项执行下面的代码。
        for result, grid in zip(results[count:], grids, strict=True):
            # 检查条件 result["success"]，成立时进入下面的分支。
            if result["success"]:
                # 将 path 设为 result["repaired_path"]。
                path = result["repaired_path"]
                # 将 shortest_length 设为 len(shortest_path(grid))。
                shortest_length = len(shortest_path(grid))
                # 根据 len(path.split()) == shortest_length 更新 optimal。
                optimal += len(path.split()) == shortest_length
                # 检查条件 score_loop_removal，成立时进入下面的分支。
                if score_loop_removal:
                    # 将 erased 设为 erase(grid, path)。
                    erased = erase(grid, path)
                    # 断言 execute(grid, erased).valid；不成立时立即停止，防止使用不符条件的数据。
                    assert execute(grid, erased).valid
                    # 将 result["erased"] 设为 erased。
                    result["erased"] = erased
                    # 根据 len(erased.split()) == shortest_length 更新 erased_optimal。
                    erased_optimal += len(erased.split()) == shortest_length
                    # 根据 path != erased 更新 shortened。
                    shortened += path != erased

        # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / (arm + ".jsonl"), results, True)。
        common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / (arm + ".jsonl"), results, True)
        # 将 row 设为 dict(。
        row = dict(
            # 将 model 设为 common.BASELINE_NAME,。
            model=common.BASELINE_NAME,
            # 将 arm 设为 arm,。
            arm=arm,
            # 将 single 设为 sum(result["success"] for result in results[:split]),。
            single=sum(result["success"] for result in results[:split]),
            # 将 double 设为 sum(result["success"] for result in results[split:count]),。
            double=sum(result["success"] for result in results[split:count]),
            # 将 end 设为 sum(result["success"] for result in results[count:]),。
            end=sum(result["success"] for result in results[count:]),
            # 将 optimal 设为 optimal,。
            optimal=optimal,
        )
        # 检查条件 score_loop_removal，成立时进入下面的分支。
        if score_loop_removal:
            # 执行或补充当前语句：row.update(erased_optimal=erased_optimal, shortened=shortened)。
            row.update(erased_optimal=erased_optimal, shortened=shortened)
        # 执行或补充当前语句：metrics.append(row)。
        metrics.append(row)
        # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / "metrics.json", metrics)。
        common.workflow_io.write_json_artifact(out / "metrics.json", metrics)
        # 输出当前进度或计算结果，便于检查运行过程。
        print(row, flush=True)

    # 删除 network 的引用，以便释放资源。
    del network
    # 释放未使用的 CUDA 缓存，为后续模型评估腾出显存。
    torch.cuda.empty_cache()
    # 把 metrics 作为当前函数的结果返回。
    return metrics


# 定义 evaluate_supplied_candidates 函数：对给定错误路径分别统计修复结果。
def evaluate_supplied_candidates(output_root, arms):
    # 将 out 设为 output_root / "separate"。
    out = output_root / "separate"
    # 执行或补充当前语句：cases, _ = common.load_cases()。
    cases, _ = common.load_cases()
    # 检查条件 any(name == "wall_both" for name, _, _ in arms)，成立时进入下面的分支。
    if any(name == "wall_both" for name, _, _ in arms):
        # 将 wall 设为 import_module("02_improvements.01_prompt_engineering.prompt").read_wall_prompt()。
        wall = import_module("02_improvements.01_prompt_engineering.prompt").read_wall_prompt()
    # 将 network 设为 common.load_baseline()。
    network = common.load_baseline()
    # 将 prompts 设为 common.workflow_io.templates()。
    prompts = common.workflow_io.templates()

    # 将 metrics 设为 []。
    metrics = []
    # 将 split 设为 common.CASES_PER_SPLIT。
    split = common.CASES_PER_SPLIT
    # 按 arm, soft, gate in arms 遍历，逐项执行下面的代码。
    for arm, soft, gate in arms:
        # 将 arm_prompts 设为 dict(prompts, V=wall) if arm == "wall_both" else prompts。
        arm_prompts = dict(prompts, V=wall) if arm == "wall_both" else prompts
        # 将 results 设为 []。
        results = []
        # 按 batch in (cases[:split], cases[split:]) 遍历，逐项执行下面的代码。
        for batch in (cases[:split], cases[split:]):
            # 开始调用或定义 results.extend，参数在后续行给出。
            results.extend(
                # 执行或补充当前语句：common.repair_cases(batch, arm_prompts, network.predict, soft_revisit=soft, endpoint=gate)。
                common.repair_cases(batch, arm_prompts, network.predict, soft_revisit=soft, endpoint=gate)
            )

        # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / (arm + ".jsonl"), results, True)。
        common.workflow_io.write_json_artifact(out / common.BASELINE_NAME / (arm + ".jsonl"), results, True)
        # 将 row 设为 dict(。
        row = dict(
            # 将 model 设为 common.BASELINE_NAME,。
            model=common.BASELINE_NAME,
            # 将 arm 设为 arm,。
            arm=arm,
            # 将 single 设为 sum(result["success"] for result in results[:split]),。
            single=sum(result["success"] for result in results[:split]),
            # 将 double 设为 sum(result["success"] for result in results[split:]),。
            double=sum(result["success"] for result in results[split:]),
        )
        # 执行或补充当前语句：metrics.append(row)。
        metrics.append(row)
        # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / "metrics.json", metrics)。
        common.workflow_io.write_json_artifact(out / "metrics.json", metrics)
        # 输出当前进度或计算结果，便于检查运行过程。
        print(row, flush=True)

    # 删除 network 的引用，以便释放资源。
    del network
    # 释放未使用的 CUDA 缓存，为后续模型评估腾出显存。
    torch.cuda.empty_cache()
    # 把 metrics 作为当前函数的结果返回。
    return metrics
