# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module

# 从 ppnl.core 导入 Grid, shortest_path，供当前模块使用。
from ppnl.core import Grid, shortest_path

# 将 common 设为 import_module("04_evaluation.common")。
common = import_module("04_evaluation.common")
# 从 . 导入 prompt，供当前模块使用。
from . import prompt


# 定义 run 函数：封装当前模块的一个处理步骤。
def run(out=common.workflow_io.ROOT / "outputs"):
    # 执行或补充当前语句：cases, _ = common.load_cases()。
    cases, _ = common.load_cases()
    # 将 wall 设为 prompt.read_wall_prompt()。
    wall = prompt.read_wall_prompt()
    # 断言 common.workflow_io.digest(prompt.WALL_PROMPT) == "ec4b2daf97f69886c1ee19637495a602382b1e8f13b3b99389d467f8ce5f23bd"；不成立时立即停止，防止使用不符条件的数据。
    assert common.workflow_io.digest(prompt.WALL_PROMPT) == "ec4b2daf97f69886c1ee19637495a602382b1e8f13b3b99389d467f8ce5f23bd"
    # 将 network 设为 common.load_baseline()。
    network = common.load_baseline()
    # 将 prompts 设为 common.workflow_io.templates()。
    prompts = common.workflow_io.templates()
    # 断言 prompts["V"] != wall；不成立时立即停止，防止使用不符条件的数据。
    assert prompts["V"] != wall
    # 将 prompts["V"] 设为 wall。
    prompts["V"] = wall

    # 将 drafts 设为 common.workflow_io.rows_at(out / common.BASELINE_NAME / "draft.jsonl")。
    drafts = common.workflow_io.rows_at(out / common.BASELINE_NAME / "draft.jsonl")
    # 断言 [draft["id"] for draft in drafts] == [case["id"] for case in cases]；不成立时立即停止，防止使用不符条件的数据。
    assert [draft["id"] for draft in drafts] == [case["id"] for case in cases]
    # 将 generated 设为 [。
    generated = [
        # 执行或补充当前语句：dict(id=case["id"], grid=case["grid"], candidate=draft["plan"])。
        dict(id=case["id"], grid=case["grid"], candidate=draft["plan"])
        # 按 case, draft in zip(cases, drafts, strict=True) 遍历，逐项执行下面的代码。
        for case, draft in zip(cases, drafts, strict=True)
    ]

    # 将 metrics 设为 {}。
    metrics = {}
    # 将 split 设为 common.CASES_PER_SPLIT。
    split = common.CASES_PER_SPLIT
    # 按 key, batch in (("single", cases[:split]), ("double", cases[split:]), ("end", generated)) 遍历，逐项执行下面的代码。
    for key, batch in (("single", cases[:split]), ("double", cases[split:]), ("end", generated)):
        # 将 results 设为 common.repair_cases(batch, prompts, network.predict)。
        results = common.repair_cases(batch, prompts, network.predict)
        # 按 result, case in zip(results, batch, strict=True) 遍历，逐项执行下面的代码。
        for result, case in zip(results, batch, strict=True):
            # 将 result["optimal"] 设为 result["success"] and len(result["repaired_path"].split()) == len(。
            result["optimal"] = result["success"] and len(result["repaired_path"].split()) == len(
                # 执行或补充当前语句：shortest_path(Grid.from_dict(case["grid"]))。
                shortest_path(Grid.from_dict(case["grid"]))
            )
        # 将 metrics[key] 设为 sum(result["success"] for result in results)。
        metrics[key] = sum(result["success"] for result in results)
        # 检查条件 key == "end"，成立时进入下面的分支。
        if key == "end":
            # 将 metrics["optimal"] 设为 sum(result["optimal"] for result in results)。
            metrics["optimal"] = sum(result["optimal"] for result in results)
        # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / "wall_only" / (key + ".jsonl"), results, True)。
        common.workflow_io.write_json_artifact(out / "wall_only" / (key + ".jsonl"), results, True)
        # 输出当前进度或计算结果，便于检查运行过程。
        print(metrics, flush=True)
    # 执行或补充当前语句：common.workflow_io.write_json_artifact(out / "wall_only/metrics.json", metrics)。
    common.workflow_io.write_json_artifact(out / "wall_only/metrics.json", metrics)
    # 把 metrics 作为当前函数的结果返回。
    return metrics


# 检查条件 __name__ == "__main__"，成立时进入下面的分支。
if __name__ == "__main__":
    # 执行或补充当前语句：run()。
    run()
