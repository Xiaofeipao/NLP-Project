"""Predict on frozen inputs, score the results and save reproducible evaluation receipts."""

# 从 collections 导入 Counter, defaultdict，供当前模块使用。
from collections import Counter, defaultdict
# 导入 gc，供后续代码调用。
import gc
# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module
# 导入 json，供后续代码调用。
import json
# 导入 time，供后续代码调用。
import time

# 导入 torch，供后续代码调用。
import torch

# 从 ppnl.core 导入 Grid, parse_verdict, shortest_path，供当前模块使用。
from ppnl.core import Grid, parse_verdict, shortest_path

# 从 .executor_adapter 导入 ExecutorFeedback, OfficialOracle，供当前模块使用。
from .executor_adapter import ExecutorFeedback, OfficialOracle

# 将 workflow_io 设为 import_module("01_baseline.workflow.io")。
workflow_io = import_module("01_baseline.workflow.io")
# 将 policy 设为 import_module("01_baseline.workflow.policy")。
policy = import_module("01_baseline.workflow.policy")
# 将 Network 设为 import_module("01_baseline.workflow.model").Network。
Network = import_module("01_baseline.workflow.model").Network
# 执行或补充当前语句：ERROR_SETS, LABELS, ROOT = workflow_io.ERROR_SETS, workflow_io.LABELS, workflow_io.ROOT。
ERROR_SETS, LABELS, ROOT = workflow_io.ERROR_SETS, workflow_io.LABELS, workflow_io.ROOT

# 将 SOURCES 设为 {"dev": ROOT / "data/derived/dev.jsonl", **workflow_io.SOURCES}。
SOURCES = {"dev": ROOT / "data/derived/dev.jsonl", **workflow_io.SOURCES}
# 将 METRIC 设为 "exact_line_by_gold_supported_type_v1"。
METRIC = "exact_line_by_gold_supported_type_v1"


# 定义 gold_rows 函数：封装当前模块的一个处理步骤。
def gold_rows(split):
    # 把 [r for r in workflow_io.rows_at(SOURCES[split]) if r.get("task", "verification") == "verification"] 作为当前函数的结果返回。
    return [r for r in workflow_io.rows_at(SOURCES[split]) if r.get("task", "verification") == "verification"]


# 定义 env_key 函数：封装当前模块的一个处理步骤。
def env_key(case):
    # 将 grid 设为 case["grid"]。
    grid = case["grid"]
    # 把 ( 作为当前函数的结果返回。
    return (
        # 给当前数据结构或函数调用补充 grid["rows"] 这一项。
        grid["rows"],
        # 给当前数据结构或函数调用补充 grid["cols"] 这一项。
        grid["cols"],
        # 给当前数据结构或函数调用补充 tuple(sorted(map(tuple, grid["obstacles"]))) 这一项。
        tuple(sorted(map(tuple, grid["obstacles"]))),
        # 给当前数据结构或函数调用补充 tuple(grid["start"]) 这一项。
        tuple(grid["start"]),
        # 给当前数据结构或函数调用补充 tuple(grid["goal"]) 这一项。
        tuple(grid["goal"]),
    )


# 定义 predictions 函数：封装当前模块的一个处理步骤。
def predictions(blind, predict, full, separate_generation_batch=False, *, feedback=None):
    # 检查条件 any(set(r) != {"id", "grid", "candidate"} for r in blind)，成立时进入下面的分支。
    if any(set(r) != {"id", "grid", "candidate"} for r in blind):
        # 抛出 ValueError("Model input files must contain only blind fields")，向调用方报告错误。
        raise ValueError("Model input files must contain only blind fields")
    # 执行或补充当前语句：ps, cache = workflow_io.templates(), {}。
    ps, cache = workflow_io.templates(), {}
    # 将 start 设为 time.perf_counter()。
    start = time.perf_counter()
    # 将 candidate 设为 policy.run_model_requests([policy.repair(c, ps) for c in blind], predict, cache)。
    candidate = policy.run_model_requests([policy.repair(c, ps) for c in blind], predict, cache)
    # 将 unique 设为 {}。
    unique = {}
    # 按 c in blind 遍历，逐项执行下面的代码。
    for c in blind:
        # 执行或补充当前语句：unique.setdefault(env_key(c), c)。
        unique.setdefault(env_key(c), c)
    # Score each environment once, with a stable independent batch for the generation arms.
    # 将 envs 设为 [unique[key] for key in sorted(unique)] if separate_generation_batch else list(unique.values())。
    envs = [unique[key] for key in sorted(unique)] if separate_generation_batch else list(unique.values())
    # 将 env_cache 设为 {} if separate_generation_batch else cache。
    env_cache = {} if separate_generation_batch else cache
    # 将 generated 设为 policy.run_model_requests([policy.generate(c, ps) for c in envs], predict, env_cache)。
    generated = policy.run_model_requests([policy.generate(c, ps) for c in envs], predict, env_cache)
    # 检查条件 full，成立时进入下面的分支。
    if full:
        # 将 pending 设为 [。
        pending = [
            # 执行或补充当前语句：dict(id=c["id"], grid=c["grid"], candidate=g["plan"])。
            dict(id=c["id"], grid=c["grid"], candidate=g["plan"])
            # 按 c, g in zip(envs, generated, strict=True) 遍历，逐项执行下面的代码。
            for c, g in zip(envs, generated, strict=True)
        ]
        # 将 self_fix 设为 policy.run_model_requests([policy.repair(c, ps) for c in pending], predict, env_cache)。
        self_fix = policy.run_model_requests([policy.repair(c, ps) for c in pending], predict, env_cache)
        # 按 draft, repair in zip(generated, self_fix, strict=True) 遍历，逐项执行下面的代码。
        for draft, repair in zip(generated, self_fix, strict=True):
            # 断言 draft["id"] == repair["id"]；不成立时立即停止，防止使用不符条件的数据。
            assert draft["id"] == repair["id"]
            # 将 draft["self_repair"] 设为 repair。
            draft["self_repair"] = repair
        # 检查条件 feedback is not None，成立时进入下面的分支。
        if feedback is not None:
            # 将 executor_repairs 设为 policy.run_model_requests(。
            executor_repairs = policy.run_model_requests(
                # 执行或补充当前语句：[policy.repair(case, ps, feedback=feedback) for case in pending], predict, env_cache。
                [policy.repair(case, ps, feedback=feedback) for case in pending], predict, env_cache
            )
            # 按 draft, repair in zip(generated, executor_repairs, strict=True) 遍历，逐项执行下面的代码。
            for draft, repair in zip(generated, executor_repairs, strict=True):
                # 断言 draft["id"] == repair["id"]；不成立时立即停止，防止使用不符条件的数据。
                assert draft["id"] == repair["id"]
                # 将 draft["executor_repair"] 设为 repair。
                draft["executor_repair"] = repair
    # 将 runtime 设为 dict(。
    runtime = dict(
        # 将 inference_wall_s 设为 time.perf_counter() - start,。
        inference_wall_s=time.perf_counter() - start,
        # 将 distinct_model_prompts 设为 len(cache.keys() | env_cache.keys()),。
        distinct_model_prompts=len(cache.keys() | env_cache.keys()),
        # 将 model_inputs_evaluated 设为 len(cache) + (len(env_cache) if separate_generation_batch else 0),。
        model_inputs_evaluated=len(cache) + (len(env_cache) if separate_generation_batch else 0),
    )
    # 检查条件 feedback is not None，成立时进入下面的分支。
    if feedback is not None:
        # 执行或补充当前语句：runtime.update(executor_feedback_cpu_wall_s=feedback.seconds, executor_feedback_calls=feedback.calls)。
        runtime.update(executor_feedback_cpu_wall_s=feedback.seconds, executor_feedback_calls=feedback.calls)
    # 把 candidate, generated, runtime 作为当前函数的结果返回。
    return candidate, generated, runtime


# 定义 canonical_verdict 函数：封装当前模块的一个处理步骤。
def canonical_verdict(text):
    # 将 parsed 设为 parse_verdict(text)。
    parsed = parse_verdict(text)
    # 检查条件 parsed is None，成立时进入下面的分支。
    if parsed is None:
        # 把 None 作为当前函数的结果返回。
        return None
    # 执行或补充当前语句：valid, step, reason = parsed。
    valid, step, reason = parsed
    # 将 expected 设为 "valid" if valid else f"invalid | step={step} | reason={reason}"。
    expected = "valid" if valid else f"invalid | step={step} | reason={reason}"
    # 把 parsed if text == expected else None 作为当前函数的结果返回。
    return parsed if text == expected else None


# 定义 structured_verification 函数：封装当前模块的一个处理步骤。
def structured_verification(gold, lines):
    """A type earns a true positive only for its complete canonical verdict, including the index."""
    # 执行或补充当前语句：support, predicted, matches = Counter(), Counter(), Counter()。
    support, predicted, matches = Counter(), Counter(), Counter()
    # 按 row, output in zip(gold, lines, strict=True) 遍历，逐项执行下面的代码。
    for row, output in zip(gold, lines, strict=True):
        # 将 expected 设为 row["reason"] or "valid"。
        expected = row["reason"] or "valid"
        # 将 parsed 设为 canonical_verdict(output)。
        parsed = canonical_verdict(output)
        # 将 kind 设为 "malformed" if parsed is None else ("valid" if parsed[0] else parsed[2])。
        kind = "malformed" if parsed is None else ("valid" if parsed[0] else parsed[2])
        # 根据 1 更新 support[expected]。
        support[expected] += 1
        # 根据 1 更新 predicted[kind]。
        predicted[kind] += 1
        # 检查条件 output == row["label"]，成立时进入下面的分支。
        if output == row["label"]:
            # 根据 1 更新 matches[expected]。
            matches[expected] += 1
    # 将 per_type 设为 {}。
    per_type = {}
    # 按 kind in LABELS 遍历，逐项执行下面的代码。
    for kind in LABELS:
        # 执行或补充当前语句：n, p, tp = support[kind], predicted[kind], matches[kind]。
        n, p, tp = support[kind], predicted[kind], matches[kind]
        # 将 per_type[kind] 设为 dict(。
        per_type[kind] = dict(
            # 将 gold 设为 n, predicted=p, tp=tp, fp=p - tp, fn=n - tp, f1=2 * tp / (n + p) if n else None。
            gold=n, predicted=p, tp=tp, fp=p - tp, fn=n - tp, f1=2 * tp / (n + p) if n else None
        )
    # 将 supported 设为 [s["f1"] for s in per_type.values() if s["gold"]]。
    supported = [s["f1"] for s in per_type.values() if s["gold"]]
    # 将 exact 设为 sum(matches.values())。
    exact = sum(matches.values())
    # 开始汇总 structured_verification 的输出字段，后续各行填入具体值。
    return dict(
        # 将 metric 设为 METRIC,。
        metric=METRIC,
        # 将 n 设为 len(gold),。
        n=len(gold),
        # 将 exact 设为 exact,。
        exact=exact,
        # 将 exact_accuracy 设为 exact / len(gold),。
        exact_accuracy=exact / len(gold),
        # 将 structured_macro_f1 设为 sum(supported) / len(supported),。
        structured_macro_f1=sum(supported) / len(supported),
        # 将 supported_types 设为 len(supported),。
        supported_types=len(supported),
        # 将 false_valid 设为 predicted["valid"] - matches["valid"],。
        false_valid=predicted["valid"] - matches["valid"],
        # 将 malformed 设为 predicted["malformed"],。
        malformed=predicted["malformed"],
        # 将 per_type 设为 per_type,。
        per_type=per_type,
    )


# 定义 grade 函数：封装当前模块的一个处理步骤。
def grade(official, gold, candidate, generated, full, *, executor_feedback=False):
    # 将 begin 设为 time.perf_counter()。
    begin = time.perf_counter()
    # 检查条件 [r["id"] for r in gold] != [r["id"] for r in candidate]，成立时进入下面的分支。
    if [r["id"] for r in gold] != [r["id"] for r in candidate]:
        # 抛出 ValueError("Gold ID order mismatch")，向调用方报告错误。
        raise ValueError("Gold ID order mismatch")
    # 将 records 设为 {r["id"]: r for r in gold}。
    records = {r["id"]: r for r in gold}
    # 将 lines 设为 [policy.format_verdict(a["verification"]) for a in candidate]。
    lines = [policy.format_verdict(a["verification"]) for a in candidate]
    # 将 verification 设为 structured_verification(gold, lines)。
    verification = structured_verification(gold, lines)

    # 定义 plan 函数：封装当前模块的一个处理步骤。
    def plan(source, text, delivered):
        # 将 grid 设为 Grid.from_dict(source["grid"])。
        grid = Grid.from_dict(source["grid"])
        # 将 result 设为 official.check(grid, text)。
        result = official.check(grid, text)
        # 将 best 设为 shortest_path(grid)。
        best = shortest_path(grid)
        # 开始汇总 plan 的输出字段，后续各行填入具体值。
        return dict(
            # 将 success 设为 bool(delivered and result.valid),。
            success=bool(delivered and result.valid),
            # 将 feasible 设为 bool(delivered and result.feasible),。
            feasible=bool(delivered and result.feasible),
            # 将 optimal 设为 bool(delivered and result.valid and len(text.split()) == len(best)),。
            optimal=bool(delivered and result.valid and len(text.split()) == len(best)),
            # 将 delivered 设为 delivered,。
            delivered=delivered,
            # 将 actual_verdict 设为 result.label(),。
            actual_verdict=result.label(),
        )

    # 定义 aggregate 函数：封装当前模块的一个处理步骤。
    def aggregate(vals):
        # 将 n 设为 len(vals)。
        n = len(vals)
        # 将 counts 设为 {k: sum(x[k] for x in vals) for k in ("success", "feasible", "optimal", "delivered")}。
        counts = {k: sum(x[k] for x in vals) for k in ("success", "feasible", "optimal", "delivered")}
        # 把 dict(n=n, counts=counts, **{k: v / n if n else None for k, v in counts.items()}) 作为当前函数的结果返回。
        return dict(n=n, counts=counts, **{k: v / n if n else None for k, v in counts.items()})

    # 将 by 设为 defaultdict(list)。
    by = defaultdict(list)
    # 将 scored 设为 []。
    scored = []
    # 将 matrix 设为 Counter()。
    matrix = Counter()
    # 按 r, a, raw in zip(gold, candidate, lines, strict=True) 遍历，逐项执行下面的代码。
    for r, a, raw in zip(gold, candidate, lines, strict=True):
        # 将 true 设为 official.check(Grid.from_dict(r["grid"]), r["candidate"])。
        true = official.check(Grid.from_dict(r["grid"]), r["candidate"])
        # 断言 true.label() == r["label"]；不成立时立即停止，防止使用不符条件的数据。
        assert true.label() == r["label"]
        # 将 result 设为 canonical_verdict(raw)。
        result = canonical_verdict(raw)
        # 将 pred 设为 "malformed" if result is None else ("valid" if result[0] else result[2])。
        pred = "malformed" if result is None else ("valid" if result[0] else result[2])
        # 将 family 设为 r["reason"] or "valid"。
        family = r["reason"] or "valid"
        # 根据 1 更新 matrix[family, pred]。
        matrix[family, pred] += 1
        # 将 z 设为 dict(。
        z = dict(
            # 将 id 设为 r["id"],。
            id=r["id"],
            # 将 gold 设为 r["label"],。
            gold=r["label"],
            # 将 prediction 设为 raw,。
            prediction=raw,
            # 将 first_step_correct 设为 False,。
            first_step_correct=False,
            # 将 reason_correct 设为 False,。
            reason_correct=False,
            # 将 joint 设为 False,。
            joint=False,
            # 将 repair 设为 plan(r, a["repaired_path"], a["repair_status"] in policy.DELIVERED),。
            repair=plan(r, a["repaired_path"], a["repair_status"] in policy.DELIVERED),
        )
        # 检查条件 not r["valid"]，成立时进入下面的分支。
        if not r["valid"]:
            # 开始调用或定义 z.update，参数在后续行给出。
            z.update(
                # 将 first_step_correct 设为 result is not None and not result[0] and result[1] == r["step"],。
                first_step_correct=result is not None and not result[0] and result[1] == r["step"],
                # 将 reason_correct 设为 result is not None and not result[0] and result[2] == r["reason"],。
                reason_correct=result is not None and not result[0] and result[2] == r["reason"],
                # 将 joint 设为 raw == r["label"],。
                joint=raw == r["label"],
            )
        # 执行或补充当前语句：by[family].append(z)。
        by[family].append(z)
        # 执行或补充当前语句：scored.append(z)。
        scored.append(z)
    # 将 invalid 设为 [z for label, items in by.items() if label != "valid" for z in items]。
    invalid = [z for label, items in by.items() if label != "valid" for z in items]
    # 将 by_reason 设为 {}。
    by_reason = {}
    # 按 label, items in sorted(by.items()) 遍历，逐项执行下面的代码。
    for label, items in sorted(by.items()):
        # 将 predicted 设为 {p: n for (y, p), n in matrix.items() if y == label}。
        predicted = {p: n for (y, p), n in matrix.items() if y == label}
        # 将 by_reason[label] 设为 dict(。
        by_reason[label] = dict(
            # 将 n 设为 len(items), prediction_counts=predicted, exact=sum(s["prediction"] == s["gold"] for s in items)。
            n=len(items), prediction_counts=predicted, exact=sum(s["prediction"] == s["gold"] for s in items)
        )
        # 检查条件 label != "valid"，成立时进入下面的分支。
        if label != "valid":
            # 开始调用或定义 by_reason[label].update，参数在后续行给出。
            by_reason[label].update(
                # 将 step_correct 设为 sum(s["first_step_correct"] for s in items),。
                step_correct=sum(s["first_step_correct"] for s in items),
                # 将 reason_correct 设为 sum(s["reason_correct"] for s in items),。
                reason_correct=sum(s["reason_correct"] for s in items),
                # 将 joint 设为 sum(s["joint"] for s in items),。
                joint=sum(s["joint"] for s in items),
                # 将 repair 设为 aggregate([s["repair"] for s in items]),。
                repair=aggregate([s["repair"] for s in items]),
            )
    # 将 repair_arms 设为 ("self_repair",) if full else ()。
    repair_arms = ("self_repair",) if full else ()
    # 检查条件 executor_feedback，成立时进入下面的分支。
    if executor_feedback:
        # 根据 ("executor_repair",) 更新 repair_arms。
        repair_arms += ("executor_repair",)
    # 将 env_rows 设为 []。
    env_rows = []
    # 按 g in generated 遍历，逐项执行下面的代码。
    for g in generated:
        # 将 r 设为 records[g["id"]]。
        r = records[g["id"]]
        # 将 q 设为 dict(id=g["id"], direct=plan(r, g["plan"], g["status"] != "malformed_C"))。
        q = dict(id=g["id"], direct=plan(r, g["plan"], g["status"] != "malformed_C"))
        # 按 arm in repair_arms 遍历，逐项执行下面的代码。
        for arm in repair_arms:
            # 将 repair 设为 g[arm]。
            repair = g[arm]
            # 将 q[arm] 设为 plan(r, repair["repaired_path"], repair["repair_status"] in policy.DELIVERED)。
            q[arm] = plan(r, repair["repaired_path"], repair["repair_status"] in policy.DELIVERED)
        # 执行或补充当前语句：env_rows.append(q)。
        env_rows.append(q)
    # 将 names 设为 ("direct", *repair_arms)。
    names = ("direct", *repair_arms)
    # 将 pipeline 设为 {name: aggregate([r[name] for r in env_rows]) for name in names}。
    pipeline = {name: aggregate([r[name] for r in env_rows]) for name in names}
    # 将 metrics 设为 dict(。
    metrics = dict(
        # 将 verification 设为 verification,。
        verification=verification,
        # 将 candidate_repair 设为 aggregate([r["repair"] for r in invalid]),。
        candidate_repair=aggregate([r["repair"] for r in invalid]),
        # 将 invalid_count 设为 len(invalid),。
        invalid_count=len(invalid),
        # 将 step_correct 设为 sum(s["first_step_correct"] for s in invalid),。
        step_correct=sum(s["first_step_correct"] for s in invalid),
        # 将 reason_correct 设为 sum(s["reason_correct"] for s in invalid),。
        reason_correct=sum(s["reason_correct"] for s in invalid),
        # 将 joint 设为 sum(s["joint"] for s in invalid),。
        joint=sum(s["joint"] for s in invalid),
        # 将 valid_count 设为 len(by["valid"]),。
        valid_count=len(by["valid"]),
        # 将 valid_correct 设为 sum(z["prediction"] == "valid" for z in by["valid"]),。
        valid_correct=sum(z["prediction"] == "valid" for z in by["valid"]),
        # 将 repair_stops 设为 dict(Counter(a["repair_status"] for a in candidate)),。
        repair_stops=dict(Counter(a["repair_status"] for a in candidate)),
        # 将 by_reason 设为 by_reason,。
        by_reason=by_reason,
        # 将 pipeline 设为 pipeline,。
        pipeline=pipeline,
    )
    # 把 metrics, scored, env_rows, time.perf_counter() - begin 作为当前函数的结果返回。
    return metrics, scored, env_rows, time.perf_counter() - begin


# 定义 evaluate 函数：封装当前模块的一个处理步骤。
def evaluate(net, work, split, family, model_hash, full=False, *, executor_feedback=False):
    # 检查条件 executor_feedback and not full，成立时进入下面的分支。
    if executor_feedback and not full:
        # 抛出 ValueError("Executor feedback requires end-to-end evaluation")，向调用方报告错误。
        raise ValueError("Executor feedback requires end-to-end evaluation")
    # 将 freeze 设为 workflow_io.read(work / "data/protocol.json")。
    freeze = workflow_io.read(work / "data/protocol.json")
    # 将 blind_path 设为 work / "data" / (split + ".jsonl")。
    blind_path = work / "data" / (split + ".jsonl")
    # 将 source 设为 SOURCES[split]。
    source = SOURCES[split]
    # 检查条件 freeze["metric"] != METRIC，成立时进入下面的分支。
    if freeze["metric"] != METRIC:
        # 抛出 ValueError("Scoring protocol differs from the frozen specification")，向调用方报告错误。
        raise ValueError("Scoring protocol differs from the frozen specification")
    # 将 protocol_hash 设为 workflow_io.digest(work / "data/protocol.json")。
    protocol_hash = workflow_io.digest(work / "data/protocol.json")
    # 将 selection_hash 设为 None。
    selection_hash = None
    # 检查条件 split in ERROR_SETS，成立时进入下面的分支。
    if split in ERROR_SETS:
        # 将 selection_path 设为 work / "selection.json"。
        selection_path = work / "selection.json"
        # 将 selection 设为 workflow_io.read(selection_path)。
        selection = workflow_io.read(selection_path)
        # 检查条件 (，成立时进入下面的分支。
        if (
            # 执行或补充当前语句：selection["protocol"] != protocol_hash。
            selection["protocol"] != protocol_hash
            # 执行或补充当前语句：or selection["primary_model"] != family。
            or selection["primary_model"] != family
            # 执行或补充当前语句：or selection["scores"][family]["weights"] != model_hash。
            or selection["scores"][family]["weights"] != model_hash
        ):
            # 抛出 ValueError("Only the checkpoint selected on development may open the test inputs")，向调用方报告错误。
            raise ValueError("Only the checkpoint selected on development may open the test inputs")
        # 将 selection_hash 设为 workflow_io.digest(selection_path)。
        selection_hash = workflow_io.digest(selection_path)
    # 检查条件 workflow_io.digest(blind_path) != freeze["inputs"][split] or workflow_io.digest(source) != freeze["source_splits"][split]，成立时进入下面的分支。
    if workflow_io.digest(blind_path) != freeze["inputs"][split] or workflow_io.digest(source) != freeze["source_splits"][split]:
        # 抛出 ValueError("Evaluation split changed")，向调用方报告错误。
        raise ValueError("Evaluation split changed")
    # 将 official 设为 OfficialOracle(ROOT / "vendor/ppnl/executor-point-sg.py")。
    official = OfficialOracle(ROOT / "vendor/ppnl/executor-point-sg.py")
    # 断言 official.sha256 == freeze["official_executor"]；不成立时立即停止，防止使用不符条件的数据。
    assert official.sha256 == freeze["official_executor"]
    # 将 out 设为 work / "scores" / family / split。
    out = work / "scores" / family / split
    # 检查条件 (out / "done.json").exists()，成立时进入下面的分支。
    if (out / "done.json").exists():
        # 将 old 设为 workflow_io.read(out / "done.json")。
        old = workflow_io.read(out / "done.json")
        # 检查条件 (，成立时进入下面的分支。
        if (
            # 执行或补充当前语句：old["protocol"] != protocol_hash。
            old["protocol"] != protocol_hash
            # 执行或补充当前语句：or old["selection"] != selection_hash。
            or old["selection"] != selection_hash
            # 执行或补充当前语句：or old["weights"] != model_hash。
            or old["weights"] != model_hash
            # 执行或补充当前语句：or old["full"] != full。
            or old["full"] != full
            # 执行或补充当前语句：or old["inputs"] != workflow_io.digest(blind_path)。
            or old["inputs"] != workflow_io.digest(blind_path)
            # 执行或补充当前语句：or any(workflow_io.digest(out / name) != h for name, h in old["files"].items())。
            or any(workflow_io.digest(out / name) != h for name, h in old["files"].items())
        ):
            # 抛出 ValueError("Evaluation receipt mismatch")，向调用方报告错误。
            raise ValueError("Evaluation receipt mismatch")
        # 将 recorded_control 设为 old.get("executor_feedback", full and "executor_feedback_calls" in old)。
        recorded_control = old.get("executor_feedback", full and "executor_feedback_calls" in old)
        # 检查条件 recorded_control == executor_feedback，成立时进入下面的分支。
        if recorded_control == executor_feedback:
            # 把 workflow_io.read(out / "metrics.json") 作为当前函数的结果返回。
            return workflow_io.read(out / "metrics.json")
    # 将 started 设为 time.time()。
    started = time.time()
    # 将 blind 设为 workflow_io.rows_at(blind_path)。
    blind = workflow_io.rows_at(blind_path)
    # 开始调用或定义 candidate, generated, runtime = predictions，参数在后续行给出。
    candidate, generated, runtime = predictions(
        # 给当前数据结构或函数调用补充 blind, net.predict, full, separate_generation_batch=split != "dev" 这一项。
        blind, net.predict, full, separate_generation_batch=split != "dev",
        # 将 feedback 设为 ExecutorFeedback(official) if executor_feedback else None,。
        feedback=ExecutorFeedback(official) if executor_feedback else None,
    )
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "candidate_predictions.jsonl", candidate, True)。
    workflow_io.write_json_artifact(out / "candidate_predictions.jsonl", candidate, True)
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "generated_predictions.jsonl", generated, True)。
    workflow_io.write_json_artifact(out / "generated_predictions.jsonl", generated, True)
    # 将 gold 设为 gold_rows(split)。
    gold = gold_rows(split)
    # 开始调用或定义 metrics, details, env, elapsed = grade，参数在后续行给出。
    metrics, details, env, elapsed = grade(
        # 执行或补充当前语句：official, gold, candidate, generated, full, executor_feedback=executor_feedback。
        official, gold, candidate, generated, full, executor_feedback=executor_feedback
    )
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "candidate_scores.jsonl", details, True)。
    workflow_io.write_json_artifact(out / "candidate_scores.jsonl", details, True)
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "generated_scores.jsonl", env, True)。
    workflow_io.write_json_artifact(out / "generated_scores.jsonl", env, True)
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "metrics.json", metrics)。
    workflow_io.write_json_artifact(out / "metrics.json", metrics)
    # 将 files 设为 [。
    files = [
        # 给当前数据结构或函数调用补充 "metrics.json" 这一项。
        "metrics.json",
        # 给当前数据结构或函数调用补充 "candidate_predictions.jsonl" 这一项。
        "candidate_predictions.jsonl",
        # 给当前数据结构或函数调用补充 "generated_predictions.jsonl" 这一项。
        "generated_predictions.jsonl",
        # 给当前数据结构或函数调用补充 "candidate_scores.jsonl" 这一项。
        "candidate_scores.jsonl",
        # 给当前数据结构或函数调用补充 "generated_scores.jsonl" 这一项。
        "generated_scores.jsonl",
    ]
    # 开始调用或定义 workflow_io.write_json_artifact，参数在后续行给出。
    workflow_io.write_json_artifact(
        # 给当前数据结构或函数调用补充 out / "done.json" 这一项。
        out / "done.json",
        # 开始调用或定义 dict，参数在后续行给出。
        dict(
            # 将 protocol 设为 protocol_hash,。
            protocol=protocol_hash,
            # 将 selection 设为 selection_hash,。
            selection=selection_hash,
            # 将 metric 设为 METRIC,。
            metric=METRIC,
            # 将 device 设为 str(net.device),。
            device=str(net.device),
            # 将 started_unix 设为 started,。
            started_unix=started,
            # 将 completed_unix 设为 time.time(),。
            completed_unix=time.time(),
            # 将 weights 设为 model_hash,。
            weights=model_hash,
            # 将 inputs 设为 workflow_io.digest(blind_path),。
            inputs=workflow_io.digest(blind_path),
            # 将 full 设为 full,。
            full=full,
            # 将 executor_feedback 设为 executor_feedback,。
            executor_feedback=executor_feedback,
            # 给当前数据结构或函数调用补充 **runtime 这一项。
            **runtime,
            # 将 grading_cpu_wall_s 设为 elapsed,。
            grading_cpu_wall_s=elapsed,
            # 将 files 设为 {f: workflow_io.digest(out / f) for f in files},。
            files={f: workflow_io.digest(out / f) for f in files},
        ),
    )
    # 开始调用或定义 print，参数在后续行给出。
    print(
        # 开始调用或定义 json.dumps，参数在后续行给出。
        json.dumps(
            # 开始调用或定义 dict，参数在后续行给出。
            dict(
                # 将 split 设为 split,。
                split=split,
                # 将 model 设为 model_hash[:10],。
                model=model_hash[:10],
                # 将 full 设为 full,。
                full=full,
                # 将 exact 设为 metrics["verification"]["exact"],。
                exact=metrics["verification"]["exact"],
                # 将 structured_macro_f1 设为 metrics["verification"]["structured_macro_f1"],。
                structured_macro_f1=metrics["verification"]["structured_macro_f1"],
                # 将 repair 设为 metrics["candidate_repair"]["success"],。
                repair=metrics["candidate_repair"]["success"],
                # 将 direct 设为 metrics["pipeline"]["direct"]["success"],。
                direct=metrics["pipeline"]["direct"]["success"],
            ),
            # 将 ensure_ascii 设为 True,。
            ensure_ascii=True,
        ),
        # 将 flush 设为 True,。
        flush=True,
    )
    # 把 metrics 作为当前函数的结果返回。
    return metrics


# 定义 assess 函数：封装当前模块的一个处理步骤。
def assess(work, folder, weights, family, splits, *, executor_feedback=False):
    # 将 net 设为 Network(folder)。
    net = Network(folder)
    # 执行或补充当前语句：net.model.eval()。
    net.model.eval()
    # 将 result 设为 {。
    result = {
        # 执行或补充当前语句：split: evaluate(net, work, split, family, weights, full, executor_feedback=executor_feedback)。
        split: evaluate(net, work, split, family, weights, full, executor_feedback=executor_feedback)
        # 按 split, full in splits 遍历，逐项执行下面的代码。
        for split, full in splits
    }
    # 删除 net 的引用，以便释放资源。
    del net
    # 执行或补充当前语句：gc.collect()。
    gc.collect()
    # 释放未使用的 CUDA 缓存，为后续模型评估腾出显存。
    torch.cuda.empty_cache()
    # 把 result 作为当前函数的结果返回。
    return result
