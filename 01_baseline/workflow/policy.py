"""The three G/C/V flows in Figure 2 and their shared inference scheduler."""

# 从 collections 导入 Counter, defaultdict，供当前模块使用。
from collections import Counter, defaultdict
# 从 dataclasses 导入 dataclass，供当前模块使用。
from dataclasses import dataclass
# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module
# 导入 re，供后续代码调用。
import re

# 从 .io 导入 LABELS, MOVES, point，供当前模块使用。
from .io import LABELS, MOVES, point

# 将 CELL 设为 re.compile(r"\((?:0|-?[1-9][0-9]*),(?:0|-?[1-9][0-9]*)\)")。
CELL = re.compile(r"\((?:0|-?[1-9][0-9]*),(?:0|-?[1-9][0-9]*)\)")
# 将 LEGAL 设为 {"goal_not_reached", "valid"}。
LEGAL = {"goal_not_reached", "valid"}
# 将 DELIVERED 设为 {"returned_plan", "returned_prefix", "unchanged"}。
DELIVERED = {"returned_plan", "returned_prefix", "unchanged"}
# 将 LIMIT 设为 36。
LIMIT = 36


# 定义 initial_prompt_fields 函数：从地图构造提示词字段。
def initial_prompt_fields(grid):
    # 开始汇总 initial_prompt_fields 的输出字段，后续各行填入具体值。
    return dict(
        # 将 current 设为 point(grid["start"]),。
        current=point(grid["start"]),
        # 将 goal 设为 point(grid["goal"]),。
        goal=point(grid["goal"]),
        # 将 walls 设为 "[" + ", ".join(map(point, sorted(grid["obstacles"]))) + "]",。
        walls="[" + ", ".join(map(point, sorted(grid["obstacles"]))) + "]",
    )


# 定义 generate 函数：由 G 选方向、C 预测落点来生成初稿。
def generate(case, prompts, limit=LIMIT):
    """Figure 2: use G then C to draft a route from a map."""
    # 执行或补充当前语句：state, moves, trace = initial_prompt_fields(case["grid"]), [], []。
    state, moves, trace = initial_prompt_fields(case["grid"]), [], []
    # 记录本次流程的结束原因："attempt_limit"。
    status = "attempt_limit"
    # 按 _ in range(limit) 遍历，逐项执行下面的代码。
    for _ in range(limit):
        # 请求 G 按当前状态给四个方向排序，暂停等待模型结果。
        ranked = yield "G", prompts["G"].format(**state)
        # 取 G 排名第一的方向作为下一步动作。
        action = ranked[0]
        # 请求 C 预测该动作的落点，供状态更新和合法性判断使用。
        cell = yield "C", prompts["C"].format(current=state["current"], action=action)
        # 把本轮方向加入正在生成的路径。
        moves.append(action)
        # 执行或补充当前语句：trace.append(dict(before=state["current"], action=action, cell=cell))。
        trace.append(dict(before=state["current"], action=action, cell=cell))
        # 检查条件 not CELL.fullmatch(cell)，成立时进入下面的分支。
        if not CELL.fullmatch(cell):
            # 记录本次流程的结束原因："malformed_C"。
            status = "malformed_C"
            # 结束当前循环。
            break
        # 把当前状态更新为 C 给出的落点，后续动作从此处继续。
        state["current"] = cell
        # 检查条件 cell == state["goal"]，成立时进入下面的分支。
        if cell == state["goal"]:
            # 记录本次流程的结束原因："predicted_goal"。
            status = "predicted_goal"
            # 结束当前循环。
            break
    # 把 dict(id=case["id"], plan=" ".join(moves), status=status, trace=trace) 作为当前函数的结果返回。
    return dict(id=case["id"], plan=" ".join(moves), status=status, trace=trace)


# 定义 _check_step 函数：用 C 和 V 或外部执行器检查单步动作。
def _check_step(case, prompts, state, prefix, action, feedback):
    """Check one attempted move in the current state."""
    # 将 current 设为 state["current"]。
    current = state["current"]
    # 检查条件 feedback is not None，成立时进入下面的分支。
    if feedback is not None:
        # 把 feedback(case["grid"], prefix, current, action) 作为当前函数的结果返回。
        return feedback(case["grid"], prefix, current, action)
    # 请求 C 预测该动作的落点，供状态更新和合法性判断使用。
    cell = yield "C", prompts["C"].format(current=current, action=action)
    # 将 event 设为 dict(before=current, action=action, cell=cell, verdict=None)。
    event = dict(before=current, action=action, cell=cell, verdict=None)
    # 检查条件 cell != "no_coordinate" and not CELL.fullmatch(cell)，成立时进入下面的分支。
    if cell != "no_coordinate" and not CELL.fullmatch(cell):
        # 将 event["failure"] 设为 "malformed_C"。
        event["failure"] = "malformed_C"
        # 把 event 作为当前函数的结果返回。
        return event
    # 请求 V 判断预测落点是否到达目标、撞墙或越界。
    verdict = yield "V", prompts["V"].format(**dict(state, current=cell))
    # 将 event["verdict"] 设为 verdict。
    event["verdict"] = verdict
    # 检查条件 verdict not in LABELS or (cell == "no_coordinate" and verdict in LEGAL)，成立时进入下面的分支。
    if verdict not in LABELS or (cell == "no_coordinate" and verdict in LEGAL):
        # 将 event["failure"] 设为 "incompatible_V"。
        event["failure"] = "incompatible_V"
    # 把 event 作为当前函数的结果返回。
    return event


# 为下面的定义应用 dataclass 装饰器。
@dataclass
# 定义 VerifiedPrefix 类，封装相关状态和操作。
class VerifiedPrefix:
    # 执行或补充当前语句：state: dict。
    state: dict
    # 执行或补充当前语句：prefix: list[str]。
    prefix: list[str]
    # 执行或补充当前语句：trace: list[dict]。
    trace: list[dict]
    # 执行或补充当前语句：diagnosis: dict。
    diagnosis: dict
    # 执行或补充当前语句：arrived: bool = False。
    arrived: bool = False
    # 执行或补充当前语句：failure: str | None = None。
    failure: str | None = None
    # 执行或补充当前语句：rejected_action: str | None = None。
    rejected_action: str | None = None


# 定义 _accept_arrival 函数：封装当前模块的一个处理步骤。
def _accept_arrival(arrived, state, endpoint):
    # 检查条件 not endpoint，成立时进入下面的分支。
    if not endpoint:
        # 把 arrived 作为当前函数的结果返回。
        return arrived
    # 将 check 设为 import_module("02_improvements.03_final_goal_check.delivery").accept_delivery。
    check = import_module("02_improvements.03_final_goal_check.delivery").accept_delivery
    # 把 check(arrived, endpoint, state["current"], state["goal"]) 作为当前函数的结果返回。
    return check(arrived, endpoint, state["current"], state["goal"])


# 定义 verify 函数：逐步验证候选路径并保留首错之前的前缀。
def verify(case, prompts, *, endpoint=False, feedback=None):
    """Figure 2: check the candidate and keep the prefix before its first error."""
    # 将 state 设为 initial_prompt_fields(case["grid"])。
    state = initial_prompt_fields(case["grid"])
    # 将 actions 设为 case["candidate"].split()。
    actions = case["candidate"].split()
    # 执行或补充当前语句：prefix, trace = [], []。
    prefix, trace = [], []
    # 将 arrived 设为 False。
    arrived = False
    # 按 step, action in enumerate(actions, 1) 遍历，逐项执行下面的代码。
    for step, action in enumerate(actions, 1):
        # 将 event 设为 yield from _check_step(case, prompts, state, prefix, action, feedback)。
        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        # 执行或补充当前语句：trace.append(event)。
        trace.append(event)
        # 检查条件 "failure" in event，成立时进入下面的分支。
        if "failure" in event:
            # 将 diagnosis 设为 dict(label="model_error", step=None, reason=None)。
            diagnosis = dict(label="model_error", step=None, reason=None)
            # 把 VerifiedPrefix(state, prefix, trace, diagnosis, failure=event["failure"]) 作为当前函数的结果返回。
            return VerifiedPrefix(state, prefix, trace, diagnosis, failure=event["failure"])
        # 读取该步的判定标签，决定接受、拒绝还是交付路径。
        verdict = event["verdict"]
        # 检查条件 verdict not in LEGAL，成立时进入下面的分支。
        if verdict not in LEGAL:
            # 将 diagnosis 设为 dict(label="invalid", step=step, reason=verdict)。
            diagnosis = dict(label="invalid", step=step, reason=verdict)
            # 把 VerifiedPrefix( 作为当前函数的结果返回。
            return VerifiedPrefix(
                # 给当前数据结构或函数调用补充 state, prefix, trace, diagnosis 这一项。
                state, prefix, trace, diagnosis,
                # 将 arrived 设为 arrived,。
                arrived=arrived,
                # 将 rejected_action 设为 action if action in MOVES else None,。
                rejected_action=action if action in MOVES else None,
            )
        # 把已接受的动作加入路径前缀，修复时保留这段已验证的路线。
        prefix.append(action)
        # 执行或补充当前语句：state["current"], arrived = event["cell"], verdict == "valid"。
        state["current"], arrived = event["cell"], verdict == "valid"

    # 检查条件 _accept_arrival(arrived, state, endpoint)，成立时进入下面的分支。
    if _accept_arrival(arrived, state, endpoint):
        # 将 diagnosis 设为 dict(label="valid", step=None, reason=None)。
        diagnosis = dict(label="valid", step=None, reason=None)
        # 把 VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived) 作为当前函数的结果返回。
        return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)
    # 将 diagnosis 设为 dict(label="invalid", step=len(actions) + 1, reason="goal_not_reached")。
    diagnosis = dict(label="invalid", step=len(actions) + 1, reason="goal_not_reached")
    # 把 VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived) 作为当前函数的结果返回。
    return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)


# 定义 repair 函数：在有效前缀后重新选择动作，直到交付或耗尽预算。
def repair(case, prompts, limit=LIMIT, *, endpoint=False, soft_revisit=False, feedback=None):
    """Figure 2: verify the candidate, then use G, C and V to extend its prefix."""
    # 将 checked 设为 yield from verify(case, prompts, endpoint=endpoint, feedback=feedback)。
    checked = yield from verify(case, prompts, endpoint=endpoint, feedback=feedback)
    # 执行或补充当前语句：state, prefix = checked.state, checked.prefix。
    state, prefix = checked.state, checked.prefix
    # 将 trace 设为 []。
    trace = []

    # 定义 finish 函数：封装当前模块的一个处理步骤。
    def finish(status):
        # 开始汇总 finish 的输出字段，后续各行填入具体值。
        return dict(
            # 将 id 设为 case["id"],。
            id=case["id"],
            # 将 verification 设为 checked.diagnosis,。
            verification=checked.diagnosis,
            # 记录本次流程的结束原因：status,。
            repair_status=status,
            # 将 repaired_path 设为 " ".join(prefix),。
            repaired_path=" ".join(prefix),
            # 将 verification_trace 设为 checked.trace,。
            verification_trace=checked.trace,
            # 将 repair_trace 设为 trace,。
            repair_trace=trace,
        )

    # 检查条件 checked.failure is not None，成立时进入下面的分支。
    if checked.failure is not None:
        # 把 finish(checked.failure) 作为当前函数的结果返回。
        return finish(checked.failure)
    # 检查条件 checked.diagnosis["label"] == "valid"，成立时进入下面的分支。
    if checked.diagnosis["label"] == "valid":
        # 把 finish("unchanged") 作为当前函数的结果返回。
        return finish("unchanged")
    # 检查条件 _accept_arrival(checked.arrived, state, endpoint)，成立时进入下面的分支。
    if _accept_arrival(checked.arrived, state, endpoint):
        # 把 finish("returned_prefix") 作为当前函数的结果返回。
        return finish("returned_prefix")

    # 将 rejected 设为 defaultdict(set)。
    rejected = defaultdict(set)
    # 检查条件 checked.rejected_action is not None，成立时进入下面的分支。
    if checked.rejected_action is not None:
        # 记录在当前格子被拒绝的方向，避免立即重复尝试。
        rejected[state["current"]].add(checked.rejected_action)
    # 将 visits 设为 Counter([point(case["grid"]["start"])])。
    visits = Counter([point(case["grid"]["start"])])
    # 检查条件 soft_revisit，成立时进入下面的分支。
    if soft_revisit:
        # 将 revisit_cost 设为 import_module("02_improvements.02_soft_revisit_penalty.revisit").revisit_cost。
        revisit_cost = import_module("02_improvements.02_soft_revisit_penalty.revisit").revisit_cost
        # 执行或补充当前语句：visits.update(event["cell"] for event in checked.trace[:len(prefix)])。
        visits.update(event["cell"] for event in checked.trace[:len(prefix)])

    # 按 _ in range(limit) 遍历，逐项执行下面的代码。
    for _ in range(limit):
        # 请求 G 按当前状态给四个方向排序，暂停等待模型结果。
        ranked = yield "G", prompts["G"].format(**state)
        # 将 candidates 设为 [action for action in ranked if action not in rejected[state["current"]]]。
        candidates = [action for action in ranked if action not in rejected[state["current"]]]
        # 将 action 设为 next(iter(candidates), None)。
        action = next(iter(candidates), None)
        # 检查条件 soft_revisit and len(candidates) > 1，成立时进入下面的分支。
        if soft_revisit and len(candidates) > 1:
            # 将 costs 设为 []。
            costs = []
            # 按 rank, candidate in enumerate(candidates) 遍历，逐项执行下面的代码。
            for rank, candidate in enumerate(candidates):
                # 请求 C 预测该动作的落点，供状态更新和合法性判断使用。
                destination = yield "C", prompts["C"].format(current=state["current"], action=candidate)
                # 执行或补充当前语句：costs.append(revisit_cost(rank, visits[destination]))。
                costs.append(revisit_cost(rank, visits[destination]))
            # 将 action 设为 candidates[min(range(len(costs)), key=costs.__getitem__)]。
            action = candidates[min(range(len(costs)), key=costs.__getitem__)]
        # 检查条件 action is None，成立时进入下面的分支。
        if action is None:
            # 把 finish("directions_exhausted") 作为当前函数的结果返回。
            return finish("directions_exhausted")

        # 将 event 设为 yield from _check_step(case, prompts, state, prefix, action, feedback)。
        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        # 执行或补充当前语句：trace.append(event)。
        trace.append(event)
        # 检查条件 "failure" in event，成立时进入下面的分支。
        if "failure" in event:
            # 把 finish(event["failure"]) 作为当前函数的结果返回。
            return finish(event["failure"])
        # 检查条件 event["verdict"] not in LEGAL，成立时进入下面的分支。
        if event["verdict"] not in LEGAL:
            # 记录在当前格子被拒绝的方向，避免立即重复尝试。
            rejected[state["current"]].add(action)
            # 跳过本次循环剩余操作，进入下一轮。
            continue

        # 把已接受的动作加入路径前缀，修复时保留这段已验证的路线。
        prefix.append(action)
        # 把当前状态更新为 C 给出的落点，后续动作从此处继续。
        state["current"] = event["cell"]
        # 检查条件 soft_revisit，成立时进入下面的分支。
        if soft_revisit:
            # 累计落点访问次数，供软重复访问惩罚计算使用。
            visits[state["current"]] += 1
        # 检查条件 _accept_arrival(event["verdict"] == "valid", state, endpoint)，成立时进入下面的分支。
        if _accept_arrival(event["verdict"] == "valid", state, endpoint):
            # 把 finish("returned_plan") 作为当前函数的结果返回。
            return finish("returned_plan")
    # 把 finish("attempt_limit") 作为当前函数的结果返回。
    return finish("attempt_limit")


# Keep the original generator names available to existing callers.
# 将 direct 设为 generate。
direct = generate
# 将 episode 设为 repair。
episode = repair


# 定义 run_model_requests 函数：合并同类 G/C/V 请求并批量执行推理。
def run_model_requests(engines, predict, cache=None):
    """Batch requests in the original model/task order."""
    # 建立预测缓存，避免相同任务和提示词重复调用模型。
    cache = {} if cache is None else cache
    # 执行或补充当前语句：waiting, results = {}, [None] * len(engines)。
    waiting, results = {}, [None] * len(engines)

    # 定义 advance 函数：封装当前模块的一个处理步骤。
    def advance(i, value):
        # 开始可能抛出异常的操作，后续分支负责处理异常或清理。
        try:
            # 将 waiting[i] 设为 engines[i].send(value)。
            waiting[i] = engines[i].send(value)
        # 捕获 StopIteration as done 对应的异常。
        except StopIteration as done:
            # 执行或补充当前语句：waiting.pop(i, None)。
            waiting.pop(i, None)
            # 将 results[i] 设为 done.value。
            results[i] = done.value

    # 按 i in range(len(engines)) 遍历，逐项执行下面的代码。
    for i in range(len(engines)):
        # 执行或补充当前语句：advance(i, None)。
        advance(i, None)
    # 在 waiting 成立期间重复执行。
    while waiting:
        # 将 unique 设为 dict.fromkeys(waiting.values())。
        unique = dict.fromkeys(waiting.values())
        # 按 task in ("G", "C", "V") 遍历，逐项执行下面的代码。
        for task in ("G", "C", "V"):
            # 将 missing 设为 [k for k in unique if k[0] == task and k not in cache]。
            missing = [k for k in unique if k[0] == task and k not in cache]
            # 检查条件 missing，成立时进入下面的分支。
            if missing:
                # 将 answers 设为 predict(task, [text for _, text in missing])。
                answers = predict(task, [text for _, text in missing])
                # 执行或补充当前语句：cache.update(zip(missing, answers, strict=True))。
                cache.update(zip(missing, answers, strict=True))
        # 按 i, key in list(waiting.items()) 遍历，逐项执行下面的代码。
        for i, key in list(waiting.items()):
            # 执行或补充当前语句：advance(i, cache[key])。
            advance(i, cache[key])
    # 把 results 作为当前函数的结果返回。
    return results


# 定义 format_verdict 函数：封装当前模块的一个处理步骤。
def format_verdict(verification):
    # 检查条件 verification["label"] == "invalid"，成立时进入下面的分支。
    if verification["label"] == "invalid":
        # 把 f"invalid | step={verification['step']} | reason={verification['reason']}" 作为当前函数的结果返回。
        return f"invalid | step={verification['step']} | reason={verification['reason']}"
    # 把 verification["label"] 作为当前函数的结果返回。
    return verification["label"]
