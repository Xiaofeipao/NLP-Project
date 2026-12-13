"""The three G/C/V flows in Figure 2 and their shared inference scheduler."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib import import_module
import re

from .io import LABELS, MOVES, point

CELL = re.compile(r"\((?:0|-?[1-9][0-9]*),(?:0|-?[1-9][0-9]*)\)")
LEGAL = {"goal_not_reached", "valid"}
DELIVERED = {"returned_plan", "returned_prefix", "unchanged"}
LIMIT = 36


def initial_prompt_fields(grid):
    return dict(
        current=point(grid["start"]),
        goal=point(grid["goal"]),
        walls="[" + ", ".join(map(point, sorted(grid["obstacles"]))) + "]",
    )


def generate(case, prompts, limit=LIMIT):
    """Figure 2: use G then C to draft a route from a map."""
    state, moves, trace = initial_prompt_fields(case["grid"]), [], []
    status = "attempt_limit"
    for _ in range(limit):
        ranked = yield "G", prompts["G"].format(**state)
        action = ranked[0]
        cell = yield "C", prompts["C"].format(current=state["current"], action=action)
        moves.append(action)
        trace.append(dict(before=state["current"], action=action, cell=cell))
        if not CELL.fullmatch(cell):
            status = "malformed_C"
            break
        state["current"] = cell
        if cell == state["goal"]:
            status = "predicted_goal"
            break
    return dict(id=case["id"], plan=" ".join(moves), status=status, trace=trace)


def _check_step(case, prompts, state, prefix, action, feedback):
    """Check one attempted move in the current state."""
    current = state["current"]
    if feedback is not None:
        return feedback(case["grid"], prefix, current, action)
    cell = yield "C", prompts["C"].format(current=current, action=action)
    event = dict(before=current, action=action, cell=cell, verdict=None)
    if cell != "no_coordinate" and not CELL.fullmatch(cell):
        event["failure"] = "malformed_C"
        return event
    verdict = yield "V", prompts["V"].format(**dict(state, current=cell))
    event["verdict"] = verdict
    if verdict not in LABELS or (cell == "no_coordinate" and verdict in LEGAL):
        event["failure"] = "incompatible_V"
    return event


@dataclass
class VerifiedPrefix:
    state: dict
    prefix: list[str]
    trace: list[dict]
    diagnosis: dict
    arrived: bool = False
    failure: str | None = None
    rejected_action: str | None = None


def _accept_arrival(arrived, state, endpoint):
    if not endpoint:
        return arrived
    check = import_module("02_improvements.03_final_goal_check.delivery").accept_delivery
    return check(arrived, endpoint, state["current"], state["goal"])


def verify(case, prompts, *, endpoint=False, feedback=None):
    """Figure 2: check the candidate and keep the prefix before its first error."""
    state = initial_prompt_fields(case["grid"])
    actions = case["candidate"].split()
    prefix, trace = [], []
    arrived = False
    for step, action in enumerate(actions, 1):
        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        trace.append(event)
        if "failure" in event:
            diagnosis = dict(label="model_error", step=None, reason=None)
            return VerifiedPrefix(state, prefix, trace, diagnosis, failure=event["failure"])
        verdict = event["verdict"]
        if verdict not in LEGAL:
            diagnosis = dict(label="invalid", step=step, reason=verdict)
            return VerifiedPrefix(
                state, prefix, trace, diagnosis,
                arrived=arrived,
                rejected_action=action if action in MOVES else None,
            )
        prefix.append(action)
        state["current"], arrived = event["cell"], verdict == "valid"

    if _accept_arrival(arrived, state, endpoint):
        diagnosis = dict(label="valid", step=None, reason=None)
        return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)
    diagnosis = dict(label="invalid", step=len(actions) + 1, reason="goal_not_reached")
    return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)


def repair(case, prompts, limit=LIMIT, *, endpoint=False, soft_revisit=False, feedback=None):
    """Figure 2: verify the candidate, then use G, C and V to extend its prefix."""
    checked = yield from verify(case, prompts, endpoint=endpoint, feedback=feedback)
    state, prefix = checked.state, checked.prefix
    trace = []

    def finish(status):
        return dict(
            id=case["id"],
            verification=checked.diagnosis,
            repair_status=status,
            repaired_path=" ".join(prefix),
            verification_trace=checked.trace,
            repair_trace=trace,
        )

    if checked.failure is not None:
        return finish(checked.failure)
    if checked.diagnosis["label"] == "valid":
        return finish("unchanged")
    if _accept_arrival(checked.arrived, state, endpoint):
        return finish("returned_prefix")

    rejected = defaultdict(set)
    if checked.rejected_action is not None:
        rejected[state["current"]].add(checked.rejected_action)
    visits = Counter([point(case["grid"]["start"])])
    if soft_revisit:
        revisit_cost = import_module("02_improvements.02_soft_revisit_penalty.revisit").revisit_cost
        visits.update(event["cell"] for event in checked.trace[:len(prefix)])

    for _ in range(limit):
        ranked = yield "G", prompts["G"].format(**state)
        candidates = [action for action in ranked if action not in rejected[state["current"]]]
        action = next(iter(candidates), None)
        if soft_revisit and len(candidates) > 1:
            costs = []
            for rank, candidate in enumerate(candidates):
                destination = yield "C", prompts["C"].format(current=state["current"], action=candidate)
                costs.append(revisit_cost(rank, visits[destination]))
            action = candidates[min(range(len(costs)), key=costs.__getitem__)]
        if action is None:
            return finish("directions_exhausted")

        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        trace.append(event)
        if "failure" in event:
            return finish(event["failure"])
        if event["verdict"] not in LEGAL:
            rejected[state["current"]].add(action)
            continue

        prefix.append(action)
        state["current"] = event["cell"]
        if soft_revisit:
            visits[state["current"]] += 1
        if _accept_arrival(event["verdict"] == "valid", state, endpoint):
            return finish("returned_plan")
    return finish("attempt_limit")


# Keep the original generator names available to existing callers.
direct = generate
episode = repair


def run_model_requests(engines, predict, cache=None):
    """Batch requests in the original model/task order."""
    cache = {} if cache is None else cache
    waiting, results = {}, [None] * len(engines)

    def advance(i, value):
        try:
            waiting[i] = engines[i].send(value)
        except StopIteration as done:
            waiting.pop(i, None)
            results[i] = done.value

    for i in range(len(engines)):
        advance(i, None)
    while waiting:
        unique = dict.fromkeys(waiting.values())
        for task in ("G", "C", "V"):
            missing = [k for k in unique if k[0] == task and k not in cache]
            if missing:
                answers = predict(task, [text for _, text in missing])
                cache.update(zip(missing, answers, strict=True))
        for i, key in list(waiting.items()):
            advance(i, cache[key])
    return results


def format_verdict(verification):
    if verification["label"] == "invalid":
        return f"invalid | step={verification['step']} | reason={verification['reason']}"
    return verification["label"]
