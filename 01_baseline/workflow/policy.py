"""The three G/C/V flows in Figure 2 and their shared inference scheduler."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib import import_module
import re

from .io import LABELS, MOVES, point

# Accept coordinate strings in the form (row,column).
CELL = re.compile(r"\((?:0|-?[1-9][0-9]*),(?:0|-?[1-9][0-9]*)\)")
# These V labels let a move remain in the route.
LEGAL = {"goal_not_reached", "valid"}
# These statuses mean the repair returned a route.
DELIVERED = {"returned_plan", "returned_prefix", "unchanged"}
# Allow at most 36 continuation moves.
LIMIT = 36


# Turn a grid into the fields used by the model prompts.
# Use the map's start, goal, and sorted walls to fill the model prompts.
# Sorting walls makes the same map produce the same prompt text.
def initial_prompt_fields(grid):
    # Pass the start, goal, and walls to the model prompts.
    return dict(
        current=point(grid["start"]),
        goal=point(grid["goal"]),
        walls="[" + ", ".join(map(point, sorted(grid["obstacles"]))) + "]",
    )


# Ask G for moves and C for positions to make a first draft.
# Start with the map alone and build a draft one move at a time.
# Stop on a predicted goal, an unusable C answer, or the move limit; this draft is not yet executor-verified.
def generate(case, prompts, limit=LIMIT):
    """Figure 2: use G then C to draft a route from a map."""
    state, moves, trace = initial_prompt_fields(case["grid"]), [], []
    # Remember why the route ended here.
    status = "attempt_limit"
    # The continuation budget counts attempted moves, including rejections. Extra C ranking queries share that move attempt.
    for _ in range(limit):
        # Ask G which move it prefers here, then wait for its ranking.
        ranked = yield "G", prompts["G"].format(**state)
        # Take G's top-ranked move.
        action = ranked[0]
        # Ask C where this move would land before updating the route.
        cell = yield "C", prompts["C"].format(current=state["current"], action=action)
        # Add the selected move to the draft route.
        moves.append(action)
        # Save this move and its predicted position for later inspection.
        trace.append(dict(before=state["current"], action=action, cell=cell))
        # Stop if C did not return a usable grid coordinate.
        if not CELL.fullmatch(cell):
            # Remember why the route ended here.
            status = "malformed_C"
            break
        # Move the current state to C's predicted landing cell.
        state["current"] = cell
        # Stop drafting when C predicts the goal cell.
        if cell == state["goal"]:
            # Remember why the route ended here.
            status = "predicted_goal"
            break
    # Return the draft route and why drafting stopped.
    return dict(id=case["id"], plan=" ".join(moves), status=status, trace=trace)


# Check one move with C and V, or with the executor control.
# In the normal path, C predicts the landing cell and V judges it.
# The optional feedback callback substitutes the real executor only in the control experiment.
def _check_step(case, prompts, state, prefix, action, feedback):
    """Check one attempted move in the current state."""
    current = state["current"]
    # Use the executor's answer for the control experiment when one is supplied.
    if feedback is not None:
        return feedback(case["grid"], prefix, current, action)
    # Ask C where this move would land before updating the route.
    cell = yield "C", prompts["C"].format(current=current, action=action)
    # Keep the predicted move, landing cell, and V label together.
    event = dict(before=current, action=action, cell=cell, verdict=None)
    # Stop if C did not return a usable grid coordinate.
    if cell != "no_coordinate" and not CELL.fullmatch(cell):
        # Mark this model response as unusable and stop this route.
        event["failure"] = "malformed_C"
        # Send the move and its verdict back to the verifier.
        return event
    # Ask V whether the predicted landing cell is valid or reaches the goal.
    verdict = yield "V", prompts["V"].format(**dict(state, current=cell))
    # Keep V's answer with the move it describes.
    event["verdict"] = verdict
    # Reject an answer outside the known V labels.
    if verdict not in LABELS or (cell == "no_coordinate" and verdict in LEGAL):
        # Mark this model response as unusable and stop this route.
        event["failure"] = "incompatible_V"
    # Send the move and its verdict back to the verifier.
    return event


@dataclass
# Keep the VerifiedPrefix data and its related operations together.
class VerifiedPrefix:
    state: dict
    prefix: list[str]
    trace: list[dict]
    diagnosis: dict
    arrived: bool = False
    failure: str | None = None
    rejected_action: str | None = None


# Apply the selected rule for deciding when a route is finished.
def _accept_arrival(arrived, state, endpoint):
    # With this option off, keep the baseline's decision from V alone.
    if not endpoint:
        return arrived
    check = import_module("02_improvements.03_final_goal_check.delivery").accept_delivery
    return check(arrived, endpoint, state["current"], state["goal"])


# Find the first bad move and keep the valid prefix.
# Read the supplied route from left to right and stop at its first bad move.
# Return the accepted prefix, current cell, diagnosis, and rejected move for repair.
def verify(case, prompts, *, endpoint=False, feedback=None):
    """Figure 2: check the candidate and keep the prefix before its first error."""
    state = initial_prompt_fields(case["grid"])
    actions = case["candidate"].split()
    prefix, trace = [], []
    arrived = False
    # Check each move in order so the first error has the right index.
    for step, action in enumerate(actions, 1):
        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        # Save this move and its predicted position for later inspection.
        trace.append(event)
        if "failure" in event:
            diagnosis = dict(label="model_error", step=None, reason=None)
            return VerifiedPrefix(state, prefix, trace, diagnosis, failure=event["failure"])
        verdict = event["verdict"]
        # Reject this move if V did not mark it as legal.
        if verdict not in LEGAL:
            diagnosis = dict(label="invalid", step=step, reason=verdict)
            return VerifiedPrefix(
                state, prefix, trace, diagnosis,
                arrived=arrived,
                rejected_action=action if action in MOVES else None,
            )
        # An intermediate arrival is still part of the prefix. Read the next supplied move, if any.
        prefix.append(action)
        state["current"], arrived = event["cell"], verdict == "valid"

    # Apply the extra endpoint check when requested.
    if _accept_arrival(arrived, state, endpoint):
        diagnosis = dict(label="valid", step=None, reason=None)
        return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)
    diagnosis = dict(label="invalid", step=len(actions) + 1, reason="goal_not_reached")
    return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)


# Continue from that prefix until the route is accepted or the budget runs out.
# Keep the prefix found by verification and ask G for replacement moves.
# C and V check each new move; optional visit and endpoint rules change ranking and delivery only.
def repair(case, prompts, limit=LIMIT, *, endpoint=False, soft_revisit=False, feedback=None):
    """Figure 2: verify the candidate, then use G, C and V to extend its prefix."""
    checked = yield from verify(case, prompts, endpoint=endpoint, feedback=feedback)
    state, prefix = checked.state, checked.prefix
    trace = []

    # Package the repair result and its traces.
    def finish(status):
        # Return the repaired route and the steps taken to get it.
        return dict(
            id=case["id"],
            verification=checked.diagnosis,
            # Remember why the route ended here.
            repair_status=status,
            repaired_path=" ".join(prefix),
            verification_trace=checked.trace,
            repair_trace=trace,
        )

    if checked.failure is not None:
        return finish(checked.failure)
    if checked.diagnosis["label"] == "valid":
        return finish("unchanged")
    # Apply the extra endpoint check when requested.
    if _accept_arrival(checked.arrived, state, endpoint):
        return finish("returned_prefix")

    rejected = defaultdict(set)
    if checked.rejected_action is not None:
        # Remember this rejected move so we do not try it again at this cell.
        rejected[state["current"]].add(checked.rejected_action)
    visits = Counter([point(case["grid"]["start"])])
    # Apply the visit penalty only when that option is enabled.
    if soft_revisit:
        revisit_cost = import_module("02_improvements.02_soft_revisit_penalty.revisit").revisit_cost
        visits.update(event["cell"] for event in checked.trace[:len(prefix)])

    # The continuation budget counts attempted moves, including rejections. Extra C ranking queries share that move attempt.
    for _ in range(limit):
        # Ask G which move it prefers here, then wait for its ranking.
        ranked = yield "G", prompts["G"].format(**state)
        # Remove moves already rejected at this cell, but keep G's remaining order.
        candidates = [action for action in ranked if action not in rejected[state["current"]]]
        action = next(iter(candidates), None)
        # Apply the visit penalty only when that option is enabled.
        if soft_revisit and len(candidates) > 1:
            costs = []
            for rank, candidate in enumerate(candidates):
                # Ask C where this move would land before updating the route.
                destination = yield "C", prompts["C"].format(current=state["current"], action=candidate)
                # Combine G's remaining rank with visits to C's predicted landing cell.
                costs.append(revisit_cost(rank, visits[destination]))
            # Choose the lowest-cost move; a tie keeps G's earlier choice.
            action = candidates[min(range(len(costs)), key=costs.__getitem__)]
        # Stop when no untried direction remains here.
        if action is None:
            return finish("directions_exhausted")

        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        # Save this move and its predicted position for later inspection.
        trace.append(event)
        if "failure" in event:
            return finish(event["failure"])
        # Reject this move if V did not mark it as legal.
        if event["verdict"] not in LEGAL:
            # Remember this rejected move so we do not try it again at this cell.
            rejected[state["current"]].add(action)
            # Skip the rest of this pass and try the next item.
            continue

        # An intermediate arrival is still part of the prefix. Read the next supplied move, if any.
        prefix.append(action)
        # Move the current state to C's predicted landing cell.
        state["current"] = event["cell"]
        # Apply the visit penalty only when that option is enabled.
        if soft_revisit:
            # Count this visit so repeated cells can cost more.
            visits[state["current"]] += 1
        # Apply the extra endpoint check when requested.
        if _accept_arrival(event["verdict"] == "valid", state, endpoint):
            return finish("returned_plan")
    return finish("attempt_limit")


# Keep the original generator names available to existing callers.
direct = generate
episode = repair


# Batch matching model requests and reuse cached answers.
# Advance many route generators together and batch identical G, C, or V requests.
# Cache each answer, then send it back to the generator that asked for it.
def run_model_requests(engines, predict, cache=None):
    """Batch requests in the original model/task order."""
    # Remember model answers so identical requests need no second run.
    cache = {} if cache is None else cache
    waiting, results = {}, [None] * len(engines)

    # Resume one model request and save its answer.
    def advance(i, value):
        # Try the next operation and handle a failure below.
        try:
            waiting[i] = engines[i].send(value)
        # Handle the failure raised by the preceding operation.
        except StopIteration as done:
            waiting.pop(i, None)
            results[i] = done.value

    for i in range(len(engines)):
        advance(i, None)
    # Keep serving requests until every case is finished.
    while waiting:
        unique = dict.fromkeys(waiting.values())
        for task in ("G", "C", "V"):
            # Send only uncached prompts of this task to the model.
            missing = [k for k in unique if k[0] == task and k not in cache]
            if missing:
                answers = predict(task, [text for _, text in missing])
                # Match each model answer to its request before resuming routes.
                cache.update(zip(missing, answers, strict=True))
        for i, key in list(waiting.items()):
            advance(i, cache[key])
    return results


# Turn a verification result into readable text.
def format_verdict(verification):
    if verification["label"] == "invalid":
        return f"invalid | step={verification['step']} | reason={verification['reason']}"
    return verification["label"]
