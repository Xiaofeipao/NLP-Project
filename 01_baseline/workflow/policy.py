# Draft generation, candidate verification, route repair and model request scheduling.

"""Generate, verify and repair routes with a shared G/C/V inference scheduler."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib import import_module
import re

from .io import LABELS, MOVES, point

# Compile the strict coordinate-text pattern accepted from C.
CELL = re.compile(r"\((?:0|-?[1-9][0-9]*),(?:0|-?[1-9][0-9]*)\)")
# Treat both goal arrival and an in-bounds non-goal step as locally acceptable.
LEGAL = {"goal_not_reached", "valid"}
# List policy termination statuses that qualify as a returned route for scoring.
DELIVERED = {"returned_plan", "returned_prefix", "unchanged"}
# Set the maximum number of proposals for a drafting or continuation phase.
LIMIT = 36


# Convert a case grid into the coordinate and wall strings required by G and V.
def initial_prompt_fields(grid):
    return dict(
        current=point(grid["start"]),
        goal=point(grid["goal"]),
        walls="[" + ", ".join(map(point, sorted(grid["obstacles"]))) + "]",
    )


# Build a draft from the map using G direction rankings and C coordinate predictions.
def generate(case, prompts, limit=LIMIT):
    """Use G to choose a move and C to update the predicted cell for the next step."""
    # Initialize the prompt state at the start cell, with an empty action list and draft trace.
    state, moves, trace = initial_prompt_fields(case["grid"]), [], []
    # Default to budget exhaustion unless an earlier stopping condition changes the status.
    status = "attempt_limit"
    for _ in range(limit):
        # Ask G for a ranked list of directions.
        ranked = yield "G", prompts["G"].format(**state)
        # Choose G's most likely direction for the initial unverified draft.
        action = ranked[0]
        # Ask C for the destination of this action.
        cell = yield "C", prompts["C"].format(current=state["current"], action=action)
        moves.append(action)
        trace.append(dict(before=state["current"], action=action, cell=cell))
        if not CELL.fullmatch(cell):
            # Record that C produced text outside the supported coordinate syntax.
            status = "malformed_C"
            break
        # Use C's predicted destination as the next current coordinate.
        state["current"] = cell
        if cell == state["goal"]:
            # Record that the draft ended at C's predicted target coordinate.
            status = "predicted_goal"
            break
    return dict(id=case["id"], plan=" ".join(moves), status=status, trace=trace)


# Evaluate one action using C/V, or the supplied executor feedback callback.
def _check_step(case, prompts, state, prefix, action, feedback):
    """Check one attempted move in the current state."""
    # Preserve the pre-action coordinate for prediction and trace recording.
    current = state["current"]
    if feedback is not None:
        return feedback(case["grid"], prefix, current, action)
    # Ask C for the destination of this action.
    cell = yield "C", prompts["C"].format(current=current, action=action)
    # Create the step record before attaching the V label.
    event = dict(before=current, action=action, cell=cell, verdict=None)
    if cell != "no_coordinate" and not CELL.fullmatch(cell):
        event["failure"] = "malformed_C"
        # Return this action's predicted coordinate, verdict and any detected model-output failure.
        return event
    # Ask V to classify this destination.
    verdict = yield "V", prompts["V"].format(**dict(state, current=cell))
    # Attach the verifier's predicted classification to this step.
    event["verdict"] = verdict
    if verdict not in LABELS or (cell == "no_coordinate" and verdict in LEGAL):
        event["failure"] = "incompatible_V"
    # Return this action's predicted coordinate, verdict and any detected model-output failure.
    return event


@dataclass
# Carry the model-accepted route prefix and diagnosis from verification into repair.
class VerifiedPrefix:
    state: dict
    prefix: list[str]
    trace: list[dict]
    diagnosis: dict
    arrived: bool = False
    failure: str | None = None
    rejected_action: str | None = None


# Apply the optional coordinate equality check to the model arrival decision.
def _accept_arrival(arrived, state, endpoint):
    if not endpoint:
        return arrived
    check = import_module("02_improvements.03_final_goal_check.delivery").accept_delivery
    return check(arrived, endpoint, state["current"], state["goal"])


# Check the candidate in order and return its accepted prefix with the first model-detected error.
def verify(case, prompts, *, endpoint=False, feedback=None):
    """Check each candidate move and return the prefix accepted before the first error."""
    state = initial_prompt_fields(case["grid"])
    # Split the supplied route into ordered action tokens.
    actions = case["candidate"].split()
    # Start with no accepted actions and no verification records.
    prefix, trace = [], []
    # Treat arrival as unconfirmed until V accepts an endpoint.
    arrived = False
    for step, action in enumerate(actions, 1):
        # Forward nested model requests and store the completed result in event.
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
        # Append the accepted action to the route prefix retained for delivery or further repair.
        prefix.append(action)
        # Advance to the predicted destination and track whether V calls it the goal.
        state["current"], arrived = event["cell"], verdict == "valid"

    if _accept_arrival(arrived, state, endpoint):
        diagnosis = dict(label="valid", step=None, reason=None)
        return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)
    diagnosis = dict(label="invalid", step=len(actions) + 1, reason="goal_not_reached")
    return VerifiedPrefix(state, prefix, trace, diagnosis, arrived=arrived)


# Verify a candidate, then extend its accepted prefix under the attempt budget and optional rules.
def repair(case, prompts, limit=LIMIT, *, endpoint=False, soft_revisit=False, feedback=None):
    """Verify the candidate, then use G, C and V to extend its accepted prefix."""
    # Run full candidate verification first, forwarding its model requests to the scheduler.
    checked = yield from verify(case, prompts, endpoint=endpoint, feedback=feedback)
    # Continue repair from the verified prefix endpoint, retaining the same accepted action list.
    state, prefix = checked.state, checked.prefix
    trace = []

    # Package the current repaired path, termination status and diagnostic traces.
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

    # Track failed directions separately at each predicted coordinate.
    rejected = defaultdict(set)
    if checked.rejected_action is not None:
        rejected[state["current"]].add(checked.rejected_action)
    # Count the starting coordinate as already visited before adding the accepted prefix.
    visits = Counter([point(case["grid"]["start"])])
    if soft_revisit:
        revisit_cost = import_module("02_improvements.02_soft_revisit_penalty.revisit").revisit_cost
        # Include only accepted prefix destinations in the initial visit counts.
        visits.update(event["cell"] for event in checked.trace[:len(prefix)])

    for _ in range(limit):
        # Ask G for a ranked list of directions.
        ranked = yield "G", prompts["G"].format(**state)
        # Filter previously rejected directions while preserving G's ranking of the remaining options.
        candidates = [action for action in ranked if action not in rejected[state["current"]]]
        # Use the best remaining direction, or None if every direction was rejected.
        action = next(iter(candidates), None)
        if soft_revisit and len(candidates) > 1:
            costs = []
            for rank, candidate in enumerate(candidates):
                # Ask C for the destination of this action.
                destination = yield "C", prompts["C"].format(current=state["current"], action=candidate)
                # Penalize each remaining direction by prior visits to its C-predicted destination.
                costs.append(revisit_cost(rank, visits[destination]))
            # Choose the lowest cost, retaining the earlier G rank when costs tie.
            action = candidates[min(range(len(costs)), key=costs.__getitem__)]
        if action is None:
            return finish("directions_exhausted")

        # Forward nested model requests and store the completed result in event.
        event = yield from _check_step(case, prompts, state, prefix, action, feedback)
        trace.append(event)
        if "failure" in event:
            return finish(event["failure"])
        if event["verdict"] not in LEGAL:
            # Remember that this direction failed at this predicted cell so it is not retried there.
            rejected[state["current"]].add(action)
            continue

        # Append the accepted action to the route prefix retained for delivery or further repair.
        prefix.append(action)
        state["current"] = event["cell"]
        if soft_revisit:
            # Increment the visit count after accepting a new destination.
            visits[state["current"]] += 1
        if _accept_arrival(event["verdict"] == "valid", state, endpoint):
            return finish("returned_plan")
    return finish("attempt_limit")


# Keep the original generator names available to existing callers.
direct = generate
episode = repair


# Drive suspended route generators, batch G/C/V requests and cache identical answers.
def run_model_requests(engines, predict, cache=None):
    """Batch requests in the original model/task order."""
    # Reuse a supplied request cache or create one for this evaluation.
    cache = {} if cache is None else cache
    # Maintain each unfinished case's pending request and its eventual ordered result.
    waiting, results = {}, [None] * len(engines)

    # Resume one suspended route and collect either its next request or its final return value.
    def advance(i, value):
        try:
            # Resume a route generator with its previous model answer and collect its next request.
            waiting[i] = engines[i].send(value)
        # A finished generator raises StopIteration, carrying its final result in value.
        except StopIteration as done:
            waiting.pop(i, None)
            # Store the completed route result in the original case order.
            results[i] = done.value

    for i in range(len(engines)):
        advance(i, None)
    while waiting:
        # Deduplicate identical task/prompt requests while preserving their first appearance order.
        unique = dict.fromkeys(waiting.values())
        # Serve action, coordinate and verdict requests in the frozen task order.
        for task in ("G", "C", "V"):
            # Select uncached requests for the current G, C or V task.
            missing = [k for k in unique if k[0] == task and k not in cache]
            if missing:
                # Run a single prediction batch for all uncached prompts of this task.
                answers = predict(task, [text for _, text in missing])
                # Associate every request with its returned answer and reject mismatched batch lengths.
                cache.update(zip(missing, answers, strict=True))
        # Snapshot pending requests before resuming generators that may modify the waiting dictionary.
        for i, key in list(waiting.items()):
            # Send the cached model response back to the requesting route generator.
            advance(i, cache[key])
    # Return outputs in the same order as the original inputs.
    return results


# Format a diagnosis as valid or as an invalid line containing the step and reason.
def format_verdict(verification):
    if verification["label"] == "invalid":
        return f"invalid | step={verification['step']} | reason={verification['reason']}"
    return verification["label"]
