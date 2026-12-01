"""Check a supplied prefix once, then extend it from the last accepted model state."""
from experiments.part1_baseline.policy import CELL, LEGAL, LIMIT, fields
from experiments.part1_baseline.protocol import LABELS


def online(case, prompts, *, agree=False, verify_only=False, limit=LIMIT):
    """With no candidate, generate online. A supplied candidate can be verified or repaired."""
    state = fields(case["grid"])
    start = state["current"]
    prefix, checked, attempts = [], [], []
    actions = case.get("candidate", "").split()

    def step(before, action):
        cell = yield "C", prompts["C"].format(current=before, action=action)
        event = dict(before=before, action=action, cell=cell, verdict=None)
        if cell != "no_coordinate" and not CELL.fullmatch(cell):
            event["failure"] = "malformed_C"
            return event
        raw = yield "V", prompts["V"].format(**dict(state, current=cell))
        event["verdict"] = raw
        if raw not in LABELS or (cell == "no_coordinate" and raw in LEGAL):
            event["failure"] = "incompatible_V"
        elif agree and raw == "valid" and cell != state["goal"]:
            event.update(raw_verdict=raw, verdict="goal_not_reached")
        return event

    def finish(verdict, status, suffix=()):
        return dict(id=case["id"], verification=verdict, repair_status=status,
                    repaired_path=" ".join([*prefix, *suffix]), verification_trace=checked,
                    repair_trace=attempts)

    current, arrived, failed_action = start, False, None
    for number, action in enumerate(actions, 1):
        event = yield from step(current, action)
        checked.append(event)
        if "failure" in event:
            return finish(dict(label="model_error", step=None, reason=None), event["failure"])
        if event["verdict"] not in LEGAL:
            failed_action = action
            verdict = dict(label="invalid", step=number, reason=event["verdict"])
            break
        prefix.append(action)
        current, arrived = event["cell"], event["verdict"] == "valid"
    else:
        if arrived:
            return finish(dict(label="valid", step=None, reason=None), "unchanged")
        verdict = dict(label="invalid", step=len(actions)+1, reason="goal_not_reached")

    if verify_only:
        return finish(verdict, "verified")
    if arrived:
        return finish(verdict, "returned_prefix")

    # Only the proposed suffix is searched. An input path may legally revisit a cell.
    # Re-entering a cell from the supplied prefix may also be necessary for a repair.
    suffix, frames, seen = [], [], {current}
    entering = True
    while True:
        if entering:
            if len(attempts) >= limit:
                return finish(verdict, "attempt_limit", suffix)
            ranked = yield "G", prompts["G"].format(**dict(state, current=current))
            options = (a for a in ranked if a != failed_action) if not frames else iter(ranked)
            frames.append((current, options))
            entering = False
        current, choices = frames[-1]
        action = next(choices, None)
        if action is None:
            frames.pop()
            if not frames:
                return finish(verdict, "directions_exhausted")
            suffix.pop()
            continue
        if len(attempts) >= limit:
            return finish(verdict, "attempt_limit", suffix)
        event = yield from step(current, action)
        attempts.append(event)
        if "failure" in event:
            return finish(verdict, event["failure"], suffix)
        if event["verdict"] not in LEGAL:
            continue
        if event["verdict"] == "valid":
            return finish(verdict, "returned_plan", [*suffix, action])
        cell = event["cell"]
        if cell in seen:
            continue
        seen.add(cell)
        suffix.append(action)
        current, entering = cell, True
