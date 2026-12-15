"""Deterministic grid semantics and a safe adapter to the upstream executor."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import re

ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
REASONS = ("obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
UPSTREAM_REVISION = "5fd0376fc50ae9860bc986085165ebac5675fd44"


@dataclass(frozen=True)
# Keep the Grid data and its related operations together.
class Grid:
    rows: int
    cols: int
    obstacles: tuple[tuple[int, int], ...]
    start: tuple[int, int]
    goal: tuple[int, int]

    # Reject grids with invalid size, positions, or blocked endpoints.
    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            # Reject a malformed grid before scoring any route on it.
            raise ValueError("Grid dimensions must be positive")
        points = (*self.obstacles, self.start, self.goal)
        if any(not self.inside(p) for p in points):
            # Reject a malformed grid before scoring any route on it.
            raise ValueError("Coordinates outside grid")
        if self.start == self.goal or self.start in self.obstacles or self.goal in self.obstacles:
            # Reject a malformed grid before scoring any route on it.
            raise ValueError("Start and goal must be distinct free cells")

    # Check whether a position lies inside the grid.
    def inside(self, p):
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    @property
    # Identify an obstacle layout without using its start or goal.
    # Hash only grid size and obstacles, leaving start and goal out.
    # This groups cases that share the same obstacle layout.
    def layout_id(self):
        # Deliberately excludes start/goal: all paths on one obstacle layout stay together.
        value = [self.rows, self.cols, sorted(set(self.obstacles))]
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:20]

    # Build the numeric grid used by the original executor.
    def world(self):
        result = [[0] * self.cols for _ in range(self.rows)]
        for r, c in self.obstacles:
            result[r][c] = 1
        result[self.start[0]][self.start[1]] = 2
        result[self.goal[0]][self.goal[1]] = 3
        return result

    @classmethod
    # Read a grid from the original executor's format.
    # Read the upstream numeric map format and find its start, goal, and obstacles.
    # Reject malformed maps before any route is scored.
    def from_world(cls, world):
        if not world or not world[0] or any(len(row) != len(world[0]) for row in world):
            raise ValueError("Expected a rectangular world")
        if any(v not in (0, 1, 2, 3) for row in world for v in row):
            # Reject a malformed grid before scoring any route on it.
            raise ValueError("Unknown world cell")
        find = lambda value: [(r, c) for r, row in enumerate(world) for c, v in enumerate(row) if v == value]
        starts, goals = find(2), find(3)
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("Only one start and one goal are supported")
        return cls(len(world), len(world[0]), tuple(find(1)), starts[0], goals[0])

    @classmethod
    # Build a grid from a stored test case.
    def from_dict(cls, value):
        return cls(value["rows"], value["cols"], tuple(map(tuple, value["obstacles"])),
                   tuple(value["start"]), tuple(value["goal"]))

    # Describe the grid in a form the model can read.
    def description(self):
        return (f"You are in a {self.rows} by {self.cols} world. Coordinates are zero-based "
                f"(row, column); up decreases row. Avoid obstacles at {list(self.obstacles)}. "
                f"Go from {self.start} to {self.goal}. Execute the entire plan.")


@dataclass
# Keep the Verdict data and its related operations together.
class Verdict:
    valid: bool
    feasible: bool
    step: int | None
    reason: str | None
    trace: list

    # Turn the execution result into an error label.
    def label(self):
        return "valid" if self.valid else f"invalid | step={self.step} | reason={self.reason}"


# Run a route under the actual grid rules.
# Apply each action to the real grid, stopping at the first invalid move.
# The returned trace and verdict are ground truth for success and repair scoring.
def execute(grid: Grid, plan: str) -> Verdict:
    """One-based failure indices; unfinished plan fails at len(actions)+1 (EOS)."""
    pos, trace = grid.start, []
    tokens = plan.split()
    for step, token in enumerate(tokens, 1):
        record = {"step": step, "from": pos, "action": token}
        reason = None
        if token not in ACTIONS:
            target, reason = pos, "invalid_action_token"
        else:
            dr, dc = ACTIONS[token]
            target = pos[0] + dr, pos[1] + dc
            if not grid.inside(target):
                reason = "out_of_bounds"
            # Try this alternative only if the earlier case did not apply.
            elif target in grid.obstacles:
                reason = "obstacle_collision"
        record.update(to=target, reason=reason)
        # Save this move and its predicted position for later inspection.
        trace.append(record)
        if reason:
            return Verdict(False, False, step, reason, trace)
        pos = target
    if pos != grid.goal:
        # Save this move and its predicted position for later inspection.
        trace.append({"step": len(tokens) + 1, "from": pos, "action": "<eos>",
                      "to": pos, "reason": "goal_not_reached"})
        return Verdict(False, True, len(tokens) + 1, "goal_not_reached", trace)
    return Verdict(True, True, None, None, trace)


# Find a shortest valid route with breadth-first search.
# Search free cells from the start until reaching the goal.
# The route length is the exact reference for the optimality metric.
def shortest_path(grid: Grid) -> list[str] | None:
    queue, seen = deque([(grid.start, [])]), {grid.start}
    while queue:
        pos, path = queue.popleft()
        if pos == grid.goal:
            return path
        for token, (dr, dc) in ACTIONS.items():
            nxt = pos[0] + dr, pos[1] + dc
            if grid.inside(nxt) and nxt not in grid.obstacles and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [token]))
    return None


# Read a verdict string into its standard fields.
def parse_verdict(text):
    if text.strip() == "valid":
        return True, None, None
    match = re.fullmatch(r"invalid\s*\|\s*step=([1-9]\d*)\s*\|\s*reason=(\w+)", text.strip())
    if match and match[2] in REASONS:
        return False, int(match[1]), match[2]
    return None  # malformed predictions remain incorrect, never silently become invalid.


# Turn the result into JSON-friendly values.
def jsonable(value):
    return asdict(value)
