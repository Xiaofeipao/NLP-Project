# Deterministic grid semantics, actual execution and breadth-first shortest paths.

"""Deterministic grid semantics and a safe adapter to the upstream executor."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import re

# Map each allowed action word to its deterministic row and column displacement.
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
# Define the supported first-error reasons emitted by actual execution.
REASONS = ("obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
# Record the upstream source revision used for the executor reference.
UPSTREAM_REVISION = "5fd0376fc50ae9860bc986085165ebac5675fd44"


# Generate container methods and prevent reassignment of grid fields.
@dataclass(frozen=True)
# Store the map dimensions, blocked cells, starting cell and target cell.
class Grid:
    rows: int
    cols: int
    obstacles: tuple[tuple[int, int], ...]
    start: tuple[int, int]
    goal: tuple[int, int]

    # Reject invalid grid dimensions, coordinates or occupied start/goal cells.
    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Grid dimensions must be positive")
        points = (*self.obstacles, self.start, self.goal)
        if any(not self.inside(p) for p in points):
            raise ValueError("Coordinates outside grid")
        if self.start == self.goal or self.start in self.obstacles or self.goal in self.obstacles:
            raise ValueError("Start and goal must be distinct free cells")

    # Return whether both coordinates are within the rectangular map boundary.
    def inside(self, p):
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    # Expose the following calculation as an attribute.
    @property
    # Fingerprint dimensions and obstacles independently of the start and goal.
    def layout_id(self):
        # Deliberately excludes start/goal: all paths on one obstacle layout stay together.
        value = [self.rows, self.cols, sorted(set(self.obstacles))]
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:20]

    # Encode free cells, walls, start and goal as the upstream numeric grid.
    def world(self):
        result = [[0] * self.cols for _ in range(self.rows)]
        for r, c in self.obstacles:
            result[r][c] = 1
        result[self.start[0]][self.start[1]] = 2
        result[self.goal[0]][self.goal[1]] = 3
        return result

    @classmethod
    # Validate a numeric grid and recover its unique start, goal and obstacle coordinates.
    def from_world(cls, world):
        if not world or not world[0] or any(len(row) != len(world[0]) for row in world):
            raise ValueError("Expected a rectangular world")
        if any(v not in (0, 1, 2, 3) for row in world for v in row):
            raise ValueError("Unknown world cell")
        find = lambda value: [(r, c) for r, row in enumerate(world) for c, v in enumerate(row) if v == value]
        starts, goals = find(2), find(3)
        if len(starts) != 1 or len(goals) != 1:
            raise ValueError("Only one start and one goal are supported")
        return cls(len(world), len(world[0]), tuple(find(1)), starts[0], goals[0])

    @classmethod
    # Convert a stored grid dictionary into the immutable Grid representation.
    def from_dict(cls, value):
        return cls(value["rows"], value["cols"], tuple(map(tuple, value["obstacles"])),
                   tuple(value["start"]), tuple(value["goal"]))

    # Describe map dimensions, obstacles and the requested route in natural language.
    def description(self):
        return (f"You are in a {self.rows} by {self.cols} world. Coordinates are zero-based "
                f"(row, column); up decreases row. Avoid obstacles at {list(self.obstacles)}. "
                f"Go from {self.start} to {self.goal}. Execute the entire plan.")


@dataclass
# Record actual route validity, feasibility, the first error and the execution trace.
class Verdict:
    valid: bool
    feasible: bool
    step: int | None
    reason: str | None
    trace: list

    # Convert the execution result to the standard diagnostic text.
    def label(self):
        return "valid" if self.valid else f"invalid | step={self.step} | reason={self.reason}"


# Replay actions on the true map and return the first error or successful goal arrival.
def execute(grid: Grid, plan: str) -> Verdict:
    """One-based failure indices; unfinished plan fails at len(actions)+1 (EOS)."""
    # Start actual execution at the map's initial cell with an empty trace.
    pos, trace = grid.start, []
    # Interpret whitespace-separated words as the route's ordered action sequence.
    tokens = plan.split()
    for step, token in enumerate(tokens, 1):
        record = {"step": step, "from": pos, "action": token}
        reason = None
        if token not in ACTIONS:
            # Keep the current position and record an unsupported action token as the first error.
            target, reason = pos, "invalid_action_token"
        else:
            # Look up the deterministic row and column change for this direction.
            dr, dc = ACTIONS[token]
            # Calculate the attempted next coordinate using the true movement rule.
            target = pos[0] + dr, pos[1] + dc
            if not grid.inside(target):
                # Classify the attempted coordinate as outside the map.
                reason = "out_of_bounds"
            elif target in grid.obstacles:
                # Classify the attempted coordinate as a blocked cell.
                reason = "obstacle_collision"
        record.update(to=target, reason=reason)
        trace.append(record)
        if reason:
            # Return the first illegal step, marking both feasibility and goal success false.
            return Verdict(False, False, step, reason, trace)
        # Advance actual execution after confirming the move is legal.
        pos = target
    if pos != grid.goal:
        trace.append({"step": len(tokens) + 1, "from": pos, "action": "<eos>",
                      "to": pos, "reason": "goal_not_reached"})
        # Mark a legal unfinished route as feasible, with failure at the end-of-sequence position.
        return Verdict(False, True, len(tokens) + 1, "goal_not_reached", trace)
    # Return a feasible route that ends at the goal with no failure index or reason.
    return Verdict(True, True, None, None, trace)


# Use breadth-first search to return a shortest legal route, or None if unreachable.
def shortest_path(grid: Grid) -> list[str] | None:
    # Initialize BFS with the start cell and an empty path, marking the start as visited.
    queue, seen = deque([(grid.start, [])]), {grid.start}
    while queue:
        # Expand the oldest queued cell so BFS visits states in nondecreasing path length.
        pos, path = queue.popleft()
        if pos == grid.goal:
            # Return the shortest action list because BFS reaches cells in increasing path length.
            return path
        for token, (dr, dc) in ACTIONS.items():
            nxt = pos[0] + dr, pos[1] + dc
            if grid.inside(nxt) and nxt not in grid.obstacles and nxt not in seen:
                # Mark the next cell on discovery to avoid repeated BFS queue entries.
                seen.add(nxt)
                # Enqueue the neighboring cell with its path extended by this action.
                queue.append((nxt, path + [token]))
    # Return no result when no valid value or reachable route was found.
    return None


# Parse a verdict string into validity, error step and reason, or None for invalid syntax.
def parse_verdict(text):
    if text.strip() == "valid":
        return True, None, None
    match = re.fullmatch(r"invalid\s*\|\s*step=([1-9]\d*)\s*\|\s*reason=(\w+)", text.strip())
    if match and match[2] in REASONS:
        return False, int(match[1]), match[2]
    # Return no parsed verdict when the format or error reason is unsupported.
    return None  # malformed predictions remain incorrect, never silently become invalid.


# Convert a dataclass result into a dictionary suitable for JSON serialization.
def jsonable(value):
    return asdict(value)
