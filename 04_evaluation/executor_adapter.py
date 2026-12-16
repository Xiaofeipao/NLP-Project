"""Adapt the upstream executor for the paired feedback comparison."""

import ast
import hashlib
from importlib import import_module
from pathlib import Path
import time

from ppnl.core import ACTIONS, REASONS, Grid, execute

workflow_io = import_module("01_baseline.workflow.io")


# Keep the OfficialOracle data and its related operations together.
class OfficialOracle:
    """Load only is_goal's AST: upstream script otherwise executes a CLI on import.

    Upstream silently ignores unknown tokens. Strict action vocabulary validation is
    an explicit project extension, applied before calling upstream on legal tokens.
    """
    # Load the upstream executor without running its command-line code on import.
    # Keep its source hash so this control can identify the exact executor used.
    def __init__(self, path):
        source = Path(path).read_text(encoding="utf-8")
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        tree = ast.parse(source)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal"]
        if len(functions) != 1:
            raise ValueError("Official source must contain exactly one is_goal function")
        namespace = {}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        self.is_goal = namespace["is_goal"]

    # Check a route against the grid rules.
    # Compare the upstream executor with the local grid rules on ordinary action tokens.
    # Use the local strict token check for unknown words, which the upstream code silently ignores.
    def check(self, grid, plan):
        verdict = execute(grid, plan)
        if all(t in ACTIONS for t in plan.split()):
            result = self.is_goal(grid.world(), grid.start, plan, grid.rows, grid.cols)
            if (result == 1) != verdict.valid:
                raise AssertionError(f"Upstream/local disagreement: {plan!r}")
            if (result == 2) != (verdict.reason == "obstacle_collision"):
                raise AssertionError("Upstream collision disagreement")
        else:
            # Official no-op token behavior cannot supply the required token label.
            assert verdict.reason in REASONS
        return verdict


# Keep the ExecutorFeedback data and its related operations together.
class ExecutorFeedback:
    """Only invoked by the explicitly named oracle-feedback pipeline."""

    # Keep the verified executor and count how often the repair policy asks for feedback.
    # The timing is recorded separately from model inference time.
    def __init__(self, oracle):
        self.oracle = oracle
        self.seconds = 0.0
        self.calls = 0

    # Supply executor feedback for one proposed move.
    # Replay the accepted prefix plus one proposed action through the real executor.
    # Return that move's position and verdict in the shape expected by the repair policy.
    def __call__(self, grid, prefix, before, action):
        start = time.perf_counter()
        # Turn the stored map into a grid object for exact checks.
        result = self.oracle.check(Grid.from_dict(grid), " ".join([*prefix, action]))
        step = result.trace[len(prefix)]
        assert workflow_io.point(step["from"]) == before and step["action"] == action
        cell = "no_coordinate" if result.reason == "invalid_action_token" else workflow_io.point(step["to"])
        self.seconds += time.perf_counter() - start
        self.calls += 1
        # Give the repair policy the executor's judgment of this move.
        return dict(
            before=before, action=action, cell=cell, verdict="valid" if result.valid else result.reason
        )
