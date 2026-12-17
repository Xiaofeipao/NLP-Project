# Adapt the upstream goal checker and provide exact feedback for the control arm.

"""Adapt the upstream executor for the historical comparison."""

import ast
import hashlib
from importlib import import_module
from pathlib import Path
import time

from .grid_rules import ACTIONS, REASONS, Grid, execute

workflow_io = import_module("01_baseline.workflow.io")


# Compare local execution with the archived upstream goal checker.
class OfficialOracle:
    """Load only is_goal's AST: upstream script otherwise executes a CLI on import.

    Upstream silently ignores unknown tokens. Strict action vocabulary validation is
    an explicit project extension, applied before calling upstream on legal tokens.
    """
    # Extract only the upstream is_goal function and record its source fingerprint.
    def __init__(self, path):
        source = Path(path).read_text(encoding="utf-8")
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        tree = ast.parse(source)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal"]
        if len(functions) != 1:
            raise ValueError("Official source must contain exactly one is_goal function")
        # Create an isolated namespace for the extracted upstream function.
        namespace = {}
        # Compile and define only is_goal, avoiding the upstream script's CLI side effects.
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        self.is_goal = namespace["is_goal"]

    # Execute the route locally and cross-check upstream outcomes for known action words.
    def check(self, grid, plan):
        # Compute actual validity and the first error with strict local grid rules.
        verdict = execute(grid, plan)
        if all(t in ACTIONS for t in plan.split()):
            # Run the archived goal checker on the same map and route for semantic cross-checking.
            result = self.is_goal(grid.world(), grid.start, plan, grid.rows, grid.cols)
            if (result == 1) != verdict.valid:
                raise AssertionError(f"Upstream/local disagreement: {plan!r}")
            if (result == 2) != (verdict.reason == "obstacle_collision"):
                raise AssertionError("Upstream collision disagreement")
        else:
            # Official no-op token behavior cannot supply the required token label.
            assert verdict.reason in REASONS
        # Return the locally computed diagnosis after the upstream consistency checks.
        return verdict


# Provide exact next-step feedback for the executor-control experiment.
class ExecutorFeedback:
    """Only invoked by the explicitly named oracle-feedback pipeline."""

    # Keep the oracle instance and initialize feedback timing/call counters.
    def __init__(self, oracle):
        self.oracle = oracle
        self.seconds = 0.0
        self.calls = 0

    # Execute the retained prefix plus one new action and return feedback in the policy event format.
    def __call__(self, grid, prefix, before, action):
        start = time.perf_counter()
        # Execute the accepted prefix plus this proposed action to produce exact control feedback.
        result = self.oracle.check(Grid.from_dict(grid), " ".join([*prefix, action]))
        # Select the new action's trace record immediately after the retained prefix.
        step = result.trace[len(prefix)]
        assert workflow_io.point(step["from"]) == before and step["action"] == action
        cell = "no_coordinate" if result.reason == "invalid_action_token" else workflow_io.point(step["to"])
        self.seconds += time.perf_counter() - start
        self.calls += 1
        return dict(
            before=before, action=action, cell=cell, verdict="valid" if result.valid else result.reason
        )
