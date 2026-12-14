"""Adapt the upstream executor for the historical comparison."""

# 导入 ast，供后续代码调用。
import ast
# 导入 hashlib，供后续代码调用。
import hashlib
# 从 importlib 导入 import_module，供当前模块使用。
from importlib import import_module
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path
# 导入 time，供后续代码调用。
import time

# 从 ppnl.core 导入 ACTIONS, REASONS, Grid, execute，供当前模块使用。
from ppnl.core import ACTIONS, REASONS, Grid, execute

# 将 workflow_io 设为 import_module("01_baseline.workflow.io")。
workflow_io = import_module("01_baseline.workflow.io")


# 定义 OfficialOracle 类，封装相关状态和操作。
class OfficialOracle:
    """Load only is_goal's AST: upstream script otherwise executes a CLI on import.

    Upstream silently ignores unknown tokens. Strict action vocabulary validation is
    an explicit project extension, applied before calling upstream on legal tokens.
    """
    # 定义 __init__ 函数：封装当前模块的一个处理步骤。
    def __init__(self, path):
        # 将 source 设为 Path(path).read_text(encoding="utf-8")。
        source = Path(path).read_text(encoding="utf-8")
        # 执行或补充当前语句：self.sha256 = hashlib.sha256(source.encode()).hexdigest()。
        self.sha256 = hashlib.sha256(source.encode()).hexdigest()
        # 将 tree 设为 ast.parse(source)。
        tree = ast.parse(source)
        # 将 functions 设为 [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal"]。
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal"]
        # 检查条件 len(functions) != 1，成立时进入下面的分支。
        if len(functions) != 1:
            # 抛出 ValueError("Official source must contain exactly one is_goal function")，向调用方报告错误。
            raise ValueError("Official source must contain exactly one is_goal function")
        # 将 namespace 设为 {}。
        namespace = {}
        # 执行或补充当前语句：exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)。
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        # 执行或补充当前语句：self.is_goal = namespace["is_goal"]。
        self.is_goal = namespace["is_goal"]

    # 定义 check 函数：封装当前模块的一个处理步骤。
    def check(self, grid, plan):
        # 将 verdict 设为 execute(grid, plan)。
        verdict = execute(grid, plan)
        # 检查条件 all(t in ACTIONS for t in plan.split())，成立时进入下面的分支。
        if all(t in ACTIONS for t in plan.split()):
            # 将 result 设为 self.is_goal(grid.world(), grid.start, plan, grid.rows, grid.cols)。
            result = self.is_goal(grid.world(), grid.start, plan, grid.rows, grid.cols)
            # 检查条件 (result == 1) != verdict.valid，成立时进入下面的分支。
            if (result == 1) != verdict.valid:
                # 抛出 AssertionError(f"Upstream/local disagreement: {plan!r}")，向调用方报告错误。
                raise AssertionError(f"Upstream/local disagreement: {plan!r}")
            # 检查条件 (result == 2) != (verdict.reason == "obstacle_collision")，成立时进入下面的分支。
            if (result == 2) != (verdict.reason == "obstacle_collision"):
                # 抛出 AssertionError("Upstream collision disagreement")，向调用方报告错误。
                raise AssertionError("Upstream collision disagreement")
        # 执行前面条件均不成立时的分支。
        else:
            # Official no-op token behavior cannot supply the required token label.
            # 断言 verdict.reason in REASONS；不成立时立即停止，防止使用不符条件的数据。
            assert verdict.reason in REASONS
        # 把 verdict 作为当前函数的结果返回。
        return verdict


# 定义 ExecutorFeedback 类，封装相关状态和操作。
class ExecutorFeedback:
    """Only invoked by the explicitly named oracle-feedback pipeline."""

    # 定义 __init__ 函数：封装当前模块的一个处理步骤。
    def __init__(self, oracle):
        # 执行或补充当前语句：self.oracle = oracle。
        self.oracle = oracle
        # 执行或补充当前语句：self.seconds = 0.0。
        self.seconds = 0.0
        # 执行或补充当前语句：self.calls = 0。
        self.calls = 0

    # 定义 __call__ 函数：封装当前模块的一个处理步骤。
    def __call__(self, grid, prefix, before, action):
        # 将 start 设为 time.perf_counter()。
        start = time.perf_counter()
        # 将 result 设为 self.oracle.check(Grid.from_dict(grid), " ".join([*prefix, action]))。
        result = self.oracle.check(Grid.from_dict(grid), " ".join([*prefix, action]))
        # 将 step 设为 result.trace[len(prefix)]。
        step = result.trace[len(prefix)]
        # 断言 workflow_io.point(step["from"]) == before and step["action"] == action；不成立时立即停止，防止使用不符条件的数据。
        assert workflow_io.point(step["from"]) == before and step["action"] == action
        # 将 cell 设为 "no_coordinate" if result.reason == "invalid_action_token" else workflow_io.point(step["to"])。
        cell = "no_coordinate" if result.reason == "invalid_action_token" else workflow_io.point(step["to"])
        # 执行或补充当前语句：self.seconds += time.perf_counter() - start。
        self.seconds += time.perf_counter() - start
        # 执行或补充当前语句：self.calls += 1。
        self.calls += 1
        # 开始汇总 __call__ 的输出字段，后续各行填入具体值。
        return dict(
            # 将 before 设为 before, action=action, cell=cell, verdict="valid" if result.valid else result.reason。
            before=before, action=action, cell=cell, verdict="valid" if result.valid else result.reason
        )
