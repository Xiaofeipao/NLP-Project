"""Deterministic grid semantics and a safe adapter to the upstream executor."""
# 从 __future__ 导入 annotations，供当前模块使用。
from __future__ import annotations

# 从 collections 导入 deque，供当前模块使用。
from collections import deque
# 从 dataclasses 导入 asdict, dataclass，供当前模块使用。
from dataclasses import asdict, dataclass
# 导入 hashlib，供后续代码调用。
import hashlib
# 导入 json，供后续代码调用。
import json
# 导入 re，供后续代码调用。
import re

# 将 ACTIONS 设为 {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}。
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
# 将 REASONS 设为 ("obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")。
REASONS = ("obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
# 将 UPSTREAM_REVISION 设为 "5fd0376fc50ae9860bc986085165ebac5675fd44"。
UPSTREAM_REVISION = "5fd0376fc50ae9860bc986085165ebac5675fd44"


# 为下面的定义应用 dataclass(frozen=True) 装饰器。
@dataclass(frozen=True)
# 定义 Grid 类，封装相关状态和操作。
class Grid:
    # 执行或补充当前语句：rows: int。
    rows: int
    # 执行或补充当前语句：cols: int。
    cols: int
    # 执行或补充当前语句：obstacles: tuple[tuple[int, int], ...]。
    obstacles: tuple[tuple[int, int], ...]
    # 执行或补充当前语句：start: tuple[int, int]。
    start: tuple[int, int]
    # 执行或补充当前语句：goal: tuple[int, int]。
    goal: tuple[int, int]

    # 定义 __post_init__ 函数：封装当前模块的一个处理步骤。
    def __post_init__(self):
        # 检查条件 self.rows <= 0 or self.cols <= 0，成立时进入下面的分支。
        if self.rows <= 0 or self.cols <= 0:
            # 抛出 ValueError("Grid dimensions must be positive")，向调用方报告错误。
            raise ValueError("Grid dimensions must be positive")
        # 将 points 设为 (*self.obstacles, self.start, self.goal)。
        points = (*self.obstacles, self.start, self.goal)
        # 检查条件 any(not self.inside(p) for p in points)，成立时进入下面的分支。
        if any(not self.inside(p) for p in points):
            # 抛出 ValueError("Coordinates outside grid")，向调用方报告错误。
            raise ValueError("Coordinates outside grid")
        # 检查条件 self.start == self.goal or self.start in self.obstacles or self.goal in self.obstacles，成立时进入下面的分支。
        if self.start == self.goal or self.start in self.obstacles or self.goal in self.obstacles:
            # 抛出 ValueError("Start and goal must be distinct free cells")，向调用方报告错误。
            raise ValueError("Start and goal must be distinct free cells")

    # 定义 inside 函数：封装当前模块的一个处理步骤。
    def inside(self, p):
        # 把 0 <= p[0] < self.rows and 0 <= p[1] < self.cols 作为当前函数的结果返回。
        return 0 <= p[0] < self.rows and 0 <= p[1] < self.cols

    # 为下面的定义应用 property 装饰器。
    @property
    # 定义 layout_id 函数：封装当前模块的一个处理步骤。
    def layout_id(self):
        # Deliberately excludes start/goal: all paths on one obstacle layout stay together.
        # 将 value 设为 [self.rows, self.cols, sorted(set(self.obstacles))]。
        value = [self.rows, self.cols, sorted(set(self.obstacles))]
        # 把 hashlib.sha256(json.dumps(value).encode()).hexdigest()[:20] 作为当前函数的结果返回。
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:20]

    # 定义 world 函数：封装当前模块的一个处理步骤。
    def world(self):
        # 将 result 设为 [[0] * self.cols for _ in range(self.rows)]。
        result = [[0] * self.cols for _ in range(self.rows)]
        # 按 r, c in self.obstacles 遍历，逐项执行下面的代码。
        for r, c in self.obstacles:
            # 执行或补充当前语句：result[r][c] = 1。
            result[r][c] = 1
        # 执行或补充当前语句：result[self.start[0]][self.start[1]] = 2。
        result[self.start[0]][self.start[1]] = 2
        # 执行或补充当前语句：result[self.goal[0]][self.goal[1]] = 3。
        result[self.goal[0]][self.goal[1]] = 3
        # 把 result 作为当前函数的结果返回。
        return result

    # 为下面的定义应用 classmethod 装饰器。
    @classmethod
    # 定义 from_world 函数：封装当前模块的一个处理步骤。
    def from_world(cls, world):
        # 检查条件 not world or not world[0] or any(len(row) != len(world[0]) for row in world)，成立时进入下面的分支。
        if not world or not world[0] or any(len(row) != len(world[0]) for row in world):
            # 抛出 ValueError("Expected a rectangular world")，向调用方报告错误。
            raise ValueError("Expected a rectangular world")
        # 检查条件 any(v not in (0, 1, 2, 3) for row in world for v in row)，成立时进入下面的分支。
        if any(v not in (0, 1, 2, 3) for row in world for v in row):
            # 抛出 ValueError("Unknown world cell")，向调用方报告错误。
            raise ValueError("Unknown world cell")
        # 将 find 设为 lambda value: [(r, c) for r, row in enumerate(world) for c, v in enumerate(row) if v == value]。
        find = lambda value: [(r, c) for r, row in enumerate(world) for c, v in enumerate(row) if v == value]
        # 执行或补充当前语句：starts, goals = find(2), find(3)。
        starts, goals = find(2), find(3)
        # 检查条件 len(starts) != 1 or len(goals) != 1，成立时进入下面的分支。
        if len(starts) != 1 or len(goals) != 1:
            # 抛出 ValueError("Only one start and one goal are supported")，向调用方报告错误。
            raise ValueError("Only one start and one goal are supported")
        # 把 cls(len(world), len(world[0]), tuple(find(1)), starts[0], goals[0]) 作为当前函数的结果返回。
        return cls(len(world), len(world[0]), tuple(find(1)), starts[0], goals[0])

    # 为下面的定义应用 classmethod 装饰器。
    @classmethod
    # 定义 from_dict 函数：封装当前模块的一个处理步骤。
    def from_dict(cls, value):
        # 把 cls(value["rows"], value["cols"], tuple(map(tuple, value["obstacles"])), 作为当前函数的结果返回。
        return cls(value["rows"], value["cols"], tuple(map(tuple, value["obstacles"])),
                   # 执行或补充当前语句：tuple(value["start"]), tuple(value["goal"]))。
                   tuple(value["start"]), tuple(value["goal"]))

    # 定义 description 函数：封装当前模块的一个处理步骤。
    def description(self):
        # 把 (f"You are in a {self.rows} by {self.cols} world. Coordinates are zero-based " 作为当前函数的结果返回。
        return (f"You are in a {self.rows} by {self.cols} world. Coordinates are zero-based "
                # 执行或补充当前语句：f"(row, column); up decreases row. Avoid obstacles at {list(self.obstacles)}. "。
                f"(row, column); up decreases row. Avoid obstacles at {list(self.obstacles)}. "
                # 执行或补充当前语句：f"Go from {self.start} to {self.goal}. Execute the entire plan.")。
                f"Go from {self.start} to {self.goal}. Execute the entire plan.")


# 为下面的定义应用 dataclass 装饰器。
@dataclass
# 定义 Verdict 类，封装相关状态和操作。
class Verdict:
    # 执行或补充当前语句：valid: bool。
    valid: bool
    # 执行或补充当前语句：feasible: bool。
    feasible: bool
    # 执行或补充当前语句：step: int | None。
    step: int | None
    # 执行或补充当前语句：reason: str | None。
    reason: str | None
    # 执行或补充当前语句：trace: list。
    trace: list

    # 定义 label 函数：封装当前模块的一个处理步骤。
    def label(self):
        # 把 "valid" if self.valid else f"invalid | step={self.step} | reason={self.reason}" 作为当前函数的结果返回。
        return "valid" if self.valid else f"invalid | step={self.step} | reason={self.reason}"


# 定义 execute 函数：按真实网格规则执行路径并给出合法性。
def execute(grid: Grid, plan: str) -> Verdict:
    """One-based failure indices; unfinished plan fails at len(actions)+1 (EOS)."""
    # 执行或补充当前语句：pos, trace = grid.start, []。
    pos, trace = grid.start, []
    # 将 tokens 设为 plan.split()。
    tokens = plan.split()
    # 按 step, token in enumerate(tokens, 1) 遍历，逐项执行下面的代码。
    for step, token in enumerate(tokens, 1):
        # 将 record 设为 {"step": step, "from": pos, "action": token}。
        record = {"step": step, "from": pos, "action": token}
        # 将 reason 设为 None。
        reason = None
        # 检查条件 token not in ACTIONS，成立时进入下面的分支。
        if token not in ACTIONS:
            # 执行或补充当前语句：target, reason = pos, "invalid_action_token"。
            target, reason = pos, "invalid_action_token"
        # 执行前面条件均不成立时的分支。
        else:
            # 执行或补充当前语句：dr, dc = ACTIONS[token]。
            dr, dc = ACTIONS[token]
            # 将 target 设为 pos[0] + dr, pos[1] + dc。
            target = pos[0] + dr, pos[1] + dc
            # 检查条件 not grid.inside(target)，成立时进入下面的分支。
            if not grid.inside(target):
                # 将 reason 设为 "out_of_bounds"。
                reason = "out_of_bounds"
            # 前一条件不成立时，再检查 target in grid.obstacles。
            elif target in grid.obstacles:
                # 将 reason 设为 "obstacle_collision"。
                reason = "obstacle_collision"
        # 执行或补充当前语句：record.update(to=target, reason=reason)。
        record.update(to=target, reason=reason)
        # 执行或补充当前语句：trace.append(record)。
        trace.append(record)
        # 检查条件 reason，成立时进入下面的分支。
        if reason:
            # 把 Verdict(False, False, step, reason, trace) 作为当前函数的结果返回。
            return Verdict(False, False, step, reason, trace)
        # 将 pos 设为 target。
        pos = target
    # 检查条件 pos != grid.goal，成立时进入下面的分支。
    if pos != grid.goal:
        # 给当前数据结构或函数调用补充 trace.append({"step": len(tokens) + 1, "from": pos, "action": "<eos>" 这一项。
        trace.append({"step": len(tokens) + 1, "from": pos, "action": "<eos>",
                      # 执行或补充当前语句："to": pos, "reason": "goal_not_reached"})。
                      "to": pos, "reason": "goal_not_reached"})
        # 把 Verdict(False, True, len(tokens) + 1, "goal_not_reached", trace) 作为当前函数的结果返回。
        return Verdict(False, True, len(tokens) + 1, "goal_not_reached", trace)
    # 把 Verdict(True, True, None, None, trace) 作为当前函数的结果返回。
    return Verdict(True, True, None, None, trace)


# 定义 shortest_path 函数：用广度优先搜索求最短可行路径。
def shortest_path(grid: Grid) -> list[str] | None:
    # 执行或补充当前语句：queue, seen = deque([(grid.start, [])]), {grid.start}。
    queue, seen = deque([(grid.start, [])]), {grid.start}
    # 在 queue 成立期间重复执行。
    while queue:
        # 执行或补充当前语句：pos, path = queue.popleft()。
        pos, path = queue.popleft()
        # 检查条件 pos == grid.goal，成立时进入下面的分支。
        if pos == grid.goal:
            # 把 path 作为当前函数的结果返回。
            return path
        # 按 token, (dr, dc) in ACTIONS.items() 遍历，逐项执行下面的代码。
        for token, (dr, dc) in ACTIONS.items():
            # 将 nxt 设为 pos[0] + dr, pos[1] + dc。
            nxt = pos[0] + dr, pos[1] + dc
            # 检查条件 grid.inside(nxt) and nxt not in grid.obstacles and nxt not in seen，成立时进入下面的分支。
            if grid.inside(nxt) and nxt not in grid.obstacles and nxt not in seen:
                # 执行或补充当前语句：seen.add(nxt)。
                seen.add(nxt)
                # 执行或补充当前语句：queue.append((nxt, path + [token]))。
                queue.append((nxt, path + [token]))
    # 把 None 作为当前函数的结果返回。
    return None


# 定义 parse_verdict 函数：封装当前模块的一个处理步骤。
def parse_verdict(text):
    # 检查条件 text.strip() == "valid"，成立时进入下面的分支。
    if text.strip() == "valid":
        # 把 True, None, None 作为当前函数的结果返回。
        return True, None, None
    # 将 match 设为 re.fullmatch(r"invalid\s*\|\s*step=([1-9]\d*)\s*\|\s*reason=(\w+)", text.strip())。
    match = re.fullmatch(r"invalid\s*\|\s*step=([1-9]\d*)\s*\|\s*reason=(\w+)", text.strip())
    # 检查条件 match and match[2] in REASONS，成立时进入下面的分支。
    if match and match[2] in REASONS:
        # 把 False, int(match[1]), match[2] 作为当前函数的结果返回。
        return False, int(match[1]), match[2]
    # 把 None  # malformed predictions remain incorrect, never silently become invalid. 作为当前函数的结果返回。
    return None  # malformed predictions remain incorrect, never silently become invalid.


# 定义 jsonable 函数：封装当前模块的一个处理步骤。
def jsonable(value):
    # 把 asdict(value) 作为当前函数的结果返回。
    return asdict(value)
