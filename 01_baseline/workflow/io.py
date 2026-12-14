"""Shared prompt, path and artifact helpers for baseline inference."""

# 导入 hashlib，供后续代码调用。
import hashlib
# 导入 json，供后续代码调用。
import json
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path

# 将 ROOT 设为 Path(__file__).resolve().parents[2]。
ROOT = Path(__file__).resolve().parents[2]
# 将 PROMPTS 设为 ROOT / "01_baseline/prompts"。
PROMPTS = ROOT / "01_baseline/prompts"
# 将 LABELS 设为 ("valid", "obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")。
LABELS = ("valid", "obstacle_collision", "out_of_bounds", "invalid_action_token", "goal_not_reached")
# 将 MOVES 设为 ("up", "down", "left", "right")。
MOVES = ("up", "down", "left", "right")
# 将 ERROR_SETS 设为 ("single_error", "double_error")。
ERROR_SETS = ("single_error", "double_error")
# 将 SOURCES 设为 {。
SOURCES = {
    # 给当前数据结构或函数调用补充 **{s: ROOT / "04_evaluation/data" / (s + "_200.jsonl") for s in ERROR_SETS} 这一项。
    **{s: ROOT / "04_evaluation/data" / (s + "_200.jsonl") for s in ERROR_SETS},
}


# 定义 read 函数：封装当前模块的一个处理步骤。
def read(path):
    # 把 json.loads(path.read_bytes()) 作为当前函数的结果返回。
    return json.loads(path.read_bytes())


# 定义 rows_at 函数：封装当前模块的一个处理步骤。
def rows_at(path):
    # 在受管理的上下文中使用 path.open(encoding="utf-8") as stream，退出时自动清理。
    with path.open(encoding="utf-8") as stream:
        # 把 [json.loads(line) for line in stream if line.strip()] 作为当前函数的结果返回。
        return [json.loads(line) for line in stream if line.strip()]


# 定义 digest 函数：封装当前模块的一个处理步骤。
def digest(path):
    # 在受管理的上下文中使用 path.open("rb") as f，退出时自动清理。
    with path.open("rb") as f:
        # 把 hashlib.file_digest(f, "sha256").hexdigest() 作为当前函数的结果返回。
        return hashlib.file_digest(f, "sha256").hexdigest()


# 定义 write_json_artifact 函数：封装当前模块的一个处理步骤。
def write_json_artifact(path, value, lines=False):
    # 执行或补充当前语句：path.parent.mkdir(exist_ok=True, parents=True)。
    path.parent.mkdir(exist_ok=True, parents=True)
    # 将 tmp 设为 path.with_name(path.name + ".pending")。
    tmp = path.with_name(path.name + ".pending")
    # 在受管理的上下文中使用 tmp.open("w", encoding="utf-8", newline="\n") as f，退出时自动清理。
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        # 检查条件 lines，成立时进入下面的分支。
        if lines:
            # 按 row in value 遍历，逐项执行下面的代码。
            for row in value:
                # 执行或补充当前语句：f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")。
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        # 执行前面条件均不成立时的分支。
        else:
            # 执行或补充当前语句：json.dump(value, f, ensure_ascii=False, indent=2)。
            json.dump(value, f, ensure_ascii=False, indent=2)
            # 执行或补充当前语句：f.write("\n")。
            f.write("\n")
    # 执行或补充当前语句：tmp.replace(path)。
    tmp.replace(path)


# 定义 templates 函数：封装当前模块的一个处理步骤。
def templates():
    # 把 {t: (PROMPTS / (t + ".txt")).read_text(encoding="utf-8").rstrip("\r\n") for t in "GCV"} 作为当前函数的结果返回。
    return {t: (PROMPTS / (t + ".txt")).read_text(encoding="utf-8").rstrip("\r\n") for t in "GCV"}


# 定义 point 函数：封装当前模块的一个处理步骤。
def point(x):
    # 把 f"({x[0]},{x[1]})" 作为当前函数的结果返回。
    return f"({x[0]},{x[1]})"
