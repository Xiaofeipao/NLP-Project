"""Load the alternative V prompt used by the wall-prompt experiments."""

# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path

# 将 WALL_PROMPT 设为 Path(__file__).with_name("V.txt")。
WALL_PROMPT = Path(__file__).with_name("V.txt")


# 定义 read_wall_prompt 函数：封装当前模块的一个处理步骤。
def read_wall_prompt():
    # 把 WALL_PROMPT.read_text(encoding="utf-8").rstrip("\r\n") 作为当前函数的结果返回。
    return WALL_PROMPT.read_text(encoding="utf-8").rstrip("\r\n")
