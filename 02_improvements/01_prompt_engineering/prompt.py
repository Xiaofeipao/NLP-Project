"""Load the alternative V prompt used by the wall-prompt experiments."""

from pathlib import Path

WALL_PROMPT = Path(__file__).with_name("V.txt")


# Load the alternate wall-checking prompt.
def read_wall_prompt():
    return WALL_PROMPT.read_text(encoding="utf-8").rstrip("\r\n")
