# Read the alternative wall-classification prompt.

"""Load the alternative V prompt used by the wall-prompt experiments."""

from pathlib import Path

# Locate the alternative V prompt next to this loader module.
WALL_PROMPT = Path(__file__).with_name("V.txt")


# Read the alternative V prompt from the adjacent text file.
def read_wall_prompt():
    return WALL_PROMPT.read_text(encoding="utf-8").rstrip("\r\n")
