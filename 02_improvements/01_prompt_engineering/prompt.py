"""Load the alternative V prompt used by the wall-prompt experiments."""

from pathlib import Path

WALL_PROMPT = Path(__file__).with_name("V.txt")


# Load the alternate wall-checking prompt.
# Read the alternate V prompt that clarifies how a coordinate matches a wall.
# Only this prompt changes in the wall-prompt experiment.
def read_wall_prompt():
    return WALL_PROMPT.read_text(encoding="utf-8").rstrip("\r\n")
