# Switches for the reported repair-policy configurations.

# Each row gives the experiment name, the soft revisit switch and the final goal check.
# The evaluator loads the wall prompt for wall_both and removes loops for its final score.
# List each reported configuration with its revisit and endpoint-check switches.
ARMS = [
    ('plain', False, False),
    ('soft', True, False),
    ('gate', False, True),
    ('wall_both', True, True),
]
