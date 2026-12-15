# Each entry is (name, use revisit penalty, require final goal check).
# The wall prompt is selected separately when the arm name is wall_both.
ARMS = [
    # Original Hope repair policy, with both optional rules off.
    ('plain', False, False),
    # Prefer cells visited fewer times while keeping the original delivery rule.
    ('soft', True, False),
    # Keep G's ranking but verify the predicted endpoint before delivery.
    ('gate', False, True),
    # Combine wall prompting with revisit ranking and the endpoint check.
    ('wall_both', True, True),
]
