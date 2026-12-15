# Only deliver a route when the chosen goal check passes.
# Without the extra check, trust V's arrival label as the baseline does.
# With it, also require C's current predicted cell to equal the stated goal.
def accept_delivery(verdict, enabled, cell, goal):
    return verdict and (not enabled or cell == goal)
