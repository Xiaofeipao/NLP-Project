# Optional final-coordinate condition for accepting model-predicted arrival.

# Require V arrival and, when enabled, equality between the predicted cell and goal.
def accept_delivery(verdict, enabled, cell, goal):
    # Accept delivery only when V signals arrival and the enabled coordinate check passes.
    return verdict and (not enabled or cell == goal)
