# Only deliver a route when the chosen goal check passes.
def accept_delivery(verdict, enabled, cell, goal):
    return verdict and (not enabled or cell == goal)
