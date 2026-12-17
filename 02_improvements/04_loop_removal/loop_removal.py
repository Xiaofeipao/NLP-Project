# Cycle removal from an already generated action route.

from importlib import import_module

grid_rules = import_module("04_evaluation.grid_rules")


# Replay a route and remove segments between repeated cells while preserving its endpoint.
def erase(g: grid_rules.Grid, p: str) -> str:
    """Remove closed loops from an executed route while preserving its endpoint."""
    # Start the cycle-removal trace at the route's true initial coordinate.
    cells = [g.start]
    # Collect actions remaining after each repeated-cell segment is removed.
    kept_moves = []
    for move in p.split():
        # Read the endpoint of the currently retained action prefix.
        row, column = cells[-1]
        # Read the deterministic movement offset for the next action.
        delta_row, delta_column = grid_rules.ACTIONS[move]
        # Calculate where the next retained action would land.
        destination = (row + delta_row, column + delta_column)
        if destination in cells:
            # Locate the earlier occurrence of the repeated cell, which starts the removable cycle.
            previous_visit = cells.index(destination)
            # Move i connects cells i and i + 1. Keep the earlier visit as the endpoint.
            # Remove all retained coordinates after that earlier visit.
            del cells[previous_visit + 1:]
            # Remove the corresponding action suffix so coordinates and actions remain aligned.
            del kept_moves[previous_visit:]
        else:
            # Retain the destination when it does not close a cycle.
            cells.append(destination)
            # Retain the action leading to this new destination.
            kept_moves.append(move)
    # Serialize the shortened action list using the original route format.
    return " ".join(kept_moves)
