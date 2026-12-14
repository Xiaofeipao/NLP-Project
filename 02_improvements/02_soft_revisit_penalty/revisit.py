# Charge a move for its rank and previous visits to its landing cell.
def revisit_cost(rank, visits):
    return rank + 2 * visits
