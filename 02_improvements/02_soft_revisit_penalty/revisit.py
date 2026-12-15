# Charge a move for its rank and previous visits to its landing cell.
# Add two points for every earlier visit to the predicted landing cell.
# A move can still be chosen after a revisit; it simply becomes less attractive.
def revisit_cost(rank, visits):
    return rank + 2 * visits
