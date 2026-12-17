# Cost function for discouraging repeated visits during repair.

# Combine a direction rank with twice the visit count of its predicted destination.
def revisit_cost(rank, visits):
    # Add two cost units per earlier visit to the remaining zero-based direction rank.
    return rank + 2 * visits
