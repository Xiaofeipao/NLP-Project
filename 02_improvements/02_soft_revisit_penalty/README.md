# Soft revisit penalty

During repair, remove moves already rejected at the current cell and keep the remaining moves in G's order. Number them from zero. For each move, add twice the visit count of C's predicted landing cell to that move's new rank. Choose the lowest score. If scores tie, choose the earlier move in G's order. [Repair implementation](../../01_baseline/workflow/policy.py)

