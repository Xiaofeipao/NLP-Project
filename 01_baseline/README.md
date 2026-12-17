# Baseline

- [Workflow](workflow/policy.py) provides generation, verification, and repair. [Model](workflow/model.py) runs G/C/V, and [workflow I/O](workflow/io.py) prepares prompts and handles files.
- [Training](training/train.py) updates G/C/V weights. [Recipe](training/recipe.py) defines the data schedule and model revisions, and [checkpoints](training/checkpoints.py) validates and exports weights.

## Generation, verification and repair

| Workflow | Function in [policy.py](workflow/policy.py) | Input and output |
|---|---|---|
| Direct generation | `generate()` | Starts from the map. G ranks moves and C updates the predicted position to build a draft. |
| Verification | `verify()` | Reads a candidate action by action. C predicts its landing cell and V judges it. Returns a diagnosis, the accepted prefix, and the state after that prefix. |
| Repair | `repair()` | Calls `verify()`. Keeps the accepted prefix, uses G to propose the next move, then uses C and V to decide whether to continue or deliver. |

On a supplied route the evaluator starts with `repair()`. On a map alone it calls `generate()` first, then repairs the draft. The shared `run_model_requests()` scheduler batches the model requests. [model.py](workflow/model.py) supplies the three model predictions; [the grid executor and BFS](../04_evaluation/grid_rules.py) separately score the delivered paths.

In the premature-delivery case, `random-40c3350d62d9a948bd5c660c`, the baseline rejects the first token and starts the repair from (2,3). It returns `up right`, which stops at (1,4). The goal is (1,5). The goal check keeps repair active for one more move. The candidate, map and first-error label are in the [single-error test data](../04_evaluation/data/single_error_200.jsonl).

See the [experiment commands](../05_experiments/README.md) for evaluating the frozen baseline, the six-method table and the paired executor comparison.
