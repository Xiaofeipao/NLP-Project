# Code comments

This project uses English comments to document the project code. Function notes describe inputs, decisions, and outputs; comments inside each workflow explain the model calls, route state, training losses, checks, and reported metrics. Obvious syntax, imports, blank lines, and closing brackets are left alone so the code stays readable.

## Files covered

| Files | What they do |
| --- | --- |
| `01_baseline/training/*.py` | Define the training recipe, losses, and checkpoint checks. |
| `01_baseline/workflow/*.py` | Run G/C/V, generate routes, find errors, and repair routes. |
| `02_improvements/**/*.py` | Apply the wall prompt, revisit cost, goal check, and loop removal. |
| `03_combined_improvements/config.py` | Select the combinations used in the report. |
| `04_evaluation/*.py` | Score checkpoints, routes, and the executor-feedback control. |
| `05_experiments/compare_matched_id.py` and `time_draft_repair.py` | Evaluate both frozen backbones on the same ID cases and time repair of model-generated drafts. |
| `05_experiments/run.py` | Run the baseline, ablations, model selection, and paired control. |
| `04_evaluation/grid_rules.py`, `04_evaluation/vendor/ppnl/executor-point-sg.py` | Execute paths and calculate grid metrics. |

The upstream executor, frozen inputs, prompts and checkpoints are byte-checked. See the [experiment commands](05_experiments/README.md).
