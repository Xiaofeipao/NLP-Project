# Code comments

This branch adds plain-English comments to the 19 Python source files. Function notes describe inputs, decisions, and outputs; comments inside each workflow explain the model calls, route state, training losses, checks, and reported metrics. Obvious syntax, imports, blank lines, and closing brackets are left alone so the code stays readable.

The comments do not change the program. Each edited Python file has the same abstract syntax tree as its version in the parent branch. The full source also passes Python compilation.

## Files covered

| Files | What they do |
| --- | --- |
| `01_baseline/training/*.py` | Define the training recipe, losses, and checkpoint checks. |
| `01_baseline/workflow/*.py` | Run G/C/V, generate routes, find errors, and repair routes. |
| `02_improvements/**/*.py` | Apply the wall prompt, revisit cost, goal check, and loop removal. |
| `03_combined_improvements/config.py` | Select the combinations used in the report. |
| `04_evaluation/*.py` | Score checkpoints, routes, and the executor-feedback control. |
| `05_experiments/run.py` | Run the baseline, ablations, model selection, and paired control. |
| `ppnl/core.py`, `vendor/ppnl/executor-point-sg.py` | Execute paths and calculate grid metrics. |

JSON, JSONL, CSV, model weights, PDFs, prompt text, and tokenizer files keep their original bytes. Adding comments inside those files would break their format, change a frozen model input, or invalidate a hash. See [`05_experiments/README.md`](05_experiments/README.md) for run commands.
