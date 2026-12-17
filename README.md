# Language-model planning on 6×6 grids

This project tests whether verification and repair improve a fine-tuned planner. G ranks the next action, C predicts its landing cell and V classifies the landing cell. During repair the planner keeps the accepted prefix and proposes a new suffix.

## Model selection and methods

Flan-T5-base and BART-base shared a training budget and were compared on development data. The selection score averaged direct planning success, structured verification macro-F1 and repair success on invalid candidates. Flan-T5-base scored 81.23% and BART-base scored 72.76%. The supplementary matched ID comparison evaluates both frozen backbones after development selection; see [experiment commands](05_experiments/README.md#matched-id-comparison-and-timing). All six configurations below use the selected Flan-T5-base weights.

- [01 Baseline](01_baseline/README.md) contains the shared generation, verification and repair workflow, and the code that trains its G/C/V model.
- [02 Individual improvements](02_improvements/) changes the wall prompt, penalizes revisits, checks the predicted goal at delivery, or removes loops.
- [03 Combined improvements](03_combined_improvements/) groups the switches used for the report's combined method.
- [04 Evaluation](04_evaluation/path_evaluation.py) scores submitted and generated paths. [Checkpoint evaluation](04_evaluation/checkpoint_evaluation.py) handles model comparison and paired feedback evaluation.
- [05 Experiments](05_experiments/README.md) runs the baseline, ablations, model selection, and executor-feedback comparison.

**Soft revisit penalty.** At the current cell, remove directions already rejected there, preserving G's order. Rank the remaining directions from zero and score each by `remaining rank + 2 * visits to C's predicted landing cell`. Choose the lowest score, breaking ties by the remaining order. For example, if G proposes up, left, right and left was rejected, up and right receive ranks 0 and 1. [Implementation](01_baseline/workflow/policy.py)

## Evaluation and results

[Candidate repair](04_evaluation/path_evaluation.py) starts with a supplied invalid candidate. Each error split contains 200 candidates. End-to-end evaluation starts with the map alone. Its success and optimality rates both use all 400 environments as the denominator. Optimality requires a legal path that reaches the goal in the shortest possible number of moves. Loop removal applies only to final successful end-to-end paths.

The six-method repair and end-to-end metrics are recorded in [the reference table](04_evaluation/results.csv) for checking evaluation output.

## Data locations

- [Training examples](01_baseline/training/data/train.jsonl) supply the G, C and V targets.
- [Evaluation data](04_evaluation/data/) contains dev_gold.jsonl, single_error_200.jsonl, double_error_200.jsonl and hashes.json.
- [Model selection data](05_experiments/model_selection/data/) contains the frozen blind inputs, training state IDs and protocol. Each blind record contains only the grid, candidate and ID. Scoring uses the labeled data above.
- [Grid rules](04_evaluation/grid_rules.py) implement route execution and BFS. The [adapter](04_evaluation/executor_adapter.py) checks the local rules against the [upstream executor](04_evaluation/vendor/ppnl/executor-point-sg.py).

## Run the evaluation

To obtain the complete repository, run:

```shell
git clone --branch main --single-branch https://github.com/Xiaofeipao/NLP-Project.git
cd NLP-Project
git lfs pull
```

This repository includes all project code, prompts, constructed datasets, model configurations, tokenizers and both complete fine-tuned weight files:

- 01_baseline/checkpoint/model.safetensors
- 05_experiments/model_selection/bart_base/model.safetensors

Their expected hashes are recorded in 05_experiments/model_selection/selection.json. Baseline, ablations and executor-control use Flan. Development model selection and the matched ID comparison use both backbones.

Use Python 3.11 or newer. Install requirements.txt in a suitable CUDA environment, then run commands from the repository root:

```shell
python -m 05_experiments.run ablations
```

The runner verifies the frozen splits, generates model predictions and compares the resulting table against the reference CSV. The GitHub main branch and the submission package use the same reorganized code layout. In the submission package, run these commands from Project/.

Run the baseline by itself with:

```shell
python -m 05_experiments.run baseline
```

This command scores only the baseline row and saves its artifacts in `outputs/baseline_only/`. The six-method run saves generated artifacts in `outputs/`.

The [experiment commands](05_experiments/README.md) also cover model selection, training and the paired executor-feedback comparison.

### Validation status

A CUDA run at commit `ba53fd9` matched all six published rows.

## Reading the code

English comments in the Python source explain the workflow, model calls, training losses, evaluation and optional improvements. The [code comment guide](ANNOTATIONS.md) summarizes module responsibilities.

- [Baseline generation, verification and repair](01_baseline/workflow/policy.py)
- [Model inference](01_baseline/workflow/model.py)
- [Experiment commands](05_experiments/README.md)
- [Current report](Report/main.pdf)
