# Experiments

Run these commands from the repository root after installing the CUDA dependencies and fetching the Git LFS weights.

| Command | What it runs | Output directory |
|---|---|---|
| `python -m 05_experiments.run baseline` | The baseline method with the frozen Flan checkpoint | `outputs/baseline_only/` |
| `python -m 05_experiments.run ablations` | The six methods in the report, checked against the published table | `outputs/` |
| `python -m 05_experiments.run select-model` | The Flan-T5-base and BART-base development comparison | `outputs/model_selection/` |
| `python -m 05_experiments.run executor-control` | Direct generation, model-feedback repair and executor-feedback repair on the same drafts | `outputs/executor_control/` |

[run.py](run.py) exposes these experiments as functions and provides their shared command-line entry. The baseline and ablations reuse both [report evaluators](../04_evaluation/path_evaluation.py). The model comparison and paired control reuse [checkpoint_evaluation.py](../04_evaluation/checkpoint_evaluation.py) for prediction, scoring and receipts. [executor_adapter.py](../04_evaluation/executor_adapter.py) adapts the upstream executor for the paired comparison. The paired results are checked against [the recorded counts](executor_control_reference.json).

## Matched ID comparison and timing

After development selection, run these commands from the repository root with the bundled checkpoints.

The measurements in report Table 3 and the repair-timing study were recorded with Python 3.12.10, PyTorch 2.11.0+cu128, Transformers 5.20.0 and Tokenizers 0.23.3. The root requirements file specifies the CUDA environment for the six-method ablation. Use the recorded supplementary environment when reproducing these measurements; timing depends on hardware and software versions.

1. `python -m 05_experiments.compare_matched_id` evaluates both frozen backbones on the same 200 single-error cases for report Table 3. Each model writes predictions, metrics and a receipt to `outputs/matched_id/<family>/`.
2. `python -m 05_experiments.time_draft_repair` uses the Flan drafts from step 1 to time the repair stage of end-to-end planning. The two trials process policies in opposite orders. The per-trial counts and batch times are in `outputs/id_repair_timing/summary.json`. These scripts use fresh output directories for their results.

## Selected methods in the report

The report compares five methods for supplied-candidate repair: baseline, verifier prompt, soft revisit penalty, final goal check, and the combination of those three improvements. End-to-end evaluation adds loop removal as a standalone method and applies it to the final successful paths of the combined method. The six published rows are in [results.csv](../04_evaluation/results.csv).

## Train and compare both models

```shell
python -m 01_baseline.training.recipe
python -m 05_experiments.run study --bases bases
```

Place the pretrained model, tokenizer and `upstream_revision.txt` in each of `bases/flan_t5_base/` and `bases/bart_base/`. [Training protocol](../01_baseline/training/recipe.py) lists the pinned revisions, weights and schedule. [train.py](../01_baseline/training/train.py) runs training and defines the losses; [checkpoints.py](../01_baseline/training/checkpoints.py) validates and exports the resulting checkpoints. The study selects the winner using development metrics, then evaluates it on the held-out splits. The [frozen development comparison](model_selection/README.md) describes the bundled models.

Run `python -m 05_experiments.run recheck` after a completed study to compare a fresh run with its recorded predictions and score files. Both commands use `outputs/part1_baseline/` by default.
