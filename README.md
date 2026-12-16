# Language-model planning on 6×6 grids

Plain-English source comments are described in [ANNOTATIONS.md](ANNOTATIONS.md). Frozen data, model weights, and prompts keep their original bytes.

For a Chinese explanation of the full workflow and every file, read [CODE_WALKTHROUGH_ZH.md](CODE_WALKTHROUGH_ZH.md).

This project tests whether verification and repair improve a fine-tuned planner. G ranks the next action, C predicts its landing cell and V classifies the landing cell. During repair the planner keeps the accepted prefix and proposes a new suffix.

## Model selection and methods

Flan-T5-base and BART-base shared a training budget and were compared on development data. The selection score averaged direct planning success, structured verification macro-F1 and repair success on invalid candidates. Flan-T5-base scored 81.23% and BART-base scored 72.76%. After selection, both backbones were evaluated on the same 200 in-distribution test maps (Table 3 of the [report](Report/main.pdf)). See the [matched comparison and timing commands](05_experiments/README.md#matched-id-comparison-and-timing). All six configurations below use the selected Flan-T5-base weights.

- [01 Baseline](01_baseline/README.md) contains the shared generation, verification and repair workflow, and the code that trains its G/C/V model.
- [02 Individual improvements](02_improvements/) changes the wall prompt, penalizes revisits, checks the predicted goal at delivery, or removes loops.
- [03 Combined improvements](03_combined_improvements/) groups the switches used for the report's combined method.
- [04 Evaluation](04_evaluation/path_evaluation.py) scores submitted and generated paths. [Checkpoint evaluation](04_evaluation/checkpoint_evaluation.py) handles model comparison and paired feedback evaluation.
- [05 Experiments](05_experiments/README.md) runs the baseline, ablations, model selection, and executor-feedback comparison.

**Soft revisit penalty.** At the current cell, remove directions already rejected there, preserving G's order. Rank the remaining directions from zero and score each by `remaining rank + 2 * visits to C's predicted landing cell`. Choose the lowest score, breaking ties by the remaining order. For example, if G proposes up, left, right and left was rejected, up and right receive ranks 0 and 1. [Implementation](01_baseline/workflow/policy.py)

## Evaluation and results

[Candidate repair](04_evaluation/path_evaluation.py) starts with a supplied invalid candidate. Each error split contains 200 candidates. End-to-end evaluation starts with the map alone. Its success and optimality rates both use all 400 environments as the denominator. Optimality requires a legal path that reaches the goal in the shortest possible number of moves. Loop removal applies only to final successful end-to-end paths.

The report's metrics are recorded in [the reference table](04_evaluation/results.csv) for checking evaluation output.

## Run the evaluation

Clone the `codex/line-comments-code-revision` branch and fetch its checkpoint files with Git LFS.

```shell
git clone --branch codex/line-comments-code-revision --single-branch https://github.com/Xiaofeipao/NLP-Project.git
cd NLP-Project
git lfs pull
```

Install the CUDA environment listed in requirements.txt, then run `python -m 05_experiments.run ablations` from the repository root. The runner uses the bundled baseline Flan-T5-base checkpoint, verifies both frozen splits, regenerates all predictions, and checks its generated table against the reference CSV. GPU batching and cache order follow the recorded runs.

Run the baseline by itself with:

```shell
python -m 05_experiments.run baseline
```

This command scores only the baseline row and saves its artifacts in `outputs/baseline_only/`. The six-method run saves generated artifacts in `outputs/`.

The [experiment commands](05_experiments/README.md) also cover model selection, training and the paired executor-feedback comparison.

### Validation status

The recorded CUDA ablation run at commit `ba53fd9` matched all six published rows.
