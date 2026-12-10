# Language-model planning on 6×6 grids

This project tests whether verification and repair improve a fine-tuned planner. G ranks the next action, C predicts its landing cell and V classifies the landing cell. During repair the planner keeps the accepted prefix and proposes a new suffix.

## Model selection and methods

Flan-T5-base and BART-base shared a training budget and were compared on development data. The selection score averaged direct planning success, structured verification macro-F1 and repair success on invalid candidates. Flan-T5-base scored 81.23% and BART-base scored 72.76%. All six configurations below use the selected Flan-T5-base weights.

- [Baseline and model selection](01_baseline/model_selection/README.md) documents the comparison. The checkpoint, original prompts and shared inference engine live under 01_baseline.
- [Individual improvements](02_improvements/) change the wall prompt at inference, penalize revisits during action ranking, check the predicted goal at delivery, or remove loops from completed paths.
- [Combined improvements](03_combined_improvements/) apply the first three changes during repair and add loop removal to successful end-to-end paths.

**Soft revisit penalty.** At the current cell, remove directions already rejected there, preserving G's order. Rank the remaining directions from zero and score each by `remaining rank + 2 * visits to C's predicted landing cell`. Choose the lowest score, breaking ties by the remaining order. For example, if G proposes up, left, right and left was rejected, up and right receive ranks 0 and 1. [Implementation](01_baseline/engine/policy.py)

## Evaluation and results

[Repair](04_evaluation/repair/) starts with a supplied invalid candidate. Each error split contains 200 candidates. [End-to-end evaluation](04_evaluation/end_to_end/) starts with the map alone. Its success and optimality rates both use all 400 environments as the denominator. Optimality requires a legal path that reaches the goal in the shortest possible number of moves. Loop removal applies only to final successful end-to-end paths.

| Method | Single-error repair | Double-error repair | End-to-end success | End-to-end optimality |
|---|---:|---:|---:|---:|
| Baseline | 82.5% | 70.5% | 77.75% | 76.75% |
| Prompt engineering | 82% | 69% | 77.75% | 76.75% |
| Soft revisit penalty | 89.5% | 85% | 92.5% | 79.25% |
| Final goal check | 92% | 83% | 80.25% | 79.25% |
| Loop removal | N/A | N/A | 77.75% | 76.75% |
| Combined improvements | 99.5% | 97.5% | 96.5% | 90.25% |

## What the executor measures

The [original executor](vendor/ppnl/executor-point-sg.py) checks actions against the grid. Model selection uses it to grade submitted paths. The six-method evaluation uses the [shared grid implementation](ppnl/core.py) for execution and shortest-path scoring.

The historical Hope experiment also tested executor feedback during repair of model-generated drafts. The model proposed the replacement actions. Across 400 end-to-end evaluations, this pipeline reached the goal on 324 (81.00%) and found a shortest path on 321 (80.25%). These rates measure the complete feedback pipeline. [Original per-split results](https://github.com/Xiaofeipao/NLP-Project/blob/80d9ad9d3ff4923827f7af2e078b261beb01069d/artifacts/part1_baseline/project_metrics.json).

## Reproduction

Clone the lowercase `final` branch and fetch its checkpoint files with Git LFS.

```shell
git clone --branch final --single-branch https://github.com/Xiaofeipao/NLP-Project.git
cd NLP-Project
git lfs pull
```

Install the CUDA environment listed in requirements.txt, then run `python reproduce.py` from the repository root. The runner uses the bundled original Hope Flan-T5-base checkpoint, verifies both frozen splits, regenerates all predictions, and compares outputs/results.csv with the published six rows. GPU batching and cache order follow the recorded runs.

01_baseline contains the checkpoint, original prompts, shared G/C/V engine and model selection evidence. 02_improvements contains the inference wall prompt, revisit ranking, delivery check and final loop removal. 03_combined_improvements describes composition. 04_evaluation/repair scores each supplied-error split independently. 04_evaluation/end_to_end generates its own draft from each map.

### Development checkpoint selection

From the repository root, use the module entry point:

```shell
python -m 01_baseline.model_selection.select
```

Launching the file by path puts its directory on the import path. Its filename, `select.py`, can then shadow Python's standard-library `select` module during the PyTorch import. Module invocation avoids that name collision.

The script verifies both checkpoint hashes and checks that the selected family matches `primary_model` in [selection.json](01_baseline/model_selection/selection.json). For numerical reproduction, compare the printed `direct`, `structured_macro_f1`, `repair` and `score` values for **each** family with its entry in the frozen record. The winner assertion can pass even when individual scores differ. Development assessment can reuse an existing evaluation receipt; use a fresh checkout for an independent rerun.

### Validation status

The review of commit `0c370e3` reported syntax checks on 17 Python files, Git LFS and SHA-256 verification of both checkpoints, and CPU smoke tests for planning and repair with the pinned Transformers version. It also checked the labels and shortest-path lengths for all 400 evaluation inputs. A subsequent CUDA run of `python reproduce.py` at commit `ba53fd9` regenerated predictions from the frozen Flan-T5-base checkpoint and matched all six published rows in `04_evaluation/results.csv`. This run covers the six final configurations; development checkpoint selection has its own entry point above.

### Retraining both baseline models

Pass the parent directory of the two pretrained checkpoints to `--bases`. For example, if that directory is named `bases`, place the Flan-T5-base files in `bases/flan_t5_base/` and the BART-base files in `bases/bart_base/`. Each model directory must also contain an `upstream_revision.txt` file with its pinned revision. The [training protocol](01_baseline/engine/protocol.py) lists both model IDs, revisions and weight hashes.

```shell
python -m 01_baseline.engine.protocol
python -m 01_baseline.engine.study --bases bases
```

