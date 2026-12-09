# Selected methods

Run `git lfs pull` after cloning, install the CUDA environment listed in requirements.txt, then run `python reproduce.py` from this directory. The runner uses the bundled original Hope Flan-T5-base checkpoint, verifies both frozen splits, regenerates all predictions, and compares outputs/results.csv with the published six rows. GPU batching and cache order follow the recorded runs.

01_baseline contains the checkpoint, original prompts, shared G/C/V engine and model selection evidence. 02_improvements contains the inference wall prompt, revisit ranking, delivery check and final loop removal. 03_combined_improvements describes composition. 04_evaluation/repair scores each supplied-error split independently. 04_evaluation/end_to_end generates its own draft from each map.

Development selection: run `python 01_baseline/model_selection/select.py` to score both bundled checkpoints. The original training recipe and frozen training corpus are provided for reference. Full inference uses CUDA BF16.

To repeat training, supply the two pretrained base directories (base IDs, pinned revisions and SHA-256 in 01_baseline/engine/protocol.py). Run `python -m 01_baseline.engine.protocol` followed by `python -m 01_baseline.engine.study --bases PATH`. Each base directory must include upstream_revision.txt. Scoring or reproducing the final table uses the bundled fine-tuned weights directly.
