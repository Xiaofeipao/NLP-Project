# Prompt engineering

Change the V prompt at inference to explain row and column matching within a single wall entry.

Use the ablations command in [Experiments](../../05_experiments/README.md). It writes the shared drafts to outputs/baseline/draft.jsonl before the prompt-only comparison reads them. For a standalone comparison, run python -m 05_experiments.run baseline followed by python -m 02_improvements.01_prompt_engineering.run. The standalone prompt command reads outputs/baseline_only/baseline/draft.jsonl first and falls back to the shared drafts.

