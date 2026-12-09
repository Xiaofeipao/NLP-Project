# Hope baseline model selection

Both candidates used the same training states, seed 42 and 375 updates. Selection used the arithmetic mean of three development metrics.

| Candidate | Direct success | Structured exact-line macro F1 | Repair success on invalid candidates | Mean |
|---|---:|---:|---:|---:|
| Flan-T5-base | 66.33% | 93.36% | 84.00% | 81.23% |
| BART-base | 56.12% | 84.16% | 78.00% | 72.76% |

Flan-T5-base scored highest and supplied the frozen weights for the baseline and selected improvements. The selection record includes both checkpoint hashes and the unrounded scores.

- [Selection record](selection.json)
- [Original training and selection code](https://github.com/Xiaofeipao/NLP-Project/blob/80d9ad9d3ff4923827f7af2e078b261beb01069d/experiments/part1_baseline/study.py)
