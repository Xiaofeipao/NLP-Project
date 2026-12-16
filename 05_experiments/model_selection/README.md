# Development selection and matched ID evaluation

Both candidates used the same training states, seed 42 and 375 updates. Selection used the arithmetic mean of three development metrics.

| Candidate | Direct success | Structured exact-line macro F1 | Repair success on invalid candidates | Mean |
|---|---:|---:|---:|---:|
| Flan-T5-base | 66.33% | 93.36% | 84.00% | 81.23% |
| BART-base | 56.12% | 84.16% | 78.00% | 72.76% |

Flan-T5-base scored highest and supplied the frozen weights for the baseline and selected improvements. The selection record includes both checkpoint hashes and the unrounded scores.

- [Selection record](selection.json)
- [Experiment commands](../README.md#matched-id-comparison-and-timing)

After development selection, both frozen checkpoints were scored on the same 200 ID cases. Flan and BART achieved 60.5% and 47.5% direct success, 82.5% and 68.5% supplied repair success, and 79.5% and 55.0% end-to-end success, respectively. [Report Table 3](../../Report/main.pdf)
