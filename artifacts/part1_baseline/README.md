# Part 1 · G/C/V 均匀穿插基线

本分支归档原 Hope 的 Part 1 记录，来源为 [dfe7141](https://github.com/Xiaofeipao/NLP-Project/tree/dfe7141a77287886527d9e0e89410f5de42f1f2e)。模型目录只保留配置、分词器和校验记录。

| 交付内容 | 文件 |
|---|---|
| 完整指标 | [开发集选型、单错测试、双错验证、生成与修复](Part1_基线结果.md) |
| 第一组错误分析 | [G 方向偏差、首错与修复失败](第一组_错误分析.md) |
| V 提示对照 | [0-shot、2-shot 和 3-shot 的整路成绩及逐步错误](few_shot_v/README.md) |
| 逐题与复现 | [预测及评分](scores/) · [指标明细](project_metrics.json) · [本次 GPU 重测](reporting_retest_20261126.json) · [初次重跑回执](rerun_confirmation.json) · [离线核对](validation.json) |
| 模型配置与校验记录 | [Flan-T5-base](models/expanded/flan_t5_base/) · [BART-base](models/expanded/bart_base/) |
| 数据 | [4,000 个训练状态](data/state_ids.json) · [协议与哈希](data/protocol.json) · [单错测试金标](../../data/random_errors_20261123/single_error_200.jsonl) · [双错验证金标](../../data/random_errors_20261123/double_error_200.jsonl) |

单错测试集和双错验证集各 200 条，来自 hope_dataset 的 d88f85b 修订。单错修改了 9 道题，双错修改了 19 道题，共替换 29 处大写方向词。Flan 与 BART 仍用原 100 条开发题选型。[hope_dataset 数据修订](https://github.com/Xiaofeipao/NLP-Project/commit/d88f85b872560f9313ac4319cdd5fa86151c0780) · [数据协议与哈希](data/protocol.json) · [替换清单](../../data/random_errors_20261123/illegal_word_replacement_20261126.json)

## 查看和复核

本分支中的逐题预测、评分和报告可直接查看。要重新推理或运行含权重校验的完整审计，需要另行准备原实验检查点。使用 `--checkpoint` 指定模型目录。训练和审计命令见[复现说明](../../experiments/part1_baseline/README.md)。

训练后的检查点来自 Google Flan-T5-base 和 Meta BART-base。起始模型的版本、训练数据与最终权重的 SHA-256 见[冻结协议](data/protocol.json)和[选型记录](selection.json)。[Flan-T5-base 原模型](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2) · [BART-base 原模型](https://huggingface.co/facebook/bart-base/tree/aadd2ab0ae0c8268c7c9693540e9904811f36177) · [Apache 2.0 许可证](models/LICENSE)
