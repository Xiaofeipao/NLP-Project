# HopeFirstPart · Part 1 基线

原 Hope 的单目标 6×6 网格 G/C/V 均匀穿插方案。开发集比较 Flan-T5-base 和 BART-base，选出 Flan 用于单错测试和双错验证，各 200 条。单错首错步号与原因均正确 **188/200（94%）**，双错 **194/200（97%）**。

- [基线结果与指标定义](artifacts/part1_baseline/Part1_基线结果.md)
- [逐题预测、评分和数据来源](artifacts/part1_baseline/README.md)
- [第一组错误分析](artifacts/part1_baseline/第一组_错误分析.md)
- [训练、推理和复现](experiments/part1_baseline/README.md)
- [课程项目原文](NLP%20Project.docx)
