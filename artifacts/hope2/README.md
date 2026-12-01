# Hope2 · Part 1 路径生成、验证与修复

Hope2 使用同一个 Flan-T5-base 第三轮检查点。G 对四个动作排序，C 计算候选落点，V 用五类标签判断该落点。程序记录首错步号，保留首错之前的路径，并在新生成的后缀里跳过已探索的预测坐标，方向用尽时回退一步。V 报 `valid` 时，流程还要求 C 的预测坐标等于题面终点。执行器用于推理完成后的离线评分。

- **两阶段（`staged`，默认）**。先由 G/C 从起点生成完整候选，再由 C/V 定位首错，必要时用 G/C/V 搜索新后缀。相同错误集上到达率最高。
- **逐步（`online`）**。从起点每走一步就用 C/V 检查，同时去环和回退。该方案先由开发集选中，两个错误集合上的最短路比例也最高。

给定现成路径时，两种模式的验证与修复逻辑相同。验证输出为 `valid` 或 `invalid | step=<index> | reason=<error_type>`。

## 单错测试与双错验证

| 方案 | 集合 | 首错步号和原因均对 | 候选修复成功 | 从起点到达 | 从起点走出最短路 |
|---|---|---:|---:|---:|---:|
| 两阶段 | 单错测试 | 189/200（94.5%） | 194/200（97%） | 194/200（97%） | 170/200（85%） |
| 两阶段 | 双错验证 | 196/200（98%） | 192/200（96%） | 195/200（97.5%） | 169/200（84.5%） |
| 逐步 | 单错测试 | 189/200（94.5%） | 194/200（97%） | 194/200（97%） | 179/200（89.5%） |
| 逐步 | 双错验证 | 196/200（98%） | 192/200（96%） | 193/200（96.5%） | 178/200（89%） |
| **两阶段合计** | **400 环境** | **385（96.25%）** | **386（96.5%）** | **389（97.25%）** | **339（84.75%）** |
| **逐步合计** | **400 环境** | **385（96.25%）** | **386（96.5%）** | **387（96.75%）** | **357（89.25%）** |

从起点只用 G/C 直接生成，单错和双错各到达 143/200（71.5%）。表中的端到端到达要求交付的路径合法且到达终点。最短路比例的分母是全部环境，另需达到离线最短步数。候选修复成功率的分母是原本无效的给定候选。可行率、修复后最优率以及按完整判词计算的宏 F1 都在各组 `metrics.json` 中。[逐题输出与评分](results/) · [单错与双错数据来源](protocol.json)

## 提升来自哪里

Hope 发布版到达 311/400、修复 306/400。换用包含两句墙解释的提示和相应的重训权重，沿用 Hope 流程，到达提高到 329/400、修复提高到 326/400。这一段同时改变了提示和权重。之后固定该检查点与提示，两种 Hope2 流程继续提高到达或修复率。

逐步方案相对同权重的 Hope 新解出 58 个环境。逐项关掉搜索或终点核对后，48 题只依赖搜索，6 题只依赖终点核对，4 题两者都需要。给定候选的 60 道新增修复成功题中，这三类分别为 29、29、2。原 Hope 已经会在动作被判非法后按 G 的原排序换方向。Hope2 新增的是跳过由 C 预测已探索的落点，以及走入死路时撤销新生成的动作。400 条给定路径的首错判词与同权重的 Hope 逐条相同。[消融统计](attribution/paired_results.json) · [错误轨迹与案例](attribution/case_attribution.json)

逐步方案在开发集 98 个独立环境中到达 96 个、走出 87 条最短路，50 条无效候选全部修复。两阶段方案的 389/400 来自后续交叉对照。两阶段可用 36 次直接动作提议，再加最多 36 次续走提议。逐步方案最多 36 次提议。两组错误数据均曾用于前期诊断。[开发集选型记录](attribution/development_selection.json) · [交叉对照记录](attribution/staged_receipt.json)

## 复核

保存的结果可直接在 CPU 上复核。先准备项目固定版本的官方评分文件，再任选一组评分。

```sh
python scripts/fetch_official.py
python -m experiments.part1_baseline.hope2_evaluate score single_error --directory artifacts/hope2/results/single_error/staged
```

两种方案共用[两句墙定义版的第三轮 Flan-T5-base 检查点](models/wall-pair-epoch3/)。这是上表实际评测的权重，完整文件为 990,345,064 字节，通过 Git LFS 下载。推理入口会按[实验清单](protocol.json)核对权重和提示的 SHA-256。配置和分词器也随检查点发布。[全部模型文件校验和](models/wall-pair-epoch3/sha256.json) · [Apache 2.0 许可证](../part1_baseline/models/LICENSE)

```sh
git lfs pull --include="artifacts/hope2/models/wall-pair-epoch3/model.safetensors" --exclude=""
python -m experiments.part1_baseline.hope2 generate --mode staged --grid artifacts/hope2/example_grid.json --checkpoint artifacts/hope2/models/wall-pair-epoch3
python -m experiments.part1_baseline.hope2 verify --grid artifacts/hope2/example_grid.json --candidate "left up left" --checkpoint artifacts/hope2/models/wall-pair-epoch3
python -m experiments.part1_baseline.hope2_evaluate predict double_error --mode online --directory outputs/hope2_online_double --checkpoint artifacts/hope2/models/wall-pair-epoch3
```

[模型提示](prompts/) · [推理入口](../../experiments/part1_baseline/hope2.py) · [离线复核入口](../../experiments/part1_baseline/hope2_evaluate.py)
