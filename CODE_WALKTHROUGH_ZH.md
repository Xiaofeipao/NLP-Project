# 代码逐文件讲解：从网格到实验结果

本文对应 `codex/line-comments-code-revision` 分支。Python 源码里已有英文行注释；这里用中文解释每个文件的职责、各段代码怎样衔接，以及为什么会得到最后的实验数字。数据、模型权重和论文等非代码文件也在末尾逐项说明。读的时候建议先看第 1–3 节，再按目录查第 4–9 节。

## 1. 一句话理解整个项目

模型在 6×6 方格里找路：**G** 猜下一步走哪边，**C** 算走完会到哪个坐标，**V** 判断这个坐标是否撞墙、越界或到达终点。如果已有路线出错，程序保留出错前走对的部分，继续用 G/C/V 补路。最后用独立的真实网格执行器检查路线是否真的走到目标，再统计成功率。

```text
训练样本 + 提示词 → 同一个序列到序列模型（按 G/C/V 三种问题调用）
地图 → G 选方向 → C 预测下一格 → 重复 → 初稿路线
已有路线或初稿 → C 算每一步 → V 判断 → 留下正确前缀
正确前缀 → G 提议新方向 → C/V 检查 → 修好的路线
修好的路线 → 真实执行器逐步运行 → 成功、可行、最短等指标
```

三个字母**是三种任务，不是三个独立模型**。例如同一套 Flan 权重收到 G 提示词就排序 `up/down/left/right`；收到 C 提示词就输出 `(行,列)`；收到 V 提示词就输出一个判定标签。BART 是模型选择时比较的另一套权重。

### 一个贯穿全文的小例子

假设 3×3 地图中起点 `(0,0)`、终点 `(0,2)`、墙在 `(1,1)`。真实最短路线是 `right right`。如果候选路线是 `right down right`：

1. 第一步 `right` 到 `(0,1)`，尚未到终点，V 应输出 `goal_not_reached`；这是**合法中间步**。
2. 第二步 `down` 到 `(1,1)`，撞墙，V 应输出 `obstacle_collision`。验证停在第 2 步，只保留前缀 `right`。
3. 修复从 `(0,1)` 重试；如果 G 提议 `right`，C 预测 `(0,2)`，V 判断 `valid`，输出 `right right`。
4. `ppnl/core.py` 的 `execute` 再从真实起点执行这两个动作；只有真实到达 `(0,2)` 才算成功。

这个 3×3 例子只帮助理解算法。仓库中的固定提示词、训练与测试数据是 **6×6、坐标 0–5**。本分支并未把实验数据改成 3×3。

## 2. 先弄懂数据词汇和结果

一个网格对象含 `rows`、`cols`、`obstacles`（墙坐标）、`start`、`goal`。行坐标向下增加，列坐标向右增加。例如 `up=(-1,0)`。候选路径是空格分隔的动作串，如 `"up right right"`。

`valid` 指完整路线走到终点；`goal_not_reached` 表示走到某个合法格子，但完整路线到此结束仍未到目标。其余失败是 `obstacle_collision`、`out_of_bounds`、`invalid_action_token`。完整判定格式为 `invalid | step=2 | reason=obstacle_collision`。`step` 从 1 开始；如果动作都合法但路线结束时没到目标，错误步数是动作数加 1，代表结束符 `<eos>`。

**不要混淆两层判定。** `workflow/policy.py` 的 V 是模型预测，可能出错；`ppnl/core.py` 的 `execute` 按真实坐标和墙计算，是最终评分依据。`feasible` 只要求没有撞墙、越界或非法动作；`success` 还要求到终点；`optimal` 进一步要求动作数等于 BFS 找到的最短长度。

仓库的 `04_evaluation/results.csv` 固定结果如下。单错与双错各以 200 为分母；端到端成功率与最优率各以 400 个环境为分母。

| 方法 | 单错修复 | 双错修复 | 端到端成功 | 端到端最优 |
| --- | ---: | ---: | ---: | ---: |
| 基线 | 82.5% | 70.5% | 77.75% | 76.75% |
| 改 V 提示词 | 82% | 69% | 77.75% | 76.75% |
| 降低重复访问倾向 | 89.5% | 85% | 92.5% | 79.25% |
| 最终目标检查 | 92% | 83% | 80.25% | 79.25% |
| 去除循环 | 不适用 | 不适用 | 77.75% | 76.75% |
| 组合改进 | 99.5% | 97.5% | 96.5% | 90.25% |

“去除循环”只在一条**已成功**的端到端路线生成后缩短路径，所以没有单独的候选修复率，也不会凭空让失败路线成功。“最优率”是全部 400 个环境中的占比，不是成功路径内部的占比。

## 3. 目录与调用顺序

| 目录 | 在流程里做什么 |
| --- | --- |
| `data/`、`05_experiments/model_selection/data/` | 固定训练、开发与测试数据，以及实验协议 |
| `01_baseline/prompts/` | G/C/V 要问模型的原始英文问题 |
| `01_baseline/training/` | 按固定数据和训练顺序训练、检查、导出权重 |
| `01_baseline/workflow/` | 加载权重，生成、验证和修复路线 |
| `02_improvements/`、`03_combined_improvements/` | 四种改进和组合开关 |
| `ppnl/`、`vendor/` | 本地真实网格规则，以及上游执行器的对照实现 |
| `04_evaluation/` | 跑案例、算指标、核对发表结果 |
| `05_experiments/run.py` | 命令行总入口 |

常用入口是仓库根目录下的 `python -m 05_experiments.run baseline`、`ablations`、`select-model`、`executor-control`。这些评估命令加载已训练权重并需要 CUDA 环境；`study` 则从指定基础权重训练或复用检查点。`outputs/` 保存运行产物，通常不提交。

## 4. 基线：提示词、模型、策略

### `01_baseline/prompts/G.txt`、`01_baseline/prompts/C.txt`、`01_baseline/prompts/V.txt`

`G.txt` 给当前格、目标格和墙，要求选一条最短路上的下一步，只输出四个英文方向之一。`C.txt` 给当前格和动作，要求只做坐标加法；即使新坐标越界也照样输出，遇到非四方向的词才输出 `no_coordinate`。`V.txt` 再看 C 的坐标、目标和墙，按**非法动作 → 越界 → 墙 → 终点 → 普通格**的优先级只给一个标签。三个文件的 `{current}`、`{goal}`、`{walls}`、`{action}` 是 Python `.format` 填入的占位符。它们写死 6×6 边界，所以换地图尺寸时必须考虑提示词与模型训练分布。

### `01_baseline/workflow/io.py`：统一的读写和常量

- 开头的 `ROOT` 从脚本路径找仓库根目录，`PROMPTS` 指向提示词文件夹。`LABELS` 是 V 的五种输出，`MOVES` 是 G 的四种方向；所有模型、策略和评估共同使用这些顺序。
- `ERROR_SETS` 和 `SOURCES` 指向单错、双错两份 200 条文件。这样各评估入口不会用不同测试文件。
- `read` 读取普通 JSON；`rows_at` 逐行读 JSONL（一行一个对象）；`digest` 计算 SHA-256，供代码确认数据或权重没有变。
- `write_json_artifact` 先写同目录的 `.pending` 临时文件，再替换正式文件。跑到一半中断时，正式结果不会成为半截 JSON；`lines=True` 用于 JSONL。
- `templates` 从磁盘读取 G/C/V 三份原文，仅去掉末尾换行；`point` 把坐标转成提示词所需的 `(行,列)` 字符串，例如 `[1,2] → "(1,2)"`。

### `01_baseline/workflow/model.py`：同一模型回答三种问题

- `padded` 把长度不同的 token 序列补到同一宽度，才能组成 GPU 张量。
- `Network.__init__` 从本地检查点加载 Transformer 和 tokenizer；核对模型类型只能是 T5 或 BART；按各模型的解码起始 token 构造 `prefix`。接着把五种 V 标签、四种方向转为 token ID，检查 V 标签的首个有效 token 两两不同，因为 V 靠首 token 打分。
- `encode_target` 把目标答案编码并检查结束 token，可缓存重复答案；BART 的起始 token 另行处理。`encode` 批量编码提示词，拒绝超过 512 token 或异常结束符。
- `logits` 对“同一提示词可能有多个可接受答案”的样本展开候选答案，先编码输入，再让解码器对每个候选答案计算逐 token 分数；如果有多个候选，复用同一次编码器结果。训练损失和 G 的方向排序都调用它。
- `predict` 每 8 条提示词一批。C 使用确定性生成来输出坐标或 `no_coordinate`；V 比较五个标签**首 token**的 logits，选分最高者；G 计算四个完整方向词的序列分数，返回从高到低的四方向列表。CUDA 上用 BF16 自动混合精度。传入未知任务会报错，避免把 G/C/V 搞混。

直观地说：G 是“四选一并给排序”，C 是“生成一段坐标文本”，V 是“五选一”。`model.py` 只负责模型怎么回答；它不知道整条路线最终对不对。

### `01_baseline/workflow/policy.py`：生成、逐步验证、修复

- 常量 `CELL` 要求 C 的坐标严格形如 `(1,2)`；`LEGAL={goal_not_reached,valid}` 表示这两种标签都可以继续沿该格走；`DELIVERED` 列出算作“交付路径”的结束状态；`LIMIT=36` 是每轮最多尝试步数。`initial_prompt_fields` 把地图转成 G/V 提示词的字段。
- `generate` 从起点开始循环：向 G 要方向排名，取第一名；向 C 要落点；把 `before/action/cell` 记入 `trace`。C 格式坏了就停，预测坐标等于目标也停，否则最多 36 步。这只是**草稿**；生成阶段没有逐步调用 V，也没有真实执行器验证。
- `_check_step` 检查一次候选动作。通常先问 C 落点，再问 V 标签，并拒绝格式损坏或互相矛盾的输出，例如 C 说 `no_coordinate` 但 V 说合法。传入 `feedback` 时，改用真实执行器提供一步反馈，供对照实验使用。
- `VerifiedPrefix` 保存验证到哪格、已接受方向列表、轨迹、诊断和失败信息。`_accept_arrival` 在普通模式相信 V 的到达结论；打开终点开关时，再要求 C 预测的当前格等于目标。
- `verify` 按顺序读 `candidate` 的动作。遇到第一个模型判定错误立即返回，留下之前合法的前缀和第几步/原因；所有动作都通过后，若还未到终点，就把 `<eos>` 当作下一步的 `goal_not_reached`。注意这里的诊断是模型推断，最后仍需真实执行器评分。
- `repair` 首先 `yield from verify`。模型输出坏了就结束；候选已有效就原样返回；若已到达可接受终点就返回前缀。否则，记住当前格曾被拒绝的动作，重复向 G 要排序，并调用 `_check_step` 检验新动作。合法就加入前缀，非法就把该动作列入当前格的拒绝集合。最多尝试 36 次。
- 若启用 `soft_revisit`，对 G 尚可选的方向分别问 C 落点，以 `rank + 2×该格此前访问次数` 选择成本最低者；这只是改变尝试顺序，仍靠 C/V 检验。`finish` 统一封装 `repaired_path`、状态和两种轨迹。
- `run_model_requests` 是并发调度器：策略函数用 `yield (任务,提示词)` 暂停，它收集所有尚未完成案例的 G/C/V 请求，按任务批量交给 `Network.predict`；相同请求用缓存只算一次，再把答案送回各案例。`format_verdict` 把诊断字典转成可比较的标准文本。`direct`、`episode` 是 `generate`、`repair` 的别名。

例如前面撞墙的例子，`verify` 返回 `prefix=['right']` 和第 2 步 `obstacle_collision`；`repair` 再从 `(0,1)` 提议新动作。真实数据里模型有时会错判，所以真实 `execute` 才决定最终 `success`。

## 5. 训练代码：数据如何变成权重

### `01_baseline/training/recipe.py`

`MODELS` 固定 Flan-T5-base 和 BART-base 的上游版本号、基础权重哈希及 tokenizer 哈希。`SEED=42` 保证随机顺序可复现，`UPDATES=125` 表示每轮 125 个更新单元。`prepare` 把已冻结的模型选择数据复制到工作目录。

`schedule(rows)` 先按原始状态 `case` 分组，再把 C 任务与 G/V 任务分成两个流；它从 C 样本读出动作，统计 V 各标签/动作的分布，为样本算权重，避免常见标签完全压过少见错误。之后每轮按固定种子洗牌并按 case 划分批次，不把同一状态随意拆散；每个 125 单元依次安排一批 C 和两批 GV，因此总共 **375 次参数更新**。返回批次顺序、每条样本的权重和归一化因子。文件底部的 CLI 仅用于把冻结协议复制到输出目录。

### `01_baseline/training/train.py`

- 顶部设置离线 Hugging Face 与 tokenizer 环境，避免训练时下载了另一版模型。`TrainingNetwork` 继承推理 `Network`，复用相同编码和 logits。
- `loss` 把 G/C 的完整答案用序列损失处理；G 若有多个正确方向，用 `logsumexp` 合并可接受答案；V 只对五个标签的首 token 做交叉熵。这样一套网络能接受三种不同形式的监督。
- `save` 保存模型并复制必要 tokenizer 文件，T5 还调整配置字段，让之后 `Network` 能按原训练语义重新加载。
- `train` 开始时对训练 JSONL、基础权重、tokenizer、上游修订号全部核 SHA；要求支持 BF16 的 CUDA GPU。它核对数据共 **36,800 行，来自 4,000 个独立状态**，以及状态 ID 文件。
- 随后调用 `schedule`，把训练顺序也做哈希；检查已有 epoch 检查点连续、哈希正确，允许断点续训。建立模型、编码提示词、记录学习率、样本数、GPU 等设置；若续训则恢复优化器。
- 主训练循环按固定批次取样，微批大小 4；每个微批算加权损失并反向传播，累积梯度；裁剪梯度后 AdamW 更新参数。它检查首次更新确实改变了权重，定期写进度。
- 每轮末尾写模型和（需要继续训练时的）优化器到临时目录，附 `done.json` 哈希，再重命名成正式 `epoch1/2/3`。三轮结束写 `train_done.json`。CLI 要求指定 `--family` 和 `--base`。

### `01_baseline/training/checkpoints.py`

`get_checkpoint` 负责两条路径：Flan 可以复用已保存的历史统一训练检查点，否则调用 `train.py` 训练新候选。两条路径都核对训练数据、基础权重、更新数 375 和最终权重哈希，然后返回检查点目录与权重哈希。`export_models` 把结果以硬链接或拷贝安放到 `models/expanded/<family>`，用临时目录避免残缺导出，再核权重、tokenizer 和配置。这些核对保证后续“比较模型”比较的是指定那两份权重。

## 6. 四项改进如何插入主流程

### `02_improvements/01_prompt_engineering/prompt.py`、`02_improvements/01_prompt_engineering/V.txt`、`02_improvements/01_prompt_engineering/run.py`

`V.txt` 是墙判断的替代提示词，强调墙坐标的匹配方式；`prompt.py` 只读这个文件。`run.py` 先检查提示词哈希，加载同一套基线 Flan 权重及原始草稿；把模板字典中的 V 换成新文本，分别对单错、双错、端到端草稿调用原来的 `repair_cases`，统计成功与最短数并写结果。也就是说这个实验**只改提问方式，没有重训模型或重写修复算法**。

### `02_improvements/02_soft_revisit_penalty/revisit.py`

唯一函数返回 `rank + 2 * visits`。`rank` 是被拒绝动作过滤后 G 排名，从 0 开始；`visits` 是 C 预测的落点此前走过几次。比如 A 排名 0 但走过 2 次，成本 4；B 排名 1 且没走过，成本 1，就先试 B。调用它的是 `policy.repair`。

### `02_improvements/03_final_goal_check/delivery.py`

`accept_delivery(verdict, enabled, cell, goal)`：开关关闭时直接采用模型 V 的“到了”判断；打开时还要求 C 给出的落点等于真实任务声明的目标坐标。它拦下“V 说到终点，但 C 的坐标明明不是终点”的矛盾结果。调用位置是 `policy._accept_arrival`。

### `02_improvements/04_loop_removal/loop_removal.py`

`erase(g,p)` 从起点回放一条动作串，同时维护经过的坐标 `cells` 和保留的动作 `a`。若一步走回以前访问的格子，就删掉这次绕圈所覆盖的后缀。例子：`right left right right` 从 `(0,0)` 出发，前两个动作走回起点，删除循环后变成 `right right`。它用于**成功路线的输出整理**；`path_evaluation.py` 会再次用真实执行器断言删圈后仍有效。

### `03_combined_improvements/config.py`

`ARMS` 每项是 `(实验名, 是否惩罚重复访问, 是否启用终点检查)`：`plain` 是原始版，`soft` 只开重复访问成本，`gate` 只开终点检查，`wall_both` 两个都开。`path_evaluation.py` 看到 `wall_both` 名称时还替换 V 墙提示词；呈现组合结果时可再选删圈后的最优数。

## 7. 真正的网格规则及上游对照

### `ppnl/core.py`

`ACTIONS` 把方向映射为行列变化；`REASONS` 限定允许的失败原因。不可变的 `Grid` 对象保存地图，`__post_init__` 拦截非正尺寸、越界坐标、起终点重合或落墙。`inside` 判断坐标边界；`layout_id` 用地图尺寸和墙做哈希；`world` 生成 0 空格、1 墙、2 起点、3 终点的二维数组；`from_world`、`from_dict` 负责两种输入格式；`description` 生成文字说明。

`Verdict` 保存 `valid`、`feasible`、首个错误步数与原因、执行轨迹；`label` 转为标准判定文本。`execute` 从真实起点逐 token 运行，先查非法词，再算目标格、边界、墙；一遇错误立刻返回。合法地走完整条路线但没到终点时，返回 `<eos>` 处的 `goal_not_reached`，其中 `feasible=True`、`valid=False`。到终点才 `valid=True`。

`shortest_path` 用广度优先搜索（BFS）：从起点逐层扩展四邻格，第一次到终点的路径就是最少步数；找不到则返回 `None`。`parse_verdict` 解析格式严格的判定文字，格式坏了就返回 `None`，不会偷偷算正确；`jsonable` 方便把 dataclass 写成 JSON。

### `vendor/ppnl/executor-point-sg.py`

这是上游参考脚本。`is_goal` 回放动作并返回编码：到终点为 1，撞墙为 2，其余失败为 0；`a_star` 搜索到目标的估计距离；`distance_from_goal` 先执行预测动作，再估计离目标多远；`is_optimal` 用上游目标判定和参考路径长度判断最优；`get_metrics` 遍历数据汇总原脚本的指标。文件尾部直接从命令行参数读取两份 JSON 并打印指标，**因此不能普通 `import` 整个文件来当库用**。仓库评估只提取其中的 `is_goal` 作为上游对照，不把上游脚本的全部打印和统计逻辑当当前实验入口。

### `04_evaluation/executor_adapter.py`

`OfficialOracle.__init__` 解析上游脚本 AST，只编译 `is_goal` 函数，同时记录源文件哈希，避开上游文件尾部的命令行副作用。`check` 先运行本地严格 `execute`；对四个合法动作组成的路线，再调用上游 `is_goal` 核对到达和撞墙结论，有分歧就报错。上游会忽略未知动作，所以项目明确由本地执行器负责非法词判定。

`ExecutorFeedback` 是专门的**真实执行器反馈对照臂**：每尝试一步，就把已有前缀与新动作交给 `OfficialOracle`，转成 `_check_step` 能读的 `cell/verdict`，并统计调用次数和耗时。它与普通方法用模型 C/V 作反馈的实验要分开理解。

## 8. 评估代码：预测、评分和防止混用数据

### `04_evaluation/common.py`

`load_cases` 读单错与双错各 200 条，先对原始字节核 SHA，再只把 `id/grid/candidate` 交给模型；用真实 `execute` 保证这 400 条候选确实无效。`load_baseline` 校验 Flan 权重哈希、载入 CUDA 模型、切到评估模式。`repair_cases` 并行执行策略，对每条输出加上真正的 `success`：修复状态属于交付状态，且真实执行器判为有效，两项缺一不可。

`result_row` 把四项计数除以 200/200/400/400 并格式化百分比；去环单独一行的前两项填 `N/A`。`check_results` 把新表写到 `outputs/results.csv`，与仓库里的固定 `04_evaluation/results.csv` 逐行比对；不同就报错，方便发现代码或环境与报告不一致。

### `04_evaluation/path_evaluation.py`

`evaluate_end_to_end` 先读 400 个地图，用 G/C 从每张地图生成草稿；对四种 `ARMS`，把 400 个已有错误候选和 400 个新草稿一起交给修复流程。它对草稿修复的后 400 项计端到端成功及原始最短数；在适用方法中，对成功路径删圈，再算删圈后的最短数。每种方法的逐案例结果和汇总都写到 `outputs/`。

`evaluate_supplied_candidates` 单独再跑已有候选修复，分别分批处理单错、双错 200 条，写逐案例结果并计数。之所以有两条评估函数，是“从地图生成并修复”的端到端问题和“给出错误候选进行修复”的问题输入不同，结果表的分母也不同。

### `04_evaluation/checkpoint_evaluation.py`

这个文件用于 Flan/BART 选择和严格的开发/留出集评估，结构比六方法结果表更细：

1. `gold_rows` 读带答案的源数据；`env_key` 用尺寸、墙、起点、终点识别同一环境，避免同地图重复生成草稿。
2. `predictions` **只接受** `id/grid/candidate` 三个盲字段，不让答案泄露给模型；跑候选修复、每种环境的直接生成；需要完整端到端比较时，再修复生成草稿，还可加真实执行器反馈臂。返回预测与耗时/缓存统计。
3. `canonical_verdict` 要求判定文字严格符合标准形式；`structured_verification` 按五种标签统计支持数、预测数、精确匹配数与宏平均 F1。只有原因和错误步数同时对，才算完整判定正确；格式损坏单列 `malformed`。
4. `grade` 用 `OfficialOracle` 验证金标准本身，并给每条修复或生成路径算 `delivered/feasible/success/optimal`；汇总首错步数、原因、联合正确数、按错误原因分组的修复效果，以及 direct/self/executor 三种管线的指标。
5. `evaluate` 先核冻结协议、盲输入和源数据的哈希；留出测试还核开发集选出的模型和权重。已有 `done.json` 时检查所有输出文件哈希才能复用，否则重新预测、评分，并写逐案例 JSONL、`metrics.json` 和含设备/时间/哈希的收据。
6. `assess` 加载一次模型，依次评估要求的 split，最后释放显存。这样模型选择与测试使用同一套评分函数。

## 9. `05_experiments/run.py`：把所有实验串起来

- `_run_evaluations` 同时跑端到端与给定候选的评估；`run_baseline` 只核基线一行；`run_ablations` 跑四个策略配置、单独墙提示词和去环展示，组装六行并对 `results.csv`。
- [compare_matched_id.py](05_experiments/compare_matched_id.py) 读取已冻结的开发集选择，在同一批 200 条 ID 案例上比较两个模型（报告表 3）。
- [time_draft_repair.py](05_experiments/time_draft_repair.py) 用同批 Flan 草稿分别计时，秒数对应整批 200 张地图的修复阶段。
- `compare_backbones` 从仓库自带 Flan/BART 检查点读取哈希、在开发集评分，并核对仓库保存的模型选择决定。
- `compare_executor_feedback` 固定选中的 Flan 权重，在单错/双错地图上比较 direct、自修复、真实执行器反馈修复，汇总可行、成功、最优计数，并与 `executor_control_reference.json` 对照。
- `development` 把**直接规划成功率、结构化验证宏 F1、候选自修复成功率**等权平均；`winner` 按此分数以及预设的平局次序选模型。冻结记录里 Flan 为约 81.23%，BART 为约 72.76%，所以六方法表用 Flan。
- `train_and_compare` 检查 4,000 状态协议，取得/训练两份模型，导出后做选择与测试；`score_development` 逐模型跑开发集；`compare_and_test` 写 `selection.json` 后才打开留出测试，防止看测试分数选模型。
- `recheck` 在新临时目录用同一输入和导出权重冷启动重跑，对照每个预测/分数文件的哈希，写 `rerun_confirmation.json`；有差异会保留两份证据并报错。
- `main` 提供 `baseline`、`ablations`、`select-model`、`executor-control`、`study`、`recheck` 六个子命令，解析路径后调用对应函数；末尾 `if __name__ == '__main__'` 让 `python -m 05_experiments.run ...` 成为入口。

## 10. 其余每份文件是什么

这些文件没有适合逐行加 Python 注释的代码，但它们直接决定实验能否加载、复现或解释。

| 文件 | 直白解释 |
| --- | --- |
| `.gitattributes` | 让大权重等文件由 Git LFS 管理；普通 Git 文本记录不等于已下载完整权重。 |
| `.gitignore` | 排除运行输出、缓存等派生文件。 |
| `requirements.txt` | Python 依赖及版本约束；运行前据此安装环境。 |
| `README.md`、`ANNOTATIONS.md` | 仓库入口说明；后者说明英文源码注释的范围。 |
| `01_baseline/README.md` | 基线训练、生成、验证和修复的运行说明。 |
| `02_improvements/01_prompt_engineering/README.md` | 墙提示词实验说明。 |
| `02_improvements/02_soft_revisit_penalty/README.md` | 重访惩罚公式说明。 |
| `02_improvements/03_final_goal_check/README.md` | 最终目标检查说明。 |
| `02_improvements/04_loop_removal/README.md` | 成功路线删圈说明。 |
| `03_combined_improvements/README.md` | 四个配置的组合关系说明。 |
| `05_experiments/README.md`、`05_experiments/model_selection/README.md` | 命令入口与模型选择协议说明。 |
| `01_baseline/checkpoint/config.json`、`01_baseline/checkpoint/generation_config.json` | Flan 网络结构和生成默认参数，加载权重时需要。 |
| `01_baseline/checkpoint/model.safetensors` | 基线 Flan 的实际数值权重；体积大，属于 Git LFS 文件。 |
| `01_baseline/checkpoint/tokenizer.json`、`01_baseline/checkpoint/tokenizer_config.json`、`01_baseline/checkpoint/special_tokens_map.json`、`01_baseline/checkpoint/spiece.model` | Flan 文本与 token ID 的对应规则；需与权重配套。 |
| `01_baseline/checkpoint/weights.json` | 随权重保存的身份/哈希信息。 |
| `05_experiments/model_selection/bart_base/config.json`、`05_experiments/model_selection/bart_base/generation_config.json` | BART 网络结构和生成配置。 |
| `05_experiments/model_selection/bart_base/model.safetensors` | 被比较的 BART 数值权重，同样由 Git LFS 管理。 |
| `05_experiments/model_selection/bart_base/tokenizer.json`、`05_experiments/model_selection/bart_base/merges.txt`、`05_experiments/model_selection/bart_base/vocab.json` | BART 分词规则与词表。 |
| `data/coordinate_gcv_review/train.jsonl` | 36,800 条 G/C/V 训练问答，每行含状态 ID、任务、提示文本及可接受答案。 |
| `data/derived/dev.jsonl` | 开发集带答案的源记录，供模型选择时评分。 |
| `04_evaluation/data/single_error_200.jsonl`、`04_evaluation/data/double_error_test_200.jsonl` | 固定的单错与双错候选路线及真值、轨迹，各 200 条。 |
| `04_evaluation/data/hashes.json` | 上面两份评估数据的 SHA-256，防止数据被悄悄替换。 |
| `04_evaluation/results.csv` | 论文六方法结果的固定对照表，代码会逐行核对。 |
| `05_experiments/model_selection/data/dev.jsonl`、`05_experiments/model_selection/data/single_error.jsonl`、`05_experiments/model_selection/data/double_error.jsonl` | 模型选择流程的盲输入文件；源码中的金标准另读。 |
| `05_experiments/model_selection/data/protocol.json` | 冻结训练来源、开发/测试输入哈希、指标与选模规则。 |
| `05_experiments/model_selection/data/state_ids.json` | 训练来源的 4,000 个状态 ID，用来查有无遗漏或混入。 |
| `05_experiments/model_selection/flan_t5_base_dev.json`、`05_experiments/model_selection/bart_base_dev.json` | 两个骨干模型的开发集结果快照，方便追查选择。 |
| `05_experiments/model_selection/selection.json` | 开发集选择结论、两模型分数与权重哈希；主实验采用开发集胜者，双模型同集对照另用已登记的两个检查点。 |
| `05_experiments/executor_control_reference.json` | 真实执行器反馈对照实验的固定计数，用于重跑核对。 |
| `Report/main.tex` | 论文正文 LaTeX 源文件；讲研究问题、方法、实验和结果。 |
| `Report/neurips_2026_for_aiaa4051.sty` | LaTeX 版式样式，控制排版而非规划算法。 |
| `Report/main.pdf` | 当前英文报告（含案例图）的 PDF；属于阅读材料，不是程序输入。 |

## 11. 想自己追一条记录时怎么读

从 `04_evaluation/data/single_error_200.jsonl` 找一行：先读 `grid` 和 `candidate`，用 `ppnl/core.py` 的 `execute` 在纸上按坐标走，确认 `label/step/reason`。再看 `policy.verify` 如何产生模型诊断及 `prefix`；看 `policy.repair` 如何重试方向。最后看 `common.repair_cases` 为什么只有交付状态且真实执行成功才给 `success=True`。有了这条线，再读模型评分、训练计划和各方法开关会容易很多。

如果只是想改实验，请先明确改的是**提示词、模型权重、策略开关、测试数据还是评分规则**；它们分别在不同文件里，并且固定哈希可能会阻止混用。换 7×7 或更密集地图时，固定的 6×6 G/C/V 提示词及相应分布尤其要核对；不能仅凭新数据文件名判断模型已经理解新的边界。

双错测试文件通过逻辑键 double_error 读取。评测按单错、双错顺序各加载 200 条，先核对原始文件哈希，再由执行器检查候选路径。结果表按该顺序分别统计两个测试集的修复成功率。
