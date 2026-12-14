"""Freeze the inputs and training schedule for the historical model comparison."""

# 从 collections 导入 Counter, defaultdict，供当前模块使用。
from collections import Counter, defaultdict
# 从 fractions 导入 Fraction，供当前模块使用。
from fractions import Fraction
# 导入 json，供后续代码调用。
import json
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path
# 导入 random，供后续代码调用。
import random


# 从 ..workflow 导入 io as workflow_io，供当前模块使用。
from ..workflow import io as workflow_io
# 将 ROOT 设为 workflow_io.ROOT。
ROOT = workflow_io.ROOT
# 将 LABELS 设为 workflow_io.LABELS。
LABELS = workflow_io.LABELS
# 将 SEED 设为 42。
SEED = 42
# 将 UPDATES 设为 125。
UPDATES = 125
# 将 MODELS 设为 {。
MODELS = {
    # 开始调用或定义 "flan_t5_base": ，参数在后续行给出。
    "flan_t5_base": (
        # 给当前数据结构或函数调用补充 "google/flan-t5-base" 这一项。
        "google/flan-t5-base",
        # 给当前数据结构或函数调用补充 "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2" 这一项。
        "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
        # 给当前数据结构或函数调用补充 "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8" 这一项。
        "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
        # 给当前数据结构或函数调用补充 "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a" 这一项。
        "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    ),
    # 开始调用或定义 "bart_base": ，参数在后续行给出。
    "bart_base": (
        # 给当前数据结构或函数调用补充 "facebook/bart-base" 这一项。
        "facebook/bart-base",
        # 给当前数据结构或函数调用补充 "aadd2ab0ae0c8268c7c9693540e9904811f36177" 这一项。
        "aadd2ab0ae0c8268c7c9693540e9904811f36177",
        # 给当前数据结构或函数调用补充 "1bd3ac8e5b3ac71c77cf18fbcd8b113e0bfceced94c5cfbbb9a2b4bb4781190b" 这一项。
        "1bd3ac8e5b3ac71c77cf18fbcd8b113e0bfceced94c5cfbbb9a2b4bb4781190b",
        # 给当前数据结构或函数调用补充 "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e" 这一项。
        "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    ),
}


# 定义 prepare 函数：封装当前模块的一个处理步骤。
def prepare(out):
    """Install the frozen selection inputs from the original experiment."""
    # 导入 shutil，供后续代码调用。
    import shutil
    # 将 source 设为 ROOT / "05_experiments/model_selection/data"。
    source = ROOT / "05_experiments/model_selection/data"
    # 执行或补充当前语句：shutil.copytree(source, out, dirs_exist_ok=True)。
    shutil.copytree(source, out, dirs_exist_ok=True)
    # 把 workflow_io.read(out / "protocol.json") 作为当前函数的结果返回。
    return workflow_io.read(out / "protocol.json")


# 定义 schedule 函数：封装当前模块的一个处理步骤。
def schedule(rows):
    # 将 groups 设为 {s: defaultdict(list) for s in ("C", "GV")}。
    groups = {s: defaultdict(list) for s in ("C", "GV")}
    # 将 actions 设为 {}。
    actions = {}
    # 按 i, r in enumerate(rows) 遍历，逐项执行下面的代码。
    for i, r in enumerate(rows):
        # 将 groups["C" if r["task"] 设为 = "C" else "GV"][r["case"]].append(i)。
        groups["C" if r["task"] == "C" else "GV"][r["case"]].append(i)
        # 检查条件 r["task"] == "C"，成立时进入下面的分支。
        if r["task"] == "C":
            # 执行或补充当前语句：actions[r["id"][:-2]] = r["text"].splitlines()[1].removeprefix("Action: ")。
            actions[r["id"][:-2]] = r["text"].splitlines()[1].removeprefix("Action: ")
    # 将 cases 设为 sorted(groups["C"])。
    cases = sorted(groups["C"])
    # 断言 set(cases) == set(groups["GV"]) and len(cases) >= UPDATES；不成立时立即停止，防止使用不符条件的数据。
    assert set(cases) == set(groups["GV"]) and len(cases) >= UPDATES
    # 将 cells 设为 Counter((r["answers"][0], actions[r["id"]]) for r in rows if r["task"] == "V")。
    cells = Counter((r["answers"][0], actions[r["id"]]) for r in rows if r["task"] == "V")
    # 将 words 设为 Counter(label for label, action in cells)。
    words = Counter(label for label, action in cells)
    # 断言 set(words) == set(LABELS)；不成立时立即停止，防止使用不符条件的数据。
    assert set(words) == set(LABELS)
    # 将 weights 设为 []。
    weights = []
    # 按 r in rows 遍历，逐项执行下面的代码。
    for r in rows:
        # 检查条件 r["task"] == "C"，成立时进入下面的分支。
        if r["task"] == "C":
            # 将 w 设为 Fraction(len(cases), len(actions))。
            w = Fraction(len(cases), len(actions))
        # 前一条件不成立时，再检查 r["task"] == "G"。
        elif r["task"] == "G":
            # 将 w 设为 Fraction(1, 2)。
            w = Fraction(1, 2)
        # 执行前面条件均不成立时的分支。
        else:
            # 将 label 设为 r["answers"][0]。
            label = r["answers"][0]
            # 将 w 设为 Fraction(len(cases), 10 * words[label] * cells[label, actions[r["id"]]])。
            w = Fraction(len(cases), 10 * words[label] * cells[label, actions[r["id"]]])
        # 执行或补充当前语句：weights.append(float(w))。
        weights.append(float(w))
    # 将 streams 设为 {}。
    streams = {}
    # 按 name, passes in (("C", 1), ("GV", 2)) 遍历，逐项执行下面的代码。
    for name, passes in (("C", 1), ("GV", 2)):
        # 将 stream 设为 []。
        stream = []
        # 按 cycle in range(passes) 遍历，逐项执行下面的代码。
        for cycle in range(passes):
            # 将 rng 设为 random.Random(SEED + (0 if name == "C" else 100) + cycle)。
            rng = random.Random(SEED + (0 if name == "C" else 100) + cycle)
            # 将 order 设为 cases.copy()。
            order = cases.copy()
            # 执行或补充当前语句：rng.shuffle(order)。
            rng.shuffle(order)
            # 按 j in range(UPDATES) 遍历，逐项执行下面的代码。
            for j in range(UPDATES):
                # 将 batch 设为 [。
                batch = [
                    # 执行或补充当前语句：i。
                    i
                    # 按 case in order[j * len(cases) // UPDATES : (j + 1) * len(cases) // UPDATES] 遍历，逐项执行下面的代码。
                    for case in order[j * len(cases) // UPDATES : (j + 1) * len(cases) // UPDATES]
                    # 按 i in groups[name][case] 遍历，逐项执行下面的代码。
                    for i in groups[name][case]
                ]
                # 执行或补充当前语句：rng.shuffle(batch)。
                rng.shuffle(batch)
                # 执行或补充当前语句：stream.append(batch)。
                stream.append(batch)
        # 将 streams[name] 设为 stream。
        streams[name] = stream
    # 将 batches 设为 []。
    batches = []
    # 按 j in range(UPDATES) 遍历，逐项执行下面的代码。
    for j in range(UPDATES):
        # 开始调用或定义 batches.extend，参数在后续行给出。
        batches.extend(
            # 开始构造多行表达式或容器。
            [
                # 给当前数据结构或函数调用补充 ("C", j, streams["C"][j]) 这一项。
                ("C", j, streams["C"][j]),
                # 给当前数据结构或函数调用补充 ("GV", 2 * j, streams["GV"][2 * j]) 这一项。
                ("GV", 2 * j, streams["GV"][2 * j]),
                # 给当前数据结构或函数调用补充 ("GV", 2 * j + 1, streams["GV"][2 * j + 1]) 这一项。
                ("GV", 2 * j + 1, streams["GV"][2 * j + 1]),
            ]
        )
    # 把 batches, weights, len(cases) / UPDATES 作为当前函数的结果返回。
    return batches, weights, len(cases) / UPDATES


# 检查条件 __name__ == "__main__"，成立时进入下面的分支。
if __name__ == "__main__":
    # 导入 argparse，供后续代码调用。
    import argparse

    # 将 parser 设为 argparse.ArgumentParser(description=__doc__)。
    parser = argparse.ArgumentParser(description=__doc__)
    # 执行或补充当前语句：parser.add_argument("--out", type=Path, default=ROOT / "outputs/part1_baseline/data")。
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/part1_baseline/data")
    # 将 args 设为 parser.parse_args()。
    args = parser.parse_args()
    # 输出当前进度或计算结果，便于检查运行过程。
    print(json.dumps(prepare(args.out), indent=2))
