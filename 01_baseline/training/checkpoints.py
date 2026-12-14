"""Load, validate and export checkpoints for training-based comparisons."""

# 导入 os，供后续代码调用。
import os
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path
# 导入 shutil，供后续代码调用。
import shutil
# 导入 subprocess，供后续代码调用。
import subprocess
# 导入 sys，供后续代码调用。
import sys
# 从 tempfile 导入 TemporaryDirectory，供当前模块使用。
from tempfile import TemporaryDirectory

# 从 .recipe 导入 MODELS, workflow_io，供当前模块使用。
from .recipe import MODELS, workflow_io

# 将 LEGACY_WEIGHTS 设为 "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"。
LEGACY_WEIGHTS = "e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473"


# 定义 export_models 函数：把经哈希验证的模型导出到评估目录。
def export_models(work, models):
    """Install immutable, reloadable checkpoints at the paths used by the prediction CLI."""
    # 将 root 设为 work / "models/expanded"。
    root = work / "models/expanded"
    # 执行或补充当前语句：root.mkdir(parents=True, exist_ok=True)。
    root.mkdir(parents=True, exist_ok=True)
    # 按 family, (source, weights) in models.items() 遍历，逐项执行下面的代码。
    for family, (source, weights) in models.items():
        # 将 dest 设为 root / family。
        dest = root / family
        # 检查条件 not dest.exists()，成立时进入下面的分支。
        if not dest.exists():
            # 在受管理的上下文中使用 TemporaryDirectory(dir=root) as tmp，退出时自动清理。
            with TemporaryDirectory(dir=root) as tmp:
                # 将 stage 设为 Path(tmp) / "model"。
                stage = Path(tmp) / "model"
                # 执行或补充当前语句：stage.mkdir()。
                stage.mkdir()
                # 按 item in source.iterdir() 遍历，逐项执行下面的代码。
                for item in source.iterdir():
                    # 检查条件 item.is_file()，成立时进入下面的分支。
                    if item.is_file():
                        # 开始可能抛出异常的操作，后续分支负责处理异常或清理。
                        try:
                            # 执行或补充当前语句：os.link(item, stage / item.name)。
                            os.link(item, stage / item.name)
                        # 捕获 OSError 对应的异常。
                        except OSError:
                            # 执行或补充当前语句：shutil.copy2(item, stage / item.name)。
                            shutil.copy2(item, stage / item.name)
                # 检查条件 workflow_io.digest(stage / "model.safetensors") != weights，成立时进入下面的分支。
                if workflow_io.digest(stage / "model.safetensors") != weights:
                    # 抛出 ValueError("Checkpoint changed during export")，向调用方报告错误。
                    raise ValueError("Checkpoint changed during export")
                # 执行或补充当前语句：stage.rename(dest)。
                stage.rename(dest)
        # 检查条件 (，成立时进入下面的分支。
        if (
            # 执行或补充当前语句：workflow_io.digest(dest / "model.safetensors") != weights。
            workflow_io.digest(dest / "model.safetensors") != weights
            # 执行或补充当前语句：or workflow_io.digest(dest / "tokenizer.json") != MODELS[family][3]。
            or workflow_io.digest(dest / "tokenizer.json") != MODELS[family][3]
            # 执行或补充当前语句：or workflow_io.digest(dest / "config.json") != workflow_io.digest(source / "config.json")。
            or workflow_io.digest(dest / "config.json") != workflow_io.digest(source / "config.json")
        ):
            # 抛出 ValueError(f"Invalid exported model at {dest}")，向调用方报告错误。
            raise ValueError(f"Invalid exported model at {dest}")


# 定义 get_checkpoint 函数：读取训练结果并核对检查点来源和哈希。
def get_checkpoint(work, bases, family, history, protocol):
    # 将 legacy 设为 history is not None and family == "flan_t5_base"。
    legacy = history is not None and family == "flan_t5_base"
    # 检查条件 legacy，成立时进入下面的分支。
    if legacy:
        # 将 root 设为 history / "runs/uniform"。
        root = history / "runs/uniform"
        # 将 folder 设为 root / "epoch3/model"。
        folder = root / "epoch3/model"
        # 将 config 设为 workflow_io.read(root / "settings.json")。
        config = workflow_io.read(root / "settings.json")
        # 将 receipt 设为 workflow_io.read(root / "train_done.json")。
        receipt = workflow_io.read(root / "train_done.json")
        # 将 weights 设为 receipt["model_sha256"]。
        weights = receipt["model_sha256"]
        # 检查条件 (，成立时进入下面的分支。
        if (
            # 执行或补充当前语句：weights != LEGACY_WEIGHTS。
            weights != LEGACY_WEIGHTS
            # 执行或补充当前语句：or config["base_sha256"] != MODELS[family][2]。
            or config["base_sha256"] != MODELS[family][2]
            # 执行或补充当前语句：or workflow_io.digest(history / "data/train.jsonl") != protocol["training_sources"]["full"]。
            or workflow_io.digest(history / "data/train.jsonl") != protocol["training_sources"]["full"]
        ):
            # 抛出 ValueError("The archived uniform checkpoint or its original corpus changed")，向调用方报告错误。
            raise ValueError("The archived uniform checkpoint or its original corpus changed")
    # 执行前面条件均不成立时的分支。
    else:
        # 将 root 设为 work / "runs/expanded" / family。
        root = work / "runs/expanded" / family
        # 检查条件 not (root / "train_done.json").exists()，成立时进入下面的分支。
        if not (root / "train_done.json").exists():
            # 开始调用或定义 subprocess.run，参数在后续行给出。
            subprocess.run(
                # 开始构造多行表达式或容器。
                [
                    # 给当前数据结构或函数调用补充 sys.executable 这一项。
                    sys.executable,
                    # 给当前数据结构或函数调用补充 "-u" 这一项。
                    "-u",
                    # 给当前数据结构或函数调用补充 "-m" 这一项。
                    "-m",
                    # 给当前数据结构或函数调用补充 "01_baseline.training.train" 这一项。
                    "01_baseline.training.train",
                    # 给当前数据结构或函数调用补充 "--work" 这一项。
                    "--work",
                    # 给当前数据结构或函数调用补充 str(work) 这一项。
                    str(work),
                    # 给当前数据结构或函数调用补充 "--family" 这一项。
                    "--family",
                    # 给当前数据结构或函数调用补充 family 这一项。
                    family,
                    # 给当前数据结构或函数调用补充 "--base" 这一项。
                    "--base",
                    # 给当前数据结构或函数调用补充 str(bases / family) 这一项。
                    str(bases / family),
                ],
                # 将 check 设为 True,。
                check=True,
            )
        # 将 config 设为 workflow_io.read(root / "settings.json")。
        config = workflow_io.read(root / "settings.json")
        # 将 receipt 设为 workflow_io.read(root / "train_done.json")。
        receipt = workflow_io.read(root / "train_done.json")
        # 将 weights 设为 receipt["weights"]。
        weights = receipt["weights"]
        # 将 folder 设为 root / "epoch3/model"。
        folder = root / "epoch3/model"
        # 检查条件 (，成立时进入下面的分支。
        if (
            # 执行或补充当前语句：config["rows"] != 36800。
            config["rows"] != 36800
            # 执行或补充当前语句：or config["training_sha256"] != protocol["training_sources"]["full"]。
            or config["training_sha256"] != protocol["training_sources"]["full"]
            # 执行或补充当前语句：or config["pretrained_sha256"] != MODELS[family][2]。
            or config["pretrained_sha256"] != MODELS[family][2]
        ):
            # 抛出 ValueError("The candidate was trained with a different corpus or base checkpoint")，向调用方报告错误。
            raise ValueError("The candidate was trained with a different corpus or base checkpoint")
    # 检查条件 receipt["updates"] != 375 or workflow_io.digest(folder / "model.safetensors") != weights，成立时进入下面的分支。
    if receipt["updates"] != 375 or workflow_io.digest(folder / "model.safetensors") != weights:
        # 抛出 ValueError("Invalid third checkpoint")，向调用方报告错误。
        raise ValueError("Invalid third checkpoint")
    # 把 folder, weights 作为当前函数的结果返回。
    return folder, weights
