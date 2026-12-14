"""Full-parameter uniform G/C/V workflow_io. Train only on the registered prompt/target file."""

# 导入 argparse，供后续代码调用。
import argparse
# 从 collections 导入 Counter，供当前模块使用。
from collections import Counter
# 导入 hashlib，供后续代码调用。
import hashlib
# 导入 json，供后续代码调用。
import json
# 导入 os，供后续代码调用。
import os
# 导入 shutil，供后续代码调用。
import shutil
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path
# 从 tempfile 导入 TemporaryDirectory，供当前模块使用。
from tempfile import TemporaryDirectory
# 导入 time，供后续代码调用。
import time

# 执行或补充当前语句：os.environ.setdefault("HF_HUB_OFFLINE", "1")。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# 执行或补充当前语句：os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# 导入 torch，供后续代码调用。
import torch
# 从 torch.nn 导入 functional as F，供当前模块使用。
from torch.nn import functional as F

# 从 ..workflow.model 导入 Network，供当前模块使用。
from ..workflow.model import Network
# 从 .recipe 导入 LABELS, MODELS, ROOT, SEED, UPDATES, workflow_io, schedule，供当前模块使用。
from .recipe import LABELS, MODELS, ROOT, SEED, UPDATES, workflow_io, schedule


# 定义 TrainingNetwork 类，封装相关状态和操作。
class TrainingNetwork(Network):
    # 定义 loss 函数：按任务计算训练损失。
    def loss(self, inputs, choices, classes):
        # 执行或补充当前语句：logits, targets = self.logits(inputs, choices)。
        logits, targets = self.logits(inputs, choices)
        # 将 counts 设为 [len(c) for c in choices]。
        counts = [len(c) for c in choices]
        # 执行或补充当前语句：seq, nseq, ver, gold = [], [], [], []。
        seq, nseq, ver, gold = [], [], [], []
        # 将 offset 设为 0。
        offset = 0
        # 按 n, cls in zip(counts, classes, strict=True) 遍历，逐项执行下面的代码。
        for n, cls in zip(counts, classes, strict=True):
            # 检查条件 cls is None，成立时进入下面的分支。
            if cls is None:
                # 执行或补充当前语句：seq.extend(range(offset, offset + n))。
                seq.extend(range(offset, offset + n))
                # 执行或补充当前语句：nseq.append(n)。
                nseq.append(n)
            # 执行前面条件均不成立时的分支。
            else:
                # 断言 n == 1；不成立时立即停止，防止使用不符条件的数据。
                assert n == 1
                # 执行或补充当前语句：ver.append(offset)。
                ver.append(offset)
                # 执行或补充当前语句：gold.append(cls)。
                gold.append(cls)
            # 根据 n 更新 offset。
            offset += n
        # 将 sequence_loss 设为 verdict_loss = iter(())。
        sequence_loss = verdict_loss = iter(())
        # 检查条件 seq，成立时进入下面的分支。
        if seq:
            # 将 lp 设为 -F.cross_entropy(logits[seq].float().transpose(1, 2), targets[seq], reduction="none").sum(。
            lp = -F.cross_entropy(logits[seq].float().transpose(1, 2), targets[seq], reduction="none").sum(
                # 将 dim 设为 1。
                dim=1
            )
            # 将 sequence_loss 设为 iter([-part.logsumexp(0) for part in lp.split(nseq)])。
            sequence_loss = iter([-part.logsumexp(0) for part in lp.split(nseq)])
        # 检查条件 ver，成立时进入下面的分支。
        if ver:
            # 将 scores 设为 logits[ver, 0][:, self.label_ids].float()。
            scores = logits[ver, 0][:, self.label_ids].float()
            # 将 verdict_loss 设为 iter(F.cross_entropy(scores, targets.new_tensor(gold), reduction="none").unbind())。
            verdict_loss = iter(F.cross_entropy(scores, targets.new_tensor(gold), reduction="none").unbind())
        # 把 torch.stack([next(sequence_loss) if cls is None else next(verdict_loss) for cls in classes]) 作为当前函数的结果返回。
        return torch.stack([next(sequence_loss) if cls is None else next(verdict_loss) for cls in classes])

    # 定义 save 函数：封装当前模块的一个处理步骤。
    def save(self, base, folder):
        # 执行或补充当前语句：self.model.save_pretrained(folder)。
        self.model.save_pretrained(folder)
        # 检查条件 self.model.config.model_type == "t5"，成立时进入下面的分支。
        if self.model.config.model_type == "t5":
            # 将 config 设为 workflow_io.read(folder / "config.json")。
            config = workflow_io.read(folder / "config.json")
            # 执行或补充当前语句：config.update(tie_word_embeddings=False, scale_decoder_outputs=False)。
            config.update(tie_word_embeddings=False, scale_decoder_outputs=False)
            # 执行或补充当前语句：workflow_io.write_json_artifact(folder / "config.json", config)。
            workflow_io.write_json_artifact(folder / "config.json", config)
        # 按 name in ( 遍历，逐项执行下面的代码。
        for name in (
            # 给当前数据结构或函数调用补充 "tokenizer.json" 这一项。
            "tokenizer.json",
            # 给当前数据结构或函数调用补充 "tokenizer_config.json" 这一项。
            "tokenizer_config.json",
            # 给当前数据结构或函数调用补充 "special_tokens_map.json" 这一项。
            "special_tokens_map.json",
            # 给当前数据结构或函数调用补充 "spiece.model" 这一项。
            "spiece.model",
            # 给当前数据结构或函数调用补充 "merges.txt" 这一项。
            "merges.txt",
            # 给当前数据结构或函数调用补充 "vocab.json" 这一项。
            "vocab.json",
            # 给当前数据结构或函数调用补充 "added_tokens.json" 这一项。
            "added_tokens.json",
        ):
            # 检查条件 (base / name).exists()，成立时进入下面的分支。
            if (base / name).exists():
                # 执行或补充当前语句：shutil.copyfile(base / name, folder / name)。
                shutil.copyfile(base / name, folder / name)


# 定义 train 函数：按冻结的数据与更新计划训练检查点。
def train(work, family, base):
    # 将 freeze 设为 workflow_io.read(work / "data/protocol.json")。
    freeze = workflow_io.read(work / "data/protocol.json")
    # 将 path 设为 ROOT / "data/coordinate_gcv_review/train.jsonl"。
    path = ROOT / "data/coordinate_gcv_review/train.jsonl"
    # 将 source 设为 freeze["training_sources"]["full"]。
    source = freeze["training_sources"]["full"]
    # 执行或补充当前语句：_, revision, base_hash, tok_hash = MODELS[family]。
    _, revision, base_hash, tok_hash = MODELS[family]
    # 检查条件 (，成立时进入下面的分支。
    if (
        # 执行或补充当前语句：workflow_io.digest(path) != source。
        workflow_io.digest(path) != source
        # 执行或补充当前语句：or workflow_io.digest(base / "model.safetensors") != base_hash。
        or workflow_io.digest(base / "model.safetensors") != base_hash
        # 执行或补充当前语句：or workflow_io.digest(base / "tokenizer.json") != tok_hash。
        or workflow_io.digest(base / "tokenizer.json") != tok_hash
        # 执行或补充当前语句：or (base / "upstream_revision.txt").read_text().strip() != revision。
        or (base / "upstream_revision.txt").read_text().strip() != revision
    ):
        # 抛出 ValueError("Training inputs or pretrained weights changed")，向调用方报告错误。
        raise ValueError("Training inputs or pretrained weights changed")
    # 检查条件 not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()，成立时进入下面的分支。
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        # 抛出 RuntimeError("The registered training recipe needs a BF16 CUDA GPU")，向调用方报告错误。
        raise RuntimeError("The registered training recipe needs a BF16 CUDA GPU")
    # 将 out 设为 work / "runs/expanded" / family。
    out = work / "runs/expanded" / family
    # 执行或补充当前语句：out.mkdir(parents=True, exist_ok=True)。
    out.mkdir(parents=True, exist_ok=True)
    # 将 rows 设为 workflow_io.rows_at(path)。
    rows = workflow_io.rows_at(path)
    # 断言 len(rows) == 36800；不成立时立即停止，防止使用不符条件的数据。
    assert len(rows) == 36800
    # 将 ids 设为 work / "data/state_ids.json"。
    ids = work / "data/state_ids.json"
    # 检查条件 (，成立时进入下面的分支。
    if (
        # 执行或补充当前语句：workflow_io.digest(ids) != freeze["states_sha256"]。
        workflow_io.digest(ids) != freeze["states_sha256"]
        # 执行或补充当前语句：or freeze["quota"]["unit"] != "source state"。
        or freeze["quota"]["unit"] != "source state"
        # 执行或补充当前语句：or len(set(r["case"] for r in rows)) != 4000。
        or len(set(r["case"] for r in rows)) != 4000
        # 执行或补充当前语句：or set(workflow_io.read(ids)) != {r["case"] for r in rows}。
        or set(workflow_io.read(ids)) != {r["case"] for r in rows}
    ):
        # 抛出 ValueError("Training rows do not match the registered 4,000 source states")，向调用方报告错误。
        raise ValueError("Training rows do not match the registered 4,000 source states")
    # 执行或补充当前语句：batches, weights, normalizer = schedule(rows)。
    batches, weights, normalizer = schedule(rows)
    # 将 batch_hash 设为 hashlib.sha256(。
    batch_hash = hashlib.sha256(
        # 执行或补充当前语句：json.dumps([b for _, _, b in batches], separators=(",", ":")).encode()。
        json.dumps([b for _, _, b in batches], separators=(",", ":")).encode()
    ).hexdigest()
    # 将 seen 设为 Counter(i for _, _, batch in batches for i in batch)。
    seen = Counter(i for _, _, batch in batches for i in batch)
    # 断言 all(seen[i] == (1 if r["task"] == "C" else 2) for i, r in enumerate(rows))；不成立时立即停止，防止使用不符条件的数据。
    assert all(seen[i] == (1 if r["task"] == "C" else 2) for i, r in enumerate(rows))

    # 将 epochs 设为 [out / f"epoch{i}" for i in range(1, 4)]。
    epochs = [out / f"epoch{i}" for i in range(1, 4)]
    # 将 n 设为 sum(d.exists() for d in epochs)。
    n = sum(d.exists() for d in epochs)
    # 检查条件 [d.exists() for d in epochs] != [i < n for i in range(3)]，成立时进入下面的分支。
    if [d.exists() for d in epochs] != [i < n for i in range(3)]:
        # 抛出 ValueError("Checkpoint gap")，向调用方报告错误。
        raise ValueError("Checkpoint gap")
    # 按 i, d in enumerate(epochs[:n], 1) 遍历，逐项执行下面的代码。
    for i, d in enumerate(epochs[:n], 1):
        # 将 receipt 设为 workflow_io.read(d / "done.json")。
        receipt = workflow_io.read(d / "done.json")
        # 检查条件 receipt["updates"] != i * UPDATES or workflow_io.digest(d / "model/model.safetensors") != receipt["weights"]，成立时进入下面的分支。
        if receipt["updates"] != i * UPDATES or workflow_io.digest(d / "model/model.safetensors") != receipt["weights"]:
            # 抛出 ValueError("Invalid resumable checkpoint")，向调用方报告错误。
            raise ValueError("Invalid resumable checkpoint")
    # 执行或补充当前语句：torch.set_num_threads(2)。
    torch.set_num_threads(2)
    # 执行或补充当前语句：torch.set_float32_matmul_precision("high")。
    torch.set_float32_matmul_precision("high")
    # 执行或补充当前语句：torch.manual_seed(SEED)。
    torch.manual_seed(SEED)
    # 将 net 设为 TrainingNetwork(epochs[n - 1] / "model" if n else base)。
    net = TrainingNetwork(epochs[n - 1] / "model" if n else base)
    # 将 model 设为 net.model。
    model = net.model
    # 断言 all(p.requires_grad for p in model.parameters())；不成立时立即停止，防止使用不符条件的数据。
    assert all(p.requires_grad for p in model.parameters())
    # 执行或补充当前语句：model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})。
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # 执行或补充当前语句：model.config.use_cache = False。
    model.config.use_cache = False
    # 将 encoded 设为 net.encode([r["text"] for r in rows])。
    encoded = net.encode([r["text"] for r in rows])
    # 将 settings 设为 dict(。
    settings = dict(
        # 将 family 设为 family,。
        family=family,
        # 将 tier 设为 "expanded",。
        tier="expanded",
        # 将 seed 设为 SEED,。
        seed=SEED,
        # 将 lr 设为 1e-4,。
        lr=1e-4,
        # 将 weight_decay 设为 0.01,。
        weight_decay=0.01,
        # 将 clip 设为 1.0,。
        clip=1.0,
        # 将 microbatch 设为 4,。
        microbatch=4,
        # 将 denominator 设为 normalizer,。
        denominator=normalizer,
        # 将 updates 设为 len(batches),。
        updates=len(batches),
        # 将 pretrained_sha256 设为 base_hash,。
        pretrained_sha256=base_hash,
        # 将 revision 设为 revision,。
        revision=revision,
        # 将 tokenizer_sha256 设为 tok_hash,。
        tokenizer_sha256=tok_hash,
        # 将 training_sha256 设为 source,。
        training_sha256=source,
        # 将 order_sha256 设为 batch_hash,。
        order_sha256=batch_hash,
        # 将 parameters 设为 sum(p.numel() for p in model.parameters()),。
        parameters=sum(p.numel() for p in model.parameters()),
        # 将 rows 设为 len(rows),。
        rows=len(rows),
        # 将 presentations 设为 dict(Counter(rows[i]["task"] for _, _, b in batches for i in b)),。
        presentations=dict(Counter(rows[i]["task"] for _, _, b in batches for i in b)),
        # 将 V_first_ids 设为 dict(zip(LABELS, net.label_ids, strict=True)),。
        V_first_ids=dict(zip(LABELS, net.label_ids, strict=True)),
        # 将 decoder_prefix 设为 list(net.prefix),。
        decoder_prefix=list(net.prefix),
        # 将 longest_input 设为 max(map(len, encoded)),。
        longest_input=max(map(len, encoded)),
        # 将 device 设为 torch.cuda.get_device_name(),。
        device=torch.cuda.get_device_name(),
        # 将 torch 设为 str(torch.__version__),。
        torch=str(torch.__version__),
    )
    # 检查条件 (out / "settings.json").exists() and workflow_io.read(out / "settings.json") != settings，成立时进入下面的分支。
    if (out / "settings.json").exists() and workflow_io.read(out / "settings.json") != settings:
        # 抛出 ValueError("Resume settings differ")，向调用方报告错误。
        raise ValueError("Resume settings differ")
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "settings.json", settings)。
    workflow_io.write_json_artifact(out / "settings.json", settings)
    # 执行或补充当前语句：opts, classes = [], []。
    opts, classes = [], []
    # 按 row in rows 遍历，逐项执行下面的代码。
    for row in rows:
        # 将 cls 设为 LABELS.index(row["answers"][0]) if row["task"] == "V" else None。
        cls = LABELS.index(row["answers"][0]) if row["task"] == "V" else None
        # 执行或补充当前语句：classes.append(cls)。
        classes.append(cls)
        # 执行或补充当前语句：opts.append([(net.label_ids[cls],)] if cls is not None else [net.encode_target(s) for s in row["answers"]])。
        opts.append([(net.label_ids[cls],)] if cls is not None else [net.encode_target(s) for s in row["answers"]])
    # 将 optimizer 设为 torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)。
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    # 检查条件 0 < n < 3，成立时进入下面的分支。
    if 0 < n < 3:
        # 开始调用或定义 optimizer.load_state_dict，参数在后续行给出。
        optimizer.load_state_dict(
            # 执行或补充当前语句：torch.load(epochs[n - 1] / "optimizer.pt", map_location="cpu", weights_only=True)。
            torch.load(epochs[n - 1] / "optimizer.pt", map_location="cpu", weights_only=True)
        )
    # 将 w 设为 torch.tensor(weights, device="cuda", dtype=torch.float32)。
    w = torch.tensor(weights, device="cuda", dtype=torch.float32)
    # 执行或补充当前语句：model.train()。
    model.train()
    # 将 watch 设为 next(。
    watch = next(
        # 执行或补充当前语句：p。
        p
        # 按 name, p in model.named_parameters() 遍历，逐项执行下面的代码。
        for name, p in model.named_parameters()
        # 检查条件 "q_proj.weight" in name or "SelfAttention.q.weight" in name，成立时进入下面的分支。
        if "q_proj.weight" in name or "SelfAttention.q.weight" in name
    )
    # 按 i in range(n, 3) 遍历，逐项执行下面的代码。
    for i in range(n, 3):
        # 将 start 设为 time.perf_counter()。
        start = time.perf_counter()
        # 按 k in range(i * UPDATES, (i + 1) * UPDATES) 遍历，逐项执行下面的代码。
        for k in range(i * UPDATES, (i + 1) * UPDATES):
            # 执行或补充当前语句：stream, idx, batch = batches[k]。
            stream, idx, batch = batches[k]
            # 执行或补充当前语句：torch.manual_seed(SEED + idx + (10000 if stream == "GV" else 0))。
            torch.manual_seed(SEED + idx + (10000 if stream == "GV" else 0))
            # 执行或补充当前语句：optimizer.zero_grad(set_to_none=True)。
            optimizer.zero_grad(set_to_none=True)
            # 将 initial 设为 watch[:8, :16].detach().clone() if idx == 0 else None。
            initial = watch[:8, :16].detach().clone() if idx == 0 else None
            # 将 total 设为 torch.zeros((), device="cuda")。
            total = torch.zeros((), device="cuda")
            # 按 offset in range(0, len(batch), 4) 遍历，逐项执行下面的代码。
            for offset in range(0, len(batch), 4):
                # 将 group 设为 batch[offset : offset + 4]。
                group = batch[offset : offset + 4]
                # 在受管理的上下文中使用 torch.autocast("cuda", dtype=torch.bfloat16)，退出时自动清理。
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # 将 terms 设为 net.loss(。
                    terms = net.loss(
                        # 执行或补充当前语句：[encoded[j] for j in group], [opts[j] for j in group], [classes[j] for j in group]。
                        [encoded[j] for j in group], [opts[j] for j in group], [classes[j] for j in group]
                    )
                    # 将 loss 设为 terms.dot(w[group]) / normalizer。
                    loss = terms.dot(w[group]) / normalizer
                # 执行或补充当前语句：loss.backward()。
                loss.backward()
                # 根据 loss.detach() 更新 total。
                total += loss.detach()
            # 将 norm 设为 torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)。
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            # 执行或补充当前语句：optimizer.step()。
            optimizer.step()
            # 将 delta 设为 (watch[:8, :16].detach() - initial).abs().max().item() if initial is not None else None。
            delta = (watch[:8, :16].detach() - initial).abs().max().item() if initial is not None else None
            # 检查条件 delta is not None and delta <= 0，成立时进入下面的分支。
            if delta is not None and delta <= 0:
                # 抛出 RuntimeError("No parameter change at first update")，向调用方报告错误。
                raise RuntimeError("No parameter change at first update")
            # 检查条件 k < 3 or (k + 1) % 10 == 0 or (k + 1) % UPDATES == 0，成立时进入下面的分支。
            if k < 3 or (k + 1) % 10 == 0 or (k + 1) % UPDATES == 0:
                # 将 progress 设为 dict(。
                progress = dict(
                    # 将 epoch 设为 i + 1,。
                    epoch=i + 1,
                    # 将 update 设为 k + 1,。
                    update=k + 1,
                    # 将 stream 设为 stream,。
                    stream=stream,
                    # 将 loss 设为 total.item(),。
                    loss=total.item(),
                    # 将 grad_norm 设为 norm.item(),。
                    grad_norm=norm.item(),
                    # 将 parameter_change 设为 delta,。
                    parameter_change=delta,
                    # 将 epoch_elapsed_s 设为 round(time.perf_counter() - start, 2),。
                    epoch_elapsed_s=round(time.perf_counter() - start, 2),
                    # 将 peak_cuda_gib 设为 round(torch.cuda.max_memory_allocated() / 2**30, 3),。
                    peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                )
                # 执行或补充当前语句：workflow_io.write_json_artifact(out / "progress.json", progress)。
                workflow_io.write_json_artifact(out / "progress.json", progress)
                # 输出当前进度或计算结果，便于检查运行过程。
                print(json.dumps(dict(family=family, **progress)), flush=True)
        # 执行或补充当前语句：optimizer.zero_grad(set_to_none=True)。
        optimizer.zero_grad(set_to_none=True)
        # 在受管理的上下文中使用 TemporaryDirectory(dir=out) as tmp，退出时自动清理。
        with TemporaryDirectory(dir=out) as tmp:
            # 将 stage 设为 Path(tmp) / "checkpoint"。
            stage = Path(tmp) / "checkpoint"
            # 执行或补充当前语句：stage.mkdir()。
            stage.mkdir()
            # 执行或补充当前语句：net.save(base, stage / "model")。
            net.save(base, stage / "model")
            # 检查条件 i < 2，成立时进入下面的分支。
            if i < 2:
                # 执行或补充当前语句：torch.save(optimizer.state_dict(), stage / "optimizer.pt")。
                torch.save(optimizer.state_dict(), stage / "optimizer.pt")
            # 将 receipt 设为 dict(。
            receipt = dict(
                # 将 epoch 设为 i + 1,。
                epoch=i + 1,
                # 将 updates 设为 (i + 1) * UPDATES,。
                updates=(i + 1) * UPDATES,
                # 将 weights 设为 workflow_io.digest(stage / "model/model.safetensors"),。
                weights=workflow_io.digest(stage / "model/model.safetensors"),
                # 将 gpu_wall_seconds 设为 time.perf_counter() - start,。
                gpu_wall_seconds=time.perf_counter() - start,
            )
            # 执行或补充当前语句：workflow_io.write_json_artifact(stage / "done.json", receipt)。
            workflow_io.write_json_artifact(stage / "done.json", receipt)
            # 执行或补充当前语句：stage.rename(epochs[i])。
            stage.rename(epochs[i])
    # 执行或补充当前语句：workflow_io.write_json_artifact(out / "train_done.json", workflow_io.read(epochs[-1] / "done.json"))。
    workflow_io.write_json_artifact(out / "train_done.json", workflow_io.read(epochs[-1] / "done.json"))


# 检查条件 __name__ == "__main__"，成立时进入下面的分支。
if __name__ == "__main__":
    # 将 cli 设为 argparse.ArgumentParser(description=__doc__)。
    cli = argparse.ArgumentParser(description=__doc__)
    # 执行或补充当前语句：cli.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")。
    cli.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    # 执行或补充当前语句：cli.add_argument("--family", choices=MODELS, required=True)。
    cli.add_argument("--family", choices=MODELS, required=True)
    # 执行或补充当前语句：cli.add_argument("--base", type=Path, required=True)。
    cli.add_argument("--base", type=Path, required=True)
    # 将 args 设为 cli.parse_args()。
    args = cli.parse_args()
    # 执行或补充当前语句：train(args.work.resolve(), args.family, args.base.resolve())。
    train(args.work.resolve(), args.family, args.base.resolve())
