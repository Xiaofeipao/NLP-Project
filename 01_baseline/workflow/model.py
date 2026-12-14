"""Native seq2seq scoring for the frozen coordinate G/C/V tasks."""

# 从 functools 导入 lru_cache，供当前模块使用。
from functools import lru_cache
# 从 pathlib 导入 Path，供当前模块使用。
from pathlib import Path

# 导入 torch，供后续代码调用。
import torch
# 从 torch.nn 导入 functional as F，供当前模块使用。
from torch.nn import functional as F
# 从 tokenizers 导入 Tokenizer，供当前模块使用。
from tokenizers import Tokenizer
# 从 transformers 导入 AutoModelForSeq2SeqLM，供当前模块使用。
from transformers import AutoModelForSeq2SeqLM
# 从 transformers.modeling_outputs 导入 BaseModelOutput，供当前模块使用。
from transformers.modeling_outputs import BaseModelOutput

# 从 .io 导入 LABELS, MOVES，供当前模块使用。
from .io import LABELS, MOVES


# 定义 padded 函数：封装当前模块的一个处理步骤。
def padded(rows, fill, device):
    # 将 width 设为 max(map(len, rows))。
    width = max(map(len, rows))
    # 把 torch.tensor([list(r) + [fill] * (width - len(r)) for r in rows], device=device) 作为当前函数的结果返回。
    return torch.tensor([list(r) + [fill] * (width - len(r)) for r in rows], device=device)


# 定义 Network 类，封装相关状态和操作。
class Network:
    # 定义 __init__ 函数：封装当前模块的一个处理步骤。
    def __init__(self, folder, device="cuda"):
        # 将 folder 设为 Path(folder)。
        folder = Path(folder)
        # 开始调用或定义 self.model = AutoModelForSeq2SeqLM.from_pretrained，参数在后续行给出。
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            # 执行或补充当前语句：str(folder), local_files_only=True, dtype=torch.float32。
            str(folder), local_files_only=True, dtype=torch.float32
        ).to(device)
        # 执行或补充当前语句：self.device = self.model.device。
        self.device = self.model.device
        # 执行或补充当前语句：self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))。
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # 执行或补充当前语句：self.tok.no_padding()。
        self.tok.no_padding()
        # 执行或补充当前语句：self.tok.no_truncation()。
        self.tok.no_truncation()
        # 将 config 设为 self.model.config。
        config = self.model.config
        # 执行或补充当前语句：self.pad, self.eos = config.pad_token_id, config.eos_token_id。
        self.pad, self.eos = config.pad_token_id, config.eos_token_id
        # 检查条件 config.model_type not in ("bart", "t5")，成立时进入下面的分支。
        if config.model_type not in ("bart", "t5"):
            # 抛出 ValueError(config.model_type)，向调用方报告错误。
            raise ValueError(config.model_type)
        # 执行或补充当前语句：self.bos = config.bos_token_id if config.model_type == "bart" else None。
        self.bos = config.bos_token_id if config.model_type == "bart" else None
        # 将 first 设为 self.model.generation_config.decoder_start_token_id。
        first = self.model.generation_config.decoder_start_token_id
        # 执行或补充当前语句：self.prefix = (first,) + ((self.bos,) if self.bos is not None else ())。
        self.prefix = (first,) + ((self.bos,) if self.bos is not None else ())
        # 检查条件 config.model_type == "t5"，成立时进入下面的分支。
        if config.model_type == "t5":
            # 断言 not getattr(config, "scale_decoder_outputs", False)；不成立时立即停止，防止使用不符条件的数据。
            assert not getattr(config, "scale_decoder_outputs", False)
            # 断言 self.model.lm_head.weight is not self.model.shared.weight；不成立时立即停止，防止使用不符条件的数据。
            assert self.model.lm_head.weight is not self.model.shared.weight
        # 执行或补充当前语句：self.label_ids = [self.encode_target(x)[0] for x in LABELS]。
        self.label_ids = [self.encode_target(x)[0] for x in LABELS]
        # 检查条件 len(set(self.label_ids)) != len(LABELS)，成立时进入下面的分支。
        if len(set(self.label_ids)) != len(LABELS):
            # 抛出 ValueError("Verifier labels share a first content token")，向调用方报告错误。
            raise ValueError("Verifier labels share a first content token")
        # 执行或补充当前语句：self.moves = [self.encode_target(a) for a in MOVES]。
        self.moves = [self.encode_target(a) for a in MOVES]

    # 为下面的定义应用 lru_cache(maxsize=512) 装饰器。
    @lru_cache(maxsize=512)
    # 定义 encode_target 函数：封装当前模块的一个处理步骤。
    def encode_target(self, text):
        # 将 ids 设为 self.tok.encode(text).ids。
        ids = self.tok.encode(text).ids
        # 断言 ids[-1] == self.eos and self.tok.decode(ids) == text；不成立时立即停止，防止使用不符条件的数据。
        assert ids[-1] == self.eos and self.tok.decode(ids) == text
        # 检查条件 self.bos is not None，成立时进入下面的分支。
        if self.bos is not None:
            # 断言 ids[0] == self.bos；不成立时立即停止，防止使用不符条件的数据。
            assert ids[0] == self.bos
            # 将 ids 设为 ids[1:]。
            ids = ids[1:]
        # 把 tuple(ids) 作为当前函数的结果返回。
        return tuple(ids)

    # 定义 encode 函数：封装当前模块的一个处理步骤。
    def encode(self, texts):
        # 将 rows 设为 [r.ids for r in self.tok.encode_batch(texts)]。
        rows = [r.ids for r in self.tok.encode_batch(texts)]
        # 检查条件 any(len(r) > 512 or r[-1] != self.eos for r in rows)，成立时进入下面的分支。
        if any(len(r) > 512 or r[-1] != self.eos for r in rows):
            # 抛出 ValueError("Malformed or oversized prompt")，向调用方报告错误。
            raise ValueError("Malformed or oversized prompt")
        # 把 rows 作为当前函数的结果返回。
        return rows

    # 定义 logits 函数：封装当前模块的一个处理步骤。
    def logits(self, inputs, choices):
        # 将 source 设为 padded(inputs, self.pad, self.device)。
        source = padded(inputs, self.pad, self.device)
        # 将 mask 设为 source.ne(self.pad).long()。
        mask = source.ne(self.pad).long()
        # 将 counts 设为 [len(opts) for opts in choices]。
        counts = [len(opts) for opts in choices]
        # 将 targets 设为 padded([a for opts in choices for a in opts], -100, self.device)。
        targets = padded([a for opts in choices for a in opts], -100, self.device)
        # 将 prefix 设为 source.new_tensor(self.prefix).expand(len(targets), -1)。
        prefix = source.new_tensor(self.prefix).expand(len(targets), -1)
        # 将 decoder 设为 torch.cat((prefix, targets[:, :-1].masked_fill(targets[:, :-1] == -100, self.pad)), dim=1)。
        decoder = torch.cat((prefix, targets[:, :-1].masked_fill(targets[:, :-1] == -100, self.pad)), dim=1)
        # 检查条件 len(targets) == len(source)，成立时进入下面的分支。
        if len(targets) == len(source):
            # 将 out 设为 self.model(。
            out = self.model(
                # 将 input_ids 设为 source, attention_mask=mask, decoder_input_ids=decoder, use_cache=False。
                input_ids=source, attention_mask=mask, decoder_input_ids=decoder, use_cache=False
            )
        # 执行前面条件均不成立时的分支。
        else:
            # 将 enc 设为 self.model.get_encoder()(input_ids=source, attention_mask=mask, return_dict=True)。
            enc = self.model.get_encoder()(input_ids=source, attention_mask=mask, return_dict=True)
            # 将 owners 设为 source.new_tensor([i for i, n in enumerate(counts) for _ in range(n)])。
            owners = source.new_tensor([i for i, n in enumerate(counts) for _ in range(n)])
            # 将 shared 设为 BaseModelOutput(last_hidden_state=enc.last_hidden_state.index_select(0, owners))。
            shared = BaseModelOutput(last_hidden_state=enc.last_hidden_state.index_select(0, owners))
            # 将 out 设为 self.model(。
            out = self.model(
                # 将 encoder_outputs 设为 shared,。
                encoder_outputs=shared,
                # 将 attention_mask 设为 mask.index_select(0, owners),。
                attention_mask=mask.index_select(0, owners),
                # 将 decoder_input_ids 设为 decoder,。
                decoder_input_ids=decoder,
                # 将 use_cache 设为 False,。
                use_cache=False,
            )
        # 把 out.logits[:, len(self.prefix) - 1 :], targets 作为当前函数的结果返回。
        return out.logits[:, len(self.prefix) - 1 :], targets

    # 为下面的定义应用 torch.inference_mode() 装饰器。
    @torch.inference_mode()
    # 定义 predict 函数：按 G、C、V 任务生成模型预测。
    def predict(self, task, texts):
        # 将 result 设为 []。
        result = []
        # 按 offset in range(0, len(texts), 8) 遍历，逐项执行下面的代码。
        for offset in range(0, len(texts), 8):
            # 将 group 设为 self.encode(texts[offset : offset + 8])。
            group = self.encode(texts[offset : offset + 8])
            # 在受管理的上下文中使用 torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")，退出时自动清理。
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                # 检查条件 task == "C"，成立时进入下面的分支。
                if task == "C":
                    # 将 ids 设为 padded(group, self.pad, self.device)。
                    ids = padded(group, self.pad, self.device)
                    # Give BART its fixed BOS up front. Both families have 32 content-token slots.
                    # 将 prefix 设为 ids.new_tensor(self.prefix).expand(len(ids), -1).contiguous()。
                    prefix = ids.new_tensor(self.prefix).expand(len(ids), -1).contiguous()
                    # 将 raw 设为 self.model.generate(。
                    raw = self.model.generate(
                        # 将 input_ids 设为 ids,。
                        input_ids=ids,
                        # 将 attention_mask 设为 ids.ne(self.pad).long(),。
                        attention_mask=ids.ne(self.pad).long(),
                        # 将 decoder_input_ids 设为 prefix,。
                        decoder_input_ids=prefix,
                        # 将 max_new_tokens 设为 32,。
                        max_new_tokens=32,
                        # 将 num_beams 设为 1,。
                        num_beams=1,
                        # 将 do_sample 设为 False,。
                        do_sample=False,
                        # 将 no_repeat_ngram_size 设为 0,。
                        no_repeat_ngram_size=0,
                        # 将 early_stopping 设为 False,。
                        early_stopping=False,
                        # 将 use_cache 设为 True,。
                        use_cache=True,
                    )
                    # 按 row in raw.tolist() 遍历，逐项执行下面的代码。
                    for row in raw.tolist():
                        # 断言 tuple(row[: len(self.prefix)]) == self.prefix；不成立时立即停止，防止使用不符条件的数据。
                        assert tuple(row[: len(self.prefix)]) == self.prefix
                        # 将 seq 设为 row[len(self.prefix) :]。
                        seq = row[len(self.prefix) :]
                        # 执行或补充当前语句：result.append(self.tok.decode(seq[: seq.index(self.eos)] if self.eos in seq else seq))。
                        result.append(self.tok.decode(seq[: seq.index(self.eos)] if self.eos in seq else seq))
                # 前一条件不成立时，再检查 task == "V"。
                elif task == "V":
                    # 执行或补充当前语句：logits, _ = self.logits(group, [[(self.label_ids[0],)]] * len(group))。
                    logits, _ = self.logits(group, [[(self.label_ids[0],)]] * len(group))
                    # 将 scores 设为 logits[:, 0, self.label_ids].float()。
                    scores = logits[:, 0, self.label_ids].float()
                    # 检查条件 not torch.isfinite(scores).all()，成立时进入下面的分支。
                    if not torch.isfinite(scores).all():
                        # 抛出 ValueError("Nonfinite verifier scores")，向调用方报告错误。
                        raise ValueError("Nonfinite verifier scores")
                    # 执行或补充当前语句：result.extend(LABELS[i] for i in scores.argmax(1).tolist())。
                    result.extend(LABELS[i] for i in scores.argmax(1).tolist())
                # 前一条件不成立时，再检查 task == "G"。
                elif task == "G":
                    # 执行或补充当前语句：logits, tgt = self.logits(group, [self.moves] * len(group))。
                    logits, tgt = self.logits(group, [self.moves] * len(group))
                    # 将 scores 设为 -F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").sum(1)。
                    scores = -F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").sum(1)
                    # 检查条件 not torch.isfinite(scores).all()，成立时进入下面的分支。
                    if not torch.isfinite(scores).all():
                        # 抛出 ValueError("Nonfinite generator scores")，向调用方报告错误。
                        raise ValueError("Nonfinite generator scores")
                    # 开始调用或定义 result.extend，参数在后续行给出。
                    result.extend(
                        # 执行或补充当前语句：[MOVES[i] for i in ranks]。
                        [MOVES[i] for i in ranks]
                        # 按 ranks in scores.reshape(-1, 4) 遍历，逐项执行下面的代码。
                        for ranks in scores.reshape(-1, 4)
                        # 执行或补充当前语句：.argsort(dim=1, descending=True, stable=True)。
                        .argsort(dim=1, descending=True, stable=True)
                        # 执行或补充当前语句：.tolist()。
                        .tolist()
                    )
                # 执行前面条件均不成立时的分支。
                else:
                    # 抛出 ValueError(task)，向调用方报告错误。
                    raise ValueError(task)
        # 把 result 作为当前函数的结果返回。
        return result
