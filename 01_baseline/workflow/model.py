"""Native seq2seq scoring for the frozen coordinate G/C/V tasks."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM
from transformers.modeling_outputs import BaseModelOutput

from .io import LABELS, MOVES


# Pad variable-length token sequences into a batch.
# Make all token sequences in a batch the same length.
# The fill value marks positions that should not contribute real tokens.
def padded(rows, fill, device):
    width = max(map(len, rows))
    return torch.tensor([list(r) + [fill] * (width - len(r)) for r in rows], device=device)


# Keep the Network data and its related operations together.
class Network:
    # Load the frozen model and tokenizer from one checkpoint directory.
    # Prepare the label and move token IDs used by G, C, and V predictions.
    def __init__(self, folder, device="cuda"):
        folder = Path(folder)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(folder), local_files_only=True, dtype=torch.float32
        ).to(device)
        self.device = self.model.device
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        config = self.model.config
        self.pad, self.eos = config.pad_token_id, config.eos_token_id
        if config.model_type not in ("bart", "t5"):
            raise ValueError(config.model_type)
        self.bos = config.bos_token_id if config.model_type == "bart" else None
        first = self.model.generation_config.decoder_start_token_id
        self.prefix = (first,) + ((self.bos,) if self.bos is not None else ())
        if config.model_type == "t5":
            assert not getattr(config, "scale_decoder_outputs", False)
            assert self.model.lm_head.weight is not self.model.shared.weight
        self.label_ids = [self.encode_target(x)[0] for x in LABELS]
        if len(set(self.label_ids)) != len(LABELS):
            raise ValueError("Verifier labels share a first content token")
        self.moves = [self.encode_target(a) for a in MOVES]

    @lru_cache(maxsize=512)
    # Encode an expected answer as model tokens.
    # Turn an expected output string into tokens, including its end token.
    # The check rejects strings that would not round-trip through this tokenizer.
    def encode_target(self, text):
        ids = self.tok.encode(text).ids
        # Keep predictions aligned with the cases they came from.
        assert ids[-1] == self.eos and self.tok.decode(ids) == text
        if self.bos is not None:
            # Keep predictions aligned with the cases they came from.
            assert ids[0] == self.bos
            ids = ids[1:]
        return tuple(ids)

    # Encode input prompts for a model batch.
    # Tokenize the prompts and pad them into a model batch.
    # The returned tensors are ready for the selected device.
    def encode(self, texts):
        rows = [r.ids for r in self.tok.encode_batch(texts)]
        if any(len(r) > 512 or r[-1] != self.eos for r in rows):
            raise ValueError("Malformed or oversized prompt")
        return rows

    # Get the model scores used to train on the target answers.
    # Run teacher-forced decoding on candidate answers.
    # Training uses these token scores to calculate sequence and verdict losses.
    def logits(self, inputs, choices):
        source = padded(inputs, self.pad, self.device)
        mask = source.ne(self.pad).long()
        counts = [len(opts) for opts in choices]
        targets = padded([a for opts in choices for a in opts], -100, self.device)
        prefix = source.new_tensor(self.prefix).expand(len(targets), -1)
        decoder = torch.cat((prefix, targets[:, :-1].masked_fill(targets[:, :-1] == -100, self.pad)), dim=1)
        if len(targets) == len(source):
            out = self.model(
                input_ids=source, attention_mask=mask, decoder_input_ids=decoder, use_cache=False
            )
        else:
            enc = self.model.get_encoder()(input_ids=source, attention_mask=mask, return_dict=True)
            owners = source.new_tensor([i for i, n in enumerate(counts) for _ in range(n)])
            shared = BaseModelOutput(last_hidden_state=enc.last_hidden_state.index_select(0, owners))
            out = self.model(
                encoder_outputs=shared,
                attention_mask=mask.index_select(0, owners),
                decoder_input_ids=decoder,
                use_cache=False,
            )
        return out.logits[:, len(self.prefix) - 1 :], targets

    @torch.inference_mode()
    # Run the model for a G, C, or V request.
    # For G, rank the four possible moves; for C, generate a coordinate; for V, choose a verdict label.
    # Keep outputs in the same order as the input prompts so the batch runner can match them back to cases.
    def predict(self, task, texts):
        result = []
        for offset in range(0, len(texts), 8):
            group = self.encode(texts[offset : offset + 8])
            # Run the forward pass in BF16 to match the GPU training setup.
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                if task == "C":
                    ids = padded(group, self.pad, self.device)
                    # Give BART its fixed BOS up front. Both families have 32 content-token slots.
                    prefix = ids.new_tensor(self.prefix).expand(len(ids), -1).contiguous()
                    raw = self.model.generate(
                        input_ids=ids,
                        attention_mask=ids.ne(self.pad).long(),
                        decoder_input_ids=prefix,
                        max_new_tokens=32,
                        num_beams=1,
                        do_sample=False,
                        no_repeat_ngram_size=0,
                        early_stopping=False,
                        use_cache=True,
                    )
                    for row in raw.tolist():
                        assert tuple(row[: len(self.prefix)]) == self.prefix
                        seq = row[len(self.prefix) :]
                        result.append(self.tok.decode(seq[: seq.index(self.eos)] if self.eos in seq else seq))
                # Try this alternative only if the earlier case did not apply.
                elif task == "V":
                    logits, _ = self.logits(group, [[(self.label_ids[0],)]] * len(group))
                    scores = logits[:, 0, self.label_ids].float()
                    if not torch.isfinite(scores).all():
                        raise ValueError("Nonfinite verifier scores")
                    result.extend(LABELS[i] for i in scores.argmax(1).tolist())
                # Try this alternative only if the earlier case did not apply.
                elif task == "G":
                    logits, tgt = self.logits(group, [self.moves] * len(group))
                    scores = -F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").sum(1)
                    if not torch.isfinite(scores).all():
                        raise ValueError("Nonfinite generator scores")
                    result.extend(
                        [MOVES[i] for i in ranks]
                        for ranks in scores.reshape(-1, 4)
                        .argsort(dim=1, descending=True, stable=True)
                        .tolist()
                    )
                else:
                    raise ValueError(task)
        return result
