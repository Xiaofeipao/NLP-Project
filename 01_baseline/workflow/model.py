# Neural model loading, tokenization and G/C/V inference.

"""Native seq2seq scoring for the frozen coordinate G/C/V tasks."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM
from transformers.modeling_outputs import BaseModelOutput

from .io import LABELS, MOVES


# Convert variable-length token lists into a rectangular tensor on the requested device.
def padded(rows, fill, device):
    # Use the longest sequence as the batch width so no real token is removed.
    width = max(map(len, rows))
    # Append the requested fill token to each row, then create a tensor on CPU or GPU.
    return torch.tensor([list(r) + [fill] * (width - len(r)) for r in rows], device=device)


# Load one sequence-to-sequence checkpoint and expose the G, C and V prediction interfaces.
class Network:
    # Load local weights/tokenizer and establish model-specific token conventions.
    def __init__(self, folder, device="cuda"):
        # Normalize the checkpoint location so subsequent file paths are built consistently.
        folder = Path(folder)
        # Restore the encoder-decoder weights and architecture from the local checkpoint directory.
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            # Load only local files and hold model parameters in float32 before mixed-precision execution.
            str(folder), local_files_only=True, dtype=torch.float32
        # Move the loaded parameters to the selected CPU or CUDA device.
        ).to(device)
        # Record the actual parameter device for all subsequently allocated tensors.
        self.device = self.model.device
        # Load the checkpoint-specific text-to-token rules so IDs match the model vocabulary.
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # Disable tokenizer padding because padded() applies the task-specific fill value later.
        self.tok.no_padding()
        # Preserve complete prompts so oversized inputs can be rejected explicitly.
        self.tok.no_truncation()
        # Read architecture settings such as token IDs and model family.
        config = self.model.config
        # Record the padding and end-of-sequence IDs used to construct and score batches.
        self.pad, self.eos = config.pad_token_id, config.eos_token_id
        if config.model_type not in ("bart", "t5"):
            raise ValueError(config.model_type)
        # BART uses an explicit beginning token; the T5 path leaves this field unset.
        self.bos = config.bos_token_id if config.model_type == "bart" else None
        # Read the token that starts the model's decoder sequence.
        first = self.model.generation_config.decoder_start_token_id
        # Build the decoder prefix, adding BART's beginning token after its decoder-start token.
        self.prefix = (first,) + ((self.bos,) if self.bos is not None else ())
        if config.model_type == "t5":
            # Require the unscaled decoder-output convention used by this T5 checkpoint.
            assert not getattr(config, "scale_decoder_outputs", False)
            # Require separate output-projection and shared input-embedding parameters for this T5 checkpoint.
            assert self.model.lm_head.weight is not self.model.shared.weight
        # Take the first content-token ID of each verdict label for five-way V classification.
        self.label_ids = [self.encode_target(x)[0] for x in LABELS]
        if len(set(self.label_ids)) != len(LABELS):
            raise ValueError("Verifier labels share a first content token")
        # Pre-encode all four action strings, including their end token, for G scoring.
        self.moves = [self.encode_target(a) for a in MOVES]

    # Cache up to 512 repeated answer tokenizations.
    @lru_cache(maxsize=512)
    # Encode an answer, validate its special tokens and return the content plus end token.
    def encode_target(self, text):
        # Convert the expected answer into tokenizer IDs, including its special tokens.
        ids = self.tok.encode(text).ids
        # Require an end token and exact text round-trip so targets have the expected representation.
        assert ids[-1] == self.eos and self.tok.decode(ids) == text
        if self.bos is not None:
            assert ids[0] == self.bos
            # Remove BART's beginning token because the decoder prefix supplies it separately.
            ids = ids[1:]
        # Return immutable target IDs so the tokenizer cache can reuse them safely.
        return tuple(ids)

    # Encode input prompts as variable-length token-ID lists and enforce the input limit.
    def encode(self, texts):
        # Encode each prompt independently, keeping variable-length token sequences until batching.
        rows = [r.ids for r in self.tok.encode_batch(texts)]
        # Reject inputs longer than 512 tokens or missing the expected end token.
        if any(len(r) > 512 or r[-1] != self.eos for r in rows):
            raise ValueError("Malformed or oversized prompt")
        # Return the collected rows in their original input order.
        return rows

    # Score candidate target sequences with teacher forcing and return token logits and target IDs.
    def logits(self, inputs, choices):
        # Pad prompt token lists into the encoder input tensor on the model device.
        source = padded(inputs, self.pad, self.device)
        # Mark real input tokens with 1 and padding tokens with 0 for encoder attention.
        mask = source.ne(self.pad).long()
        # Count acceptable target sequences for each input, allowing G to have several correct actions.
        counts = [len(opts) for opts in choices]
        # Flatten answer alternatives and pad targets with -100, which cross-entropy ignores.
        targets = padded([a for opts in choices for a in opts], -100, self.device)
        # Repeat the decoder-start prefix for every expanded answer candidate.
        prefix = source.new_tensor(self.prefix).expand(len(targets), -1)
        # Shift targets right behind the decoder prefix and replace ignored targets with pad tokens.
        decoder = torch.cat((prefix, targets[:, :-1].masked_fill(targets[:, :-1] == -100, self.pad)), dim=1)
        # Use the direct model call when each input has exactly one answer candidate.
        if len(targets) == len(source):
            # Run teacher-forced decoding to obtain a vocabulary score at each target position.
            out = self.model(
                input_ids=source, attention_mask=mask, decoder_input_ids=decoder, use_cache=False
            )
        else:
            # Encode each input once before scoring its multiple answer alternatives.
            enc = self.model.get_encoder()(input_ids=source, attention_mask=mask, return_dict=True)
            # Map each expanded answer back to the input whose encoder state it must reuse.
            owners = source.new_tensor([i for i, n in enumerate(counts) for _ in range(n)])
            # Repeat each input's encoder states for the answer alternatives belonging to that input.
            shared = BaseModelOutput(last_hidden_state=enc.last_hidden_state.index_select(0, owners))
            # Run teacher-forced decoding to obtain a vocabulary score at each target position.
            out = self.model(
                encoder_outputs=shared,
                attention_mask=mask.index_select(0, owners),
                decoder_input_ids=decoder,
                use_cache=False,
            )
        # Remove prefix-only positions so logits align with the target tokens used for scoring.
        return out.logits[:, len(self.prefix) - 1 :], targets

    # Disable autograd bookkeeping for prediction.
    @torch.inference_mode()
    # Return ranked actions for G, generated coordinate text for C, or a selected label for V.
    def predict(self, task, texts):
        result = []
        # Limit inference batches to eight prompts to control GPU memory use.
        for offset in range(0, len(texts), 8):
            # Tokenize the next group of at most eight requests.
            group = self.encode(texts[offset : offset + 8])
            # Use BF16 for eligible operations on CUDA while leaving CPU inference in its normal precision.
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                # Generate text for the coordinate task, whose answer is not a fixed class label.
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
                        # Discard decoder-start tokens before converting generated tokens to answer text.
                        seq = row[len(self.prefix) :]
                        # Decode only the generated content before the first end token, if present.
                        result.append(self.tok.decode(seq[: seq.index(self.eos)] if self.eos in seq else seq))
                # Score only the five allowed verdict labels for the verification task.
                elif task == "V":
                    # Obtain the first decoder-position scores; the one-token dummy target only determines tensor shape.
                    logits, _ = self.logits(group, [[(self.label_ids[0],)]] * len(group))
                    # Select first-position logits for the five V label tokens and compare them in float32.
                    scores = logits[:, 0, self.label_ids].float()
                    # Reject NaN or infinite model scores rather than producing an arbitrary ranking.
                    if not torch.isfinite(scores).all():
                        raise ValueError("Nonfinite verifier scores")
                    # Convert the highest-scoring class index for each prompt to its verdict label.
                    result.extend(LABELS[i] for i in scores.argmax(1).tolist())
                # Score all four complete direction strings for action ranking.
                elif task == "G":
                    # Evaluate all four direction candidates for every G input.
                    logits, tgt = self.logits(group, [self.moves] * len(group))
                    # Sum target-token log probabilities to score each complete action string.
                    scores = -F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none").sum(1)
                    # Reject NaN or infinite model scores rather than producing an arbitrary ranking.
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
