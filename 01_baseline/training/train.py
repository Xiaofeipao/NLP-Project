"""Full-parameter uniform G/C/V workflow_io. Train only on the registered prompt/target file."""

import argparse
from collections import Counter
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from torch.nn import functional as F

from ..workflow.model import Network
from .recipe import LABELS, MODELS, ROOT, SEED, UPDATES, workflow_io, schedule


# Keep the TrainingNetwork data and its related operations together.
class TrainingNetwork(Network):
    # Measure how far the model output is from the training answer.
    # G and C learn from whole answer sequences; V learns from its label token.
    # The function returns one loss per example so the fixed schedule can weight them later.
    def loss(self, inputs, choices, classes):
        # Score every allowed target sequence before combining alternatives.
        logits, targets = self.logits(inputs, choices)
        counts = [len(c) for c in choices]
        seq, nseq, ver, gold = [], [], [], []
        offset = 0
        for n, cls in zip(counts, classes, strict=True):
            # G and C use sequence loss; their examples have no V class index.
            if cls is None:
                seq.extend(range(offset, offset + n))
                nseq.append(n)
            else:
                assert n == 1
                ver.append(offset)
                gold.append(cls)
            offset += n
        sequence_loss = verdict_loss = iter(())
        # Sum token losses for each candidate answer and combine accepted answers with log-sum-exp.
        if seq:
            lp = -F.cross_entropy(logits[seq].float().transpose(1, 2), targets[seq], reduction="none").sum(
                dim=1
            )
            sequence_loss = iter([-part.logsumexp(0) for part in lp.split(nseq)])
        # V is a five-way classification task, so score its first label token directly.
        if ver:
            scores = logits[ver, 0][:, self.label_ids].float()
            verdict_loss = iter(F.cross_entropy(scores, targets.new_tensor(gold), reduction="none").unbind())
        return torch.stack([next(sequence_loss) if cls is None else next(verdict_loss) for cls in classes])

    # Save model weights and tokenizer files as a reloadable checkpoint.
    # Save the trained network together with the tokenizer needed to read its inputs.
    # For T5, write the untied-output settings so a reload uses the same model layout.
    def save(self, base, folder):
        self.model.save_pretrained(folder)
        if self.model.config.model_type == "t5":
            config = workflow_io.read(folder / "config.json")
            config.update(tie_word_embeddings=False, scale_decoder_outputs=False)
            # Save config.json so the result can be checked or reused.
            workflow_io.write_json_artifact(folder / "config.json", config)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "spiece.model",
            "merges.txt",
            "vocab.json",
            "added_tokens.json",
        ):
            if (base / name).exists():
                shutil.copyfile(base / name, folder / name)


# Train the model using the fixed data and update schedule.
# Check the data, base weights, tokenizer, and GPU before doing any updates.
# Resume only complete verified epochs; save each new epoch with a receipt and weight hash.
def train(work, family, base):
    freeze = workflow_io.read(work / "data/protocol.json")
    path = ROOT / "data/coordinate_gcv_review/train.jsonl"
    source = freeze["training_sources"]["full"]
    _, revision, base_hash, tok_hash = MODELS[family]
    if (
        workflow_io.digest(path) != source
        or workflow_io.digest(base / "model.safetensors") != base_hash
        or workflow_io.digest(base / "tokenizer.json") != tok_hash
        or (base / "upstream_revision.txt").read_text().strip() != revision
    ):
        raise ValueError("Training inputs or pretrained weights changed")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        # This training recipe requires the recorded CUDA hardware support.
        raise RuntimeError("The registered training recipe needs a BF16 CUDA GPU")
    out = work / "runs/expanded" / family
    # Create the output directory if it is missing.
    out.mkdir(parents=True, exist_ok=True)
    rows = workflow_io.rows_at(path)
    # The registered corpus must contain exactly 36,800 G/C/V examples.
    assert len(rows) == 36800
    ids = work / "data/state_ids.json"
    if (
        workflow_io.digest(ids) != freeze["states_sha256"]
        or freeze["quota"]["unit"] != "source state"
        or len(set(r["case"] for r in rows)) != 4000
        or set(workflow_io.read(ids)) != {r["case"] for r in rows}
    ):
        raise ValueError("Training rows do not match the registered 4,000 source states")
    # Freeze both example order and task weights before training starts.
    batches, weights, normalizer = schedule(rows)
    batch_hash = hashlib.sha256(
        json.dumps([b for _, _, b in batches], separators=(",", ":")).encode()
    ).hexdigest()
    seen = Counter(i for _, _, batch in batches for i in batch)
    assert all(seen[i] == (1 if r["task"] == "C" else 2) for i, r in enumerate(rows))

    epochs = [out / f"epoch{i}" for i in range(1, 4)]
    n = sum(d.exists() for d in epochs)
    if [d.exists() for d in epochs] != [i < n for i in range(3)]:
        # Reject a missing, incomplete, or mismatched model checkpoint.
        raise ValueError("Checkpoint gap")
    for i, d in enumerate(epochs[:n], 1):
        receipt = workflow_io.read(d / "done.json")
        # Stop if the file no longer matches the frozen version.
        if receipt["updates"] != i * UPDATES or workflow_io.digest(d / "model/model.safetensors") != receipt["weights"]:
            # Reject a missing, incomplete, or mismatched model checkpoint.
            raise ValueError("Invalid resumable checkpoint")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    # Load the saved model for this run.
    net = TrainingNetwork(epochs[n - 1] / "model" if n else base)
    model = net.model
    # Check that every model parameter can receive a training update.
    assert all(p.requires_grad for p in model.parameters())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    encoded = net.encode([r["text"] for r in rows])
    settings = dict(
        family=family,
        tier="expanded",
        seed=SEED,
        lr=1e-4,
        weight_decay=0.01,
        clip=1.0,
        microbatch=4,
        denominator=normalizer,
        updates=len(batches),
        pretrained_sha256=base_hash,
        revision=revision,
        tokenizer_sha256=tok_hash,
        training_sha256=source,
        order_sha256=batch_hash,
        parameters=sum(p.numel() for p in model.parameters()),
        rows=len(rows),
        presentations=dict(Counter(rows[i]["task"] for _, _, b in batches for i in b)),
        V_first_ids=dict(zip(LABELS, net.label_ids, strict=True)),
        decoder_prefix=list(net.prefix),
        longest_input=max(map(len, encoded)),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    if (out / "settings.json").exists() and workflow_io.read(out / "settings.json") != settings:
        raise ValueError("Resume settings differ")
    # Record the exact settings so a resumed run cannot silently change them.
    workflow_io.write_json_artifact(out / "settings.json", settings)
    opts, classes = [], []
    for row in rows:
        cls = LABELS.index(row["answers"][0]) if row["task"] == "V" else None
        classes.append(cls)
        opts.append([(net.label_ids[cls],)] if cls is not None else [net.encode_target(s) for s in row["answers"]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    if 0 < n < 3:
        optimizer.load_state_dict(
            torch.load(epochs[n - 1] / "optimizer.pt", map_location="cpu", weights_only=True)
        )
    w = torch.tensor(weights, device="cuda", dtype=torch.float32)
    # Switch the model to training mode.
    model.train()
    watch = next(
        p
        for name, p in model.named_parameters()
        if "q_proj.weight" in name or "SelfAttention.q.weight" in name
    )
    # Resume from the first missing epoch and train until all three epochs exist.
    for i in range(n, 3):
        start = time.perf_counter()
        for k in range(i * UPDATES, (i + 1) * UPDATES):
            stream, idx, batch = batches[k]
            torch.manual_seed(SEED + idx + (10000 if stream == "GV" else 0))
            optimizer.zero_grad(set_to_none=True)
            initial = watch[:8, :16].detach().clone() if idx == 0 else None
            total = torch.zeros((), device="cuda")
            # Split one update into microbatches of four to fit GPU memory.
            for offset in range(0, len(batch), 4):
                group = batch[offset : offset + 4]
                # Run the forward pass in BF16 to match the GPU training setup.
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = net.loss(
                        [encoded[j] for j in group], [opts[j] for j in group], [classes[j] for j in group]
                    )
                    # Weight each example's loss, then scale the update by the fixed denominator.
                    loss = terms.dot(w[group]) / normalizer
                # Accumulate gradients across the microbatches of this update.
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            # Apply one optimizer update after all microbatches have contributed.
            optimizer.step()
            delta = (watch[:8, :16].detach() - initial).abs().max().item() if initial is not None else None
            if delta is not None and delta <= 0:
                raise RuntimeError("No parameter change at first update")
            if k < 3 or (k + 1) % 10 == 0 or (k + 1) % UPDATES == 0:
                progress = dict(
                    epoch=i + 1,
                    update=k + 1,
                    stream=stream,
                    loss=total.item(),
                    grad_norm=norm.item(),
                    parameter_change=delta,
                    epoch_elapsed_s=round(time.perf_counter() - start, 2),
                    peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                )
                # Save live loss and GPU usage so a long training run can be inspected.
                workflow_io.write_json_artifact(out / "progress.json", progress)
                # Show progress so the run can be checked while it is working.
                print(json.dumps(dict(family=family, **progress)), flush=True)
        optimizer.zero_grad(set_to_none=True)
        # Stage files here until the full checkpoint or comparison is ready.
        with TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp) / "checkpoint"
            # Create the output directory if it is missing.
            stage.mkdir()
            net.save(base, stage / "model")
            if i < 2:
                torch.save(optimizer.state_dict(), stage / "optimizer.pt")
            receipt = dict(
                epoch=i + 1,
                updates=(i + 1) * UPDATES,
                weights=workflow_io.digest(stage / "model/model.safetensors"),
                gpu_wall_seconds=time.perf_counter() - start,
            )
            # Save a completion receipt that later runs can verify.
            workflow_io.write_json_artifact(stage / "done.json", receipt)
            # Publish the finished epoch only after its weights and receipt have been written.
            stage.rename(epochs[i])
    # Save a completion receipt that later runs can verify.
    workflow_io.write_json_artifact(out / "train_done.json", workflow_io.read(epochs[-1] / "done.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    cli.add_argument("--family", choices=MODELS, required=True)
    cli.add_argument("--base", type=Path, required=True)
    args = cli.parse_args()
    train(args.work.resolve(), args.family, args.base.resolve())
