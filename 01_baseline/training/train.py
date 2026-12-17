# Frozen multitask fine-tuning with checkpoint validation and resumable updates.

"""Full-parameter G/C/V training. Train only on the registered prompt/target file."""

import argparse
from collections import Counter
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import time

# Default to offline model access so training uses the supplied local checkpoint.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Disable tokenizer worker parallelism to keep this process's resource use controlled.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from torch.nn import functional as F

from ..workflow.model import Network
from .recipe import LABELS, MODELS, ROOT, SEED, UPDATES, workflow_io, schedule


# Extend the inference network with task-specific training losses and checkpoint export.
class TrainingNetwork(Network):
    # Return one training loss per example, combining acceptable G/C answers or classifying V labels.
    def loss(self, inputs, choices, classes):
        # Score every allowed target sequence before separating sequence tasks from V classification.
        logits, targets = self.logits(inputs, choices)
        # Record how many acceptable target sequences belong to each training example.
        counts = [len(c) for c in choices]
        # Collect G/C answer indices, their group sizes, V answer indices and V class targets.
        seq, nseq, ver, gold = [], [], [], []
        # Track the first flattened answer index belonging to the current example.
        offset = 0
        for n, cls in zip(counts, classes, strict=True):
            # Treat examples without a V class index as G/C sequence-learning examples.
            if cls is None:
                # Select all acceptable answer rows belonging to this G/C example.
                seq.extend(range(offset, offset + n))
                # Remember the answer-group size needed to combine alternatives for this example.
                nseq.append(n)
            else:
                assert n == 1
                # Select the single answer row used for this V classification example.
                ver.append(offset)
                # Record the correct V class index in the same order as its score row.
                gold.append(cls)
            # Advance the flattened answer index past this example's alternatives.
            offset += n
        # Initialize empty loss streams for batches that omit one of the task groups.
        sequence_loss = verdict_loss = iter(())
        if seq:
            # Compute each G/C answer's log probability by summing its token log probabilities.
            lp = -F.cross_entropy(logits[seq].float().transpose(1, 2), targets[seq], reduction="none").sum(
                dim=1
            )
            # For each G/C example, sum probabilities of acceptable answers before taking negative log.
            sequence_loss = iter([-part.logsumexp(0) for part in lp.split(nseq)])
        if ver:
            # Select the first-token score of each V label for the V examples only.
            scores = logits[ver, 0][:, self.label_ids].float()
            # Compute one five-class cross-entropy loss per V example and expose it in order.
            verdict_loss = iter(F.cross_entropy(scores, targets.new_tensor(gold), reduction="none").unbind())
        # Restore original example order when combining G/C losses and V losses into one tensor.
        return torch.stack([next(sequence_loss) if cls is None else next(verdict_loss) for cls in classes])

    # Export model weights, configuration and available tokenizer files for later reload.
    def save(self, base, folder):
        # Write weights and architecture configuration in the reloadable Transformers format.
        self.model.save_pretrained(folder)
        if self.model.config.model_type == "t5":
            config = workflow_io.read(folder / "config.json")
            # Preserve the separate T5 output head and unscaled decoder convention after reload.
            config.update(tie_word_embeddings=False, scale_decoder_outputs=False)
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


# Validate frozen inputs, train or resume 375 updates, and save verified epoch checkpoints.
def train(work, family, base):
    # Load the frozen data hashes, training budget and evaluation rules for this run.
    freeze = workflow_io.read(work / "data/protocol.json")
    path = ROOT / "01_baseline/training/data/train.jsonl"
    # Read the registered training-corpus hash for input verification.
    source = freeze["training_sources"]["full"]
    # Unpack the pinned upstream revision and the expected base-weight and tokenizer fingerprints.
    _, revision, base_hash, tok_hash = MODELS[family]
    if (
        workflow_io.digest(path) != source
        or workflow_io.digest(base / "model.safetensors") != base_hash
        or workflow_io.digest(base / "tokenizer.json") != tok_hash
        or (base / "upstream_revision.txt").read_text().strip() != revision
    ):
        raise ValueError("Training inputs or pretrained weights changed")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The registered training recipe needs a BF16 CUDA GPU")
    out = work / "runs/expanded" / family
    out.mkdir(parents=True, exist_ok=True)
    rows = workflow_io.rows_at(path)
    assert len(rows) == 36800
    ids = work / "data/state_ids.json"
    if (
        workflow_io.digest(ids) != freeze["states_sha256"]
        or freeze["quota"]["unit"] != "source state"
        or len(set(r["case"] for r in rows)) != 4000
        or set(workflow_io.read(ids)) != {r["case"] for r in rows}
    ):
        raise ValueError("Training rows do not match the registered 4,000 source states")
    # Construct the deterministic update batches, per-example weights and normalization factor.
    batches, weights, normalizer = schedule(rows)
    # Fingerprint the complete scheduled row-index order to detect training-order changes.
    batch_hash = hashlib.sha256(
        json.dumps([b for _, _, b in batches], separators=(",", ":")).encode()
    ).hexdigest()
    # Count how often each training row appears across the planned updates.
    seen = Counter(i for _, _, batch in batches for i in batch)
    assert all(seen[i] == (1 if r["task"] == "C" else 2) for i, r in enumerate(rows))

    # List the three checkpoint directories representing 125-update intervals.
    epochs = [out / f"epoch{i}" for i in range(1, 4)]
    # Count completed checkpoint intervals to determine where training can resume.
    n = sum(d.exists() for d in epochs)
    if [d.exists() for d in epochs] != [i < n for i in range(3)]:
        raise ValueError("Checkpoint gap")
    for i, d in enumerate(epochs[:n], 1):
        receipt = workflow_io.read(d / "done.json")
        if receipt["updates"] != i * UPDATES or workflow_io.digest(d / "model/model.safetensors") != receipt["weights"]:
            raise ValueError("Invalid resumable checkpoint")
    # Limit PyTorch CPU computation to two threads for the recorded evaluation/training setup.
    torch.set_num_threads(2)
    # Use the configured high-precision float32 matrix multiplication policy.
    torch.set_float32_matmul_precision("high")
    # Initialize PyTorch randomness with the frozen training seed.
    torch.manual_seed(SEED)
    # Resume from the last complete epoch model, or start from the pretrained base checkpoint.
    net = TrainingNetwork(epochs[n - 1] / "model" if n else base)
    # Keep a local reference to the trainable Transformer model.
    model = net.model
    assert all(p.requires_grad for p in model.parameters())
    # Recompute intermediate activations during backward passes to reduce training memory.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Disable decoder key/value caching during training with gradient checkpointing.
    model.config.use_cache = False
    # Tokenize all training prompts once before entering the update loops.
    encoded = net.encode([r["text"] for r in rows])
    # Record all training settings and provenance needed to validate a later resume.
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
    workflow_io.write_json_artifact(out / "settings.json", settings)
    # Prepare answer alternatives and V class indices in training-row order.
    opts, classes = [], []
    for row in rows:
        # Assign a class index only to V examples; G/C retain sequence targets.
        cls = LABELS.index(row["answers"][0]) if row["task"] == "V" else None
        classes.append(cls)
        opts.append([(net.label_ids[cls],)] if cls is not None else [net.encode_target(s) for s in row["answers"]])
    # Optimize all parameters with the frozen AdamW learning rate and weight decay.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    if 0 < n < 3:
        optimizer.load_state_dict(
            torch.load(epochs[n - 1] / "optimizer.pt", map_location="cpu", weights_only=True)
        )
    w = torch.tensor(weights, device="cuda", dtype=torch.float32)
    # Enable training behavior such as dropout while calculating parameter updates.
    model.train()
    # Select an attention-weight matrix whose change can confirm that optimization actually occurs.
    watch = next(
        p
        for name, p in model.named_parameters()
        if "q_proj.weight" in name or "SelfAttention.q.weight" in name
    )
    # Continue with the first missing checkpoint interval until all 375 updates are complete.
    for i in range(n, 3):
        start = time.perf_counter()
        # Process the next 125 scheduled optimizer updates in their recorded order.
        for k in range(i * UPDATES, (i + 1) * UPDATES):
            # Read the task stream, stream-local index and example indices for this update.
            stream, idx, batch = batches[k]
            torch.manual_seed(SEED + idx + (10000 if stream == "GV" else 0))
            # Clear gradients so the next scheduled update does not reuse previous gradients.
            optimizer.zero_grad(set_to_none=True)
            # Snapshot a small parameter slice for the first-update change check.
            initial = watch[:8, :16].detach().clone() if idx == 0 else None
            total = torch.zeros((), device="cuda")
            # Split this update into microbatches of four examples to fit GPU memory.
            for offset in range(0, len(batch), 4):
                # Select the example indices for the current microbatch.
                group = batch[offset : offset + 4]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = net.loss(
                        [encoded[j] for j in group], [opts[j] for j in group], [classes[j] for j in group]
                    )
                    # Weight individual example losses and divide by source states per scheduled update.
                    loss = terms.dot(w[group]) / normalizer
                # Accumulate parameter gradients from this microbatch without updating weights yet.
                loss.backward()
                # Accumulate a logging total without retaining the backward computation graph.
                total += loss.detach()
            # Clip the gradient norm to 1.0 and stop if a gradient norm is not finite.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            # Apply one AdamW update using gradients accumulated across the full scheduled batch.
            optimizer.step()
            # Measure the largest absolute change in the monitored parameter slice.
            delta = (watch[:8, :16].detach() - initial).abs().max().item() if initial is not None else None
            # Fail if the monitored first update left its parameter slice unchanged.
            if delta is not None and delta <= 0:
                raise RuntimeError("No parameter change at first update")
            if k < 3 or (k + 1) % 10 == 0 or (k + 1) % UPDATES == 0:
                # Collect current loss, update count, elapsed time and memory use for the progress log.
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
                workflow_io.write_json_artifact(out / "progress.json", progress)
                print(json.dumps(dict(family=family, **progress)), flush=True)
        # Clear gradients so the next scheduled update does not reuse previous gradients.
        optimizer.zero_grad(set_to_none=True)
        with TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()
            net.save(base, stage / "model")
            # Save optimizer state only when another checkpoint interval still needs training.
            if i < 2:
                torch.save(optimizer.state_dict(), stage / "optimizer.pt")
            receipt = dict(
                epoch=i + 1,
                updates=(i + 1) * UPDATES,
                weights=workflow_io.digest(stage / "model/model.safetensors"),
                gpu_wall_seconds=time.perf_counter() - start,
            )
            workflow_io.write_json_artifact(stage / "done.json", receipt)
            # Publish the completed epoch directory after its model and receipt are ready.
            stage.rename(epochs[i])
    workflow_io.write_json_artifact(out / "train_done.json", workflow_io.read(epochs[-1] / "done.json"))


if __name__ == "__main__":
    # Create the command-line interface for the training entry point.
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=ROOT / "outputs/part1_baseline")
    cli.add_argument("--family", choices=MODELS, required=True)
    cli.add_argument("--base", type=Path, required=True)
    args = cli.parse_args()
    train(args.work.resolve(), args.family, args.base.resolve())
