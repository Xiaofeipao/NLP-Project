"""Compare both frozen backbones on the same 200 ID maps after development selection."""
import argparse
import gc
import hashlib
import json
import os
import platform
import time
from importlib import import_module
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
import tokenizers
import transformers

ev = import_module("04_evaluation.checkpoint_evaluation")
io = ev.workflow_io
root = io.ROOT
store = root / "05_experiments/model_selection"
data = store / "data"
protocol = io.read(data / "protocol.json")
choice = io.read(store / "selection.json")
inputs = data / "single_error.jsonl"
assert io.digest(data / "protocol.json") == choice["protocol"] == "b340f2051118d555a17271868b0b05c576967bad732357d46843cd909fee0eca"
assert choice["primary_model"] == "flan_t5_base"
assert io.digest(inputs) == protocol["inputs"]["single_error"]
assert io.digest(ev.SOURCES["single_error"]) == protocol["source_splits"]["single_error"]
assert all(io.digest(io.PROMPTS / (task + ".txt")) == value for task, value in protocol["prompts"].items())
for family, row in choice["scores"].items():
    assert io.digest(store / (family + "_dev.json")) == row["metrics_sha256"]
oracle = ev.OfficialOracle(root / "04_evaluation/vendor/ppnl/executor-point-sg.py")
assert oracle.sha256 == protocol["official_executor"]
blind = io.rows_at(inputs)
assert len(blind) == len({ev.env_key(x) for x in blind}) == 200
assert all(set(x) == {"id", "grid", "candidate"} for x in blind)


def compare(family, target):
    # Refuse to overwrite a completed comparison before loading its model.
    dest = target / family
    if dest.exists():
        raise FileExistsError(f"Comparison output already exists: {dest}")
    checkpoint = root / "01_baseline/checkpoint" if family == "flan_t5_base" else store / family
    sha = io.digest(checkpoint / "model.safetensors")
    assert sha == choice["scores"][family]["weights"]
    print("Verified", family, sha, flush=True)
    net = ev.Network(checkpoint)
    net.model.eval()
    # Warm both models with the same eight development inputs. Each call has fresh caches.
    ev.predictions(io.rows_at(data / "dev.jsonl")[:8], net.predict, True, True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    candidates, drafts, stats = ev.predictions(blind, net.predict, True, True)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated()
    # Read gold labels for scoring after all predictions have been made.
    gold = ev.gold_rows("single_error")
    assert all(x == {k: y[k] for k in x} for x, y in zip(blind, gold, strict=True))
    metrics, scores, generated, grade_s = ev.grade(oracle, gold, candidates, drafts, True)
    assert metrics["invalid_count"] == metrics["pipeline"]["direct"]["n"] == 200
    assert metrics["verification"]["malformed"] == 0
    correct = sum(x["prediction"] != "valid" for x in scores)
    metrics["invalid_recall"] = correct / 200
    metrics["binary_macro_f1"] = correct / (200 + correct)  # valid F1 is zero
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, obj in (("candidate_predictions.jsonl", candidates), ("generated_predictions.jsonl", drafts),
                      ("candidate_scores.jsonl", scores), ("generated_scores.jsonl", generated), ("metrics.json", metrics)):
        io.write_json_artifact(dest / name, obj, name.endswith(".jsonl"))
        hashes[name] = io.digest(dest / name)
    receipt = dict(family=family, weights=sha, protocol=choice["protocol"], dev_winner=choice["primary_model"],
                   selection=io.digest(store / "selection.json"), inputs=io.digest(inputs), official_executor=oracle.sha256,
                   gpu=torch.cuda.get_device_name(), python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, tokenizers=tokenizers.__version__, batch=8, warmup_dev=8,
                   precision="BF16 autocast", full=True, executor_feedback=False, synchronized_inference_s=wall,
                   peak_tensor_bytes=peak, cpu_grade_wall_s=grade_s, files=hashes,
                   script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **stats)
    io.write_json_artifact(dest / "done.json", receipt)
    print(family, metrics["pipeline"], metrics["candidate_repair"], "step", metrics["step_correct"],
          "binary", metrics["binary_macro_f1"], "structured", metrics["verification"]["structured_macro_f1"],
          "seconds", wall, "peak GiB", peak / 2**30, flush=True)
    del net
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=root / "outputs/matched_id")
    parser.add_argument("--families", nargs="+", choices=list(choice["scores"]), default=["bart_base", "flan_t5_base"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    print("Frozen winner", choice["primary_model"], "GPU", torch.cuda.get_device_name(), flush=True)
    for family in args.families:
        compare(family, args.out)
    print("Evaluation complete", flush=True)
