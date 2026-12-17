"""Time draft repair on the same 200 maps, holding the draft cache fixed."""
from .compare_matched_id import ev, io, torch, root, choice, data, blind, store, protocol
from importlib import import_module
from collections import Counter
from pathlib import Path
import time

grid_rules = import_module("04_evaluation.grid_rules")

def main():
    policy = ev.policy
    erase = import_module("02_improvements.04_loop_removal.loop_removal").erase
    alt = import_module("02_improvements.01_prompt_engineering.prompt")
    assert io.digest(alt.WALL_PROMPT) == "ec4b2daf97f69886c1ee19637495a602382b1e8f13b3b99389d467f8ce5f23bd"
    prompts = io.templates()
    out = root / "outputs/id_repair_timing"
    # Validate the prerequisite run and output location before spending GPU time.
    base = root / "outputs/matched_id/flan_t5_base/generated_predictions.jsonl"
    receipt_path = base.parent / "done.json"
    receipt = io.read(receipt_path)
    assert receipt["family"] == "flan_t5_base"
    assert receipt["weights"] == choice["scores"]["flan_t5_base"]["weights"]
    assert receipt["selection"] == io.digest(store / "selection.json")
    assert receipt["inputs"] == protocol["inputs"]["single_error"]
    assert receipt["official_executor"] == protocol["official_executor"]
    assert receipt["files"][base.name] == io.digest(base)
    original = io.rows_at(base)
    if out.exists():
        raise FileExistsError(f"Timing output already exists: {out}")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    folder = root / "01_baseline/checkpoint"
    weights = io.digest(folder / "model.safetensors")
    assert weights == choice["scores"]["flan_t5_base"]["weights"]
    net = ev.Network(folder)
    net.model.eval()
    ev.predictions(io.rows_at(data / "dev.jsonl")[:8], net.predict, True, True)
    envs = sorted(blind, key=ev.env_key)
    out.mkdir(parents=True, exist_ok=False)
    grids = [grid_rules.Grid.from_dict(x["grid"]) for x in envs]
    optimal = [len(grid_rules.shortest_path(g)) for g in grids]
    draft_cache = {}
    torch.cuda.synchronize()
    t = time.perf_counter()
    drafts = policy.run_model_requests([policy.generate(e, prompts) for e in envs], net.predict, draft_cache)
    torch.cuda.synchronize()
    generation_s = time.perf_counter() - t
    assert all(d == {k: r[k] for k in d} for d, r in zip(drafts, original, strict=True))
    cases = [dict(grid=e["grid"], id=e["id"], candidate=d["plan"]) for e, d in zip(envs, drafts, strict=True)]
    summary = dict(weights=weights, drafts_sha256=io.digest(base), script=io.digest(Path(__file__)),
                   device=torch.cuda.get_device_name(), generation_s=generation_s, draft_inputs=len(draft_cache),
                   n=len(cases), order="forward then reverse", trials=[])
    print("Identical drafts", len(cases), generation_s, len(draft_cache), flush=True)
    arms = [("baseline", False, False, False), ("prompt", True, False, False),
            ("revisit", False, True, False), ("goal", False, False, True),
            ("no_prompt", False, True, True), ("combined", True, True, True)]
    for trial, sequence in enumerate((arms, arms[::-1]), 1):
        for name, wall, soft, gate in sequence:
            template = dict(prompts, V=alt.read_wall_prompt()) if wall else prompts
            cache = draft_cache.copy()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            results = policy.run_model_requests(
                [policy.repair(c, template, soft_revisit=soft, endpoint=gate) for c in cases], net.predict, cache)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated()
            counts = Counter(task for task, text in cache if (task, text) not in draft_cache)
            if name == "baseline":
                assert results == [r["self_repair"] for r in original]
            paths = []
            for i, (r, g) in enumerate(zip(results, grids, strict=True)):
                assert r["id"] == cases[i]["id"]
                if r["repair_status"] in policy.DELIVERED and grid_rules.execute(g, r["repaired_path"]).valid:
                    paths.append((i, r["repaired_path"]))
            shortest = sum(len(p.split()) == optimal[i] for i, p in paths)
            t = time.perf_counter()
            erased = [(i, erase(grids[i], p)) for i, p in paths]
            cpu_s = time.perf_counter() - t
            assert all(grid_rules.execute(grids[i], p).valid for i, p in erased)
            reduced = sum(len(p.split()) == optimal[i] for i, p in erased)
            row = dict(arm=name, trial=trial, repair_s=elapsed, inputs=sum(counts.values()), by_task=dict(counts),
                       peak_bytes=peak, success=len(paths), shortest=shortest, shortest_after_erase=reduced,
                       erase_s=cpu_s)
            file = out / (name + ".jsonl")
            if trial == 1:
                io.write_json_artifact(file, results, True)
            else:
                assert results == io.rows_at(file)
            row["sha256"] = io.digest(file)
            summary["trials"].append(row)
            io.write_json_artifact(out / "summary.json", summary)
            print(row, flush=True)
    print("Both trials agreed on all predictions.", flush=True)



if __name__ == "__main__":
    main()
