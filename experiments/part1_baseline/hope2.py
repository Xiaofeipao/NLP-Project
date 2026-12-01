"""Run the two evaluated Hope2 policies using the frozen Flan-T5 checkpoint."""

import argparse
import json
from pathlib import Path

from . import policy
from .online import online
from .protocol import ROOT, digest, read

RELEASE = ROOT / "artifacts/hope2"
MODES = ("staged", "online")


def solve(cases, prompts, predict, mode, *, task, generation_cache=None):
    cache = {} if generation_cache is None else generation_cache
    if task == "generate":
        if mode == "staged":
            initial = policy.run([policy.direct(case, prompts) for case in cases], predict, cache)
            cases = [
                dict(case, candidate=result["plan"])
                for case, result in zip(cases, initial, strict=True)
            ]
        else:
            cases = [dict(case, candidate="") for case in cases]
    episodes = (online(case, prompts, agree=True, verify_only=task == "verify") for case in cases)
    return policy.run(list(episodes), predict, cache)


def load_runtime(checkpoint, device):
    import torch

    from .model import Network

    frozen = read(RELEASE / "protocol.json")
    if digest(checkpoint / "model.safetensors") != frozen["weights"]:
        raise ValueError("Checkpoint SHA-256 differs from the evaluated Hope2 checkpoint.")
    prompts = {}
    for task, expected in frozen["prompts"].items():
        path = RELEASE / "prompts" / f"{task}.txt"
        if digest(path) != expected:
            raise ValueError(f"{task} prompt differs from the frozen version.")
        prompts[task] = path.read_text(encoding="utf-8").rstrip("\r\n")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    network = Network(checkpoint, device)
    network.model.eval()
    return prompts, network.predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("generate", "verify", "repair"))
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="staged")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--candidate", help="Space-separated path. Use an empty string for zero moves.")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if (args.task == "generate") != (args.candidate is None):
        parser.error("Supply --candidate for verify and repair. Generation takes a grid alone.")
    grid = read(args.grid)
    if (grid["rows"], grid["cols"]) != (6, 6) or grid["start"] == grid["goal"]:
        parser.error("Expected a 6x6 grid with distinct start and goal.")
    prompts, predict = load_runtime(args.checkpoint, args.device)
    case = dict(id="input", grid=grid, candidate=args.candidate or "")
    result = solve([case], prompts, predict, args.mode, task=args.task)[0]
    if args.trace:
        print(json.dumps(result, indent=2))
    elif args.task == "verify":
        print(policy.line(result["verification"]))
    elif result["repair_status"] in policy.DELIVERED:
        print(result["repaired_path"])
    else:
        raise SystemExit(f"No accepted path: {result['repair_status']}")


if __name__ == "__main__":
    main()
