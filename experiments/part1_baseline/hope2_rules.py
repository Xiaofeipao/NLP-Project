"""Evaluate one Hope repair rule with the frozen Hope2 checkpoint and wall prompt."""
import argparse

from . import policy
from .hope2 import RELEASE, load_runtime
from .hope2_evaluate import blind_inputs, score
from .protocol import ERROR_SETS, ROOT, put, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rule", choices=("endpoint", "soft_revisit"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    manifest = read(RELEASE / "protocol.json")
    prompts, predict = load_runtime(RELEASE / "models/wall-pair-epoch3", args.device)
    for split in ERROR_SETS:
        cases, environments = blind_inputs(split, manifest)
        cache = {}
        drafts = policy.run([policy.direct(case, prompts) for case in environments], predict, cache)
        generated = [
            dict(case, candidate=draft["plan"])
            for case, draft in zip(environments, drafts, strict=True)
        ]
        directory = ROOT / "outputs/hope2_rules" / split / args.rule
        for name, inputs in (("candidates", cases), ("environments", generated)):
            engines = [policy.episode(case, prompts, **{args.rule: True}) for case in inputs]
            put(directory / f"{name}.jsonl", policy.run(engines, predict, cache), True)
        metrics, candidates, maps = score(split, manifest, cases, environments, directory)
        put(directory / "metrics.json", metrics)
        put(directory / "candidate_scores.jsonl", candidates, True)
        put(directory / "environment_scores.jsonl", maps, True)
        print(split, directory / "metrics.json")


if __name__ == "__main__":
    main()
