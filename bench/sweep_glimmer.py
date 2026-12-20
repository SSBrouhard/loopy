#!/usr/bin/env python3
"""Tune DFlash-2 against previously saved greedy IDs. Keep the even half untouched until selection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import statistics


def run(args, split, label, options):
    directory = args.output
    prompt_path = directory / (split + ".json")
    output = directory / (split + "-" + label + ".json")
    overrides = {"LOOPY_GLIMMER_" + key: str(value) for key, value in options.items()}
    print(f"{split} {label} {options}", flush=True)
    with output.open("w") as out, output.with_suffix(".log").open("w") as err:
        subprocess.run(
            [args.binary, "bench", "-m", args.model, "--prompts-json", prompt_path,
             "--max-tokens", str(args.tokens), "--skip-synthetic", "--json"],
            env=dict(os.environ, LOOPY_BENCH_REPS="1", LOOPY_GLIMMER_REFERENCE=str(args.reference), **overrides),
            stdout=out, stderr=err, check=True,
        )
    rows = json.loads(output.read_text())["prompts"]
    modes = [p["dflash2"] for p in rows]
    steps = sum(m["verify_steps"] for m in modes)
    seconds = sum(m["decode_ms"] for m in modes) / 1000
    generated = sum(m["generated_tokens"] - 1 for m in modes)
    record = dict(split=split, label=label, options=options, prompts=len(rows),
                  matches=sum(p["tokens_match"] for p in rows), tok_s=generated/seconds,
                  tokens_per_step=generated/steps, draft_ms=sum(m["draft_ms"] for m in modes)/steps,
                  target_ms=sum(m["target_ms"] for m in modes)/steps,
                  median=statistics.median(m["decode_tok_s"] for m in modes),
                  skips=sum(m["draft_skipped_steps"] for m in modes), chains=sum(m["chained_steps"] for m in modes))
    print(json.dumps(record), flush=True)
    with (directory / "results.jsonl").open("a") as f:
        print(json.dumps(record), file=f)
    return record["tok_s"] if record["matches"] == len(rows) else 0.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("model")
    p.add_argument("prompts", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tokens", type=int, default=128)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.prompts.read_text())
    for name, offset in [("odd", 1), ("even", 0)]:
        (args.output / (name + ".json")).write_text(json.dumps(dict(source, prompts=source["prompts"][offset::2])))
    best = {}
    score = run(args, "odd", "default", best)
    if not score:
        raise RuntimeError("default does not match archived tokens")
    for group in [
        [("no_graft", dict(GRAFT=0)), ("conservative", dict(GRAFT=0, LOOKUP_SKIP_MATCH=14)),
         ("cold", dict(TREE_TEMP=.8, TREE_DEPTH_PENALTY=.05)), ("warm", dict(TREE_TEMP=1.2))],
        [("overlap", dict(OVERLAP=1)), ("bf16", dict(DFL_BF16=1, DFL_FAST_ATTN=1, INJECT_INT8=1, OVERLAP=1)),
         ("int8", dict(DFL_BF16=1, DFL_FAST_ATTN=1, DRAFT_ACT="int8", OVERLAP=1))],
        [(str(n), dict(DFL_SHORTLIST=n)) for n in (16384, 32768, 65536, 98304)],
        [("prompt_rows", dict(DFL_SHORTLIST=65536, DFL_PROMPT_ROWS=512))],
        [("split_vec", dict(VEC_SPLIT=1)), ("direct", dict(TREE_DIRECT=1)), ("unfused", dict(FUSE_ATTN=0))],
        [(f"tree{n}", dict(TREE=n)) for n in (23,31,47)] + [("chain", dict(CHAIN_MIN_P=.65))],
    ]:
        base = best
        for name, update in group:
            candidate = dict(base, **update)
            speed = run(args, "odd", name, candidate)
            if speed > score * 1.003:
                best, score = candidate, speed
    baseline = run(args, "even", "default", {})
    verified = run(args, "even", "selected", best)
    if not baseline or verified <= baseline:
        best = {}
    (args.output / "selected.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    main()
