#!/usr/bin/env python3
"""Renders the compact 3-card Muse Glimmer 1.5 RTX 5090 summary image: decode with DFlash-2,
prefill and decode without the drafter.

Usage:
    python3 scripts/render_glimmer_card.py --date YYYY-MM-DD [--png out.png] [--theme dark|light]

Decode comes from the evaluation set of bench/build_glimmer_eval_prompts.py (120 prompts from
MT-Bench, CanItEdit and CNN/DailyMail): bench/results/glimmer_loopy_5090_eval.json
(`loopy bench --json`) and glimmer_llama_5090_eval.json (bench/bench_glimmer_llama.py). Both
engines ran the DFlash-2 drafter, so the first card compares like with like. A decode rate is
all generated tokens over all decode time, so long answers count for what they cost; the mean
of per-prompt rates would be led by the few prompts whose answers copy their input.

Prefill comes from the paired run of the four-prompt suite (glimmer_loopy_5090_1024.json, its
second run _after and glimmer_llama_5090_1024.json). It compares the best run of each engine:
`loopy bench` reports its best run, so the llama-bench value is the best of its samples.
Uses the layout and palette of scripts/render_inkling2_card.py.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from render_inkling2_card import build_html
from render_qwen4_card import screenshot

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
DEFAULT_TITLE = "Muse Glimmer 1.5 30B on one RTX 5090"
DEFAULT_SUBTITLE = (
    "meta-models/Muse-Glimmer-1.5-30B-GGUF, INT4 Q4_K, 15.7 GB, "
    "with its DFlash-2 drafter (Q4_K, 1.9 GB)"
)


def overall(modes: list[dict]) -> float:
    """All generated tokens over all decode time."""
    tokens = sum(m["generated_tokens"] for m in modes)
    secs = sum(m["generated_tokens"] / m["decode_tok_s"] for m in modes if m["generated_tokens"])
    return tokens / secs


def load_metrics(loopy_path: Path, llama_path: Path, syn_loopy: list[Path], syn_llama: Path) -> tuple[list[dict], dict]:
    """Returns the three cards and the numbers the footer quotes."""
    loopy = json.loads(loopy_path.read_text(encoding="utf-8"))
    llama = json.loads(llama_path.read_text(encoding="utf-8"))
    ids = [p["id"] for p in loopy["prompts"]]
    llama_by = {mode: {p["id"]: p for p in llama["modes"][mode]["prompts"]} for mode in ("plain", "dflash2")}
    missing = [i for i in ids if i not in llama_by["plain"] or i not in llama_by["dflash2"]]
    if missing:
        raise SystemExit(f"{llama_path} lacks prompts {missing[:5]}")
    per = {
        ("loopy", mode): [p[mode] for p in loopy["prompts"]] for mode in ("plain", "dflash2")
    } | {("llama", mode): [llama_by[mode][i] for i in ids] for mode in ("plain", "dflash2")}
    rate = {k: overall(v) for k, v in per.items()}

    syn_runs = [json.loads(p.read_text(encoding="utf-8")) for p in syn_loopy if p.exists()]
    syn_l = json.loads(syn_llama.read_text(encoding="utf-8"))
    if not syn_runs:
        raise SystemExit(f"no prefill result among {[str(p) for p in syn_loopy]}")
    loopy_pp = statistics.fmean(run["synthetic"]["pp2048"]["tok_per_sec"] for run in syn_runs)
    entry = syn_l["synthetic"]["pp2048"]
    llama_pp = max(entry.get("samples_tok_s") or [entry["tok_per_sec"]])

    n = len(ids)
    sub = f"tok/s over {n} prompts, higher is better"
    cards = [
        {
            "title": "Decode, 1 user, both with DFlash-2",
            "sub": sub,
            "rows": [("loopy", rate["loopy", "dflash2"]), ("llama", rate["llama", "dflash2"])],
        },
        {
            "title": "Prefill, 2048-token prompt",
            "sub": "tok/s (pp2048), higher is better",
            "rows": [("loopy", loopy_pp), ("llama", llama_pp)],
        },
        {
            "title": "Decode, 1 user, no drafter",
            "sub": sub,
            "rows": [("loopy", rate["loopy", "plain"]), ("llama", rate["llama", "plain"])],
        },
    ]

    def spread(modes: list[dict]) -> tuple[float, float, float]:
        rates = sorted(m["decode_tok_s"] for m in modes)
        q = statistics.quantiles(rates, n=10) if len(rates) >= 10 else [rates[0]] * 8 + [rates[-1]]
        return q[0], statistics.median(rates), q[-1]

    facts = {
        "n": n,
        "tokens": sum(m["generated_tokens"] for m in per["loopy", "dflash2"]),
        "max_tokens": max(p.get("max_tokens", 0) for p in loopy["prompts"]),
        "reps": int(loopy.get("reps", 0)),
        "draft_len": int(llama.get("draft_len", 0)),
        "loopy_spread": spread(per["loopy", "dflash2"]),
        "llama_spread": spread(per["llama", "dflash2"]),
        "loopy_same": sum(1 for p in loopy["prompts"] if p.get("tokens_match")),
        "llama_same": sum(
            1 for i in ids if llama_by["dflash2"][i].get("token_ids") == llama_by["plain"][i].get("token_ids")
        ),
        "syn_reps": int(syn_l.get("reps", 0)),
        "n_syn_runs": len(syn_runs),
    }
    return cards, facts


def default_footnote(facts: dict, date_str: str) -> str:
    lo, mid, hi = facts["loopy_spread"]
    llo, lmid, lhi = facts["llama_spread"]
    runs = "one timed run" if facts["reps"] == 1 else f"median of {facts['reps']} timed runs"
    return (
        f"Same GGUF and drafter on one RTX 5090, {date_str}. Decode: {facts['n']} prompts (MT-Bench 80, CanItEdit "
        f"code edits 20, CNN/DailyMail summaries 20), up to {facts['max_tokens']:,} tokens each, {runs} per prompt, "
        f"{facts['draft_len']} draft tokens; the rate is all tokens over all decode time. Per prompt, DFlash-2 "
        f"decode has median {round(mid):,} tok/s for loopy (10th to 90th percentile {round(lo):,} to "
        f"{round(hi):,}) and {round(lmid):,} for llama.cpp ({round(llo):,} to {round(lhi):,}). loopy's DFlash-2 "
        f"output equals its plain greedy output on {facts['loopy_same']} of {facts['n']} prompts, llama.cpp's on "
        f"{facts['llama_same']}. Prefill is the best of {facts['syn_reps']} runs."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--png", type=Path, default=RESULTS / "loopy_glimmer_5090.png")
    ap.add_argument("--loopy", type=Path, default=RESULTS / "glimmer_loopy_5090_eval.json")
    ap.add_argument("--llama", type=Path, default=RESULTS / "glimmer_llama_5090_eval.json")
    ap.add_argument("--prefill-loopy", type=Path, default=RESULTS / "glimmer_loopy_5090_1024.json")
    ap.add_argument("--prefill-loopy-after", type=Path, default=RESULTS / "glimmer_loopy_5090_1024_after.json")
    ap.add_argument("--prefill-llama", type=Path, default=RESULTS / "glimmer_llama_5090_1024.json")
    ap.add_argument("--date", type=str, required=True, help="date of the runs, YYYY-MM-DD")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--title", type=str, default=DEFAULT_TITLE)
    ap.add_argument("--subtitle", type=str, default=DEFAULT_SUBTITLE)
    ap.add_argument("--footnote", type=str, default=None)
    ap.add_argument("--height", type=int, default=628)
    args = ap.parse_args()

    cards, facts = load_metrics(
        args.loopy, args.llama, [args.prefill_loopy, args.prefill_loopy_after], args.prefill_llama
    )
    page = build_html(
        cards,
        args.date,
        facts["reps"],
        None,
        0.0,
        args.theme,
        title=args.title,
        subtitle=args.subtitle or None,
        footnote=args.footnote or default_footnote(facts, args.date),
        height=args.height,
    )
    screenshot(page, args.png, args.height)
    for card in cards:
        print(card["title"], {eng: round(v, 1) for eng, v in card["rows"]})
    print(facts)


if __name__ == "__main__":
    main()
