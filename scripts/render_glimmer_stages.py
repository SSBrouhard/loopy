#!/usr/bin/env python3
"""Render the stage 1–4 comparison from complete, token-checked RTX 5090 runs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from render_qwen4_card import screenshot

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"
STEM = RESULTS / "loopy_glimmer_5090_stages"


def load(label):
    return json.loads((RESULTS / f"glimmer_{label}.json").read_text())


def rate(rows):
    # Preserve the published BENCHMARKS.md convention for both Loopy runs.
    # llama.cpp recorded rates instead of elapsed milliseconds.
    if not rows:
        raise ValueError("Empty benchmark group")
    if "decode_ms" in rows[0]:
        seconds = sum(p["decode_ms"] for p in rows) / 1000
    else:
        seconds = sum(p["generated_tokens"] / p["decode_tok_s"] for p in rows if p["generated_tokens"])
    return sum(p["generated_tokens"] for p in rows) / seconds


def metrics():
    before, after, llama = "loopy_5090_", "loopy_5090_stages_", "llama_5090_"
    old = load(before + "eval")["prompts"]
    new = load(after + "eval")["prompts"]
    ref = load(llama + "eval")["modes"]
    orb = [load(name + "orbital")["prompts"][0] for name in [after, before]]
    orbital = load(llama + "orbital")["modes"]["dflash2"]["prompts"][0]
    if len(new) != 120 or len(old) != 120:
        raise ValueError("Expected all 120 prompts")
    for a, b in [*zip(new, old), tuple(orb)]:
        if (a["id"] != b["id"] or a["prompt_tokens"] != b["prompt_tokens"]
                or not a["tokens_match"] or a["token_ids"] != b["token_ids"]):
            raise ValueError(f"Token or prompt mismatch for {a['id']}")
    if len(orb[0]["token_ids"]) != 3000 or len(orb[0]["dflash2"]["reps_decode_tok_s"]) != 3:
        raise ValueError("Expected three 3,000-token orbital runs")

    def mixed(mode, group=""):
        subsets = [[p[mode] for p in rows if p["id"].startswith(group)] for rows in (new, old)]
        subsets.append([p for p in ref[mode]["prompts"] if p["id"].startswith(group)])
        return [rate(rows) for rows in subsets]

    pp = [statistics.mean(load(prefix + name)["synthetic"]["pp2048"]["tok_per_sec"] for name in names)
          for prefix, names in [(after, ("prefill", "prefill_after")), (before, ("1024", "1024_after"))]]
    pp.append(max(load(llama + "1024")["synthetic"]["pp2048"]["samples_tok_s"]))
    orbit = [statistics.mean(p["dflash2"]["reps_decode_tok_s"]) for p in orb]
    orbit.append(statistics.mean(orbital["reps_decode_tok_s"]))
    return {
        "Mixed decode": mixed("dflash2"),
        "Orbital decode": orbit,
        "Plain decode": mixed("plain"),
        "Prefill": pp,
        "MT-Bench": mixed("dflash2", "mt_"),
        "Code edits": mixed("dflash2", "edit_"),
        "Summaries": mixed("dflash2", "sum_"),
    }


def render(data, standalone=False):
    names = ["Loopy · updated", "Loopy · original", "llama.cpp"]
    colors = ["#36b9a1", "#7796d0", "#d99455"] if standalone else [
        "var(--chart-1,#36b9a1)", "var(--chart-2,#7796d0)", "var(--chart-3,#d99455)"
    ]
    legend = "".join(f'<span><i style="background:{c}"></i>{label}</span>' for label, c in zip(names, colors))
    cards = []
    subs = ["120 prompts · DFlash-2", "3,000 tokens · DFlash-2", "120 prompts · greedy", "2,048 input tokens"]
    for (label, values), sub in zip(data.items(), subs):
        delta = values[0] / values[1] - 1
        bars = "".join(
            f'<div class="bar" title="{name}"><div><b style="width:{v/max(values)*100:.3f}%;background:{c}"></b></div>'
            f'<strong>{v:,.1f}</strong></div>' for v, c, name in zip(values, colors, names)
        )
        cards.append(f'<section><div class="title">{label}<em class="{"down" if delta<0 else ""}">{delta:+.1%}</em></div>'
                     f'<div class="sub">{sub}</div>{bars}</section>')
    rows = "".join(f'<tr><th>{name}</th>' + "".join(f"<td>{v:,.1f}</td>" for v in values) + "</tr>"
                   for name, values in list(data.items())[4:])
    theme = """body{background:#101419;color:#f4f6fa;padding:28px;--border:#313940;--muted:#9daab9;
        --card:#171d24;--success:#55d5bd;--warning:#ffb679;--radius:14px;--font-sans:Arial}""" if standalone else ""
    heading = ('<h1>Muse Glimmer 1.5 30B · RTX 5090</h1>' if standalone
               else '<strong>Muse Glimmer 1.5 30B · RTX 5090</strong>')
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}body{{font:14px var(--font-sans, sans-serif);margin:0;font-variant-numeric:tabular-nums}}
    {theme}
    h1{{font-size:24px;letter-spacing:-.7px;margin:0 0 6px}}.sub,footer{{color:var(--muted-foreground,var(--muted,#606975));font-size:12px;line-height:1.45}}
    .legend{{display:flex;gap:8px 18px;flex-wrap:wrap;margin:16px 0;font-size:12px}}
    i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}}
    main{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
    section{{border:1px solid var(--border,#cccccc);background:var(--card);border-radius:var(--radius);padding:16px}}
    .title{{font-size:16px;font-weight:650;display:flex;justify-content:space-between;margin-bottom:3px}}
    em{{font-style:normal;color:var(--success,#15846e);font-size:14px}}em.down{{color:var(--warning)}}
    .bar{{display:grid;grid-template-columns:1fr 65px;align-items:center;margin-top:10px;text-align:right;font-size:13px}}
    .bar div{{background:var(--border,#cccccc);border-radius:3px}}.bar b{{display:block;height:10px;border-radius:3px}}
    h2{{font-size:15px;margin:20px 0 5px}}table{{width:100%;border-collapse:collapse;font-size:13px}}
    th,td{{text-align:right;padding:7px 0;border-bottom:1px solid var(--border,#cccccc)}}th:first-child{{text-align:left}}
    thead th{{font-weight:500;font-size:12px;color:var(--muted-foreground,var(--muted,#606975))}}footer{{margin-top:14px}}
    @media(max-width:560px){{main{{grid-template-columns:1fr}}h1{{font-size:21px}}}}
    </style></head><body>{heading}
    <div class="sub">One user · Q4_K · tokens per second · change from original Loopy</div>
    <div class="legend">{legend}</div><main>{''.join(cards)}</main>
    <h2>Mixed decode by workload</h2>
    <table><thead><tr><th>DFlash-2</th><th>Updated</th><th>Original</th><th>llama.cpp</th></tr></thead>
    <tbody>{rows}</tbody></table>
    <footer>Updated Loopy matched original greedy tokens on 120/120 prompts and all three orbital runs.
    Mixed rates use total tokens over decode time. Orbital shows three-run means.
    Original Loopy and llama.cpp are saved measurements. The updated plain and prefill tests skip drafter work that the original Loopy tests included.</footer>
    </body></html>"""


if __name__ == "__main__":
    data = metrics()
    print(json.dumps(data, indent=2))
    screenshot(render(data, True), STEM.with_suffix(".png"), 688)
    STEM.with_suffix(".html").write_text(render(data))
