#!/usr/bin/env python3
"""Render the v3 Muse Glimmer 1.5 RTX 5090 comparison from verified runs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from render_qwen4_card import screenshot

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"
STEM = RESULTS / "loopy_glimmer_5090_v3"


def load(label: str):
    return json.loads((RESULTS / f"glimmer_{label}.json").read_text())


def rate(rows):
    if not rows:
        raise ValueError("Empty benchmark group")
    if "decode_ms" in rows[0]:
        seconds = sum(p["decode_ms"] for p in rows) / 1000.0
    else:
        seconds = sum(p["generated_tokens"] / p["decode_tok_s"] for p in rows if p["generated_tokens"])
    return sum(p["generated_tokens"] for p in rows) / seconds


def metrics():
    v3, stages, orig, llama = "loopy_5090_v3_", "loopy_5090_stages_", "loopy_5090_", "llama_5090_"
    r_v3 = load(v3 + "eval")["prompts"]
    r_st = load(stages + "eval")["prompts"]
    r_or = load(orig + "eval")["prompts"]
    ref = load(llama + "eval")["modes"]

    if len(r_v3) != 120 or len(r_st) != 120 or len(r_or) != 120:
        raise ValueError("Expected all 120 prompts")
    for p in r_v3:
        if not p["tokens_match"]:
            raise ValueError(f"v3 token mismatch on {p['id']}")

    o_v3 = load(v3 + "orbital")["prompts"][0]
    o_st = load(stages + "orbital")["prompts"][0]
    o_or = load(orig + "orbital")["prompts"][0]
    o_ll = load(llama + "orbital")["modes"]["dflash2"]["prompts"][0]
    if not o_v3["tokens_match"] or len(o_v3["token_ids"]) != 3000:
        raise ValueError("v3 orbital incomplete or mismatched")

    def mixed(mode: str, group: str = ""):
        return [
            rate([p[mode] for p in r_v3 if p["id"].startswith(group)]),
            rate([p[mode] for p in r_st if p["id"].startswith(group)]),
            rate([p[mode] for p in r_or if p["id"].startswith(group)]),
            rate([p for p in ref[mode]["prompts"] if p["id"].startswith(group)]),
        ]

    pp_v3 = statistics.mean(load(v3 + n)["synthetic"]["pp2048"]["tok_per_sec"] for n in ("prefill", "prefill_after"))
    pp_st = statistics.mean(load(stages + n)["synthetic"]["pp2048"]["tok_per_sec"] for n in ("prefill", "prefill_after"))
    pp_or = statistics.mean(load(orig + n)["synthetic"]["pp2048"]["tok_per_sec"] for n in ("1024", "1024_after"))
    pp_ll = max(load(llama + "1024")["synthetic"]["pp2048"]["samples_tok_s"])

    orbit = [
        statistics.mean(o_v3["dflash2"]["reps_decode_tok_s"]),
        statistics.mean(o_st["dflash2"]["reps_decode_tok_s"]),
        statistics.mean(o_or["dflash2"]["reps_decode_tok_s"]),
        statistics.mean(o_ll["reps_decode_tok_s"]),
    ]
    ppl = load("ppl_v3")
    return {
        "cards": {
            "Mixed decode": (mixed("dflash2"), "120 prompts · DFlash-2"),
            "Orbital decode": (orbit, "3,000 tokens · DFlash-2"),
            "Plain decode": (mixed("plain"), "120 prompts · greedy"),
            "Prefill": ([pp_v3, pp_st, pp_or, pp_ll], "2,048 input tokens"),
        },
        "table": {
            "MT-Bench (80)": mixed("dflash2", "mt_"),
            "Code edits (20)": mixed("dflash2", "edit_"),
            "Summaries (20)": mixed("dflash2", "sum_"),
        },
        "ppl": ppl,
    }


def render(data, dark=True):
    names = ["Loopy · v3", "Loopy · stages", "Loopy · original", "llama.cpp"]
    colors = ["#2dd4bf", "#60a5fa", "#94a3b8", "#f59e0b"] if dark else ["#0f766e", "#2563eb", "#64748b", "#d97706"]
    bg = "#0f1419" if dark else "#f8fafc"
    card = "#161d26" if dark else "#ffffff"
    fg = "#f1f5f9" if dark else "#0f172a"
    muted = "#94a3b8" if dark else "#475569"
    border = "#283240" if dark else "#cbd5e1"
    track = "#232d3a" if dark else "#e2e8f0"
    good = "#34d399" if dark else "#059669"

    legend = "".join(f'<span><i style="background:{c}"></i>{label}</span>' for label, c in zip(names, colors))
    cards_html = []
    for label, (values, sub) in data["cards"].items():
        delta_orig = values[0] / values[2] - 1.0
        delta_llama = values[0] / values[3]
        mx = max(values)
        bars = "".join(
            f'<div class="bar" title="{name}"><div><b style="width:{v/mx*100:.2f}%;background:{c}"></b></div>'
            f'<strong>{v:,.1f}</strong></div>'
            for v, c, name in zip(values, colors, names)
        )
        cards_html.append(
            f'<section><div class="title">{label}<em>{delta_orig:+.1%} vs orig · {delta_llama:.2f}× llama</em></div>'
            f'<div class="sub">{sub}</div>{bars}</section>'
        )
    rows_html = "".join(
        f'<tr><th>{name}</th>' + "".join(f"<td>{v:,.1f}</td>" for v in values) + "</tr>"
        for name, values in data["table"].items()
    )
    p8 = data["ppl"]["ppl_int8"]["ppl"]
    p8a = data["ppl"]["ppl_int8_vs_llama"]["top1_agreement"] * 100.0
    p16 = data["ppl"]["ppl_int16"]["ppl"]
    pll = data["ppl"]["ppl_int8_vs_llama"]["ppl"]
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}
    body{{margin:0;padding:24px;background:{bg};color:{fg};font:13.5px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}}
    h1{{font-size:22px;letter-spacing:-.5px;margin:0 0 4px}}
    .sub,footer{{color:{muted};font-size:11.5px;line-height:1.45}}
    .legend{{display:flex;gap:8px 16px;flex-wrap:wrap;margin:12px 0 14px;font-size:12px}}
    i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}}
    main{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
    section{{border:1px solid {border};background:{card};border-radius:12px;padding:14px 16px}}
    .title{{font-size:15px;font-weight:650;display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:2px}}
    em{{font-style:normal;color:{good};font-size:11.5px;font-weight:600;white-space:nowrap}}
    .bar{{display:grid;grid-template-columns:1fr 66px;align-items:center;margin-top:8px;text-align:right;font-size:12.5px;gap:8px}}
    .bar div{{background:{track};border-radius:3px;overflow:hidden}}
    .bar b{{display:block;height:9px;border-radius:3px}}
    h2{{font-size:14px;margin:16px 0 6px}}
    table{{width:100%;border-collapse:collapse;font-size:12.5px}}
    th,td{{text-align:right;padding:6px 0;border-bottom:1px solid {border}}}
    th:first-child{{text-align:left}}
    thead th{{font-weight:500;font-size:11.5px;color:{muted}}}
    footer{{margin-top:12px}}
    @media(max-width:560px){{main{{grid-template-columns:1fr}}}}
    </style></head><body>
    <h1>Muse Glimmer 1.5 30B · RTX 5090 (v3)</h1>
    <div class="sub">Single stream (B=1) · Q4_K · tokens/sec · lossless DFlash-2 + exact W4A8 target</div>
    <div class="legend">{legend}</div>
    <main>{''.join(cards_html)}</main>
    <h2>Mixed decode by workload (DFlash-2)</h2>
    <table><thead><tr><th>Workload</th><th>Loopy v3</th><th>Stages</th><th>Original</th><th>llama.cpp</th></tr></thead>
    <tbody>{rows_html}</tbody></table>
    <footer>v3 matched fresh plain greedy on 120/120 eval prompts and 3×3,000 orbital tokens.
    WikiText-2 PPL (32,704 tokens): v3 INT8 {p8:.5f} (vs orig 9.00979, {p8a:.2f}% top-1 agree with llama.cpp {pll:.5f}); v3 INT16 {p16:.5f}.
    Key v3 wins: f16 G256 scales, register-resident vec + fused SwiGLU, exact_s2 attn, INT8 drafter + low splits, 2-stage 1-bit drafter LM head (M=512), depth-32 adaptive trees, byte_perm spread4 + auto tiled warps.</footer>
    </body></html>"""


if __name__ == "__main__":
    data = metrics()
    print(json.dumps(data, indent=2))
    screenshot(render(data, True), STEM.with_suffix(".png"), 720)
    screenshot(render(data, False), Path(str(STEM) + "_light.png"), 720)
    STEM.with_suffix(".html").write_text(render(data, True))
