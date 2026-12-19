#!/usr/bin/env python3
"""Compares the Mac mini M4 Pro and M6 instabox runs of the same benchmark set.

Usage:
    python3 scripts/render_mac_m6_vs_m4.py [--png out.png] [--html out.html]

Reads the GGUF comparison JSONs in bench/results/mac (M4 Pro) and bench/results/mac_m6 (M6), and
the MLX fast-runner logs in bench/results/mac_m6/mlx. The M4 Pro MLX numbers have no raw output in
the repo, so they are copied from scripts/inkling2_base_mlx/README.md. Writes
bench/results/mac_m6/summary_m6_vs_m4.json, and with --png a screenshot made by headless Chrome.

Each llama.cpp ratio is loopy against llama.cpp on the same box. For speculative decode that is
the mean over the four prompts against the best llama.cpp single-stream mode on those prompts.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M4 = ROOT / "bench" / "results" / "mac"
M6 = ROOT / "bench" / "results" / "mac_m6"
PROMPTS = ["short_qa", "code_refactor", "long_context", "story_gen"]
CHROME = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
]

# M4 Pro fast MLX runner, from scripts/inkling2_base_mlx/README.md (no raw output in the repo).
M4_MLX = {
    "plain": 58.1,
    "spec_factual": 66.2,
    "spec_prose": 60.2,
    "spec_code": 75.8,
    "spec_rag": 102.8,
    "pp512": 364.0,
    "b8": 136.6,
    "b16": 149.1,
    "stock_plain": 20.55,
    "stock_pp512": 285.0,
}

GGUF = [
    ("Qwen4-35B-A3B IQ2_XS", "comparison_qwen4_mac", "comparison_qwen4_mac", "MTP"),
    ("Inkling 2 Mini UD-IQ3_XXS", "comparison_inkling2_mac_dspark", "comparison_inkling2_mac_dspark", "DSpark"),
    ("Gemma 4 26B-A4B UD-IQ3_XXS", "comparison_gemma4_26b_a4b_mac", "comparison_gemma4_26b_a4b_mac", "MTP"),
    ("Gemma 4 31B UD-IQ3_XXS", "comparison_gemma4_31b_mac", "comparison_gemma4_31b_mac", "MTP"),
]
LLAMA_REF = [
    ("Qwen4-35B-A3B", "llama_qwen4_mac_baseline"),
    ("Gemma 4 26B-A4B", "llama_gemma4_26b_a4b_mac_baseline"),
    ("Gemma 4 31B", "llama_gemma4_31b_mac_baseline"),
]
BATCH16 = {"comparison_inkling2_mac_dspark": "comparison_inkling2_mac_dspark_batch16"}


def med(entry: dict | None, key: str) -> float | None:
    if not entry:
        return None
    v = entry.get(key)
    return v.get("median") if isinstance(v, dict) else v


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def gguf_metrics(d: dict | None, b16: dict | None) -> dict:
    """{metric: (loopy, llama or None)}"""
    out: dict = {}
    if not d:
        return out
    pr = d.get("prompts") or {}
    if pr and all(p in pr for p in PROMPTS):
        modes = pr[PROMPTS[0]].keys()

        def mean(mode: str) -> float | None:
            vals = [med(pr[p].get(mode), "decode_tok_s") for p in PROMPTS]
            return statistics.fmean(vals) if all(v is not None for v in vals) else None

        llama = [v for m in modes if m.startswith("llama:") and (v := mean(m)) is not None]
        best_llama = max(llama) if llama else None
        if mean("loopy:mtp") is not None:
            out["spec"] = (mean("loopy:mtp"), best_llama)
        if mean("loopy:off") is not None:
            out["plain"] = (mean("loopy:off"), mean("llama:none"))
    syn = d.get("synthetic") or {}
    for case in ("tg128", "pp512"):
        if case in syn:
            lo = med(syn[case].get("loopy"), "tok_per_sec")
            ll = med(syn[case].get("llama"), "tok_per_sec")
            out[case] = (lo, ll or None)
    for src in (d, b16 or {}):
        for b in src.get("batches") or []:
            n = b["batch_size"]
            modes = b["modes"]
            lo = med(modes.get(f"loopy:batch{n}"), "aggregate_decode_tok_s")
            ll = med(modes.get(f"llama:np{n}"), "aggregate_decode_tok_s")
            if lo:
                out[f"b{n}"] = (lo, ll)
    return out


def mlx_m6() -> dict:
    d = M6 / "mlx"
    out: dict = {}
    m = d / "fast_model_b8.log"
    if m.is_file():
        t = m.read_text()
        for name, key in (("short", "plain"), ("pp512_s256", "pp512_dec"), ("pp2048_s256", "ctx2048")):
            if r := re.search(rf"^{name}\s*: prefill=\s*([\d.]+) tok/s\s+decode=\s*([\d.]+)", t, re.M):
                out[key] = float(r.group(2))
                if name == "pp512_s256":
                    out["pp512"] = float(r.group(1))
        if r := re.search(r"batch= 8 decode:\s*([\d.]+) agg", t):
            out["b8"] = float(r.group(1))
    m = d / "fast_model_b16.log"
    if m.is_file() and (r := re.search(r"batch=16 decode:\s*([\d.]+) agg", m.read_text())):
        out["b16"] = float(r.group(1))
    m = d / "fast_dspark.log"
    if m.is_file():
        for line in m.read_text().splitlines():
            if r := re.match(r"(\S+)\s*: plain=\s*([\d.]+)\s+spec=\s*([\d.]+) tok/s.*parity=(\S+)", line):
                out[f"spec:{r.group(1)}"] = (float(r.group(3)), r.group(4))
    v = load(d / "verify_stock_mlx_lm.json")
    if v:
        g = v.get("generate", {})
        out["stock_plain"] = g.get("short", {}).get("generation_tps")
        out["stock_pp512"] = g.get("pp512_step256", {}).get("prompt_tps")
    return out


def build_rows() -> list[dict]:
    rows: list[dict] = []
    labels = {
        "spec": "{s} decode, 4-prompt mean",
        "plain": "Plain decode, 4-prompt mean",
        "tg128": "tg128",
        "pp512": "Prefill pp512",
        "b8": "8 users, aggregate",
        "b16": "16 users, aggregate",
    }
    for model, f4, f6, spec in GGUF:
        a = gguf_metrics(load(M4 / f"{f4}.json"), load(M4 / f"{BATCH16.get(f4, f4)}.json") if f4 in BATCH16 else None)
        b = gguf_metrics(load(M6 / f"{f6}.json"), load(M6 / f"{BATCH16.get(f6, f6)}.json") if f6 in BATCH16 else None)
        if a and not b:
            m4, _ = a.get("spec", (None, None))
            rows.append({"model": model, "metric": labels["spec"].format(s=spec), "m4": m4, "m6": None,
                         "vs_llama_m4": None, "vs_llama_m6": None})
            continue
        for key in ("spec", "tg128", "pp512", "b8", "b16"):
            if key not in a and key not in b:
                continue
            m4, l4 = a.get(key, (None, None))
            m6, l6 = b.get(key, (None, None))
            rows.append({
                "model": model, "metric": labels[key].format(s=spec),
                "m4": m4, "m6": m6,
                "vs_llama_m4": m4 / l4 if m4 and l4 else None,
                "vs_llama_m6": m6 / l6 if m6 and l6 else None,
            })
    for model, base in LLAMA_REF:
        a = load(M4 / f"{base}.json")
        b = load(M6 / f"{base}.json")
        for case, label in (("tg128", "llama.cpp tg128"), ("pp512", "llama.cpp pp512")):
            rows.append({
                "model": "llama.cpp on the same box (hardware reference)",
                "metric": f"{model}, {label.split()[1]}",
                "m4": a["synthetic"][case]["tok_per_sec"] if a else None,
                "m6": b["synthetic"][case]["tok_per_sec"] if b else None,
                "vs_llama_m4": None, "vs_llama_m6": None,
            })
    x = mlx_m6()
    spec_names = {"spec_factual": "short_fact", "spec_prose": "prose_512", "spec_code": "python_code", "spec_rag": "rag_copy"}
    mlx_rows = [
        ("Stock mlx_lm decode, short", "stock_plain", "stock_plain", None),
        ("Plain decode, short", "plain", "plain", "stock_plain"),
        ("DSpark, factual", "spec_factual", None, "stock_plain"),
        ("DSpark, prose", "spec_prose", None, "stock_plain"),
        ("DSpark, Python code", "spec_code", None, "stock_plain"),
        ("DSpark, RAG copy", "spec_rag", None, "stock_plain"),
        ("Prefill pp512", "pp512", "pp512", "stock_pp512"),
        ("8 users, aggregate", "b8", "b8", None),
        ("16 users, aggregate", "b16", "b16", None),
    ]
    for label, k4, k6, stock in mlx_rows:
        m6 = x.get(k6) if k6 else (x.get(f"spec:{spec_names[k4]}") or (None,))[0]
        rows.append({
            "model": "Inkling 2 Mini Base 3-bit MLX", "metric": label,
            "m4": M4_MLX[k4], "m6": m6,
            "vs_llama_m4": M4_MLX[k4] / M4_MLX[stock] if stock else None,
            "vs_llama_m6": m6 / x[stock] if stock and m6 and x.get(stock) else None,
            "baseline": "stock mlx_lm",
        })
    return rows


def fmt(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def page(rows: list[dict]) -> str:
    lo, hi = 0.0, max(1.3, max((r["m6"] / r["m4"] for r in rows if r["m4"] and r["m6"]), default=1.3) + 0.08)
    width = 300

    def x(v: float) -> float:
        return (v - lo) / (hi - lo) * width

    body = []
    for model in dict.fromkeys(r["model"] for r in rows):
        body.append(f'<tr class="grp"><td colspan="5">{html.escape(model)}</td></tr>')
        for r in (r for r in rows if r["model"] == model):
            ratio = r["m6"] / r["m4"] if r["m4"] and r["m6"] else None
            bar = ""
            if ratio is None and r["m4"]:
                bar = '<span class="fail">loopy did not finish: Metal GPU timeouts on every retry</span>'
            if ratio is not None:
                bar = (f'<svg width="{width + 60}" height="18"><line x1="{x(1):.1f}" x2="{x(1):.1f}" y1="0" y2="18" class="ref"/>'
                       f'<rect x="0" y="4" width="{x(ratio):.1f}" height="10" rx="2" class="bar"/>'
                       f'<text x="{x(ratio) + 6:.1f}" y="13">{ratio:.2f}x</text></svg>')
            base = r.get("baseline", "llama.cpp")
            vs = lambda v: "" if v is None else f"{v:.2f}x"
            vs_txt = f'{vs(r["vs_llama_m4"])} &rarr; {vs(r["vs_llama_m6"])}' if (r["vs_llama_m4"] or r["vs_llama_m6"]) else "n/a"
            body.append(
                f'<tr><td class="metric">{html.escape(r["metric"])}</td><td class="num">{fmt(r["m4"])}</td>'
                f'<td class="num">{fmt(r["m6"])}</td><td>{bar}</td><td class="vs" title="vs {base}">{vs_txt}</td></tr>')
    ticks = "".join(
        f'<span style="left:{x(t):.0f}px">{t:.2f}x</span>' for t in (0.5, 0.75, 1.0, 1.25) if t <= hi)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#fff;color:#191919;font:13px -apple-system,Helvetica,Arial,sans-serif}}
.wrap{{padding:22px 26px 18px}}
h1{{font-size:19px;margin:0 0 4px}} .sub{{color:#666;margin:0 0 14px;line-height:1.45}}
table{{border-collapse:collapse;width:100%}}
th{{text-align:left;color:#666;font-weight:500;font-size:12px;padding:4px 6px;border-bottom:1px solid #e6e6e6}}
td{{padding:3px 6px;vertical-align:middle}} td.num{{text-align:right;font-variant-numeric:tabular-nums;width:62px}}
th.num{{text-align:right}} td.metric{{width:210px}} td.vs{{color:#666;font-variant-numeric:tabular-nums;white-space:nowrap}}
tr.grp td{{font-weight:600;padding-top:12px;border-bottom:1px solid #e6e6e6}}
svg text{{font-size:11px;fill:#191919;font-variant-numeric:tabular-nums}}
.bar{{fill:#257de0}} .ref{{stroke:#9c9c9c;stroke-width:1;stroke-dasharray:3 2}}
.axis{{position:relative;height:14px;color:#666;font-size:11px}} .axis span{{position:absolute;transform:translateX(-50%)}}
.fail{{color:#666;font-style:italic;font-size:12px}}
.foot{{color:#666;font-size:11.5px;margin-top:12px;line-height:1.45}}
</style></head><body><div class="wrap">
<h1>loopy on the instabox Mac mini: M6 vs M4 Pro</h1>
<p class="sub">Both are 12-core, 16 GB macOS VMs with a paravirtual GPU. Same loopy commit, same GGUF files, same llama.cpp commit and patch.
Bars show M6 throughput divided by M4 Pro throughput (dashed line = equal). All values are tok/s.</p>
<table><tr><th>Workload</th><th class="num">M4 Pro</th><th class="num">M6</th>
<th><div class="axis" style="width:{width}px">{ticks}</div></th><th>vs baseline, M4 Pro &rarr; M6</th></tr>
{''.join(body)}</table>
<p class="foot">On the M6, loopy runs hit kIOGPUCommandBufferCallbackErrorTimeout again and again (llama.cpp hit it too at 16 users on Qwen4).
Only Gemma 4 26B-A4B finished, with retries. Rows marked failed have no M6 number.
Baseline is llama.cpp on the same box for GGUF rows (speculative rows: best llama.cpp single-stream mode) and stock mlx_lm for the MLX rows.
M4 Pro GGUF runs used 5 interleaved rounds against one stored llama.cpp run; M6 runs used 3 rounds against a llama.cpp run made on the M6.
M4 Pro MLX values come from scripts/inkling2_base_mlx/README.md, which has no raw output.</p>
</div></body></html>"""


def screenshot(doc: str, png: Path, height: int) -> None:
    html_path = png.resolve().with_suffix(".html")
    html_path.write_text(doc, encoding="utf-8")
    chrome = next((c for c in CHROME if Path(c).exists() or shutil.which(c)), None)
    if chrome is None:
        raise RuntimeError("No Chrome or Chromium binary found for headless screenshot")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--screenshot={png.resolve()}", f"--window-size=900,{height}", html_path.as_uri()],
                   check=True, capture_output=True)
    html_path.unlink()
    print(f"wrote {png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", type=Path)
    ap.add_argument("--html", type=Path)
    args = ap.parse_args()
    rows = build_rows()
    M6.mkdir(parents=True, exist_ok=True)
    (M6 / "summary_m6_vs_m4.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    doc = page(rows)
    if args.html:
        args.html.write_text(doc, encoding="utf-8")
    if args.png:
        screenshot(doc, args.png, 330 + 27 * len(rows) + 36 * len({r["model"] for r in rows}))
    for r in rows:
        print(f'{r["model"][:28]:28s} {r["metric"]:28s} {fmt(r["m4"]):>7s} {fmt(r["m6"]):>7s}')


if __name__ == "__main__":
    main()
