#!/usr/bin/env python3
"""Render the dark and light Inkling 2 CUDA charts from the paired Loopy runs."""

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from render_qwen4_card import THEMES, screenshot

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"
HEIGHT = 688


def rate(value):
    return f"{value.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"


def chart(data, theme):
    t = THEMES[theme]
    results = data["results"]
    groups = {
        "Single-user decode": [
            ("Mini + DSpark", results["dspark"]["decode_mean"]),
            ("Mini", results["mini"]["decode_mean"]),
            ("Mini Base", results["base"]["decode_mean"]),
        ],
        "Aggregate decode": [
            (f"{label} · {size} users", results[model][f"batch{size}"])
            for size in (8, 16)
            for model, label in (("mini", "Mini"), ("base", "Mini Base"))
        ],
        "Prefill · 2,048 tokens": [
            ("Mini", results["mini"]["pp2048"]),
            ("Mini Base", results["base"]["pp2048"]),
        ],
    }
    rows = []
    scale = max(abs(m["change_pct"]) for group in groups.values() for _, m in group)
    for title, group in groups.items():
        rows.append(f"<h2>{title}</h2>")
        for label, metric in group:
            suffix = "_median" if "before_median" in metric else ""
            before, after = (rate(metric[key + suffix]) for key in ("before", "after"))
            delta = metric["change_pct"]
            width = abs(delta) / scale * 100
            direction = "gain" if delta >= 0 else "loss"
            rows.append(f"""
              <div class="row {direction}"><span>{label}</span><span>{before}</span>
                <strong>{after}</strong><div class="plot"><i style="width:{width:.3f}%"></i></div>
                <b>{delta:+.2f}%</b></div>""")

    return f"""<!DOCTYPE html><meta charset="utf-8">
<style>
* {{ box-sizing:border-box; margin:0 }}
body {{
  background:{t['bg']}; color:{t['fg']}; padding:26px 30px;
  font:15px/1.3 -apple-system, BlinkMacSystemFont, Arial, sans-serif;
  font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased;
}}
header, .meta {{ display:flex; justify-content:space-between; align-items:center }}
header {{ color:{t['muted']}; font-weight:550; font-size:14px }}
header strong {{ color:{t['colors']['loopy']}; font-size:21px; letter-spacing:-.8px }}
h1 {{ font-size:29px; letter-spacing:-.8px; margin:8px 0 4px }}
.meta, footer, .keys, .row span:nth-child(2) {{ color:{t['muted']} }}
.meta {{ font-size:14px }}
.row {{ display:grid; grid-template-columns:180px 105px 109px 1fr 83px;
  align-items:center; height:34px; text-align:right }}
.row :first-child {{ text-align:left }}
.keys {{ font-size:13px; font-weight:550; margin-top:13px }}
h2 {{ border-top:1px solid {t['border']}; padding-top:10px;
  height:35px; font-size:16px; letter-spacing:-.2px }}
h2:not(:first-of-type) {{ margin-top:9px }}
.row strong {{ font-size:17px }}
.plot {{ height:100%; margin-left:32px; border-left:1px solid {t['muted']};
  position:relative; display:flex; align-items:center }}
.plot i {{ height:12px; border-radius:0 3px 3px 0; background:{t['colors']['loopy']} }}
.gain b {{ color:{t['ratio']} }}
.loss b {{ color:{t['muted']} }}
.loss i {{ position:absolute; right:100%; background:{t['muted']}; border-radius:3px 0 0 3px }}
footer {{ margin-top:15px; border-top:1px solid {t['border']}; padding-top:12px;
  font-size:13px; line-height:1.55 }}
</style>
<header><strong>loopy</strong><span>{data['hardware']} &nbsp; / &nbsp; NVFP4 &nbsp; / &nbsp; Dec 15, 2026</span></header>
<h1>Inkling 2 Mini and Mini Base</h1>
<div class="meta">Throughput in tokens per second · Three runs per build</div>
<div class="row keys"><span>Model</span><span>Prior · {data['baseline'][:7]}</span>
  <span>Latest</span><span></span><span>Change</span></div>
{''.join(rows)}
<footer>Single-user decode averages four prompt medians, with 128 greedy tokens per prompt.<br>
Batch and prefill show medians. Batch runs use 8 or 16 slots to match the user count.</footer>"""


if __name__ == "__main__":
    data = json.loads((RESULTS / "inkling2_decode_ab_5090.json").read_text(), parse_float=Decimal)
    for theme, suffix in (("dark", ""), ("light", "_light")):
        screenshot(chart(data, theme), RESULTS / f"loopy_inkling2_decode_5090{suffix}.png", HEIGHT)
