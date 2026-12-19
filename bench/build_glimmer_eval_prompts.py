#!/usr/bin/env python3
"""Builds the 120-prompt Muse Glimmer evaluation set from public data.

Usage:
    python3 bench/build_glimmer_eval_prompts.py --cache-dir DIR --out prompts_glimmer_eval.json

Sources, taken in file order with no selection:
  * MT-Bench (lm-sys/FastChat): the first turn of all 80 questions, 10 each of writing,
    roleplay, reasoning, math, coding, extraction, stem and humanities.
  * CanItEdit (nuprl/CanItEdit, test split): the first 20 code-editing tasks, as the short
    ("lazy") instruction followed by the code to change.
  * CNN/DailyMail 3.0.0 (abisee/cnn_dailymail, test split): the first 20 articles, each with
    a request for a three-sentence summary.

The downloads are cached in --cache-dir (use a directory that holds nothing else) and are
not part of this repository. Prompts are formatted with the chat template string of
bench/prompts_glimmer.json, so loopy and llama.cpp tokenize the same text.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "mt_bench.jsonl": "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl",
    "canitedit.json": "https://datasets-server.huggingface.co/rows?dataset=nuprl%2FCanItEdit&config=default&split=test&offset=0&length=100",
    "cnn.json": "https://datasets-server.huggingface.co/rows?dataset=abisee%2Fcnn_dailymail&config=3.0.0&split=test&offset=0&length=100",
}
N_EDIT = 20
N_SUMMARY = 20


def fetch(cache: Path, name: str) -> Path:
    path = cache / name
    if not path.exists():
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "curl"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            path.write_bytes(resp.read())
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    base = json.loads((ROOT / "prompts_glimmer.json").read_text(encoding="utf-8"))
    template = base["chat_template_format"]
    items: list[tuple[str, str, str]] = []

    with fetch(args.cache_dir, "mt_bench.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                items.append((f"mt_{q['category']}_{q['question_id']}", f"MT-Bench {q['category']}", q["turns"][0]))

    rows = json.loads(fetch(args.cache_dir, "canitedit.json").read_text(encoding="utf-8"))["rows"]
    for r in rows[:N_EDIT]:
        row = r["row"]
        text = f"{row['instruction_lazy']}\n\n```python\n{row['before']}\n```"
        items.append((f"edit_{int(row['id']):03d}", "CanItEdit code edit", text))

    rows = json.loads(fetch(args.cache_dir, "cnn.json").read_text(encoding="utf-8"))["rows"]
    for k, r in enumerate(rows[:N_SUMMARY]):
        text = f"Summarize this article in three sentences.\n\n{r['row']['article']}"
        items.append((f"sum_{k:03d}", "CNN/DailyMail summary", text))

    out = {k: v for k, v in base.items() if k != "prompts"}
    out["note"] = "Built by bench/build_glimmer_eval_prompts.py from MT-Bench, CanItEdit and CNN/DailyMail. " + base["note"]
    out["prompts"] = []
    for pid, desc, text in items:
        prompt = template.replace("{prompt}", text)
        out["prompts"].append(
            {
                "id": pid,
                "description": desc,
                "user_prompt": text,
                "prompt": prompt,
                "chat_template": False,
                "enable_thinking": True,
                "formatted_prompt": prompt,
                "max_tokens": args.max_tokens,
                "temp": 0.0,
            }
        )
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {len(out['prompts'])} prompts to {args.out}")


if __name__ == "__main__":
    main()
