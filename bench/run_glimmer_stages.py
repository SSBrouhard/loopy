#!/usr/bin/env python3
"""Run the 5090 suite serially. Reject a changed prompt, output, or missing repetition."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench/results"
SHORT = ROOT / "bench/prompts_glimmer.json"
ORBIT = (
    "Write a complete self-contained HTML5 + JavaScript single-file 3D orbital gravity simulator "
    "with a glowing sun, 6 planets, orbital trails, and click-to-launch comets."
)


def write_orbital(path):
    suite = json.loads(SHORT.read_text())
    formatted = suite["chat_template_format"].replace("{prompt}", ORBIT)
    suite["prompts"] = [dict(id="orbital_sim", prompt=formatted, user_prompt=ORBIT,
                             chat_template=False, enable_thinking=True, formatted_prompt=formatted,
                             max_tokens=3000, temp=0.0)]
    path.write_text(json.dumps(suite))


def validate(data, label, reps):
    key = label if label in ("eval", "orbital") else "1024"
    expected = json.loads((RESULTS / f"glimmer_loopy_5090_{key}.json").read_text())["prompts"]
    rows = data["prompts"]
    if len(rows) != len(expected) or data["reps"] != reps:
        raise ValueError(f"{label} incomplete")
    for row, ref in zip(rows, expected):
        ids = ref["token_ids"][:8] if label.startswith("prefill") else ref["token_ids"]
        if (row["id"] != ref["id"] or row["prompt_tokens"] != ref["prompt_tokens"]
                or row["token_ids"] != ids or not row["tokens_match"]):
            raise ValueError(f"Prompt or greedy mismatch in {label} on {row['id']}")
        for mode in ("plain", "dflash2"):
            if len(row[mode]["reps_decode_tok_s"]) != reps or row[mode]["generated_tokens"] != len(ids):
                raise ValueError(f"Incomplete {mode} result on {row['id']}")
        row.pop("text", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path, help="output of build_glimmer_eval_prompts.py")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LOOPY_GLIMMER_")}
    with tempfile.TemporaryDirectory() as tmp:
        orbital = Path(tmp) / "orbital.json"
        write_orbital(orbital)
        for label, suite, reps in [
            ("prefill", SHORT, 3), ("orbital", orbital, 3),
            ("eval", args.prompts, 1), ("prefill_after", SHORT, 3),
        ]:
            flags = ["--max-tokens", "8"] if suite == SHORT else ["--skip-synthetic"]
            out = subprocess.check_output(
                [ROOT / "scripts/glimmer_5090.sh", "bench", "-m", args.model, "--spec", "mtp",
                 "--prompts-json", suite, "--json", *flags], env=dict(env, LOOPY_BENCH_REPS=str(reps)))
            data = json.loads(out)
            validate(data, label, reps)
            dest = args.output / f"glimmer_loopy_5090_stages_{label}.json"
            dest.write_text(json.dumps(data, indent=2) + "\n")
            print(f"Verified {dest}", flush=True)


if __name__ == "__main__":
    main()
