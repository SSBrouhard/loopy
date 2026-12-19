#!/usr/bin/env python3
"""llama.cpp baseline for Muse Glimmer 1.5: llama-bench plus greedy runs of the prompt suite.

Two server modes are measured on the same pre-formatted prompts loopy uses:
  plain    the target alone (--spec-type none)
  dflash2  the target with its DFlash-2 drafter (--spec-type draft-dflash2)

Each prompt gets one warm-up request and then --reps timed requests; the median decode rate is
reported next to every sample. Rates come from the server's own timings.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_runner import find_free_port, resolve_llama_bin, run_llama_bench  # noqa: E402

MODEL_DIR = Path.home() / ".cache/loopy/models"
MODEL = MODEL_DIR / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFTER = MODEL_DIR / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"


def llama_version() -> str:
    try:
        out = subprocess.run(
            [resolve_llama_bin("llama-server"), "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
        ).stdout
        for line in out.splitlines():
            if line.startswith("version:"):
                return line.strip()
        return out.strip().splitlines()[0] if out.strip() else "unknown"
    except Exception as exc:  # pragma: no cover - diagnostics only
        return f"unknown ({exc})"


class Server:
    def __init__(self, args: argparse.Namespace, mode: str) -> None:
        self.port = find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.cmd = [
            resolve_llama_bin("llama-server"),
            "-m", str(args.model),
            "-ngl", "999",
            "-fa", "on",
            "-c", str(args.ctx_size),
            "-np", "1",
            "--no-cache-prompt",
            "--host", "127.0.0.1",
            "--port", str(self.port),
        ]
        if mode == "dflash2":
            self.cmd += [
                "--model-draft", str(args.drafter),
                "-ngld", "999",
                "--spec-type", "draft-dflash2",
                "--spec-draft-n-max", str(args.draft_len),
            ]
        else:
            self.cmd += ["--spec-type", "none"]
        for extra in args.server_arg:
            self.cmd += extra.split()
        self.log = open(args.out.with_suffix(f".{mode}.server.log"), "w")
        self.proc: subprocess.Popen[str] | None = None
        self.load_s = 0.0

    def __enter__(self) -> "Server":
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, text=True)
        deadline = t0 + 900.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log.name}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        self.load_s = time.perf_counter() - t0
                        return self
            except Exception:
                time.sleep(0.5)
        raise RuntimeError("llama-server did not become healthy in 900 s")

    def __exit__(self, *exc: Any) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

    def complete(self, prompt: str, max_tokens: int) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "typical_p": 1.0,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "dry_multiplier": 0.0,
            "samplers": ["top_k", "temperature"],
            "seed": 0,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.url}/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1800.0) as resp:
            return json.loads(resp.read())


def run_mode(args: argparse.Namespace, mode: str, prompts: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    with Server(args, mode) as srv:
        srv.complete("Hello", 4)
        for p in prompts:
            max_tokens = args.max_tokens or int(p.get("max_tokens", 128))
            first = srv.complete(p["prompt"], max_tokens)
            samples = [srv.complete(p["prompt"], max_tokens) for _ in range(args.reps)]
            for s in samples:
                if s.get("tokens") != first.get("tokens"):
                    print(f"[warn] {mode}/{p['id']}: a repeated request produced different tokens", file=sys.stderr)
            decode = [s["timings"]["predicted_per_second"] for s in samples]
            prefill = [s["timings"]["prompt_per_second"] for s in samples]
            t = samples[0]["timings"]
            row = {
                "id": p["id"],
                "prompt_tokens": t.get("prompt_n"),
                "generated_tokens": t.get("predicted_n"),
                "decode_tok_s": statistics.median(decode),
                "prefill_tok_s": statistics.median(prefill),
                "reps_decode_tok_s": decode,
                "reps_prefill_tok_s": prefill,
                "draft_n": t.get("draft_n"),
                "draft_n_accepted": t.get("draft_n_accepted"),
                "stop_type": samples[0].get("stop_type"),
                "token_ids": first.get("tokens"),
                "text": first.get("content"),
            }
            rows.append(row)
            print(
                f"[{mode}] {p['id']}: prompt {row['prompt_tokens']} tok, prefill {row['prefill_tok_s']:.1f} tok/s, "
                f"decode {row['decode_tok_s']:.1f} tok/s over {row['generated_tokens']} tok"
                + (f", drafts {row['draft_n_accepted']}/{row['draft_n']}" if row["draft_n"] else ""),
                flush=True,
            )
        return {"server_cmd": srv.cmd, "load_s": srv.load_s, "prompts": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--drafter", type=Path, default=DRAFTER)
    ap.add_argument("--prompts-json", type=Path, default=Path(__file__).resolve().parent / "prompts_glimmer.json")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results/glimmer_llama_5090.json")
    ap.add_argument("--modes", default="plain,dflash2")
    ap.add_argument("--draft-len", type=int, default=15)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=0, help="override the per-prompt max_tokens")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip-llama-bench", action="store_true")
    ap.add_argument("--server-arg", action="append", default=[], help="extra llama-server arguments (repeatable)")
    args = ap.parse_args()

    prompts = json.loads(args.prompts_json.read_text())["prompts"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "engine": "llama.cpp",
        "llama_version": llama_version(),
        "model": str(args.model),
        "drafter": str(args.drafter),
        "draft_len": args.draft_len,
        "reps": args.reps,
        "synthetic": {},
        "modes": {},
    }
    if not args.skip_llama_bench:
        synth = run_llama_bench(args.model, pp_sizes=(128, 512, 2048), tg_sizes=(128,), reps=args.reps, ngl=999)
        out["synthetic"] = {k: {x: v[x] for x in ("n_prompt", "n_gen", "wall_ms", "tok_per_sec", "samples_tok_s")} for k, v in synth.items()}
        for k, v in out["synthetic"].items():
            print(f"[llama-bench] {k}: {v['tok_per_sec']:.1f} tok/s", flush=True)
        args.out.write_text(json.dumps(out, indent=2))
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        out["modes"][mode] = run_mode(args, mode, prompts)
        args.out.write_text(json.dumps(out, indent=2))
    if "plain" in out["modes"] and "dflash2" in out["modes"]:
        for a, b in zip(out["modes"]["plain"]["prompts"], out["modes"]["dflash2"]["prompts"]):
            same = a["token_ids"] == b["token_ids"]
            b["tokens_match_plain"] = same
            if not same:
                print(f"[warn] {a['id']}: dflash2 tokens differ from plain tokens", file=sys.stderr)
        args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
