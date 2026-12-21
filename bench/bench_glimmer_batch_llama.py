#!/usr/bin/env python3
"""Multi-user concurrent batch benchmark for Muse Glimmer 1.5 on llama-server (and optional loopy serve).

Launches llama-server with `-np B -c (B * slot_ctx) -ngl 999 -fa on --no-cache-prompt --spec-type none`
for each requested batch size B, sends B distinct prompts concurrently synchronized on a barrier
(1 warmup + --reps timed passes), and reports aggregate decode tok/s, per-stream tok/s, TTFT, and
GPU VRAM used (via nvidia-smi).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llama_runner import find_free_port, resolve_llama_bin  # noqa: E402

MODEL = Path("/data/home/.cache/loopy/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
DRAFTER = Path("/data/home/.cache/loopy/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")


def gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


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
    except Exception as exc:
        return f"unknown ({exc})"


class LlamaBatchServer:
    def __init__(
        self,
        model: Path,
        batch_size: int,
        slot_ctx: int,
        log_path: Path,
        drafter: Path | None = None,
        draft_len: int = 15,
    ) -> None:
        self.port = find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        total_ctx = batch_size * slot_ctx
        self.cmd = [
            resolve_llama_bin("llama-server"),
            "-m", str(model),
            "-ngl", "999",
            "-fa", "on",
            "-c", str(total_ctx),
            "-np", str(batch_size),
            "--no-cache-prompt",
            "--host", "127.0.0.1",
            "--port", str(self.port),
        ]
        if drafter is not None:
            self.cmd += [
                "--model-draft", str(drafter),
                "-ngld", "999",
                "--spec-type", "draft-dflash2",
                "--spec-draft-n-max", str(draft_len),
            ]
        else:
            self.cmd += ["--spec-type", "none"]
        self.log = open(log_path, "w")
        self.proc: subprocess.Popen[str] | None = None
        self.load_s = 0.0

    def __enter__(self) -> "LlamaBatchServer":
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, text=True)
        deadline = t0 + 300.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log.name}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        self.load_s = time.perf_counter() - t0
                        return self
            except Exception:
                time.sleep(0.3)
        raise RuntimeError("llama-server did not become healthy in 300 s")

    def __exit__(self, *exc: Any) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

    def complete_stream(self, prompt: str, max_tokens: int) -> dict[str, Any]:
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
            "stream": True,
        }
        req = urllib.request.Request(
            f"{self.url}/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        t_first: float | None = None
        final_obj: dict[str, Any] = {}
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                evt = json.loads(body)
                if t_first is None and (evt.get("content") or evt.get("stop")):
                    t_first = time.perf_counter()
                if evt.get("stop"):
                    final_obj = evt
                    break
        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end
        timings = final_obj.get("timings") or {}
        return {
            "prompt_tokens": int(timings.get("prompt_n", 0)),
            "generated_tokens": int(timings.get("predicted_n", 0)),
            "prompt_ms": float(timings.get("prompt_ms", 0.0)),
            "predicted_ms": float(timings.get("predicted_ms", 0.0)),
            "predicted_per_second": float(timings.get("predicted_per_second", 0.0)),
            "t_start": t0,
            "t_first": t_first,
            "t_end": t_end,
            "ttft_ms": (t_first - t0) * 1000.0,
        }

    def run_batch(self, prompts: list[dict[str, Any]], batch_size: int, max_tokens: int) -> dict[str, Any]:
        barrier = threading.Barrier(batch_size)
        chosen = [prompts[i % len(prompts)] for i in range(batch_size)]

        def worker(idx: int) -> dict[str, Any]:
            p = chosen[idx]
            barrier.wait()
            res = self.complete_stream(p["prompt"], max_tokens)
            res["slot"] = idx
            res["prompt_id"] = p["id"]
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            results = list(ex.map(worker, range(batch_size)))

        t0 = min(r["t_start"] for r in results)
        t_first = min(r["t_first"] for r in results)
        t_last_ttft = max(r["t_first"] for r in results)
        t_end = max(r["t_end"] for r in results)
        total_prompt = sum(r["prompt_tokens"] for r in results)
        total_gen = sum(r["generated_tokens"] for r in results)
        decode_window_ms = max(1e-6, (t_end - t_first) * 1000.0)
        steady_decode_ms = max(1e-6, (t_end - t_last_ttft) * 1000.0)
        wall_ms = max(1e-6, (t_end - t0) * 1000.0)
        sum_reported_decode = sum(r["predicted_per_second"] for r in results)
        return {
            "total_prompt_tokens": total_prompt,
            "total_generated_tokens": total_gen,
            "prefill_ms": (t_last_ttft - t0) * 1000.0,
            "decode_window_ms": decode_window_ms,
            "steady_decode_ms": steady_decode_ms,
            "total_wall_ms": wall_ms,
            "aggregate_decode_tok_s": total_gen / (decode_window_ms / 1000.0),
            "aggregate_steady_decode_tok_s": total_gen / (steady_decode_ms / 1000.0),
            "sum_reported_decode_tok_s": sum_reported_decode,
            "aggregate_e2e_gen_tok_s": total_gen / (wall_ms / 1000.0),
            "per_stream_decode_tok_s": (total_gen / (decode_window_ms / 1000.0)) / batch_size,
            "mean_ttft_ms": statistics.fmean(r["ttft_ms"] for r in results),
            "max_ttft_ms": max(r["ttft_ms"] for r in results),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--drafter", type=Path, default=None)
    ap.add_argument("--prompts-json", type=Path, required=True)
    ap.add_argument("--batch", default="1,2,3,4,8,16,32")
    ap.add_argument("--slot-ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prompts = json.loads(args.prompts_json.read_text())["prompts"]
    batches = [int(x.strip()) for x in args.batch.split(",") if x.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in batches:
        log_path = args.out.with_suffix(f".b{b}.log")
        try:
            with LlamaBatchServer(args.model, b, args.slot_ctx, log_path, drafter=args.drafter) as srv:
                srv.run_batch(prompts, b, min(16, args.max_tokens))
                vram_mib = gpu_mem_mib()
                samples = [srv.run_batch(prompts, b, args.max_tokens) for _ in range(args.reps)]
                agg_vals = [s["aggregate_decode_tok_s"] for s in samples]
                steady_vals = [s["aggregate_steady_decode_tok_s"] for s in samples]
                sum_vals = [s["sum_reported_decode_tok_s"] for s in samples]
                e2e_vals = [s["aggregate_e2e_gen_tok_s"] for s in samples]
                med_idx = sorted(range(len(agg_vals)), key=lambda i: agg_vals[i])[len(agg_vals) // 2]
                med = samples[med_idx]
                row = {
                    "batch_size": b,
                    "slot_ctx": args.slot_ctx,
                    "total_ctx": b * args.slot_ctx,
                    "vram_mib": vram_mib,
                    "load_s": srv.load_s,
                    "total_prompt_tokens": med["total_prompt_tokens"],
                    "total_generated_tokens": med["total_generated_tokens"],
                    "aggregate_decode_tok_s": statistics.median(agg_vals),
                    "aggregate_steady_decode_tok_s": statistics.median(steady_vals),
                    "sum_reported_decode_tok_s": statistics.median(sum_vals),
                    "aggregate_e2e_gen_tok_s": statistics.median(e2e_vals),
                    "per_stream_decode_tok_s": statistics.median(agg_vals) / b,
                    "mean_ttft_ms": med["mean_ttft_ms"],
                    "max_ttft_ms": med["max_ttft_ms"],
                    "samples_aggregate_decode_tok_s": agg_vals,
                }
                rows.append(row)
                print(
                    f"[llama B={b:2d}] agg_decode={row['aggregate_decode_tok_s']:7.1f} tok/s "
                    f"(steady={row['aggregate_steady_decode_tok_s']:7.1f}, per_stream={row['per_stream_decode_tok_s']:5.1f}, "
                    f"e2e={row['aggregate_e2e_gen_tok_s']:7.1f}, vram={vram_mib} MiB)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[llama B={b:2d}] FAILED: {exc}", flush=True)
            rows.append({"batch_size": b, "slot_ctx": args.slot_ctx, "error": str(exc)})
        out = {
            "engine": "llama.cpp",
            "llama_version": llama_version(),
            "model": str(args.model),
            "drafter": str(args.drafter) if args.drafter else None,
            "slot_ctx": args.slot_ctx,
            "max_tokens": args.max_tokens,
            "reps": args.reps,
            "batches": rows,
        }
        args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
