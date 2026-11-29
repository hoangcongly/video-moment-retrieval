"""Reproducible HTTP serving load benchmark (PyTorch vs ONNX, cold vs warm cache, batching).

Starts an isolated uvicorn server for each configured backend and measures end-to-end
HTTP throughput (QPS) and latency percentiles (p50, p95, p99) over real requests.

Usage:
    python -m serving.load_test --index demo/.cache/big_buck_bunny \
        --onnx serving/.cache/clip_text.onnx \
        --out benchmarks/serving/results/apple-m5.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

BASE_QUERIES = [
    "a giant rabbit standing in a green meadow",
    "a butterfly flying near yellow flowers",
    "a squirrel holding a nut on a tree branch",
    "three small rodents laughing in the forest",
    "two birds chirping in a sunny morning",
    "a bunny walking out of a dark cave",
    "a flying squirrel gliding between trees",
    "a close up of a white rabbit face",
    "a wooden bow and arrow aimed at a target",
    "a rodent throwing a stone at a butterfly",
    "tall green pine trees in bright sunlight",
    "a rabbit sharpening sticks in a clearing",
    "a red apple falling from a branch",
    "a small blue bird sitting on a twig",
    "a bunny sleeping peacefully on the grass",
    "a forest path surrounded by green leaves",
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(base_url: str, timeout_s: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = client.get(f"{base_url}/ready")
                if resp.status_code == 200:
                    return resp.json()
            except Exception:
                pass
            time.sleep(0.25)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def _summarize(latencies_ms: list[float], elapsed_s: float, total_queries: int) -> dict:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "queries": total_queries,
        "requests": len(latencies_ms),
        "elapsed_s": round(elapsed_s, 3),
        "qps": round(total_queries / max(elapsed_s, 1e-6), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def _run_single_scenario(
    base_url: str,
    queries: list[str],
    *,
    concurrency: int,
) -> dict:
    def _call(text: str) -> float:
        t0 = time.perf_counter()
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{base_url}/v1/search", json={"queries": [text], "top_k": 5})
            resp.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0

    t_start = time.perf_counter()
    if concurrency == 1:
        with httpx.Client(timeout=30.0) as client:
            latencies = []
            for text in queries:
                t0 = time.perf_counter()
                resp = client.post(f"{base_url}/v1/search", json={"queries": [text], "top_k": 5})
                resp.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000.0)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            latencies = list(pool.map(_call, queries))
    elapsed = time.perf_counter() - t_start
    return _summarize(latencies, elapsed, total_queries=len(queries))


def _run_batch_scenario(
    base_url: str,
    batches: list[list[str]],
) -> dict:
    latencies: list[float] = []
    total_q = sum(len(b) for b in batches)
    t_start = time.perf_counter()
    with httpx.Client(timeout=60.0) as client:
        for batch in batches:
            payload = {"items": [{"queries": [q]} for q in batch], "top_k": 5}
            t0 = time.perf_counter()
            resp = client.post(f"{base_url}/v1/search/batch", json=payload)
            resp.raise_for_status()
            latencies.append((time.perf_counter() - t0) * 1000.0)
    elapsed = time.perf_counter() - t_start
    return _summarize(latencies, elapsed, total_queries=total_q)


def benchmark_backend(
    *,
    backend: str,
    index_dir: Path,
    model_path: Path | None,
    threads: int,
    n_cold: int,
    n_warm: int,
    n_batches: int,
    batch_size: int,
) -> dict:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(
        {
            "SERVING_INDEX_DIR": str(index_dir),
            "SERVING_BACKEND": backend,
            "SERVING_THREADS": str(threads),
            "SERVING_CACHE_SIZE": "2048",
        }
    )
    if model_path is not None:
        env["SERVING_MODEL_PATH"] = str(model_path)
    else:
        env.pop("SERVING_MODEL_PATH", None)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "serving.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = _wait_ready(base_url)

        # Warmup JIT / thread pools with distinct warmup queries
        _run_single_scenario(base_url, [f"warmup scene {i}" for i in range(6)], concurrency=1)

        # 1. Cold cache, single-thread (every query unique)
        cold_c1 = _run_single_scenario(
            base_url,
            [f"{BASE_QUERIES[i % len(BASE_QUERIES)]} variant {i}" for i in range(n_cold)],
            concurrency=1,
        )

        # 2. Cold cache, concurrency=4
        cold_c4 = _run_single_scenario(
            base_url,
            [f"{BASE_QUERIES[i % len(BASE_QUERIES)]} concurrent {i}" for i in range(n_cold)],
            concurrency=4,
        )

        # 3. Warm cache, concurrency=4 (queries repeat from BASE_QUERIES)
        _run_single_scenario(base_url, BASE_QUERIES, concurrency=1)
        warm_c4 = _run_single_scenario(
            base_url,
            [BASE_QUERIES[i % len(BASE_QUERIES)] for i in range(n_warm)],
            concurrency=4,
        )

        # 4. Batched cold inference (batch_size unique queries per HTTP request)
        batches = [
            [
                f"{BASE_QUERIES[(b * batch_size + i) % len(BASE_QUERIES)]} batch {b}-{i}"
                for i in range(batch_size)
            ]
            for b in range(n_batches)
        ]
        batched = _run_batch_scenario(base_url, batches)

        with httpx.Client(timeout=10.0) as client:
            metrics_snap = client.get(f"{base_url}/metrics/json").json()

        return {
            "backend": backend,
            "ready_info": ready,
            "cold_c1": cold_c1,
            "cold_c4": cold_c4,
            "warm_c4": warm_c4,
            "batch_cold": {**batched, "batch_size": batch_size},
            "server_metrics": metrics_snap,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def render_markdown(report: dict) -> str:
    lines = [
        "# HTTP Serving Load Benchmark",
        "",
        f"- **Machine**: `{report['machine']}` (`{report['platform']}`)",
        f"- **Index**: `{report['index_frames']}` keyframes / `{report['index_shots']}` shots · "
        f"`threads={report['threads']}`",
        "",
        "| Backend | Scenario | Queries/s (QPS) | p50 (ms) | p95 (ms) | p99 (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for res in report["results"]:
        b = res["backend"]
        for key, label in (
            ("cold_c1", "Cold cache (c=1)"),
            ("cold_c4", "Cold cache (c=4)"),
            ("warm_c4", "Warm LRU cache (c=4)"),
            ("batch_cold", f"Cold batched (batch={res['batch_cold']['batch_size']})"),
        ):
            s = res[key]
            lines.append(
                f"| `{b}` | {label} | **{s['qps']:.1f}** | {s['p50_ms']:.2f} | "
                f"{s['p95_ms']:.2f} | {s['p99_ms']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HTTP serving load benchmark")
    parser.add_argument("--index", type=Path, default=Path("demo/.cache/big_buck_bunny"))
    parser.add_argument("--onnx", type=Path, default=None, help="optional ONNX text encoder path")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cold", type=int, default=60)
    parser.add_argument("--warm", type=int, default=160)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--label", default=platform.machine())
    parser.add_argument("--out", type=Path, default=Path("benchmarks/serving/results/latest.json"))
    args = parser.parse_args()

    results = [
        benchmark_backend(
            backend="pytorch",
            index_dir=args.index,
            model_path=None,
            threads=args.threads,
            n_cold=args.cold,
            n_warm=args.warm,
            n_batches=args.batches,
            batch_size=args.batch_size,
        )
    ]
    if args.onnx is not None and args.onnx.is_file():
        results.append(
            benchmark_backend(
                backend="onnx",
                index_dir=args.index,
                model_path=args.onnx,
                threads=args.threads,
                n_cold=args.cold,
                n_warm=args.warm,
                n_batches=args.batches,
                batch_size=args.batch_size,
            )
        )

    ready0 = results[0]["ready_info"]
    report = {
        "label": args.label,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "threads": args.threads,
        "index_frames": ready0["indexed_frames"],
        "index_shots": ready0["indexed_shots"],
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(md_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
