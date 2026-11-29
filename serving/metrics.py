"""Thread-safe Prometheus and JSON telemetry for the retrieval serving microservice."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np


class ServingMetrics:
    """Tracks request counts, error rates, rolling p50/p95/p99 latencies, and cache stats."""

    def __init__(self, window_size: int = 1000) -> None:
        self._lock = threading.Lock()
        self._started_at = time.monotonic()
        self._requests: dict[tuple[str, int], int] = {}
        self._total_queries = 0
        self._latencies_ms: deque[float] = deque(maxlen=window_size)
        self._encode_ms: deque[float] = deque(maxlen=window_size)

    def record(
        self,
        *,
        endpoint: str,
        status_code: int,
        total_ms: float,
        encode_ms: float | None = None,
        query_count: int = 1,
    ) -> None:
        with self._lock:
            key = (endpoint, status_code)
            self._requests[key] = self._requests.get(key, 0) + 1
            self._total_queries += query_count
            self._latencies_ms.append(float(total_ms))
            if encode_ms is not None:
                self._encode_ms.append(float(encode_ms))

    @staticmethod
    def _percentiles(values: deque[float]) -> dict[str, float]:
        if not values:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "mean_ms": round(float(np.mean(arr)), 3),
        }

    def snapshot(self, *, cache_stats: dict | None = None, index_info: dict | None = None) -> dict:
        with self._lock:
            total_req = sum(self._requests.values())
            errors = sum(cnt for (_, code), cnt in self._requests.items() if code >= 500)
            by_endpoint = {
                f"{ep}:{code}": cnt for (ep, code), cnt in sorted(self._requests.items())
            }
            lat = self._percentiles(self._latencies_ms)
            enc = self._percentiles(self._encode_ms)
            uptime = round(time.monotonic() - self._started_at, 2)
        return {
            "uptime_seconds": uptime,
            "requests_total": total_req,
            "errors_total": errors,
            "queries_total": self._total_queries,
            "requests_by_endpoint": by_endpoint,
            "latency_ms": lat,
            "encode_latency_ms": enc,
            "cache": cache_stats or {},
            "index": index_info or {},
        }

    def to_prometheus(
        self,
        *,
        cache_stats: dict | None = None,
        index_info: dict | None = None,
    ) -> str:
        snap = self.snapshot(cache_stats=cache_stats, index_info=index_info)
        lines = [
            "# HELP vmr_uptime_seconds Serving process uptime in seconds.",
            "# TYPE vmr_uptime_seconds gauge",
            f"vmr_uptime_seconds {snap['uptime_seconds']}",
            "# HELP vmr_requests_total Total HTTP requests handled by endpoint and status.",
            "# TYPE vmr_requests_total counter",
        ]
        for key, count in snap["requests_by_endpoint"].items():
            endpoint, status = key.rsplit(":", 1)
            lines.append(
                f'vmr_requests_total{{endpoint="{endpoint}",status="{status}"}} {count}'
            )
        lines.extend(
            [
                "# HELP vmr_queries_total Total retrieval queries processed (including batches).",
                "# TYPE vmr_queries_total counter",
                f"vmr_queries_total {snap['queries_total']}",
                "# HELP vmr_latency_ms Rolling end-to-end request latency in milliseconds.",
                "# TYPE vmr_latency_ms gauge",
                f'vmr_latency_ms{{quantile="0.50"}} {snap["latency_ms"]["p50_ms"]}',
                f'vmr_latency_ms{{quantile="0.95"}} {snap["latency_ms"]["p95_ms"]}',
                f'vmr_latency_ms{{quantile="0.99"}} {snap["latency_ms"]["p99_ms"]}',
                "# HELP vmr_encode_latency_ms Rolling text encoder latency in milliseconds.",
                "# TYPE vmr_encode_latency_ms gauge",
                f'vmr_encode_latency_ms{{quantile="0.50"}} {snap["encode_latency_ms"]["p50_ms"]}',
                f'vmr_encode_latency_ms{{quantile="0.95"}} {snap["encode_latency_ms"]["p95_ms"]}',
            ]
        )
        cache = snap["cache"]
        if cache:
            lines.extend(
                [
                    "# HELP vmr_cache_hit_rate Text embedding LRU cache hit ratio.",
                    "# TYPE vmr_cache_hit_rate gauge",
                    f"vmr_cache_hit_rate {cache.get('hit_rate', 0.0)}",
                    "# HELP vmr_cache_entries Current number of cached text embeddings.",
                    "# TYPE vmr_cache_entries gauge",
                    f"vmr_cache_entries {cache.get('size', 0)}",
                ]
            )
        idx = snap["index"]
        if idx:
            lines.extend(
                [
                    "# HELP vmr_indexed_frames Total indexed video keyframes.",
                    "# TYPE vmr_indexed_frames gauge",
                    f"vmr_indexed_frames {idx.get('frames', 0)}",
                    "# HELP vmr_indexed_shots Total indexed video shots.",
                    "# TYPE vmr_indexed_shots gauge",
                    f"vmr_indexed_shots {idx.get('shots', 0)}",
                ]
            )
        return "\n".join(lines) + "\n"
