# HTTP Serving Load Benchmark

- **Machine**: `arm64` (`macOS-27.2.1-arm64-arm-64bit-Mach-O`)
- **Index**: `596` keyframes / `121` shots · `threads=4`

| Backend | Scenario | Queries/s (QPS) | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|---:|
| `pytorch` | Cold cache (c=1) | **81.3** | 12.23 | 12.48 | 12.59 |
| `pytorch` | Cold cache (c=4) | **133.8** | 29.14 | 35.31 | 36.26 |
| `pytorch` | Warm LRU cache (c=4) | **967.4** | 3.46 | 9.60 | 12.87 |
| `pytorch` | Cold batched (batch=16) | **67.0** | 266.02 | 297.65 | 300.44 |
| `onnx` | Cold cache (c=1) | **107.5** | 9.10 | 9.63 | 11.60 |
| `onnx` | Cold cache (c=4) | **187.5** | 19.98 | 25.40 | 28.89 |
| `onnx` | Warm LRU cache (c=4) | **891.8** | 3.84 | 10.56 | 13.68 |
| `onnx` | Cold batched (batch=16) | **69.2** | 232.88 | 290.24 | 305.70 |
