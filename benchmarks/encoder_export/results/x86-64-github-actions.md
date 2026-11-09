# CLIP encoder runtimes on AMD EPYC 9V74 80-Core Processor

`ViT-B-32-quickgelu` / `openai`, 4 CPU threads, 1000 COCO val2017 images, 5001 caption queries. Latency covers one forward pass and excludes tokenization and image decoding.

| Variant | Size (MB) | Text p50 (ms) | Text p95 (ms) | Image p50 (ms) | Image p95 (ms) | R@1 | R@5 | R@10 | MRR | Text cos | Image cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 (reference) | 577.1 | 83.95 | 94.3 | 128.87 | 140.15 | 0.4769 | 0.7806 | 0.8786 | 0.6108 | 1.00000 | 1.00000 |
| ONNX Runtime FP32 | 577.7 | 128.02 | 166.07 | 187.9 | 218.32 | 0.4769 | 0.7806 | 0.8786 | 0.6108 | 1.00000 | 1.00000 |
| ONNX Runtime INT8 (dynamic) | 225.1 | 45.4 | 67.41 | 55.78 | 84.15 | 0.3927 | 0.6817 | 0.7992 | 0.5242 | 0.82981 | 0.99023 |
| OpenVINO FP32 | 577.8 | 31.96 | 33.6 | 45.49 | 46.62 | 0.4783 | 0.7796 | 0.8794 | 0.6118 | 0.99996 | 0.99985 |
| OpenVINO INT8 (NNCF) | 147.6 | 18.74 | 20.3 | 25.74 | 26.53 | 0.4503 | 0.7409 | 0.8650 | 0.5834 | 0.94296 | 0.98296 |

Library versions: torch 2.15.0+cpu, open_clip 4.2.1, onnx 1.23.2, onnxruntime 1.31.1, openvino 2026.4.1, nncf 3.4.0.
