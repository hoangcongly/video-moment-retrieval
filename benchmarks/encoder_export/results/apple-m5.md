# CLIP encoder runtimes on Apple M5

`ViT-B-32-quickgelu` / `openai`, 4 CPU threads, 1000 COCO val2017 images, 5001 caption queries. Latency covers one forward pass and excludes tokenization and image decoding.

| Variant | Size (MB) | Text p50 (ms) | Text p95 (ms) | Image p50 (ms) | Image p95 (ms) | R@1 | R@5 | R@10 | MRR | Text cos | Image cos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 (reference) | 577.1 | 10.7 | 11.1 | 15.88 | 17.16 | 0.4769 | 0.7806 | 0.8786 | 0.6108 | 1.00000 | 1.00000 |
| ONNX Runtime FP32 | 577.7 | 7.84 | 9.15 | 11.72 | 13.74 | 0.4769 | 0.7806 | 0.8786 | 0.6108 | 1.00000 | 1.00000 |
| ONNX Runtime INT8 (dynamic) | 225.1 | 7.64 | 7.93 | 11.05 | 11.92 | 0.4727 | 0.7718 | 0.8748 | 0.6050 | 0.99268 | 0.99447 |
| OpenVINO FP32 | 577.8 | 13.14 | 14.18 | 19.57 | 21.0 | 0.4787 | 0.7822 | 0.8780 | 0.6124 | 0.99940 | 0.99947 |
| OpenVINO INT8 (NNCF) | 147.6 | 10.61 | 17.86 | 18.19 | 25.3 | 0.4137 | 0.7115 | 0.8286 | 0.5482 | 0.93739 | 0.88330 |

Library versions: torch 2.15.0, open_clip 4.2.1, onnx 1.23.2, onnxruntime 1.31.1, openvino 2026.4.1, nncf 3.4.0.
