# 🗜️ Edge AI Optimization: FP32 vs INT8 Quantization

## 🧪 Experiment Overview
As AI models move from the cloud to edge devices, memory bandwidth and inference latency become critical bottlenecks. This project serves as a standalone benchmark comparing a standard 32-bit floating-point (FP32) object detection model against an 8-bit integer (INT8) quantized version.

The goal was to demonstrate the hardware-level benefits (and potential pitfalls) of dynamic quantization using **YOLOv8** and **ONNX Runtime** on CPU environments.

## 📊 Benchmark Results (CPU Inference)
| Metric | FP32 (Original) | INT8 (Quantized) | Improvement |
| :--- | :--- | :--- | :--- |
| **Model Footprint** | 12.3 MB | 3.3 MB | **3.7x Smaller** |
| **Inference Latency** | 210.5 ms | 219.8 ms | **~4% Slower** (See Analysis) |

*(Hardware: Standard CPU environment via Google Colab. Results averaged over 50 iterations.)*

## 🧠 Systems Analysis: The "Latency Anomaly"
You might notice the INT8 model is slightly *slower* than the FP32 model in this specific benchmark run. Why does this happen?

While dynamic quantization successfully shrinks the memory footprint by **3.7x** (drastically reducing the von Neumann bottleneck), INT8 arithmetic only accelerates inference if the underlying hardware has specialized vector instructions (such as **AVX-512 VNNI** on modern Intel CPUs or ARM NEON dot-product instructions).

If the CPU lacks these extensions, or if ONNX Runtime falls back to unoptimized kernels, the overhead of converting activations between FP32 and INT8 (Quantize/Dequantize nodes) at runtime costs more CPU cycles than the integer math saves.

**The Takeaway:** For Edge AI, INT8 quantization is strictly necessary to fit models into limited RAM (3.3 MB vs 12.3 MB). However, for latency gains, the software execution provider must perfectly align with the silicon's instruction set.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install ultralytics onnxruntime matplotlib`
3. Execute the benchmark:
```bash
python  YOLOqunatization.py
