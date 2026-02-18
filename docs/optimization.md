# Agrichain AI Optimization Strategy

## Constraints
*   **Model Size**: < 400MB
*   **Hardware**: CPU Inference (Edge/Cloud)
*   **Requirement**: Real-time Streaming

## 1. Model Selection

### Vision Encoder: `EfficientNet-B1`
*   **Size**: ~30 MB (Weights)
*   **Performance**: State-of-the-art accuracy/compuataion ratio.
*   **Embedding Dim**: 1280
*   **Why**: Fits easily in memory, fast on CPU (approx 30-50ms per image).

### Language Model: `google/flan-t5-small`
*   **Size**: ~300 MB (FP32)
*   **Type**: Sequence-to-Sequence (Encoder-Decoder)
*   **Why**: 
    *   Strictly meets the <400MB limit.
    *   "Instruction Tuned" (Flan) means it follows the JSON formatting prompts much better than raw T5 or GPT-2 of similar size.
    *   Inference speed on CPU is acceptable (<200ms per token).

## 2. Quantization & Acceleration

### Dynamic Quantization (PyTorch)
For `Flan-T5-Small`, we apply dynamic quantization to reduce memory and increase speed on CPU.

```python
import torch
from transformers import AutoModelForSeq2SeqLM

model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
# Size reduction: ~300MB -> ~100MB
# Speedup: ~1.5x - 2x on compatible CPUs
```

### ONNX Runtime
To further optimize, we can export both models to ONNX.
*   **Graph Optimizations**: Fusion of layers (Conv+BN+Relu).
*   **Execution**: Multi-threaded execution via ONNX Runtime.

## 3. Caching & Vector Search
*   **FAISS Index**: `IndexFlatIP` is O(N) but for N=57k, it takes < 5ms.
*   **Response Caching**:
    *   Compute SHA256 of image.
    *   Check Redis/InMemory Cache.
    *   If hit, return previous diagnosis immediately (0ms latency).

## 4. Latency Budget (Target)
| Step | Time (CPU) |
| :--- | :--- |
| Preprocessing | 10ms |
| Image Embedding | 50ms |
| Retrieval (FAISS) | 5ms |
| Reranking | 20ms |
| LLM Generation | 50ms (First Token) + 30ms/token |
| **Total to First Token** | **~135ms** |

This meets the "Real-time" requirement for a responsive UI.
