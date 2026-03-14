# 📚 Documentation Folder - Quick Reference

## 🗂️ File Overview

| File                               | Purpose                              | When to Read                    |
| ---------------------------------- | ------------------------------------ | ------------------------------- |
| **`arch.md`**                      | Model architecture (PyTorch modules) | Understanding overall structure |
| **`TENSOR_SHAPES.md`**             | All 653 tensors with shapes          | Weight mapping, debugging       |
| **`GGML_NEMO_MAPPING.md`**         | C++ ↔ Python code mapping            | Implementing features           |
| **`STREAMING.md`**                 | Cache-aware streaming design         | Understanding real-time ASR     |
| **`STREAMING_ANALYSIS.md`**        | Streaming performance analysis       | Optimization                    |
| **`STREAMING-v2.md`**              | Streaming v2 implementation          | Advanced streaming              |
| **`STATUS.md`**                    | Implementation status & benchmarks   | Checking what's working         |
| **`TENSOR_FORMAT.md`**             | Tensor storage details               | GGUF conversion                 |
| **`GGML_PORT_PLAN.md`**            | Porting plan (12 phases)             | Development roadmap             |
| **`PLAN-raw.md`**                  | Original planning notes              | Historical context              |
| **`STATUS-raw.md`**                | Raw status notes                     | Development history             |
| **`instrumentable_modules_*.txt`** | Module hierarchy                     | Understanding NeMo structure    |
| **`SAFETENSOR_TO_GGUF_GUIDE.md`**  | SafeTensor conversion guide          | Converting models               |

---

## 🎯 Quick Navigation

### **For Beginners:**

1. Read `README.md` (project root)
2. Read `arch.md` - See model structure
3. Read `TENSOR_SHAPES.md` - Understand weights
4. Try running the examples

### **For Model Conversion:**

1. Read `SAFETENSOR_TO_GGUF_GUIDE.md`
2. Check `TENSOR_SHAPES.md` for expected names
3. Check `TENSOR_FORMAT.md` for format details
4. Use `scripts/convert_safetensor_to_gguf.py`

### **For Understanding Code:**

1. Read `GGML_NEMO_MAPPING.md` - See C++ ↔ Python mapping
2. Read `arch.md` - See PyTorch structure
3. Check `STATUS.md` - See what's implemented
4. Look at `src/nemo-ggml.cpp`

### **For Streaming Implementation:**

1. Read `STREAMING.md` - Main design doc
2. Check `STATUS.md` - See streaming status
3. Look at `src/nemo-stream.cpp`
4. Check `src/transcribe_stream.cpp` example

---

## 📊 Key Information from Docs

### Model Architecture (from `arch.md`)

```
EncDecRNNTBPEModel
├── preprocessor: Mel-spectrogram (128 mels)
├── encoder: ConformerEncoder
│   ├── pre_encode: ConvSubsampling (8x downsample)
│   └── layers: 24× ConformerLayer
│       ├── feed_forward1 (1024→4096→1024)
│       ├── self_attn (8 heads, 128 dim each)
│       ├── conv (depthwise + pointwise)
│       └── feed_forward2 (1024→4096→1024)
├── decoder: RNNTDecoder (2-layer LSTM, hidden=640)
└── joint: RNNTJoint (640→1025 vocab)
```

### Tensor Counts (from `TENSOR_SHAPES.md`)

- **Total tensors:** 653
- **ConvSubsampling:** 13 tensors
- **Per Conformer Layer:** 27 tensors × 24 layers = 648 tensors
- **Decoder:** 9 tensors
- **Joint:** 6 tensors
- **Positional Encoding:** 1 tensor

### Performance (from `STATUS.md`)

| Backend         | 20s Audio | RTF   | Notes       |
| --------------- | --------- | ----- | ----------- |
| CPU             | 5.8 sec   | 0.29x | Intel CPU   |
| CUDA (RTX 4080) | 2.0 sec   | 0.10x | 2.9x faster |
| CUDA Streaming  | 1.2 sec   | 0.06x | 4.8x faster |

**RTF = Real-Time Factor** (lower is better, <1.0 means faster than real-time)

### Streaming Configurations (from `STREAMING.md`)

| Mode       | Left | Right | Latency | Use Case          |
| ---------- | ---- | ----- | ------- | ----------------- |
| `[70, 0]`  | 70   | 0     | 80ms    | Ultra-low latency |
| `[70, 1]`  | 70   | 1     | 160ms   | Low latency       |
| `[70, 6]`  | 70   | 6     | 560ms   | Balanced          |
| `[70, 13]` | 70   | 13    | 1120ms  | Best quality      |

**Left context = 70 frames** = 5.6 seconds of audio history

### Memory Usage (from `STREAMING.md`)

Per concurrent stream:

- Attention cache: 6.9 MB (24 × 70 × 1024 × 4 bytes)
- Conv cache: 768 KB (24 × 1024 × 8 × 4 bytes)
- Decoder state: 10 KB
- **Total: ~7.7 MB per stream**

---

## 🔑 Important Concepts

### **1. GGML (from code)**

- Lightweight ML library for C/C++
- Operations: matrix mul, conv, layer norm, etc.
- Supports CPU, CUDA, Metal backends
- Column-major storage (opposite of PyTorch)

### **2. GGUF (from `TENSOR_FORMAT.md`)**

- File format for storing model weights
- Structure:
  - Header (magic, version, counts)
  - Metadata (hyperparameters, vocab)
  - Tensor info (names, shapes, types, offsets)
  - Tensor data (aligned, quantized)

### **3. Quantization (from conversion scripts)**

- **Q8_0**: 8-bit quantization, ~4× smaller, minimal quality loss
- **Q4_0**: 4-bit quantization, ~8× smaller, some quality loss
- **F16**: 16-bit float, 2× smaller, no quality loss
- **F32**: Original 32-bit float, no compression

### **4. RNN-T Decoding (from `GGML_NEMO_MAPPING.md`)**

- For each encoder frame:
  - Predict tokens until blank
  - Only update LSTM on non-blank
- Greedy decoding (argmax)
- Beam search not yet implemented

### **5. Cache-Aware Streaming (from `STREAMING.md`)**

- **K/V cache**: Store past attention keys/values
- **Conv cache**: Store past convolution inputs
- **Decoder state**: Maintain LSTM h/c across chunks
- Process in 80ms chunks with O(1) per chunk

---

## 🛠️ Development Workflow

### **Testing** (from `STATUS.md`)

```bash
# Build and run all tests
make test_ggml_weights test_ggml_compute
./test_ggml_weights    # Load weights
./test_ggml_compute    # Verify computation (16 tests)

# Streaming tests
make test_streaming
./test_streaming        # Cache and streaming tests
```

### **Building** (from project root)

```bash
# 1. Build GGML library first
cd ggml && mkdir -p build && cd build
cmake .. -DGGML_CUDA=ON    # Optional: enable CUDA
make -j8
cd ../..

# 2. Build nemotron-asr.cpp
make nemotron-asr.cpp
```

### **Conversion** (from scripts)

```bash
# NeMo to GGUF
python scripts/convert_to_gguf.py model.nemo output.gguf --quantize q8_0

# SafeTensor to GGUF (requires customization!)
python scripts/convert_safetensor_to_gguf.py \
    model.safetensors output.gguf \
    --config config.json \
    --tokenizer tokenizer.json \
    --quantize q8_0
```

---

## 📖 Related External Docs

- **GGML**: https://github.com/ggml-org/ggml
- **GGUF Spec**: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
- **NeMo**: https://docs.nvidia.com/deeplearning/nemo/
- **Conformer Paper**: https://arxiv.org/abs/2005.08100
- **RNN-T Paper**: https://arxiv.org/abs/1211.3711

---

## 💡 Tips

1. **Start simple**: Read `README.md` and `arch.md` first
2. **Understand tensors**: `TENSOR_SHAPES.md` is your friend for debugging
3. **Check status**: `STATUS.md` shows what's working and performance
4. **Conversion help**: `SAFETENSOR_TO_GGUF_GUIDE.md` for detailed steps
5. **Code mapping**: Use `GGML_NEMO_MAPPING.md` to find C++ ↔ Python equivalents

---

## 🎓 Summary

The `docs/` folder contains:

- **Architecture docs** (`arch.md`, `TENSOR_SHAPES.md`)
- **Implementation guides** (`GGML_NEMO_MAPPING.md`, `GGML_PORT_PLAN.md`)
- **Streaming design** (`STREAMING.md`, `STREAMING_ANALYSIS.md`)
- **Status tracking** (`STATUS.md`)
- **Conversion guides** (`SAFETENSOR_TO_GGUF_GUIDE.md`)

**Your next steps:**

1. ✅ Read `arch.md` to understand the model
2. ✅ Check `STATUS.md` for current capabilities
3. ✅ Try examples: `./transcribe.sh audio.wav`
4. ✅ If converting models: read `SAFETENSOR_TO_GGUF_GUIDE.md`

Happy coding! 🚀
