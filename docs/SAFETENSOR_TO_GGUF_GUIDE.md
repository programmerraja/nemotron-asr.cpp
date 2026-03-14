# 📖 SafeTensor to GGUF Conversion Guide

## 🎯 Overview

This guide explains how to convert ASR (Automatic Speech Recognition) models from SafeTensor format to GGUF format for use with nemotron-asr.cpp.

---

## ✅ What You Need

### 1. **Model Files**

```
your-model/
├── model.safetensors      # Model weights (required)
├── config.json           # Model configuration (required)
└── tokenizer.json        # Vocabulary/tokenizer (required)
```

### 2. **Python Dependencies**

```bash
pip install safetensors numpy
```

### 3. **Model Architecture Match**

⚠️ **CRITICAL**: The model must have a **compatible architecture** with nemotron-asr.cpp:

- Conformer-based encoder
- RNN-T (Recurrent Neural Network Transducer) decoder
- LSTM prediction network
- Joint network

If your model has a different architecture (e.g., Whisper, Wav2Vec2), you'll need to implement the architecture in C++ first!

---

## 🔍 Step 1: Inspect Your Model

### Check SafeTensor Contents

```python
from safetensors import safe_open

model_path = "model.safetensors"

with safe_open(model_path, framework="numpy") as f:
    print(f"Total tensors: {len(f.keys())}")
    print("\nFirst 10 tensor names:")
    for i, key in enumerate(list(f.keys())[:10]):
        tensor = f.get_tensor(key)
        print(f"  {key}: {tensor.shape}")
```

### Check Config

```python
import json

with open("config.json", "r") as f:
    config = json.load(f)
    print(json.dumps(config, indent=2))
```

Look for these parameters:

- `n_mels` or `num_mel_bins` - Mel spectrogram features (should be 128)
- `d_model` or `hidden_size` - Model dimension
- `n_heads` or `num_attention_heads` - Attention heads
- `n_layers` or `num_hidden_layers` - Number of layers
- `vocab_size` - Vocabulary size

---

## 🗺️ Step 2: Create Tensor Name Mapping

**This is the hardest part!** You need to map SafeTensor names to NeMo format.

### Example Mapping Discovery Process:

1. **List all tensor names** from your SafeTensor file
2. **Compare with NeMo names** from `docs/TENSOR_SHAPES.md`
3. **Create mapping dictionary**

```python
# Example - ADAPT FOR YOUR MODEL!
SAFETENSOR_TO_NEMO = {
    # Encoder subsampling
    "encoder.conv.0.weight": "encoder.pre_encode.conv.0.weight",
    "encoder.conv.0.bias": "encoder.pre_encode.conv.0.bias",

    # Conformer layers (for each layer 0-23)
    "encoder.layers.{i}.attention.query.weight": "encoder.layers.{i}.self_attn.linear_q.weight",
    "encoder.layers.{i}.attention.key.weight": "encoder.layers.{i}.self_attn.linear_k.weight",
    "encoder.layers.{i}.attention.value.weight": "encoder.layers.{i}.self_attn.linear_v.weight",
    "encoder.layers.{i}.attention.output.weight": "encoder.layers.{i}.self_attn.linear_out.weight",

    "encoder.layers.{i}.ffn.fc1.weight": "encoder.layers.{i}.feed_forward1.linear1.weight",
    "encoder.layers.{i}.ffn.fc2.weight": "encoder.layers.{i}.feed_forward1.linear2.weight",

    "encoder.layers.{i}.conv.depthwise.weight": "encoder.layers.{i}.conv.depthwise_conv.weight",
    "encoder.layers.{i}.conv.pointwise1.weight": "encoder.layers.{i}.conv.pointwise_conv1.weight",
    "encoder.layers.{i}.conv.pointwise2.weight": "encoder.layers.{i}.conv.pointwise_conv2.weight",

    # Decoder
    "decoder.embedding.weight": "decoder.prediction.embed.weight",
    "decoder.lstm.weight_ih_l0": "decoder.prediction.dec_rnn.lstm.weight_ih_l0",
    "decoder.lstm.weight_hh_l0": "decoder.prediction.dec_rnn.lstm.weight_hh_l0",

    # Joint network
    "joint.encoder_proj.weight": "joint.enc.weight",
    "joint.decoder_proj.weight": "joint.pred.weight",
    "joint.output.weight": "joint.joint_net.2.weight",
}
```

### Reference: Expected NeMo Tensor Names

See `docs/TENSOR_SHAPES.md` for the complete list. Key patterns:

```
# Encoder subsampling
encoder.pre_encode.conv.{0,2,3,5,6}.{weight,bias}
encoder.pre_encode.out.{weight,bias}

# Conformer layers (i = 0-23)
encoder.layers.{i}.norm_feed_forward1.{weight,bias}
encoder.layers.{i}.feed_forward1.linear{1,2}.weight
encoder.layers.{i}.norm_self_att.{weight,bias}
encoder.layers.{i}.self_attn.linear_{q,k,v,pos,out}.weight
encoder.layers.{i}.self_attn.pos_bias_{u,v}
encoder.layers.{i}.norm_conv.{weight,bias}
encoder.layers.{i}.conv.pointwise_conv{1,2}.weight
encoder.layers.{i}.conv.depthwise_conv.weight
encoder.layers.{i}.conv.batch_norm.{weight,bias}
encoder.layers.{i}.norm_feed_forward2.{weight,bias}
encoder.layers.{i}.feed_forward2.linear{1,2}.weight
encoder.layers.{i}.norm_out.{weight,bias}

# Decoder
decoder.prediction.embed.weight
decoder.prediction.dec_rnn.lstm.weight_{ih,hh}_l{0,1}
decoder.prediction.dec_rnn.lstm.bias_{ih,hh}_l{0,1}

# Joint
joint.enc.{weight,bias}
joint.pred.{weight,bias}
joint.joint_net.2.{weight,bias}
```

---

## 🔧 Step 3: Customize the Conversion Script

Edit `scripts/convert_safetensor_to_gguf.py`:

### Update `map_tensor_name()` function:

```python
def map_tensor_name(safetensor_name: str) -> str:
    """Map SafeTensor name to NeMo format."""

    # Direct mappings
    SIMPLE_MAPPINGS = {
        "encoder.embed.weight": "encoder.pre_encode.out.weight",
        # ... add your mappings
    }

    if safetensor_name in SIMPLE_MAPPINGS:
        return SIMPLE_MAPPINGS[safetensor_name]

    # Pattern-based mappings with layer index
    import re

    # Example: encoder.layers.5.attention.query.weight
    #       → encoder.layers.5.self_attn.linear_q.weight
    match = re.match(r'encoder\.layers\.(\d+)\.attention\.query\.weight', safetensor_name)
    if match:
        layer_idx = match.group(1)
        return f"encoder.layers.{layer_idx}.self_attn.linear_q.weight"

    # Add more pattern matches...

    # Fallback: return as-is (might fail)
    print(f"Warning: No mapping for {safetensor_name}")
    return safetensor_name
```

### Update `load_vocabulary()` function:

```python
def load_vocabulary(tokenizer_path: str) -> bytes:
    """Load vocabulary from your tokenizer format."""

    with open(tokenizer_path, 'r') as f:
        tokenizer_data = json.load(f)

    # Adapt based on your tokenizer format:

    # Option 1: HuggingFace tokenizer
    if "model" in tokenizer_data and "vocab" in tokenizer_data["model"]:
        vocab = list(tokenizer_data["model"]["vocab"].keys())

    # Option 2: Direct vocab list
    elif "vocab" in tokenizer_data:
        vocab = tokenizer_data["vocab"]

    # Option 3: Added tokens
    elif "added_tokens" in tokenizer_data:
        vocab = [t["content"] for t in tokenizer_data["added_tokens"]]

    # Format as GGUF expects (8 bytes per token)
    WORD_SIZE_BYTES = 8
    rv = bytearray(len(vocab) * WORD_SIZE_BYTES)
    for i, token in enumerate(vocab):
        encoded = token.encode("utf-8") + b"\0"
        if len(encoded) > WORD_SIZE_BYTES:
            encoded = encoded[:WORD_SIZE_BYTES-1] + b"\0"
        rv[i * WORD_SIZE_BYTES:i * WORD_SIZE_BYTES + len(encoded)] = encoded

    return bytes(rv)
```

---

## ▶️ Step 4: Run the Conversion

```bash
# Basic conversion (F32 - full precision)
python scripts/convert_safetensor_to_gguf.py \
    model.safetensors \
    output.gguf \
    --config config.json \
    --tokenizer tokenizer.json

# With Q8_0 quantization (recommended)
python scripts/convert_safetensor_to_gguf.py \
    model.safetensors \
    output-q8.gguf \
    --config config.json \
    --tokenizer tokenizer.json \
    --quantize q8_0

# With F16 quantization
python scripts/convert_safetensor_to_gguf.py \
    model.safetensors \
    output-f16.gguf \
    --config config.json \
    --tokenizer tokenizer.json \
    --quantize f16
```

---

## ✅ Step 5: Verify the Conversion

### Check file size:

```bash
ls -lh output.gguf
# Should be similar to original model size (or smaller if quantized)
```

### Try loading in nemotron-asr.cpp:

```bash
# Build the executable first
make nemotron-asr.cpp

# Test transcription
ffmpeg -i test.mp3 -ar 16000 -ac 1 -f s16le test.pcm
./nemotron-asr.cpp output.gguf test.pcm 70 13
```

If you get errors, check:

1. **Tensor name mismatches** - Missing or incorrectly named tensors
2. **Shape mismatches** - Wrong dimensions
3. **Missing vocabulary** - Tokenizer not loaded correctly

---

## 🐛 Common Issues & Solutions

### Issue 1: "Tensor not found: encoder.layers.0.self_attn.linear_q.weight"

**Solution:** Your tensor names don't match. Update the `map_tensor_name()` function.

```python
# Debug: Print all your tensor names
from safetensors import safe_open
with safe_open("model.safetensors", framework="numpy") as f:
    for key in sorted(f.keys()):
        print(key)
```

### Issue 2: "Shape mismatch for tensor X"

**Solution:** Your model architecture is different. You may need to:

- Transpose weights (PyTorch vs. GGML convention)
- Reshape tensors
- Check if your model uses different dimensions

### Issue 3: "Vocabulary size mismatch"

**Solution:** Check your tokenizer:

```python
import json
with open("tokenizer.json") as f:
    data = json.load(f)
    # Find where vocab is stored
    print(json.dumps(data, indent=2))
```

### Issue 4: Model architecture is completely different

**Solution:** You'll need to:

1. Understand your model's architecture
2. Implement it in C++ (like `nemo-ggml.cpp`)
3. This is a significant undertaking!

---

## 📋 Checklist

Before running the conversion, ensure:

- [ ] SafeTensor file loads correctly
- [ ] Config.json contains all necessary hyperparameters
- [ ] Tokenizer.json contains vocabulary
- [ ] Tensor name mapping is complete (all ~653 tensors mapped)
- [ ] Model architecture matches Conformer + RNN-T
- [ ] Tensor shapes match expected dimensions

---

## 🎓 Learning Resources

To understand the conversion better, read:

1. **`docs/TENSOR_SHAPES.md`** - See all expected tensors and shapes
2. **`docs/arch.md`** - Understand the model architecture
3. **`scripts/convert_to_gguf.py`** - Reference implementation for .nemo files
4. **GGUF specification**: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md

---

## 💡 Alternative: If Your Model is Different

If your SafeTensor model has a **different architecture** (e.g., Whisper, Wav2Vec2, Hubert):

1. **Option A**: Find or create a GGML implementation for that architecture
   - Check: https://github.com/ggml-org/ggml/tree/master/examples
   - whisper.cpp: https://github.com/ggerganov/whisper.cpp

2. **Option B**: Convert to a supported format first
   - Some models can be converted to NeMo format
   - Check NVIDIA NeMo documentation

3. **Option C**: Implement the architecture yourself in C++
   - Study `src/nemo-ggml.cpp` as a reference
   - Implement your model's layers using GGML operations
   - This is advanced but gives you full control

---

## 📞 Need Help?

If you're stuck:

1. **Check existing implementations**: Look for GGML/GGUF conversions of similar models
2. **Compare tensor names**: Use the debug script above to list all tensors
3. **Verify architecture**: Make sure your model matches the Conformer + RNN-T structure

**Remember:** This is a template. Every model is different, and you'll need to customize the mapping for your specific model!

---

## 📝 Summary

**What you need to provide:**

1. ✅ Model files (safetensors, config, tokenizer)
2. ✅ Tensor name mapping (customize `map_tensor_name()`)
3. ✅ Vocabulary loading (customize `load_vocabulary()`)
4. ✅ Model config (hyperparameters)

**The script handles:**

- ✅ Reading SafeTensor format
- ✅ Quantization (Q8_0, F16)
- ✅ GGUF file writing
- ✅ Tensor alignment and formatting

**You customize:**

- ❗ Tensor name mapping (critical!)
- ❗ Vocabulary extraction
- ❗ Config parameters

Good luck! 🚀
