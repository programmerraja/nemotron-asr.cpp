#!/usr/bin/env python3
"""
Convert SafeTensor ASR model weights to GGUF format.

This is a template script - you'll need to adapt it for your specific model:
1. Update SAFETENSOR_TO_NEMO_MAPPING for your model's tensor names
2. Update MODEL_CONFIG with your model's hyperparameters
3. Load vocabulary from your tokenizer

Usage:
    python convert_safetensor_to_gguf.py model.safetensors output.gguf
    python convert_safetensor_to_gguf.py model.safetensors output.gguf --quantize q8_0
"""

import argparse
import struct
import json
from pathlib import Path
from typing import Dict
import numpy as np

try:
    from safetensors import safe_open
except ImportError:
    print("Error: safetensors library not found")
    print("Install with: pip install safetensors")
    exit(1)

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

# Quantization constants
QK8_0 = 32  # Block size for Q8_0


def write_string(f, s: str | bytes):
    """Write a GGUF string (length + data)."""
    if isinstance(s, str):
        data = s.encode("utf-8")
    else:
        data = s
    f.write(struct.pack("<Q", len(data)))
    f.write(data)


def write_kv_string(f, key: str, value: str):
    """Write a string key-value pair."""
    write_string(f, key)
    f.write(struct.pack("<i", GGUF_TYPE_STRING))
    write_string(f, value)


def write_kv_uint32(f, key: str, value: int):
    """Write a uint32 key-value pair."""
    write_string(f, key)
    f.write(struct.pack("<i", GGUF_TYPE_UINT32))
    f.write(struct.pack("<I", value))


def quantize_q8_0(data: np.ndarray) -> bytes:
    """
    Quantize float32 array to Q8_0 format.

    Q8_0 block: 2 bytes scale (float16) + 32 bytes quantized values (int8)
    """
    data = data.astype(np.float32).flatten()
    n_elements = len(data)

    # Pad to multiple of block size
    if n_elements % QK8_0 != 0:
        pad_size = QK8_0 - (n_elements % QK8_0)
        data = np.pad(data, (0, pad_size), mode="constant", constant_values=0)

    n_blocks = len(data) // QK8_0
    blocks = data.reshape(n_blocks, QK8_0)

    # Compute scales for all blocks
    amax = np.max(np.abs(blocks), axis=1)
    scales = np.where(amax != 0, amax / 127.0, 0.0).astype(np.float16)

    # Quantize all blocks
    scales_expanded = scales[:, np.newaxis].astype(np.float32)
    scales_safe = np.where(scales_expanded != 0, scales_expanded, 1.0)
    quantized = np.round(blocks / scales_safe).astype(np.int8)
    quantized = np.where(scales_expanded != 0, quantized, 0).astype(np.int8)

    # Build output
    block_dtype = np.dtype([("scale", np.float16), ("quants", np.int8, QK8_0)])
    output_arr = np.empty(n_blocks, dtype=block_dtype)
    output_arr["scale"] = scales
    output_arr["quants"] = quantized

    return output_arr.tobytes()


def load_safetensor_model(path: str) -> Dict[str, np.ndarray]:
    """Load weights from SafeTensor file."""
    tensors = {}
    with safe_open(path, framework="numpy") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def load_vocabulary(tokenizer_path: str) -> bytes:
    """
    Load vocabulary from tokenizer.json

    TODO: Adapt this for your tokenizer format!
    This assumes a SentencePiece-style tokenizer.
    """
    if not Path(tokenizer_path).exists():
        print(f"Warning: tokenizer file not found: {tokenizer_path}")
        print("Using placeholder vocabulary")
        # Create placeholder vocab
        vocab = [f"<token_{i}>" for i in range(1025)]
    else:
        with open(tokenizer_path, "r") as f:
            tokenizer_data = json.load(f)

        # Extract vocabulary - adapt this based on your tokenizer format
        if "model" in tokenizer_data and "vocab" in tokenizer_data["model"]:
            vocab = list(tokenizer_data["model"]["vocab"].keys())
        else:
            print("Warning: Could not extract vocab from tokenizer")
            vocab = [f"<token_{i}>" for i in range(1025)]

    print(f"Loaded vocabulary with {len(vocab)} tokens")

    # Format as GGUF expects
    WORD_SIZE_BYTES = 8
    rv = bytearray(len(vocab) * WORD_SIZE_BYTES)
    for i, token in enumerate(vocab):
        encoded = token.encode("utf-8") + b"\0"
        if len(encoded) > WORD_SIZE_BYTES:
            encoded = encoded[: WORD_SIZE_BYTES - 1] + b"\0"
        rv[i * WORD_SIZE_BYTES : i * WORD_SIZE_BYTES + len(encoded)] = encoded

    return bytes(rv)


def map_tensor_name(safetensor_name: str) -> str:
    """
    Map SafeTensor tensor name to NeMo format.

    TODO: CUSTOMIZE THIS FOR YOUR MODEL!

    This is just an example mapping. Your model will have different names.
    """
    # Example mappings - ADAPT THESE!
    SAFETENSOR_TO_NEMO = {
        # Encoder layers
        "encoder.layers.{i}.self_attn.q_proj.weight": "encoder.layers.{i}.self_attn.linear_q.weight",
        "encoder.layers.{i}.self_attn.k_proj.weight": "encoder.layers.{i}.self_attn.linear_k.weight",
        "encoder.layers.{i}.self_attn.v_proj.weight": "encoder.layers.{i}.self_attn.linear_v.weight",
        "encoder.layers.{i}.self_attn.out_proj.weight": "encoder.layers.{i}.self_attn.linear_out.weight",
        # Add more mappings here...
    }

    # Simple passthrough for now
    # TODO: Implement your mapping logic
    return safetensor_name


def convert_safetensor_to_gguf(
    input_path: str,
    output_path: str,
    config_path: str = None,
    tokenizer_path: str = None,
    quantize: str = None,
):
    """Convert SafeTensor model to GGUF format."""

    print(f"Loading SafeTensor model from {input_path}...")
    tensors = load_safetensor_model(input_path)
    print(f"Loaded {len(tensors)} tensors")

    # Load configuration
    # TODO: Load from your config.json if available
    if config_path and Path(config_path).exists():
        with open(config_path, "r") as f:
            config = json.load(f)
        print(f"Loaded config from {config_path}")
    else:
        print("Warning: Using default configuration")
        config = {}

    # Model hyperparameters - CUSTOMIZE THESE!
    hparams = {
        "nemo.n_mels": config.get("n_mels", 128),
        "nemo.d_model": config.get("d_model", 1024),
        "nemo.n_heads": config.get("n_heads", 8),
        "nemo.d_head": config.get("d_head", 128),
        "nemo.d_ff": config.get("d_ff", 4096),
        "nemo.n_layers": config.get("n_layers", 24),
        "nemo.kernel_size": config.get("kernel_size", 9),
        "nemo.vocab_size": config.get("vocab_size", 1025),
        "nemo.decoder_dim": config.get("decoder_dim", 640),
        "nemo.joint_dim": config.get("joint_dim", 640),
    }

    # Load vocabulary
    if tokenizer_path:
        vocab = load_vocabulary(tokenizer_path)
    else:
        print("Warning: No tokenizer provided, using placeholder")
        vocab = load_vocabulary("")

    # Parse quantization
    ggml_quant_type = GGML_TYPE_F32
    quant_name = "F32"
    if quantize:
        quantize = quantize.lower()
        if quantize in ("q8_0", "q8"):
            ggml_quant_type = GGML_TYPE_Q8_0
            quant_name = "Q8_0"
        elif quantize in ("f16", "fp16"):
            ggml_quant_type = GGML_TYPE_F16
            quant_name = "F16"

    print(f"\nProcessing tensors with {quant_name} quantization...")

    # Prepare tensor info
    tensor_infos = []
    current_offset = 0

    stats = {
        "f32_tensors": 0,
        "f32_bytes": 0,
        "quantized_tensors": 0,
        "quantized_bytes_before": 0,
        "quantized_bytes_after": 0,
    }

    for name, data in tensors.items():
        # Map tensor name to NeMo format
        nemo_name = map_tensor_name(name)

        # GGUF uses row-major with dimensions in reverse order
        shape_gguf = list(reversed(data.shape))
        while len(shape_gguf) < 4:
            shape_gguf.append(1)

        n_elements = int(np.prod(data.shape))

        # Decide whether to quantize
        do_quantize = (
            ggml_quant_type != GGML_TYPE_F32
            and n_elements >= 256
            and len(data.shape) >= 2
        )

        if do_quantize:
            tensor_type = ggml_quant_type
            if ggml_quant_type == GGML_TYPE_Q8_0:
                tensor_data = quantize_q8_0(data)
            elif ggml_quant_type == GGML_TYPE_F16:
                tensor_data = data.astype(np.float16).tobytes()
            else:
                tensor_data = data.astype(np.float32).tobytes()
                tensor_type = GGML_TYPE_F32

            stats["quantized_tensors"] += 1
            stats["quantized_bytes_before"] += n_elements * 4
            stats["quantized_bytes_after"] += len(tensor_data)
        else:
            tensor_type = GGML_TYPE_F32
            tensor_data = data.astype(np.float32).tobytes()
            stats["f32_tensors"] += 1
            stats["f32_bytes"] += len(tensor_data)

        # Calculate aligned offset
        aligned_offset = (
            (current_offset + GGUF_DEFAULT_ALIGNMENT - 1)
            // GGUF_DEFAULT_ALIGNMENT
            * GGUF_DEFAULT_ALIGNMENT
        )

        tensor_infos.append(
            {
                "name": nemo_name,
                "shape": shape_gguf[:4],
                "n_dims": len(data.shape),
                "type": tensor_type,
                "offset": aligned_offset,
                "data": tensor_data,
            }
        )

        current_offset = aligned_offset + len(tensor_data)

        if len(tensor_infos) % 50 == 0:
            print(f"  Processed {len(tensor_infos)}/{len(tensors)} tensors...")

    # Print stats
    print(f"\nQuantization: {quant_name}")
    print(f"  F32 tensors: {stats['f32_tensors']} ({stats['f32_bytes'] / 1e6:.1f} MB)")
    if stats["quantized_tensors"] > 0:
        ratio = stats["quantized_bytes_before"] / stats["quantized_bytes_after"]
        print(f"  Quantized tensors: {stats['quantized_tensors']}")
        print(f"    Before: {stats['quantized_bytes_before'] / 1e6:.1f} MB")
        print(f"    After:  {stats['quantized_bytes_after'] / 1e6:.1f} MB")
        print(f"    Ratio:  {ratio:.2f}x compression")

    total_before = stats["f32_bytes"] + stats["quantized_bytes_before"]
    total_after = stats["f32_bytes"] + stats["quantized_bytes_after"]
    print(f"\nTotal size: {total_before / 1e6:.1f} MB → {total_after / 1e6:.1f} MB")

    # Write GGUF file
    print(f"\nWriting GGUF to {output_path}...")

    with open(output_path, "wb") as f:
        # Write header
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<I", GGUF_VERSION))
        f.write(struct.pack("<q", len(tensor_infos)))
        f.write(struct.pack("<q", len(hparams) + 3))

        # Write KV pairs
        write_kv_string(f, "general.architecture", "nemo")
        write_kv_string(f, "general.name", "custom-asr-model")
        write_kv_string(f, "tokenizer.vocab", vocab)

        for key, value in hparams.items():
            write_kv_uint32(f, key, value)

        # Write tensor infos
        for info in tensor_infos:
            write_string(f, info["name"])
            f.write(struct.pack("<I", info["n_dims"]))
            for dim in info["shape"][: info["n_dims"]]:
                f.write(struct.pack("<q", dim))
            f.write(struct.pack("<i", info["type"]))
            f.write(struct.pack("<Q", info["offset"]))

        # Align before tensor data
        current_pos = f.tell()
        aligned_pos = (
            (current_pos + GGUF_DEFAULT_ALIGNMENT - 1)
            // GGUF_DEFAULT_ALIGNMENT
            * GGUF_DEFAULT_ALIGNMENT
        )
        f.write(b"\x00" * (aligned_pos - current_pos))

        data_start = f.tell()

        # Write tensor data
        for info in tensor_infos:
            target_pos = data_start + info["offset"]
            current_pos = f.tell()
            if target_pos > current_pos:
                f.write(b"\x00" * (target_pos - current_pos))
            f.write(info["data"])

        file_size = f.tell()

    print(f"✅ Successfully written {file_size / 1024 / 1024:.2f} MB to {output_path}")
    print("\n⚠️  IMPORTANT: This is a template conversion!")
    print("   You need to customize:")
    print("   1. Tensor name mapping (map_tensor_name function)")
    print("   2. Model configuration (hparams)")
    print("   3. Vocabulary loading (load_vocabulary function)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert SafeTensor ASR model to GGUF format (Template)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="Input SafeTensor file (.safetensors)")
    parser.add_argument("output", help="Output GGUF file (.gguf)")
    parser.add_argument("--config", help="Model config file (config.json)")
    parser.add_argument("--tokenizer", help="Tokenizer file (tokenizer.json)")
    parser.add_argument(
        "-q", "--quantize", choices=["q8_0", "q8", "f16"], help="Quantization type"
    )

    args = parser.parse_args()

    convert_safetensor_to_gguf(
        args.input,
        args.output,
        config_path=args.config,
        tokenizer_path=args.tokenizer,
        quantize=args.quantize,
    )


if __name__ == "__main__":
    main()
