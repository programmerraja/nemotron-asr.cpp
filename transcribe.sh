#!/bin/bash
# Transcribe any audio file using nemotron-asr.cpp
# Usage: ./transcribe.sh <audio-file> [chunk_ms] [right_context]

# Check arguments
if [ $# -lt 1 ]; then
    echo "Usage: $0 <audio-file> [chunk_ms] [right_context]"
    echo ""
    echo "Examples:"
    echo "  $0 audio.wav"
    echo "  $0 audio.mp3 80 13"
    echo "  $0 podcast.m4a 70 6"
    echo ""
    echo "Parameters:"
    echo "  audio-file     - Any audio format (wav, mp3, m4a, flac, etc.)"
    echo "  chunk_ms       - Chunk size in milliseconds (default: 80)"
    echo "  right_context  - Look-ahead frames: 0, 1, 6, or 13 (default: 13)"
    echo "                   Higher = better quality but more latency"
    exit 1
fi

AUDIO_FILE="$1"
CHUNK_MS="${2:-80}"
RIGHT_CONTEXT="${3:-13}"
MODEL_FILE="nemotron-speech-streaming-0.6B-v0.1.Q8_0.gguf"

# Check if audio file exists
if [ ! -f "$AUDIO_FILE" ]; then
    echo "Error: Audio file '$AUDIO_FILE' not found"
    exit 1
fi

# Check if model file exists
if [ ! -f "$MODEL_FILE" ]; then
    echo "Error: Model file '$MODEL_FILE' not found"
    echo "Download from: https://huggingface.co/m1el/nemotron-speech-streaming-0.6B-gguf"
    exit 1
fi

# Check if executable exists
if [ ! -f "./nemotron-asr.cpp" ]; then
    echo "Error: nemotron-asr.cpp executable not found"
    echo "Build it first with: make nemotron-asr.cpp"
    exit 1
fi

echo "================================================"
echo "Transcribing: $AUDIO_FILE"
echo "Model: $MODEL_FILE"
echo "Chunk size: ${CHUNK_MS}ms"
echo "Right context: $RIGHT_CONTEXT (latency: $((80 + RIGHT_CONTEXT * 80))ms)"
echo "================================================"
echo ""

# Convert and pipe to ASR
ffmpeg -hide_banner -loglevel error \
    -i "$AUDIO_FILE" \
    -ar 16000 \
    -ac 1 \
    -f s16le \
    - \
| ./nemotron-asr.cpp "$MODEL_FILE" - "$CHUNK_MS" "$RIGHT_CONTEXT"

echo ""
echo "================================================"
echo "Transcription complete!"
echo "================================================"
