#!/bin/bash
# VisionSeq AI - Startup Launcher Script

cd "$(dirname "$0")"

echo "========================================================================="
echo "   VisionSeq AI - Real-World CNN & RNN Dual-Domain Studio"
echo "========================================================================="

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
        PYTHON="$(command -v python)"
    else
        echo "Error: Python executable not found. Set PYTHON=/path/to/python." >&2
        exit 1
    fi
fi

HOST="${VISIONSEQ_HOST:-127.0.0.1}"
PORT="${VISIONSEQ_PORT:-8090}"

# Verify weights exist, otherwise train them
if [ ! -f "data/cnn_weights.pth" ]; then
    echo "[*] Pre-trained weights not found. Training models now..."
    PYTHONPATH=. $PYTHON visionseq/train_models.py
fi

PORT="$("$PYTHON" -c "from app import find_available_port; print(find_available_port('$HOST', $PORT))")"
echo "[*] Launching VisionSeq AI Live Web Server on port $PORT..."
PYTHONPATH=. "$PYTHON" -m uvicorn app:app --host "$HOST" --port "$PORT"
