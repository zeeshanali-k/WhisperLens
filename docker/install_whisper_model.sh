#!/bin/bash
# Install a vendored whisper.cpp GGML model into the image.
# Usage: install_whisper_model.sh <host_cache_dir> <model_filename>
#
# Example:
#   install_whisper_model.sh /whispercpp ggml-base.bin
set -e

HOST_CACHE_DIR="$1"
MODEL_FILE="$2"

if [ -z "$HOST_CACHE_DIR" ] || [ -z "$MODEL_FILE" ]; then
    echo "Usage: $0 <host_whispercpp_cache_dir> <model_filename>"
    exit 1
fi

DEST_DIR="/app"
mkdir -p "$DEST_DIR"

SRC_FILE="${HOST_CACHE_DIR}/${MODEL_FILE}"
DEST_FILE="${DEST_DIR}/${MODEL_FILE}"

if [ ! -f "$SRC_FILE" ]; then
    echo "INFO: vendored whisper.cpp model not found at $SRC_FILE; relying on pre-download step."
    exit 0
fi

echo "Installing whisper.cpp model '$MODEL_FILE' from $SRC_FILE..."
cp "$SRC_FILE" "$DEST_FILE"
echo "whisper.cpp model installed at $DEST_FILE"
