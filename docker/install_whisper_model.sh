#!/bin/bash
# Install a vendored OpenAI Whisper model checkpoint into the image.
# Usage: install_whisper_model.sh <host_cache_dir> <model_name>
#
# Example:
#   install_whisper_model.sh /Users/zeeshanali/.cache/whisper small
set -e

HOST_CACHE_DIR="$1"
MODEL_NAME="$2"

if [ -z "$HOST_CACHE_DIR" ] || [ -z "$MODEL_NAME" ]; then
    echo "Usage: $0 <host_whisper_cache_dir> <model_name>"
    exit 1
fi

DEST_DIR="/root/.cache/whisper"
mkdir -p "$DEST_DIR"

SRC_FILE="${HOST_CACHE_DIR}/${MODEL_NAME}.pt"
DEST_FILE="${DEST_DIR}/${MODEL_NAME}.pt"

if [ ! -f "$SRC_FILE" ]; then
    echo "ERROR: Whisper checkpoint not found: $SRC_FILE"
    echo "Please download it first, e.g.:"
    echo "  python -c \"import whisper; whisper.load_model('$MODEL_NAME')\""
    exit 1
fi

echo "Installing Whisper model '$MODEL_NAME' from $SRC_FILE..."
cp "$SRC_FILE" "$DEST_FILE"
echo "Whisper model installed at $DEST_FILE"
