#!/bin/bash
# Stage vendored Ollama binary archive and model blobs from external drives into
# local temp directories, then build the Docker image. This avoids xattr /
# resource-fork issues when the model cache lives on exFAT/NTFS/network drives.
set -e

# OLLAMA_SRC="${1:-/Volumes/Lexar/AI/Ollama}"
WHISPER_SRC="${2:-.}"
# OLLAMA_BIN_SRC="${OLLAMA_BIN_SRC:-./ollama-linux-amd64.tar.zst}"
WHISPER_CPP_MODEL="${WHISPER_CPP_MODEL:-ggml-base.bin}"
# OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:e2b}"
IMAGE_TAG="${IMAGE_TAG:-zeeshank1/whisperlens-fw:gpu}"

# OLLAMA_STAGE="/tmp/ollama-context"
# OLLAMABIN_STAGE="/tmp/ollamabin-context"
WHISPER_STAGE="/tmp/whispercpp-context"

# echo "Staging Ollama models from $OLLAMA_SRC..."
# rm -rf "$OLLAMA_STAGE"
# mkdir -p "$OLLAMA_STAGE/manifests" "$OLLAMA_STAGE/blobs"
# cp -R "$OLLAMA_SRC/manifests/"* "$OLLAMA_STAGE/manifests/"
# cp -R "$OLLAMA_SRC/blobs/"* "$OLLAMA_STAGE/blobs/"

# echo "Staging Ollama binary archive from $OLLAMA_BIN_SRC..."
# rm -rf "$OLLAMABIN_STAGE"
# mkdir -p "$OLLAMABIN_STAGE"
# cp "$OLLAMA_BIN_SRC" "$OLLAMABIN_STAGE/ollama-linux-amd64.tar.zst"

echo "Staging whisper.cpp model (${WHISPER_CPP_MODEL}) from $WHISPER_SRC..."
rm -rf "$WHISPER_STAGE"
mkdir -p "$WHISPER_STAGE"
cp "$WHISPER_SRC/${WHISPER_CPP_MODEL}" "$WHISPER_STAGE/"

echo "Building Docker image..."
  # --build-arg OLLAMA_MODEL="$OLLAMA_MODEL" \
  # --build-context ollama="$OLLAMA_STAGE" \
  # --build-context ollamabin="$OLLAMABIN_STAGE" \
docker buildx build \
  --platform linux/amd64 \
  --tag "$IMAGE_TAG" \
  --build-arg WHISPER_CPP_MODEL="$WHISPER_CPP_MODEL" \
  --build-context whispercpp="$WHISPER_STAGE" \
  --cache-to type=inline \
  --cache-from "$IMAGE_TAG" \
  --build-arg FIREWORKS_API_KEY=fw_GKb4yAiKs563aJdQ1RQY1i \
  --push .
