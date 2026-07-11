#!/bin/bash
# Stage vendored Ollama and whisper.cpp models from external drives into local temp
# directories, then build the Docker image. This avoids xattr / resource-fork
# issues when the model cache lives on exFAT/NTFS/network drives.
set -e

OLLAMA_SRC="${1:-/Volumes/Lexar/AI/Ollama}"
WHISPER_SRC="${2:-.}"
WHISPER_CPP_MODEL="${WHISPER_CPP_MODEL:-ggml-base.bin}"
OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:e2b}"
IMAGE_TAG="${IMAGE_TAG:-zeeshank1/video-captioning:gpu}"

OLLAMA_STAGE="/tmp/ollama-context"
WHISPER_STAGE="/tmp/whispercpp-context"

echo "Staging Ollama models from $OLLAMA_SRC..."
rm -rf "$OLLAMA_STAGE"
mkdir -p "$OLLAMA_STAGE/manifests" "$OLLAMA_STAGE/blobs"
cp -R "$OLLAMA_SRC/manifests/"* "$OLLAMA_STAGE/manifests/"
cp -R "$OLLAMA_SRC/blobs/"* "$OLLAMA_STAGE/blobs/"

echo "Staging whisper.cpp model (${WHISPER_CPP_MODEL}) from $WHISPER_SRC..."
rm -rf "$WHISPER_STAGE"
mkdir -p "$WHISPER_STAGE"
cp "$WHISPER_SRC/${WHISPER_CPP_MODEL}" "$WHISPER_STAGE/"

echo "Building Docker image..."
docker buildx build \
  --platform linux/amd64 \
  --tag "$IMAGE_TAG" \
  --build-arg OLLAMA_MODEL="$OLLAMA_MODEL" \
  --build-arg WHISPER_CPP_MODEL="$WHISPER_CPP_MODEL" \
  --build-context ollama="$OLLAMA_STAGE" \
  --build-context whispercpp="$WHISPER_STAGE" \
  --push .
