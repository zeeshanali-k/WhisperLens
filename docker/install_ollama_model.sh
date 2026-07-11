#!/bin/bash
# Copy a vendored Ollama model into the image's Ollama model directory.
# Usage: install_ollama_model.sh <host_model_dir>
#
# host_model_dir is the local Ollama models root, e.g. /Volumes/Lexar/AI/Ollama.
# The model tag to install is read from the OLLAMA_MODEL environment variable.
set -e

HOST_OLLAMA_DIR="$1"
MODEL="${OLLAMA_MODEL:-}"

if [ -z "$HOST_OLLAMA_DIR" ]; then
    echo "Usage: $0 <host_ollama_model_dir>"
    exit 1
fi

if [ -z "$MODEL" ]; then
    echo "ERROR: OLLAMA_MODEL is not set."
    exit 1
fi

DEST_DIR="/root/.ollama/models"
mkdir -p "${DEST_DIR}/manifests" "${DEST_DIR}/blobs"

# Parse model tag into registry/namespace/name/quant path components.
# Supported formats:
#   gemma4:e2b          -> registry.ollama.ai/library/gemma4/e2b
#   library/gemma4:e2b  -> registry.ollama.ai/library/gemma4/e2b
#   registry.example.com/ns/model:tag
normalize_model_tag() {
    local tag="$1"
    local name="${tag%%:*}"
    local version="${tag##*:}"
    [ "$name" = "$tag" ] && version="latest"

    # If no registry is present, default to registry.ollama.ai.
    if [[ "$name" != */* ]]; then
        name="library/$name"
    elif [[ "$name" != *.*/* ]]; then
        name="library/$name"
    fi

    if [[ "$name" != *.*/* ]]; then
        name="registry.ollama.ai/$name"
    fi

    echo "${name}/${version}"
}

MANIFEST_REL=$(normalize_model_tag "$MODEL")
SRC_MANIFEST="${HOST_OLLAMA_DIR}/manifests/${MANIFEST_REL}"
DEST_MANIFEST="${DEST_DIR}/manifests/${MANIFEST_REL}"

# Export variables used by the Python blob-copy helper below.
export HOST_OLLAMA_DIR DEST_DIR SRC_MANIFEST

if [ ! -f "$SRC_MANIFEST" ]; then
    echo "ERROR: Manifest not found for model '$MODEL': $SRC_MANIFEST"
    echo "Available manifests under ${HOST_OLLAMA_DIR}/manifests:"
    find "${HOST_OLLAMA_DIR}/manifests" -type f | sed "s|${HOST_OLLAMA_DIR}/manifests/||" | sort || true
    exit 1
fi

echo "Installing Ollama model '$MODEL' from $HOST_OLLAMA_DIR..."
mkdir -p "$(dirname "$DEST_MANIFEST")"
cp "$SRC_MANIFEST" "$DEST_MANIFEST"

# Copy all blobs referenced by the manifest.
python3 - <<PY
import json
import os
import shutil
import sys

src_root = os.environ["HOST_OLLAMA_DIR"]
dest_root = os.environ["DEST_DIR"]
manifest_path = os.environ["SRC_MANIFEST"]

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

def collect_digests(obj):
    digests = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "digest" and isinstance(v, str):
                digests.add(v)
            else:
                digests.update(collect_digests(v))
    elif isinstance(obj, list):
        for item in obj:
            digests.update(collect_digests(item))
    return digests

for digest in collect_digests(manifest):
    # Digest is like "sha256:abc123..."; Ollama blob filenames use "sha256-abc123...".
    if ":" not in digest:
        continue
    filename = digest.replace(":", "-")
    src = os.path.join(src_root, "blobs", filename)
    dest = os.path.join(dest_root, "blobs", filename)
    if os.path.exists(dest):
        print(f"Blob already present: {filename}")
        continue
    if not os.path.exists(src):
        print(f"ERROR: blob not found: {src}", file=sys.stderr)
        sys.exit(1)
    print(f"Copying blob {filename}...")
    shutil.copy2(src, dest)

PY

echo "Model '$MODEL' installed successfully."
