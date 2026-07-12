#!/bin/bash
# Pull an Ollama model during the Docker build.
# Usage: pull_ollama_model.sh <model_name>
set -e

MODEL="$1"
if [ -z "$MODEL" ]; then
    echo "Usage: $0 <model_name>"
    exit 1
fi

echo "Starting temporary Ollama server to pull model: $MODEL"
ollama serve &
SERVE_PID=$!

cleanup() {
    echo "Stopping temporary Ollama server..."
    kill "$SERVE_PID" 2>/dev/null || true
    wait "$SERVE_PID" 2>/dev/null || true
}
trap cleanup EXIT

# Wait for the Ollama API to become ready.
for i in $(seq 1 60); do
    if curl -fsSL http://localhost:11434/api/tags >/dev/null 2>&1; then
        echo "Ollama server is ready."
        break
    fi
    sleep 1
done

if ! curl -fsSL http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "ERROR: Ollama server failed to start." >&2
    exit 1
fi

echo "Pulling Ollama model: $MODEL"
ollama pull "$MODEL"
echo "Model $MODEL pulled successfully."
