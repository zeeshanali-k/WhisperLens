#!/bin/bash
# Container entrypoint: start Ollama, wait for it, then run the captioning pipeline.
set -e

echo "Starting Ollama server..."
ollama serve &
SERVE_PID=$!

cleanup() {
    echo "Stopping Ollama server..."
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

# Ensure the requested model is available. If it was baked into the image this is a no-op.
if [ -n "$OLLAMA_MODEL" ]; then
    echo "Ensuring Ollama model '$OLLAMA_MODEL' is available..."
    ollama pull "$OLLAMA_MODEL" || true
fi

echo "Running video captioning pipeline..."
python /app/main.py

echo "Pipeline finished. Results written to $RESULTS_PATH"
