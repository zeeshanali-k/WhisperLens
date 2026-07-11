#!/bin/bash
# Run the video captioning pipeline on demand inside the container.
# This script assumes Ollama is already running (started by entrypoint.sh).
set -e

# Wait briefly if Ollama was just started by the entrypoint.
for i in $(seq 1 30); do
    if curl -fsSL http://localhost:11434/api/tags >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

if ! curl -fsSL http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "ERROR: Ollama server is not running. Start the container first." >&2
    exit 1
fi

echo "Running video captioning pipeline..."
/app/docker/install_torch.sh || true
python /app/main.py

echo "Pipeline finished. Results written to ${RESULTS_PATH:-/output/results.json}"
