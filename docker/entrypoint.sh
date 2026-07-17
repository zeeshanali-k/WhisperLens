#!/bin/bash
# Container entrypoint: start Ollama and then either run the pipeline or wait.
#
# Environment variables:
#   AUTO_RUN_PIPELINE=0  -> start Ollama and keep the container alive (default).
#   AUTO_RUN_PIPELINE=1  -> start Ollama, run the pipeline, then exit.
#
# You can also pass a custom command to docker run, e.g.:
#   docker run --rm <image> /app/docker/run_pipeline.sh
set -e

AUTO_RUN_PIPELINE="${AUTO_RUN_PIPELINE:-0}"
#TODO: Uncomment the Ollama server startup code below once we have a working Ollama binary in the image.
# echo "Starting Ollama server..."
# OLLAMA_BIN="/usr/local/bin/ollama"
# if [ ! -x "$OLLAMA_BIN" ]; then
#     echo "ERROR: Ollama binary not found at $OLLAMA_BIN" >&2
#     exit 1
# fi
# "$OLLAMA_BIN" serve &
# SERVE_PID=$!

# cleanup() {
#     echo "Stopping Ollama server..."
#     kill "$SERVE_PID" 2>/dev/null || true
#     wait "$SERVE_PID" 2>/dev/null || true
# }
# trap cleanup EXIT

# # Wait for the Ollama API to become ready.
# for i in $(seq 1 60); do
#     if curl -fsSL http://localhost:11434/api/tags >/dev/null 2>&1; then
#         echo "Ollama server is ready."
#         break
#     fi
#     sleep 1
# done

# if ! curl -fsSL http://localhost:11434/api/tags >/dev/null 2>&1; then
#     echo "ERROR: Ollama server failed to start." >&2
#     exit 1
# fi

# # Ensure the requested model is available. If it was baked into the image this is a no-op.
# if [ -n "$OLLAMA_MODEL" ]; then
#     echo "Ensuring Ollama model '$OLLAMA_MODEL' is available..."
#     "$OLLAMA_BIN" pull "$OLLAMA_MODEL" || true
# fi

# If a command was explicitly passed to docker run, execute it instead of the default behavior.
if [ $# -gt 0 ]; then
    echo "Executing provided command: $*"
    exec "$@"
fi

if [ "$AUTO_RUN_PIPELINE" = "1" ]; then
    echo "Running video captioning pipeline..."
    python /app/main.py
    echo "Pipeline finished. Results written to ${RESULTS_PATH:-/output/results.json}"
else
    echo "AUTO_RUN_PIPELINE=0: container is staying alive. Run /app/docker/run_pipeline.sh to execute the pipeline."
    # Keep the container alive so judges can exec in or mount videos after startup.
    wait "$SERVE_PID"
fi
