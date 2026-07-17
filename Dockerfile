# syntax=docker/dockerfile:1

# -----------------------------------------------------------------------------
# Docker image for the AMD Hackathon Track 2: Video Captioning Agent.
#
# VLM backend is Fireworks AI (hosted API) — no local VLM weights are baked
# into the image. ASR uses whisper.cpp (via pywhispercpp), so no GPU-specific
# PyTorch wheel is required for speech recognition.
#
# Build:
#   docker buildx build \
#     --platform linux/amd64 \
#     --tag your-image:latest \
#     --build-context whispercpp=/path/to/ggml/models \
#     --build-arg WHISPER_CPP_MODEL=ggml-base.bin \
#     --push .
#
# Run (Fireworks API key passed at runtime, never baked into the image):
#   docker run --rm \
#     -e FIREWORKS_API_KEY=your_key_here \
#     -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run in setup-only mode (default):
#   docker run --rm -e FIREWORKS_API_KEY=your_key_here \
#     -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run the pipeline automatically on startup (for hackathon submission):
#   docker run --rm -e AUTO_RUN_PIPELINE=1 -e FIREWORKS_API_KEY=your_key_here \
#     -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run the pipeline manually inside an already-running container:
#   docker exec <container_id> /app/docker/run_pipeline.sh
# -----------------------------------------------------------------------------


FROM python:3.11-slim-bookworm

# Whisper ASR model file. Use a smaller GGML model (e.g. ggml-tiny.bin) to shrink the image.
ARG WHISPER_CPP_MODEL=ggml-base.bin
ENV WHISPER_CPP_MODEL=${WHISPER_CPP_MODEL}

# Whisper.cpp binding backend. "auto" tries pywhispercpp first, then whisper-cpp-python, then CLI.
ENV WHISPER_CPP_BINDING=auto

# Default to setup-only mode. Set AUTO_RUN_PIPELINE=1 to run the pipeline on startup.
ARG AUTO_RUN_PIPELINE=1
ENV AUTO_RUN_PIPELINE=${AUTO_RUN_PIPELINE}

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Pipeline paths required by the hackathon harness.
ENV TASKS_PATH=/input/tasks.json
ENV RESULTS_PATH=/output/results.json

# VLM backend configuration. Fireworks is a hosted API, so only the base URL
# and model id are baked in as defaults — FIREWORKS_API_KEY must be supplied
# at `docker run` time via -e, never as a build ARG (build args land in image
# history and are not secret).
ENV VLM_PROVIDER=fireworks
ENV FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1
ENV FIREWORKS_MODEL=accounts/fireworks/models/minimax-m3

# Frame sampling / captioning defaults (override at runtime with -e as needed).
ENV VLM_MAX_IMAGE_SIZE=512
ENV VLM_KEYFRAME_COUNT=4
ENV VLM_KEYFRAME_INTERVAL_SECONDS=30

# Copy the install helper early so it is available for whisper model installation.
COPY docker/install_whisper_model.sh /tmp/install_whisper_model.sh

WORKDIR /app

# Copy requirements before installing so pip can find them.
COPY requirements.txt requirements-docker.txt ./

# Install runtime dependencies and Python packages in one layer, then remove
# build-only packages so they don't bloat the final image.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    ca-certificates \
    cmake \
    build-essential \
    && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt && \
    rm -rf /root/.cache/pip && \
    apt-get purge -y cmake build-essential && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

# Copy application code. The vendored GGML model directory is excluded via
# .dockerignore because it is mounted from a separate build context.
COPY . /app/

# Vendored whisper.cpp model directory on the host, exposed via a BuildKit
# build context. Usage:
#   --build-context whispercpp=/path/to/ggml/models
ARG HOST_WHISPER_CPP_MODEL_DIR=/whispercpp

# Copy the requested whisper.cpp GGML model into the image from the host cache.
RUN --mount=type=bind,from=whispercpp,target=/whispercpp \
    chmod +x /tmp/install_whisper_model.sh && \
    /tmp/install_whisper_model.sh "${HOST_WHISPER_CPP_MODEL_DIR}" "${WHISPER_CPP_MODEL}"

# Fallback: download the whisper.cpp GGML model from Hugging Face if no vendored
# checkpoint was provided. This requires network at build time.
RUN python - <<PY
from whisper_cpp_asr import download_builtin_model
import os
model = os.getenv("WHISPER_CPP_MODEL", "ggml-base.bin")
# If model is a built-in name, download it; otherwise assume it was vendored.
if model in {"tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en",
             "large-v1", "large-v2", "large-v3", "large-v3-turbo"}:
    download_builtin_model(model, dest_dir="/app")
PY

# Create the hackathon input/output mount points.
RUN mkdir -p /input /output

# Make scripts executable.
RUN chmod +x /app/docker/entrypoint.sh /app/docker/run_pipeline.sh /app/docker/install_whisper_model.sh

ENTRYPOINT ["/app/docker/entrypoint.sh"]