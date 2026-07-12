# syntax=docker/dockerfile:1

# -----------------------------------------------------------------------------
# Docker image for the AMD Hackathon Track 2: Video Captioning Agent.
#
# Default build uses whisper.cpp (via pywhispercpp) for ASR, so no GPU-specific
# PyTorch wheel is required for speech recognition. If you still need PyTorch
# for other reasons, install it separately.
#
# Build (on Apple Silicon add --platform linux/amd64):
#   docker buildx build \
#     --platform linux/amd64 \
#     --tag your-image:latest \
#     --build-context ollama=/Volumes/Lexar/AI/Ollama \
#     --build-context ollamabin=/path/to/ollama-linux-amd64.tar.zst \
#     --build-context whispercpp=/path/to/ggml/models \
#     --build-arg OLLAMA_MODEL=qwen3-vl:8b \
#     --build-arg WHISPER_CPP_MODEL=ggml-base.bin \
#     --push .
#
# Run on AMD GPU:
#   docker run --rm --device /dev/kfd --device /dev/dri \
#     -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run on NVIDIA GPU:
#   docker run --rm --gpus all \
#     -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run in setup-only mode (default):
#   docker run --rm -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run the pipeline automatically on startup (for hackathon submission):
#   docker run --rm -e AUTO_RUN_PIPELINE=1 -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
#
# Run the pipeline manually inside an already-running container:
#   docker exec <container_id> /app/docker/run_pipeline.sh
# -----------------------------------------------------------------------------


FROM python:3.11-slim-bookworm

# Ollama model to bake into the image. Override at build time, e.g.:
#   --build-arg OLLAMA_MODEL=gemma4:e4b
ARG OLLAMA_MODEL=qwen3-vl:8b
ENV OLLAMA_MODEL=${OLLAMA_MODEL}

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

# VLM backend configuration for inside the container.
ENV VLM_PROVIDER=ollama
ENV OLLAMA_BASE_URL=http://localhost:11434

# Install zstd early so we can extract the vendored Ollama archive. It is kept
# installed because it is tiny and useful; other build-only packages are removed
# in the combined step below.
RUN apt-get update && \
    apt-get install -y --no-install-recommends zstd && \
    rm -rf /var/lib/apt/lists/*

# Install Ollama from a vendored archive supplied via a separate build context.
# The archive is mounted, not copied into the main build context, so it does not
# bloat the final image layer.
# Download the archive first on the host with:
#   curl -L -o ollama-linux-amd64.tar.zst https://ollama.com/download/ollama-linux-amd64.tar.zst
RUN --mount=type=bind,from=ollamabin,target=/ollamabin \
    tar --zstd -xvf /ollamabin/ollama-linux-amd64.tar.zst -C /usr/local && \
    rm -rf /usr/local/lib/ollama/cuda* 2>/dev/null || true && \
    ls -la /usr/local/bin/ollama

# Copy the install helpers early so they are available for vendored model installation.
COPY docker/install_ollama_model.sh /tmp/install_ollama_model.sh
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

# Copy application code. Large vendored files (Ollama archive, GGML models) are
# excluded via .dockerignore because they are mounted from separate build contexts.
COPY . /app/

# Vendored model directories on the host, exposed via BuildKit build contexts.
# Usage:
#   --build-context ollama=/path/to/Ollama
#   --build-context whispercpp=/path/to/ggml/models
ARG HOST_OLLAMA_MODEL_DIR=/ollama
ARG HOST_WHISPER_CPP_MODEL_DIR=/whispercpp

# Copy only the requested Ollama model into the image.
# The install script reads the manifest and pulls only the referenced blobs.
RUN --mount=type=bind,from=ollama,target=/ollama \
    chmod +x /tmp/install_ollama_model.sh && /tmp/install_ollama_model.sh "${HOST_OLLAMA_MODEL_DIR}"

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
RUN chmod +x /app/docker/entrypoint.sh /app/docker/run_pipeline.sh /app/docker/install_ollama_model.sh /app/docker/install_whisper_model.sh

ENTRYPOINT ["/app/docker/entrypoint.sh"]
