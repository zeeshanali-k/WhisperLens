# syntax=docker/dockerfile:1

# -----------------------------------------------------------------------------
# Docker image for the AMD Hackathon Track 2: Video Captioning Agent.
#
# Build (on Apple Silicon add --platform linux/amd64):
#   docker buildx build --platform linux/amd64 --tag your-image:latest --push .
#
# Run locally:
#   docker run --rm -v $(pwd)/input:/input -v $(pwd)/output:/output your-image:latest
# -----------------------------------------------------------------------------

FROM python:3.11-slim-bookworm

# Ollama model to bake into the image. Override at build time, e.g.:
#   --build-arg OLLAMA_MODEL=gemma4:e4b
ARG OLLAMA_MODEL=gemma4:e2b
ENV OLLAMA_MODEL=${OLLAMA_MODEL}

# Whisper ASR model size. Use a smaller value (e.g. medium) to shrink the image.
ARG WHISPER_MODEL_SIZE=large-v3
ENV WHISPER_MODEL_SIZE=${WHISPER_MODEL_SIZE}

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Pipeline paths required by the hackathon harness.
ENV TASKS_PATH=/input/tasks.json
ENV RESULTS_PATH=/output/results.json

# VLM backend configuration for inside the container.
ENV VLM_PROVIDER=ollama
ENV OLLAMA_BASE_URL=http://localhost:11434

# Install system dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama.
RUN curl -fsSL https://ollama.com/install.sh | sh

WORKDIR /app

# Install Python dependencies using CPU-only PyTorch to keep the image small.
COPY requirements.txt requirements-docker.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt && \
    rm -rf /root/.cache/pip

# Pre-download the Whisper ASR model so the container does not need network at runtime.
RUN python - <<PY
from faster_whisper import WhisperModel
WhisperModel("${WHISPER_MODEL_SIZE}", compute_type="int8")
PY

# Pre-pull the Ollama VLM model so the container does not need network at runtime.
COPY docker/pull_ollama_model.sh /tmp/pull_ollama_model.sh
RUN chmod +x /tmp/pull_ollama_model.sh && /tmp/pull_ollama_model.sh "${OLLAMA_MODEL}"

# Copy application code.
COPY . /app/

# Create the hackathon input/output mount points.
RUN mkdir -p /input /output

# Make the entrypoint executable.
RUN chmod +x /app/docker/entrypoint.sh

ENTRYPOINT ["/app/docker/entrypoint.sh"]
