# syntax=docker/dockerfile:1

# -----------------------------------------------------------------------------
# Docker image for the AMD Hackathon Track 2: Video Captioning Agent.
#
# Default build uses ROCm 6.2 PyTorch for AMD GPUs. To build for NVIDIA or
# CPU-only, override TORCH_INDEX_URL at build time:
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
#
# Build (on Apple Silicon add --platform linux/amd64):
#   docker buildx build \
#     --platform linux/amd64 \
#     --tag your-image:latest \
#     --build-context ollama=/Volumes/Lexar/AI/Ollama \
#     --build-context whisper=/Users/zeeshanali/.cache/whisper \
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
ARG OLLAMA_MODEL=moondream:latest
ENV OLLAMA_MODEL=${OLLAMA_MODEL}

# Whisper ASR model size. Use a smaller value (e.g. medium) to shrink the image.
ARG WHISPER_MODEL_SIZE=small
ENV WHISPER_MODEL_SIZE=${WHISPER_MODEL_SIZE}

# Default to setup-only mode. Set AUTO_RUN_PIPELINE=1 to run the pipeline on startup.
ARG AUTO_RUN_PIPELINE=0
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

# Install system dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    ca-certificates \
    build-essential \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama from a vendored archive placed in the repository root.
# Download it first on the host with:
#   curl -L -o ollama-linux-amd64.tar.zst https://ollama.com/download/ollama-linux-amd64.tar.zst
COPY ollama-linux-amd64.tar.zst /tmp/ollama-linux-amd64.tar.zst
RUN tar --zstd -xvf /tmp/ollama-linux-amd64.tar.zst -C /usr/local && \
    rm /tmp/ollama-linux-amd64.tar.zst

# Copy the install helpers early so they are available for vendored model installation.
COPY docker/install_ollama_model.sh /tmp/install_ollama_model.sh
COPY docker/install_whisper_model.sh /tmp/install_whisper_model.sh
COPY docker/install_torch.sh /tmp/install_torch.sh

WORKDIR /app

# Torch backend selection. Default is ROCm 6.2 for AMD GPUs.
# Fallback build args:
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124   (NVIDIA)
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu     (CPU-only)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.2
ARG TORCH_PACKAGE_SPEC="torch torchvision torchaudio"

COPY requirements.txt requirements-docker.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ${TORCH_PACKAGE_SPEC} --index-url ${TORCH_INDEX_URL} && \
    pip install --no-cache-dir -r requirements-docker.txt && \
    rm -rf /root/.cache/pip

# Pre-download the OpenAI Whisper ASR model so the container does not need network at runtime.
# If a vendored checkpoint is provided via the 'whisper' build context, this is a quick no-op.
RUN python - <<PY
import whisper
whisper.load_model("${WHISPER_MODEL_SIZE}")
PY

# Vendored model directories on the host, exposed via BuildKit build contexts.
# The model names are controlled by OLLAMA_MODEL and WHISPER_MODEL_SIZE.
# Usage:
#   --build-context ollama=/path/to/Ollama
#   --build-context whisper=/path/to/whisper/cache
ARG HOST_OLLAMA_MODEL_DIR=/ollama
ARG HOST_WHISPER_MODEL_DIR=/whisper

# Copy only the requested Ollama model into the image.
# The install script reads the manifest and pulls only the referenced blobs.
RUN chmod +x /tmp/install_ollama_model.sh && /tmp/install_ollama_model.sh "${HOST_OLLAMA_MODEL_DIR}"

# Copy only the requested Whisper checkpoint into the image.
RUN chmod +x /tmp/install_whisper_model.sh && \
    /tmp/install_whisper_model.sh "${HOST_WHISPER_MODEL_DIR}" "${WHISPER_MODEL_SIZE}"

# Copy application code.
COPY . /app/

# Create the hackathon input/output mount points.
RUN mkdir -p /input /output

# Make scripts executable.
RUN chmod +x /app/docker/entrypoint.sh /app/docker/run_pipeline.sh /app/docker/install_torch.sh /app/docker/install_ollama_model.sh /app/docker/install_whisper_model.sh

ENTRYPOINT ["/app/docker/entrypoint.sh"]
