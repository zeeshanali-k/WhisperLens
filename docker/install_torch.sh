#!/bin/bash
# Runtime torch backend check and optional fallback installer.
#
# The Docker image is built with ROCm PyTorch by default. If the container
# ends up on an NVIDIA or CPU-only host, this script can reinstall the
# matching wheel at runtime when TORCH_RUNTIME_FALLBACK=1.
set -e

ROCM_INDEX="${TORCH_ROCM_INDEX:-https://download.pytorch.org/whl/rocm6.2}"
CUDA_INDEX="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu124}"
CPU_INDEX="${TORCH_CPU_INDEX:-https://download.pytorch.org/whl/cpu}"

echo "[torch-check] Detecting runtime GPU backend..."

vendor="cpu"
if [ -e /dev/kfd ]; then
    # Look for a render node to confirm an AMD GPU is present.
    for d in /dev/dri/renderD*; do
        if [ -e "$d" ]; then
            vendor="amd"
            break
        fi
    done
fi

if [ "$vendor" = "cpu" ] && { [ -e /dev/nvidia0 ] || [ -e /proc/driver/nvidia/version ]; }; then
    vendor="nvidia"
fi

echo "[torch-check] Detected GPU vendor: ${vendor}"

installed_backend=$(python - <<PY
import torch
if torch.version.hip:
    print("rocm")
elif torch.version.cuda:
    print("cuda")
else:
    print("cpu")
PY
)

echo "[torch-check] Installed PyTorch backend: ${installed_backend}"

case "$vendor" in
    amd)
        desired_backend="rocm"
        desired_index="$ROCM_INDEX"
        ;;
    nvidia)
        desired_backend="cuda"
        desired_index="$CUDA_INDEX"
        ;;
    *)
        desired_backend="cpu"
        desired_index="$CPU_INDEX"
        ;;
esac

if [ "$installed_backend" = "$desired_backend" ]; then
    echo "[torch-check] PyTorch backend matches runtime GPU (${desired_backend})."
    exit 0
fi

echo "[torch-check] WARNING: PyTorch backend '${installed_backend}' does not match runtime GPU '${vendor}'."
echo "[torch-check] Desired wheel index: ${desired_index}"

if [ "${TORCH_RUNTIME_FALLBACK:-0}" != "1" ]; then
    echo "[torch-check] Set TORCH_RUNTIME_FALLBACK=1 to auto-install the matching wheel at runtime (requires network),"
    echo "              or rebuild the image with --build-arg TORCH_INDEX_URL=${desired_index}"
    exit 0
fi

echo "[torch-check] TORCH_RUNTIME_FALLBACK=1: reinstalling torch/torchvision/torchaudio from ${desired_index}..."
pip install --no-cache-dir --force-reinstall torch torchvision torchaudio --index-url "$desired_index"

echo "[torch-check] PyTorch reinstalled. Verifying backend..."
python - <<PY
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"ROCm available: {torch.version.hip is not None}")
PY
