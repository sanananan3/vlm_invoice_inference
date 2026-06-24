#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=1

echo "[1/7] Installing system packages..."
apt-get update
apt-get install -y \
  git \
  git-lfs \
  python3-pip \
  python3-venv \
  python3-dev \
  build-essential \
  cmake \
  ninja-build \
  pkg-config \
  libopenblas-dev \
  libjpeg-dev \
  zlib1g-dev \
  libpng-dev \
  libopenmpi-dev \
  openmpi-bin \
  ca-certificates \
  curl

echo "[2/7] Upgrading Python packaging tools..."
python3 -m pip install --upgrade pip setuptools wheel

echo "[3/7] Installing Jetson-compatible PyTorch stack..."
if ! python3 -c "import torch" >/dev/null 2>&1; then
  python3 -m pip install \
    --extra-index-url https://pypi.jetson-ai-lab.dev/jp6/cu126 \
    torch torchvision torchaudio
else
  python3 - <<'PY'
import torch
print(f"torch already installed: {torch.__version__}, cuda={torch.version.cuda}")
PY
fi

echo "[4/7] Installing InternVL runtime dependencies..."
python3 -m pip install \
  "transformers>=4.37.2" \
  "accelerate>=0.26.0" \
  "sentencepiece" \
  "einops" \
  "timm" \
  "pillow" \
  "opencv-python-headless" \
  "numpy<2" \
  "pandas" \
  "protobuf" \
  "safetensors" \
  "huggingface-hub"

echo "[5/7] Installing optional quantization packages where available..."
python3 -m pip install "optimum" "datasets" "evaluate" || true
python3 -m pip install "bitsandbytes" || true

echo "[6/7] Checking TensorRT Python binding..."
python3 - <<'PY'
import importlib.util

mods = [
    "torch",
    "torchvision",
    "transformers",
    "PIL",
    "numpy",
    "tensorrt",
    "tensorrt_llm",
    "bitsandbytes",
]
for mod in mods:
    print(f"{mod}: {bool(importlib.util.find_spec(mod))}")

import torch
print("torch version:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

echo "[7/7] Done."
echo
echo "Next smoke test:"
echo "  cd /workspace/invoice-vlm"
echo "  python3 intern_profile.py --model_id /workspace/invoice-vlm/models/InternVL3-2B-Instruct --image_dir test/cj_room_number_crop --label_path test/cj_room_number_crop/labels.json --out_dir results_profile_2b_smoke --device cuda --dtype float16 --flash_attn off --chat_backend generate --max_new_tokens 24 --warmup 0"
