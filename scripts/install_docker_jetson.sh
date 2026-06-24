#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Run with sudo:"
  echo "  sudo bash $0"
  exit 1
fi

TARGET_USER="${SUDO_USER:-watt}"

echo "[1/5] Updating apt package index..."
apt-get update

echo "[2/5] Installing Docker from Ubuntu arm64 packages..."
apt-get install -y docker.io

echo "[3/5] Configuring NVIDIA Container Runtime for Docker..."
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  echo "nvidia-ctk is missing. Install nvidia-container-toolkit first."
  exit 1
fi
nvidia-ctk runtime configure --runtime=docker

echo "[4/5] Restarting Docker..."
systemctl enable --now docker
systemctl restart docker

echo "[5/5] Adding ${TARGET_USER} to docker group..."
usermod -aG docker "${TARGET_USER}"

echo
echo "Docker install complete."
echo "Open a new shell, or run: newgrp docker"
echo
echo "Quick checks:"
echo "  docker --version"
echo "  docker info | grep -i runtime"
echo "  sudo docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-jetpack:r36.4.0 cat /etc/nv_tegra_release"
