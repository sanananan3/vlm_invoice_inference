#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-/workspace/invoice-vlm/models/InternVL3-2B-Instruct}"
IMAGE_DIR="${IMAGE_DIR:-test/cj_room_number_crop}"
LABEL_PATH="${LABEL_PATH:-test/cj_room_number_crop/labels.json}"
OUT_DIR="${OUT_DIR:-results_profile_2b_smoke}"

cd /workspace/invoice-vlm

python3 intern_profile.py \
  --model_id "${MODEL_ID}" \
  --image_dir "${IMAGE_DIR}" \
  --label_path "${LABEL_PATH}" \
  --out_dir "${OUT_DIR}" \
  --device cuda \
  --dtype float16 \
  --quantization none \
  --flash_attn off \
  --chat_backend generate \
  --output_mode compact \
  --max_new_tokens 24 \
  --min_new_tokens 0 \
  --warmup 0
