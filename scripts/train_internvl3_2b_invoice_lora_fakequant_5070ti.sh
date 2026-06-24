#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/teamsw/jjy/invoice_vlm}"
MODEL_ID="${MODEL_ID:-${REPO_DIR}/models/InternVL3-2B-Instruct}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/checkpoints/internvl3_2b_invoice_lora_fakequant}"

cd "${REPO_DIR}"

PYTHONNOUSERSITE=1 python train_internvl_lora_fakequant_5070ti.py \
  --model_id "${MODEL_ID}" \
  --image_dir dataset/real_case \
  --label_path dataset/real_case/labels.json \
  --output_dir "${OUT_DIR}" \
  --task invoice_unit \
  --input_size 448 \
  --dtype bfloat16 \
  --epochs 20 \
  --batch_size 1 \
  --grad_accum 8 \
  --lr 1e-4 \
  --lora_vision \
  --lora_llm \
  --no-lora_projector \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --fake_quant \
  --fake_quant_bits 8 \
  --fake_quant_scope lora_paths \
  --save_merged
