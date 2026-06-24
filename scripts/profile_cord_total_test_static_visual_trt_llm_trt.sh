#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace}"
MODEL_ID="${MODEL_ID:-${REPO_DIR}/models/InternVL3-2B-Instruct}"
ENGINE_DIR="${ENGINE_DIR:-${REPO_DIR}/trtllm_out/internvl3_2b_llm_w8a8_sq/engine}"
VISUAL_ENGINE="${VISUAL_ENGINE:-${REPO_DIR}/trtllm_out/internvl3_2b_visual_fp16/visual_encoder_fp16.plan}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/results_profile_compare/cord_total_test_static_visual_trt_llm_trt}"

cd "${REPO_DIR}"

python3 trtllm/internvl_static_trtllm_profile.py \
  --model_id "${MODEL_ID}" \
  --engine_dir "${ENGINE_DIR}" \
  --visual_engine "${VISUAL_ENGINE}" \
  --image_dir "${REPO_DIR}/dataset/cord_total/test" \
  --label_path "${REPO_DIR}/dataset/cord_total/test/labels.json" \
  --out_dir "${OUT_DIR}" \
  --task receipt_total \
  --answer_key total_price \
  --dtype float16 \
  --input_size 448 \
  --max_new_tokens 24 \
  --output_mode compact \
  --warmup 3
