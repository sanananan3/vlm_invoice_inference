#!/usr/bin/env bash
set -euo pipefail

# Build InternVL visual encoder as a normal TensorRT engine.
# This is not TensorRT-LLM: it uses ONNX export + TensorRT.
#
# Exported graph:
#   pixel_values [1,3,448,448] -> visual_embeds [1,256,1536]
#
# Intended to run inside the vlm_dev / Jetson TensorRT container.

REPO_DIR="${REPO_DIR:-/workspace}"
MODEL_ID="${MODEL_ID:-${REPO_DIR}/models/InternVL3-2B-Instruct}"
OUT_ROOT="${OUT_ROOT:-${REPO_DIR}/trtllm_out/internvl3_2b_visual_fp16}"
ONNX_PATH="${ONNX_PATH:-${OUT_ROOT}/visual_encoder.onnx}"
ENGINE_PATH="${ENGINE_PATH:-${OUT_ROOT}/visual_encoder_fp16.plan}"
DTYPE="${DTYPE:-float16}"
WORKSPACE_MB="${WORKSPACE_MB:-4096}"

cd "${REPO_DIR}"
mkdir -p "${OUT_ROOT}"

echo "[1/3] Export visual encoder ONNX..."
python3 trtllm/export_internvl_visual_encoder_onnx.py \
  --model_id "${MODEL_ID}" \
  --out "${ONNX_PATH}" \
  --dtype "${DTYPE}" \
  --device cuda

echo "[2/3] Check TensorRT builder..."
if command -v trtexec >/dev/null 2>&1; then
  echo "[3/3] Build TensorRT FP16 engine with trtexec..."
  TRTEXEC_ARGS=(
    --onnx="${ONNX_PATH}"
    --saveEngine="${ENGINE_PATH}"
    --fp16
    --shapes=pixel_values:1x3x448x448
  )

  if trtexec --help 2>/dev/null | grep -q -- "--memPoolSize"; then
    TRTEXEC_ARGS+=(--memPoolSize="workspace:${WORKSPACE_MB}")
  else
    TRTEXEC_ARGS+=(--workspace="${WORKSPACE_MB}")
  fi

  trtexec "${TRTEXEC_ARGS[@]}"
else
  echo "[3/3] trtexec not found; build TensorRT FP16 engine with Python API..."
  python3 trtllm/build_visual_engine.py \
    --onnx "${ONNX_PATH}" \
    --engine "${ENGINE_PATH}" \
    --workspace_mb "${WORKSPACE_MB}" \
    --fp16
fi

echo "Done."
echo "ONNX:   ${ONNX_PATH}"
echo "Engine: ${ENGINE_PATH}"
