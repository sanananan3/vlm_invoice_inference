#!/usr/bin/env bash
set -euo pipefail

# This script targets legacy/source TensorRT-LLM flows that still expose
# SmoothQuant / int8_sq conversion options. Current public TensorRT-LLM docs
# do not list Jetson Orin as supported hardware, so treat this as a best-effort
# builder for local validation.

MODEL_ID="${MODEL_ID:-/workspace/invoice-vlm/models/InternVL3-2B-Instruct}"
LLM_DIR="${LLM_DIR:-/workspace/invoice-vlm/models/InternVL3-2B-Instruct-LLM}"
TRTLLM_DIR="${TRTLLM_DIR:-/opt/TensorRT-LLM}"
OUT_ROOT="${OUT_ROOT:-/workspace/invoice-vlm/trtllm_out/internvl3_2b_llm_w8a8_sq}"
CKPT_DIR="${CKPT_DIR:-${OUT_ROOT}/checkpoint}"
ENGINE_DIR="${ENGINE_DIR:-${OUT_ROOT}/engine}"
CALIB_DATASET="${CALIB_DATASET:-cnn_dailymail}"
CALIB_SIZE="${CALIB_SIZE:-64}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"
MAX_INPUT_LEN="${MAX_INPUT_LEN:-768}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"

cd /workspace/invoice-vlm

mkdir -p "${OUT_ROOT}"

echo "[1/5] Exporting InternVL language_model as standalone HF LLM..."
if [[ ! -f "${LLM_DIR}/config.json" ]]; then
  python3 scripts/export_internvl_llm.py \
    --model_id "${MODEL_ID}" \
    --out_dir "${LLM_DIR}" \
    --dtype float16
else
  echo "Standalone LLM already exists: ${LLM_DIR}"
fi

echo "[2/5] Checking TensorRT-LLM availability..."
if ! python3 -c "import tensorrt_llm" >/dev/null 2>&1; then
  echo "ERROR: Python package 'tensorrt_llm' is not importable."
  echo
  echo "On Jetson Orin this is expected unless you built/installed a Jetson-compatible TensorRT-LLM."
  echo "Set TRTLLM_DIR to a source checkout/build that works on this Jetson, then rerun."
  exit 2
fi

if ! command -v trtllm-build >/dev/null 2>&1; then
  echo "ERROR: trtllm-build is not on PATH."
  exit 2
fi

CONVERT_PY=""
for candidate in \
  "${TRTLLM_DIR}/examples/qwen/convert_checkpoint.py" \
  "${TRTLLM_DIR}/examples/qwen2/convert_checkpoint.py" \
  "${TRTLLM_DIR}/examples/llama/convert_checkpoint.py"
do
  if [[ -f "${candidate}" ]]; then
    CONVERT_PY="${candidate}"
    break
  fi
done

if [[ -z "${CONVERT_PY}" ]]; then
  echo "ERROR: Could not find a TensorRT-LLM convert_checkpoint.py under TRTLLM_DIR=${TRTLLM_DIR}"
  echo "Expected one of examples/qwen, examples/qwen2, or examples/llama."
  exit 2
fi

echo "Using converter: ${CONVERT_PY}"

CONVERT_HELP="${OUT_ROOT}/convert_help.txt"
python3 "${CONVERT_PY}" --help > "${CONVERT_HELP}" || true

echo "[3/5] Converting checkpoint with SmoothQuant/W8A8 options..."
CONVERT_ARGS=(
  --model_dir "${LLM_DIR}"
  --output_dir "${CKPT_DIR}"
  --dtype float16
)

if grep -q -- "--qformat" "${CONVERT_HELP}"; then
  CONVERT_ARGS+=(--qformat int8_sq)
elif grep -q -- "--use_smooth_quant" "${CONVERT_HELP}"; then
  CONVERT_ARGS+=(--use_smooth_quant)
else
  echo "ERROR: Converter does not expose --qformat or --use_smooth_quant."
  echo "Saved help at: ${CONVERT_HELP}"
  exit 3
fi

if grep -q -- "--calib_dataset" "${CONVERT_HELP}"; then
  CONVERT_ARGS+=(--calib_dataset "${CALIB_DATASET}")
fi

if grep -q -- "--calib_size" "${CONVERT_HELP}"; then
  CONVERT_ARGS+=(--calib_size "${CALIB_SIZE}")
fi

if grep -q -- "--per_token" "${CONVERT_HELP}"; then
  CONVERT_ARGS+=(--per_token)
fi

if grep -q -- "--per_channel" "${CONVERT_HELP}"; then
  CONVERT_ARGS+=(--per_channel)
fi

python3 "${CONVERT_PY}" "${CONVERT_ARGS[@]}"

echo "[4/5] Building TensorRT-LLM engine..."
BUILD_HELP="${OUT_ROOT}/trtllm_build_help.txt"
trtllm-build --help > "${BUILD_HELP}" || true

BUILD_ARGS=(
  --checkpoint_dir "${CKPT_DIR}"
  --output_dir "${ENGINE_DIR}"
  --max_batch_size "${MAX_BATCH_SIZE}"
  --max_input_len "${MAX_INPUT_LEN}"
  --max_seq_len "${MAX_SEQ_LEN}"
)

if grep -q -- "--gemm_plugin" "${BUILD_HELP}"; then
  BUILD_ARGS+=(--gemm_plugin float16)
fi

if grep -q -- "--gpt_attention_plugin" "${BUILD_HELP}"; then
  BUILD_ARGS+=(--gpt_attention_plugin float16)
fi

trtllm-build "${BUILD_ARGS[@]}"

echo "[5/5] Done."
echo "Checkpoint: ${CKPT_DIR}"
echo "Engine:     ${ENGINE_DIR}"
