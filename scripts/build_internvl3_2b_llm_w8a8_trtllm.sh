#!/usr/bin/env bash
set -euo pipefail

# Build only InternVL3-2B-Instruct's nested Qwen2 language_model as a
# TensorRT-LLM W8A8 SmoothQuant engine. The vision tower and mlp1 stay in
# PyTorch; runtime visual embeddings are injected through TRT-LLM prompt_table.
#
# Intended to run inside the vlm_dev container.

REPO_DIR="${REPO_DIR:-/workspace}"
MODEL_ID="${MODEL_ID:-${REPO_DIR}/models/InternVL3-2B-Instruct}"
LLM_DIR="${LLM_DIR:-${REPO_DIR}/models/InternVL3-2B-Instruct-LLM}"
TRTLLM_DIR="${TRTLLM_DIR:-/opt/TensorRT-LLM}"
OUT_ROOT="${OUT_ROOT:-${REPO_DIR}/trtllm_out/internvl3_2b_llm_w8a8_sq}"
CKPT_DIR="${CKPT_DIR:-${OUT_ROOT}/checkpoint}"
ENGINE_DIR="${ENGINE_DIR:-${OUT_ROOT}/engine}"

DTYPE="${DTYPE:-float16}"
SMOOTHQUANT="${SMOOTHQUANT:-0.5}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"
MAX_INPUT_LEN="${MAX_INPUT_LEN:-512}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-576}"
MAX_PROMPT_EMBEDDING_TABLE_SIZE="${MAX_PROMPT_EMBEDDING_TABLE_SIZE:-512}"

cd "${REPO_DIR}"
mkdir -p "${OUT_ROOT}"

# echo "[1/5] Export standalone Qwen2 LLM from InternVL..."
# if [[ ! -f "${LLM_DIR}/config.json" ]]; then
#   python3 scripts/export_internvl_llm.py \
#     --model_id "${MODEL_ID}" \
#     --out_dir "${LLM_DIR}" \
#     --dtype "${DTYPE}"
# else
#   echo "Standalone LLM already exists: ${LLM_DIR}"
# fi

# echo "[2/5] Locate TensorRT-LLM qwen/qwen2 converter..."
# CONVERT_PY=""
# for candidate in \
#   "${TRTLLM_DIR}/examples/qwen/convert_checkpoint.py" \
#   "${TRTLLM_DIR}/examples/qwen2/convert_checkpoint.py"
# do
#   if [[ -f "${candidate}" ]]; then
#     CONVERT_PY="${candidate}"
#     break
#   fi
# done

# if [[ -z "${CONVERT_PY}" ]]; then
#   echo "ERROR: could not find qwen/qwen2 convert_checkpoint.py under ${TRTLLM_DIR}" >&2
#   exit 2
# fi
# echo "Using converter: ${CONVERT_PY}"

# echo "[3/5] Convert to W8A8 SmoothQuant checkpoint..."
# CONVERT_HELP="${OUT_ROOT}/convert_help.txt"
# python3 "${CONVERT_PY}" --help > "${CONVERT_HELP}" || true

# CONVERT_ARGS=(
#   --model_dir "${LLM_DIR}"
#   --output_dir "${CKPT_DIR}"
#   --dtype "${DTYPE}"
# )

# if grep -q -- "--smoothquant" "${CONVERT_HELP}"; then
#   CONVERT_ARGS+=(--smoothquant "${SMOOTHQUANT}")
# elif grep -q -- "--qformat" "${CONVERT_HELP}"; then
#   CONVERT_ARGS+=(--qformat int8_sq)
# else
#   echo "ERROR: converter exposes neither --smoothquant nor --qformat." >&2
#   echo "Saved help: ${CONVERT_HELP}" >&2
#   exit 3
# fi

# if grep -q -- "--per_token" "${CONVERT_HELP}"; then
#   CONVERT_ARGS+=(--per_token)
# fi
# if grep -q -- "--per_channel" "${CONVERT_HELP}"; then
#   CONVERT_ARGS+=(--per_channel)
# fi
# if grep -q -- "--qwen_type" "${CONVERT_HELP}"; then
#   CONVERT_ARGS+=(--qwen_type qwen2)
# fi

# python3 "${CONVERT_PY}" "${CONVERT_ARGS[@]}"

echo "[4/5] Build TensorRT-LLM engine with prompt-table support..."
BUILD_HELP="${OUT_ROOT}/trtllm_build_help.txt"
trtllm-build --help > "${BUILD_HELP}" || true

BUILD_ARGS=(
  --checkpoint_dir "${CKPT_DIR}"
  --output_dir "${ENGINE_DIR}"
  --max_batch_size "${MAX_BATCH_SIZE}"
  --max_input_len "${MAX_INPUT_LEN}"
  --max_seq_len "${MAX_SEQ_LEN}"
)

if grep -q -- "--max_prompt_embedding_table_size" "${BUILD_HELP}"; then
  BUILD_ARGS+=(--max_prompt_embedding_table_size "${MAX_PROMPT_EMBEDDING_TABLE_SIZE}")
else
  echo "WARNING: trtllm-build help does not show --max_prompt_embedding_table_size." >&2
  echo "The hybrid InternVL runtime needs prompt-table/PTuning support." >&2
fi

if grep -q -- "--gemm_plugin" "${BUILD_HELP}"; then
  BUILD_ARGS+=(--gemm_plugin auto)
fi
if grep -q -- "--gpt_attention_plugin" "${BUILD_HELP}"; then
  BUILD_ARGS+=(--gpt_attention_plugin auto)
fi

trtllm-build "${BUILD_ARGS[@]}"

echo "[5/5] Done"
echo "Standalone LLM: ${LLM_DIR}"
echo "TRT checkpoint: ${CKPT_DIR}"
echo "TRT engine:     ${ENGINE_DIR}"
