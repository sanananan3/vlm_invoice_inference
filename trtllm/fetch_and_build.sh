#!/usr/bin/env bash
# Jetson / vlm_dev container: fetch a merged InternVL checkpoint from W&B,
# then build:
#   1. ViT + MLP projection  -> TensorRT FP16 engine
#   2. Qwen2.5-1.5B LLM      -> TRT-LLM W8A8 SmoothQuant engine
#
# Run after push_checkpoint.py has uploaded the merged model artifact from
# Blackwell.  The base model (for ViT+MLP1 weights) is taken from MODEL_ID,
# but the LLM weights come from the downloaded merged checkpoint.
#
# Usage (inside vlm_dev container):
#   # text calibration (fast, less accurate):
#   ARTIFACT=<entity>/<project>/<name>:<alias> bash trtllm/fetch_and_build.sh
#
#   # visual calibration (recommended — matches inference distribution):
#   ARTIFACT=... \
#   CALIB_LABELS=dataset/invoice/train/labels.json \
#   CALIB_IMAGE_ROOT=dataset/invoice/train/images \
#   CALIB_PROMPT="이 택배 송장에서 수취인 호수만 출력하세요." \
#   TRTLLM_QWEN=/opt/TensorRT-LLM/examples/qwen \
#   bash trtllm/fetch_and_build.sh
#
# Key env vars:
#   ARTIFACT          W&B artifact URI for the merged InternVL checkpoint (required)
#   REPO_DIR          repo root inside container (default /workspace)
#   TRTLLM_QWEN       path to TRT-LLM examples/qwen dir (required for text-calib fallback)
#   CALIB_LABELS      labels.json for visual calibration (optional, enables visual mode)
#   CALIB_IMAGE_ROOT  image root dir for visual calibration
#   CALIB_PROMPT      inference prompt (must match training prompt)
#   CALIB_N           number of calibration images (default 64)
set -euo pipefail

: "${TRTLLM_QWEN:?Set TRTLLM_QWEN to the TRT-LLM examples/qwen dir (or qwen2 dir)}"

REPO_DIR="${REPO_DIR:-/workspace}"
OUT_ROOT="${OUT_ROOT:-${REPO_DIR}/trtllm_out/internvl3_2b_lora_finetuned}"
MERGED_DIR="${MERGED_DIR:-${OUT_ROOT}/merged_checkpoint}"
LLM_DIR="${LLM_DIR:-${OUT_ROOT}/qwen2_5_1_5b_llm}"
ENGINE_DIR="${ENGINE_DIR:-${OUT_ROOT}/trt_engine_w8a8_sq}"
VIT_OUT="${VIT_OUT:-${OUT_ROOT}/visual_fp16}"
ONNX_PATH="${VIT_OUT}/visual_encoder.onnx"
ENGINE_VIT="${VIT_OUT}/visual_encoder_fp16.plan"

# SmoothQuant calibration: visual mode (calibrate_smoothquant.py) vs text mode (convert_checkpoint.py)
# Set CALIB_LABELS + CALIB_IMAGE_ROOT + CALIB_PROMPT to enable visual calibration.
# If unset, falls back to text-corpus calibration via convert_checkpoint.py.
CALIB_LABELS="${CALIB_LABELS:-}"           # e.g. dataset/invoice/train/labels.json
CALIB_IMAGE_ROOT="${CALIB_IMAGE_ROOT:-}"   # e.g. dataset/invoice/train/images
CALIB_PROMPT="${CALIB_PROMPT:-}"           # must match training prompt
CALIB_N="${CALIB_N:-64}"                   # number of images to calibrate on
CALIB_ALPHA="${CALIB_ALPHA:-0.5}"          # SmoothQuant alpha
CALIB_MAX_NUM="${CALIB_MAX_NUM:-1}"        # ViT tiling (match train/inference)

# CKPT_DIR is set below depending on calibration mode
DTYPE="${DTYPE:-float16}"
SMOOTHQUANT="${SMOOTHQUANT:-0.5}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"
MAX_INPUT_LEN="${MAX_INPUT_LEN:-4096}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4160}"
MAX_PROMPT_EMBEDDING_TABLE_SIZE="${MAX_PROMPT_EMBEDDING_TABLE_SIZE:-4096}"
VIT_WORKSPACE_MB="${VIT_WORKSPACE_MB:-4096}"

mkdir -p "${OUT_ROOT}" "${VIT_OUT}"
cd "${REPO_DIR}"

# ---------------------------------------------------------------------------
# 1. Download merged checkpoint from W&B (skipped if ARTIFACT unset or MERGED_DIR exists)
# ---------------------------------------------------------------------------
echo ""
if [[ -d "${MERGED_DIR}" ]]; then
    echo "=== [1/5] Using existing merged checkpoint: ${MERGED_DIR} ==="
elif [[ -n "${ARTIFACT:-}" ]]; then
    echo "=== [1/5] Fetch merged checkpoint from W&B: ${ARTIFACT} ==="
    python3 - <<PYEOF
import wandb, os, sys
artifact = wandb.Api().artifact("${ARTIFACT}", type="model")
out = artifact.download("${MERGED_DIR}")
print(f"[wandb] downloaded -> {out}")
PYEOF
    if [[ ! -d "${MERGED_DIR}" ]]; then
        echo "ERROR: download did not produce ${MERGED_DIR}" >&2
        exit 1
    fi
else
    echo "ERROR: MERGED_DIR=${MERGED_DIR} does not exist and ARTIFACT is not set." >&2
    exit 1
fi

# Print train_meta if present
if [[ -f "${MERGED_DIR}/train_meta.json" ]]; then
    echo "[train_meta]"
    cat "${MERGED_DIR}/train_meta.json"
    echo ""
fi

# ---------------------------------------------------------------------------
# 2. Export standalone Qwen2.5 LLM from the merged InternVL checkpoint
# ---------------------------------------------------------------------------
echo ""
echo "=== [2/5] Export standalone Qwen2.5 LLM ==="
python3 trtllm/export_llm.py \
    --src "${MERGED_DIR}" \
    --out "${LLM_DIR}"

# ---------------------------------------------------------------------------
# 3. Build ViT + MLP1 TensorRT FP16 engine
#    (visual weights live in MERGED_DIR; the build script just needs MODEL_ID
#     pointing at a dir with the InternVL trust_remote_code .py files + weights)
# ---------------------------------------------------------------------------
echo ""
echo "=== [3/5] Build ViT TensorRT FP16 engine ==="
python3 trtllm/export_internvl_visual_encoder_onnx.py \
    --model_id "${MERGED_DIR}" \
    --out "${ONNX_PATH}" \
    --dtype "${DTYPE}" \
    --device cuda

if command -v trtexec >/dev/null 2>&1; then
    TRTEXEC_ARGS=(
        --onnx="${ONNX_PATH}"
        --saveEngine="${ENGINE_VIT}"
        --fp16
        --shapes=pixel_values:1x3x448x448
    )
    if trtexec --help 2>/dev/null | grep -q -- "--memPoolSize"; then
        TRTEXEC_ARGS+=(--memPoolSize="workspace:${VIT_WORKSPACE_MB}")
    else
        TRTEXEC_ARGS+=(--workspace="${VIT_WORKSPACE_MB}")
    fi
    trtexec "${TRTEXEC_ARGS[@]}"
else
    python3 trtllm/build_visual_engine.py \
        --onnx "${ONNX_PATH}" \
        --engine "${ENGINE_VIT}" \
        --workspace_mb "${VIT_WORKSPACE_MB}" \
        --fp16
fi

# ---------------------------------------------------------------------------
# 4. W8A8 SmoothQuant calibration + TRT-LLM checkpoint
#
# Visual mode  (CALIB_LABELS set): calibrate_smoothquant.py feeds real invoice
#   images through ViT+MLP1 so calibration activations match inference.
#   If modelopt is available, produces TRT-LLM checkpoint directly.
#   If not, falls back to text calibration below.
#
# Text mode  (CALIB_LABELS unset): standard convert_checkpoint.py path.
# ---------------------------------------------------------------------------
echo ""
echo "=== [4/5] W8A8 SmoothQuant calibration + TRT-LLM checkpoint ==="

VISUAL_CKPT_DIR="${OUT_ROOT}/trt_ckpt_w8a8_sq_visual"
TEXT_CKPT_DIR="${OUT_ROOT}/trt_ckpt_w8a8_sq_text"
CKPT_DIR="${TEXT_CKPT_DIR}"   # default; overridden if visual calibration succeeds

if [[ -n "${CALIB_LABELS}" && -n "${CALIB_IMAGE_ROOT}" && -n "${CALIB_PROMPT}" ]]; then
    echo "[calib] visual mode: labels=${CALIB_LABELS}, n=${CALIB_N}"
    python3 trtllm/calibrate_smoothquant.py \
        --internvl_dir  "${MERGED_DIR}" \
        --llm_dir       "${LLM_DIR}" \
        --labels        "${CALIB_LABELS}" \
        --image_root    "${CALIB_IMAGE_ROOT}" \
        --prompt        "${CALIB_PROMPT}" \
        --out_dir       "${VISUAL_CKPT_DIR}" \
        --calib_n       "${CALIB_N}" \
        --alpha         "${CALIB_ALPHA}" \
        --max_num       "${CALIB_MAX_NUM}" \
        --dtype         "${DTYPE}"

    # If modelopt produced a checkpoint, use it; otherwise fall through to text mode
    if [[ -f "${VISUAL_CKPT_DIR}/trt_ckpt_w8a8_sq_visual/config.json" ]]; then
        CKPT_DIR="${VISUAL_CKPT_DIR}/trt_ckpt_w8a8_sq_visual"
        echo "[calib] using visual-calibrated checkpoint: ${CKPT_DIR}"
    else
        echo "[calib] modelopt checkpoint not produced; falling back to text calibration"
    fi
else
    echo "[calib] CALIB_LABELS/CALIB_IMAGE_ROOT/CALIB_PROMPT not set -> text calibration"
fi

# Text calibration fallback (or primary if visual mode not requested)
if [[ "${CKPT_DIR}" == "${TEXT_CKPT_DIR}" ]]; then
    CONVERT_PY=""
    for candidate in \
        "${TRTLLM_QWEN}/convert_checkpoint.py" \
        "${TRTLLM_QWEN}/../qwen2/convert_checkpoint.py"
    do
        if [[ -f "${candidate}" ]]; then
            CONVERT_PY="${candidate}"
            break
        fi
    done
    if [[ -z "${CONVERT_PY}" ]]; then
        echo "ERROR: could not find convert_checkpoint.py under ${TRTLLM_QWEN}" >&2
        exit 2
    fi
    echo "Using converter: ${CONVERT_PY}"

    CONVERT_HELP="$(python3 "${CONVERT_PY}" --help 2>&1 || true)"
    CONVERT_ARGS=(
        --model_dir "${LLM_DIR}"
        --output_dir "${TEXT_CKPT_DIR}"
        --dtype "${DTYPE}"
    )
    if echo "${CONVERT_HELP}" | grep -q -- "--smoothquant"; then
        CONVERT_ARGS+=(--smoothquant "${SMOOTHQUANT}")
    elif echo "${CONVERT_HELP}" | grep -q -- "--qformat"; then
        CONVERT_ARGS+=(--qformat int8_sq)
    fi
    echo "${CONVERT_HELP}" | grep -q -- "--per_token"    && CONVERT_ARGS+=(--per_token)
    echo "${CONVERT_HELP}" | grep -q -- "--per_channel"  && CONVERT_ARGS+=(--per_channel)
    echo "${CONVERT_HELP}" | grep -q -- "--qwen_type"    && CONVERT_ARGS+=(--qwen_type qwen2)

    python3 "${CONVERT_PY}" "${CONVERT_ARGS[@]}"
    CKPT_DIR="${TEXT_CKPT_DIR}"
fi

# ---------------------------------------------------------------------------
# 5. Build TRT-LLM engine
# ---------------------------------------------------------------------------
echo ""
echo "=== [5/5] Build TRT-LLM W8A8 engine ==="
BUILD_HELP="$(trtllm-build --help 2>&1 || true)"
BUILD_ARGS=(
    --checkpoint_dir "${CKPT_DIR}"
    --output_dir "${ENGINE_DIR}"
    --max_batch_size "${MAX_BATCH_SIZE}"
    --max_input_len "${MAX_INPUT_LEN}"
    --max_seq_len "${MAX_SEQ_LEN}"
)
echo "${BUILD_HELP}" | grep -q -- "--max_prompt_embedding_table_size" \
    && BUILD_ARGS+=(--max_prompt_embedding_table_size "${MAX_PROMPT_EMBEDDING_TABLE_SIZE}")
echo "${BUILD_HELP}" | grep -q -- "--gemm_plugin"          && BUILD_ARGS+=(--gemm_plugin auto)
echo "${BUILD_HELP}" | grep -q -- "--gpt_attention_plugin" && BUILD_ARGS+=(--gpt_attention_plugin auto)

trtllm-build "${BUILD_ARGS[@]}"

# ---------------------------------------------------------------------------
echo ""
echo "=== Build complete ==="
echo "Merged checkpoint : ${MERGED_DIR}"
echo "Standalone LLM    : ${LLM_DIR}"
echo "ViT ONNX          : ${ONNX_PATH}"
echo "ViT TRT engine    : ${ENGINE_VIT}"
echo "LLM TRT checkpoint: ${CKPT_DIR}"
echo "LLM TRT engine    : ${ENGINE_DIR}"
echo ""
echo "To benchmark (inside vlm_dev, adjust paths as needed):"
echo "  python3 trtllm/internvl_static_trtllm_profile.py \\"
echo "      --model_dir ${MERGED_DIR} \\"
echo "      --visual_engine ${ENGINE_VIT} \\"
echo "      --engine_dir ${ENGINE_DIR} \\"
echo "      --image <invoice_image>"
