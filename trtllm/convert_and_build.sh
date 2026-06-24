#!/usr/bin/env bash
# Step 2-3: convert the exported Qwen2.5-1.5B to a TRT-LLM W8A8 SmoothQuant
# checkpoint, then build the INT8 engine. Run inside the dedicated trtllm env.
#
# Requires the TensorRT-LLM examples dir. Find it after install with:
#   python -c "import tensorrt_llm, os; print(os.path.dirname(tensorrt_llm.__file__))"
# and locate examples/qwen/convert_checkpoint.py (or clone the matching-version repo).
set -euo pipefail

LLM_DIR=${LLM_DIR:-./qwen2_5_1_5b_llm}          # from export_llm.py
CKPT=${CKPT:-./trt_ckpt_int8_sq}
ENGINE=${ENGINE:-./trt_engine_int8_sq}
TRTLLM_QWEN=${TRTLLM_QWEN:?set TRTLLM_QWEN to the TRT-LLM examples/qwen dir}
ALPHA=${ALPHA:-0.5}                              # SmoothQuant alpha (validated 0.5)

# --- convert: W8A8 SmoothQuant, per-token + per-channel (matches our sanity test) ---
# CAVEAT: convert_checkpoint.py calibrates SmoothQuant scales on a TEXT dataset by
# default. Our deployment feeds VISUAL embeddings, whose activation distribution
# differs -> text-calibrated scales may lose accuracy. See README "calibration".
# Options: (a) accept text calib and measure, (b) patch the calib loader to feed
# our prefill activations (preferred), (c) use precomputed scales from our
# _smoothquant_sanity.py act_max.
python "$TRTLLM_QWEN/convert_checkpoint.py" \
  --model_dir "$LLM_DIR" \
  --output_dir "$CKPT" \
  --dtype float16 \
  --smoothquant "$ALPHA" \
  --per_token --per_channel \
  --qwen_type qwen2

# --- build engine ---
# max_prompt_embedding_table_size enables injecting the pruned visual embeddings
# as a ptuning prompt_table at runtime (>= max kept visual tokens; mn=6 ~1300, headroom 4096).
trtllm-build \
  --checkpoint_dir "$CKPT" \
  --output_dir "$ENGINE" \
  --gemm_plugin auto \
  --max_batch_size 1 \
  --max_input_len 4096 \
  --max_seq_len 4160 \
  --max_prompt_embedding_table_size 4096

echo "built INT8 engine -> $ENGINE"
