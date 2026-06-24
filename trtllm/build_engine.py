"""Step B-1: build + SAVE a W8A8 SmoothQuant(0.5) TensorRT engine of Qwen2.5-1.5B
with ptuning enabled (max_prompt_embedding_table_size) so the pruned visual
embeddings can be injected via prompt_table at runtime.
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from tensorrt_llm._tensorrt_engine import LLM
from tensorrt_llm.llmapi import QuantConfig, CalibConfig, BuildConfig
from tensorrt_llm.quantization import QuantAlgo

HF = "./qwen2_5_1_5b_llm"
ENGINE = "./trt_engine_w8a8_ptuning"
PTUNING = 4096   # >= max kept visual tokens (mn6 ~1300); headroom

build = BuildConfig(
    max_batch_size=1,
    max_input_len=4096,
    max_seq_len=4160,
    max_prompt_embedding_table_size=PTUNING,   # enables prompt_table injection
)
qc = QuantConfig(quant_algo=QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TOKEN_PLUGIN, smoothquant_val=0.5)
cc = CalibConfig(calib_batches=4, calib_batch_size=4, calib_max_seq_length=512)

print("building W8A8 + ptuning engine ...", flush=True)
llm = LLM(model=HF, build_config=build, quant_config=qc, calib_config=cc)
llm.save(ENGINE)
print(f"saved engine -> {ENGINE}")
