import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
from tensorrt_llm._tensorrt_engine import LLM
from tensorrt_llm.llmapi import BuildConfig
build=BuildConfig(max_batch_size=1,max_input_len=4096,max_seq_len=4160,max_prompt_embedding_table_size=4096)
llm=LLM(model="./qwen2_5_1_5b_llm",build_config=build,dtype="bfloat16")
llm.save("./trt_engine_bf16_ptuning")
print("saved engine -> ./trt_engine_bf16_ptuning")
