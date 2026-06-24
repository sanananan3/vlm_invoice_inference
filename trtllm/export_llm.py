"""Step 1 (TRT-LLM-free): export the InternVL3-2B language_model as a standalone
HF Qwen2.5 model directory, so TRT-LLM's `examples/qwen/convert_checkpoint.py`
can consume it. The vision tower / classifier / mlp1 stay in PyTorch at runtime;
only the Qwen2.5-1.5B decoder goes through TRT-LLM.

Usage:
    python export_llm.py --src ../models/internvl3-2b-seprune --out ./qwen2_5_1_5b_llm
"""
import argparse, os
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../models/internvl3-2b-seprune")
    ap.add_argument("--out", default="./qwen2_5_1_5b_llm")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    model = AutoModel.from_pretrained(
        args.src, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=False, trust_remote_code=True,
    ).eval()
    llm = model.language_model            # Qwen2ForCausalLM
    # ensure the saved config advertises a plain Qwen2 arch (not the InternVL wrapper)
    llm.config.architectures = ["Qwen2ForCausalLM"]
    llm.config.auto_map = {}
    llm.save_pretrained(args.out, safe_serialization=True)

    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True, use_fast=False)
    tok.save_pretrained(args.out)

    print(f"exported standalone Qwen2.5 LLM -> {args.out}")
    print(f"  hidden_size      = {llm.config.hidden_size}")
    print(f"  num_layers       = {llm.config.num_hidden_layers}")
    print(f"  vocab_size       = {llm.config.vocab_size}")
    print(f"  architectures    = {llm.config.architectures}")


if __name__ == "__main__":
    main()
