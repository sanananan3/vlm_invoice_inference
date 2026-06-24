#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Export InternVL's nested language_model as a standalone HF CausalLM checkpoint."
    )
    parser.add_argument(
        "--model_id",
        default="/workspace/invoice-vlm/models/InternVL3-2B-Instruct",
        help="InternVL checkpoint path or HF model id.",
    )
    parser.add_argument(
        "--out_dir",
        default="/workspace/invoice-vlm/models/InternVL3-2B-Instruct-LLM",
        help="Output path for the standalone language model.",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--max_shard_size", default="2GB")
    args = parser.parse_args()

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export] loading InternVL from {args.model_id}")
    model = AutoModel.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()

    if not hasattr(model, "language_model"):
        raise AttributeError("Loaded model does not expose .language_model")

    language_model = model.language_model
    print(f"[export] saving standalone LLM to {out_dir}")
    language_model.save_pretrained(
        out_dir,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.save_pretrained(out_dir)

    print("[export] done")


if __name__ == "__main__":
    main()
