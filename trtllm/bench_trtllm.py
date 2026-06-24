"""Step 4: benchmark the TRT-LLM INT8 LLM engine end-to-end against the PyTorch
bf16 baseline, on the invoice 동/호 task.

Architecture (hybrid):
  PyTorch:  image -> ViT + mlp1 -> patch-classifier pruning -> build the full
            input embedding sequence (text embeds + kept visual embeds).
  TRT-LLM:  the Qwen2.5-1.5B decoder runs as an INT8 engine. The pruned visual
            embeddings are injected via the ptuning prompt_table; text tokens use
            normal ids; image slots use virtual ids (vocab_size + i).

This file is SCAFFOLDING — the TRT-LLM runtime API (ModelRunner / prompt_table
argument names) shifts between versions; verify against the installed version.
Run inside the dedicated trtllm env.
"""
import argparse, json, os, time
import torch

# from the repo eval helpers (importable: add repo path)
import sys
sys.path.insert(0, os.path.abspath("../index-preserving-lightweight-token-pruning"))
from run_internvl_prune_eval import load_image, PROMPT, is_correct, is_correct_loose  # noqa


def build_prompt_inputs(model, tokenizer, pixel_values, prompt_text):
    """Replicate the SEPrune generate() preprocessing in PyTorch, but return the
    pieces TRT-LLM needs: (input_ids_with_virtual_image_ids, visual_embeds_table).

    Returns:
      ids:   LongTensor [L]   text token ids, with image slots = vocab_size + k
      table: FloatTensor [N_kept, D]  the kept visual embeddings (ptuning table)
    """
    # NOTE: mirrors InternVLChatModel.chat / SEPrune.generate token layout.
    # 1) build the templated input_ids exactly as model.chat does (IMG_CONTEXT
    #    expanded to num_image_token per tile), 2) run _pruned_visual_features to
    #    get kept embeds per tile, 3) replace each kept IMG_CONTEXT slot with a
    #    virtual id vocab_size+k and collect embeds into `table` in order.
    raise NotImplementedError(
        "Fill in using model.chat's input construction + model._pruned_visual_features. "
        "Keep token order (index-preserving)."
    )


def run_trtllm(runner, ids, table, max_new_tokens, eos_id, pad_id):
    # tensorrt_llm.runtime.ModelRunner(.generate) with prompt_table=table and
    # prompt_tasks/virtual-token ids. Verify arg names for the installed version.
    raise NotImplementedError("Wire to tensorrt_llm.runtime ModelRunner.generate with prompt_table.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="./trt_engine_int8_sq")
    ap.add_argument("--src", default="../models/internvl3-2b-seprune")
    ap.add_argument("--data_dir", default="../dataset/real_case")
    ap.add_argument("--max_num", type=int, default=6)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from transformers import AutoModel, AutoTokenizer
    from tensorrt_llm.runtime import ModelRunner  # noqa

    model = AutoModel.from_pretrained(args.src, dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                      use_flash_attn=False, trust_remote_code=True).eval().cuda()
    model.pruning_enabled = True; model.zspa_enabled = False
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True, use_fast=False)
    runner = ModelRunner.from_dir(engine_dir=args.engine, rank=0)

    samples = json.load(open(os.path.join(args.data_dir, "labels.json")))
    c = cl = 0; tot = 0.0
    for s in samples:
        pv = load_image(os.path.join(args.data_dir, s["image"]), max_num=args.max_num).to(torch.bfloat16).cuda()
        ids, table = build_prompt_inputs(model, tok, pv, PROMPT)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = run_trtllm(runner, ids, table, args.max_new_tokens,
                         eos_id=tok.eos_token_id, pad_id=tok.pad_token_id or tok.eos_token_id)
        torch.cuda.synchronize(); tot += time.perf_counter() - t0
        pred = tok.decode(out, skip_special_tokens=True)
        gt = s["answer"]["address"]
        c += int(is_correct(pred, gt)); cl += int(is_correct_loose(pred, gt))
    n = len(samples)
    print(f"TRT-LLM INT8: acc {c/n*100:.1f}% | loose {cl/n*100:.1f}% | {tot/n*1000:.1f} ms/img")
    print("Compare vs PyTorch bf16 baseline (prune+mn6): 52.7% / 69.6% / ~397 ms")


if __name__ == "__main__":
    main()
