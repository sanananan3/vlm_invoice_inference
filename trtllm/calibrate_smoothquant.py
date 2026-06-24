"""Visual-prefill SmoothQuant calibration for InternVL3-2B's Qwen2.5 LLM.

Why this exists
---------------
TRT-LLM's convert_checkpoint.py --smoothquant calibrates activation scales on
a TEXT corpus (cnn_dailymail etc.).  At inference the LLM receives visual
embeddings (from ViT+MLP1) in the prefill — a different activation distribution,
especially for outlier channels.  This script collects the actual visual-prefill
activation statistics and produces a TRT-LLM-ready W8A8 SmoothQuant checkpoint.

Two modes
---------
A) modelopt available (modern TRT-LLM container):
   - Quantizes the standalone Qwen2.5 LLM via modelopt W8A8 SmoothQuant
   - Custom calibration dataloader feeds real invoice visual+text embeddings
   - Exports TRT-LLM checkpoint directly → trtllm-build can consume it

B) modelopt not available (fallback):
   - Only collects activation maxima, saves act_scales.pt
   - Prints instructions for using convert_checkpoint.py

Usage (inside vlm_dev container, after merge_lora.py + export_llm.py):
    python trtllm/calibrate_smoothquant.py \\
        --internvl_dir  models/internvl3-2b-invoice-merged \\
        --llm_dir       trtllm_out/.../qwen2_5_1_5b_llm \\
        --labels        dataset/invoice/train/labels.json \\
        --image_root    dataset/invoice/train/images \\
        --out_dir       trtllm_out/.../trt_ckpt_w8a8_sq_visual \\
        --prompt        "이 택배 송장에서 수취인 호수만 출력하세요." \\
        --calib_n       64 \\
        --alpha         0.5 \\
        --max_num       1
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# LLM linear projection names to hook (must match InternVL's Qwen2 sublayer names)
LLM_PROJ_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------
# Image loading (replicates InternVL's canonical preprocessing)
# ---------------------------------------------------------------------------
def load_image_tiles(path, input_size=448, max_num=1):
    from finetune.dataset import build_transform, dynamic_preprocess
    from PIL import Image
    img = Image.open(path).convert("RGB")
    tf = build_transform(input_size)
    tiles = dynamic_preprocess(img, max_num=max_num, image_size=input_size,
                               use_thumbnail=(max_num > 1))
    return torch.stack([tf(t) for t in tiles])   # (n_tiles, 3, H, W)


# ---------------------------------------------------------------------------
# Hook helpers
# ---------------------------------------------------------------------------
def _register_act_hooks(model):
    """Hook every LLM linear projection; return (act_max dict, hook handles)."""
    act_max = {}
    hooks = []

    def _make_hook(key):
        def h(mod, inp, out):
            x = inp[0].detach().float().abs()              # (B, seq, in_ch)
            ch_max = x.reshape(-1, x.shape[-1]).amax(dim=0)  # (in_ch,)
            act_max[key] = ch_max if key not in act_max else torch.maximum(act_max[key], ch_max)
        return h

    for li, layer in enumerate(model.language_model.model.layers):
        for kind, parent in (("attn", layer.self_attn), ("mlp", layer.mlp)):
            for nm in LLM_PROJ_NAMES:
                lin = getattr(parent, nm, None)
                if isinstance(lin, nn.Linear):
                    key = (li, kind, nm)
                    hooks.append(lin.register_forward_hook(_make_hook(key)))

    return act_max, hooks


# ---------------------------------------------------------------------------
# Collect visual-prefill activation statistics
# ---------------------------------------------------------------------------
def collect_act_max(model, tokenizer, records, image_root, prompt, max_num, calib_n):
    """Run calib_n invoice images through model.chat() and collect act_max."""
    act_max, hooks = _register_act_hooks(model)
    gen_cfg = dict(max_new_tokens=1, do_sample=False)

    for i, rec in enumerate(records[:calib_n]):
        img_path = os.path.join(image_root, rec["image"])
        if not os.path.exists(img_path):
            print(f"  [warn] missing {img_path}, skipping", flush=True)
            continue
        pv = load_image_tiles(img_path, max_num=max_num).to(torch.bfloat16).cuda()
        with torch.no_grad():
            model.chat(tokenizer, pv, prompt, gen_cfg)
        if (i + 1) % 8 == 0:
            print(f"  calibrated {i+1}/{min(calib_n, len(records))}", flush=True)

    for h in hooks:
        h.remove()
    return {k: v.cpu() for k, v in act_max.items()}


# ---------------------------------------------------------------------------
# Build inputs_embeds batches for modelopt calibration
# ---------------------------------------------------------------------------
def _build_prefill_embeds(model, tokenizer, records, image_root, prompt,
                           max_num, calib_n):
    """Yield (inputs_embeds, attention_mask) matching real inference prefill."""
    from finetune.dataset import IMG_CONTEXT_TOKEN, IMG_START_TOKEN, IMG_END_TOKEN
    import sys
    base_path = os.path.abspath(str(REPO_ROOT / "models" / "InternVL3-2B-Instruct"))
    # fallback: use internvl_dir passed in main via module-level var
    if "_INTERNVL_DIR" in globals():
        base_path = _INTERNVL_DIR
    sys.path.insert(0, base_path)
    from conversation import get_conv_template

    img_ctx_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    # InternVLChatModel stores num_image_token at the top level
    for _m in (model, getattr(model, "base_model", None)):
        if _m is not None and hasattr(_m, "num_image_token"):
            num_image_token = _m.num_image_token
            break
    else:
        num_image_token = 256  # InternVL3-2B default (448px / patch14 = 32^2)

    embed_fn = model.language_model.model.embed_tokens

    batches = []
    for rec in records[:calib_n]:
        img_path = os.path.join(image_root, rec["image"])
        if not os.path.exists(img_path):
            continue

        pv = load_image_tiles(img_path, max_num=max_num).to(torch.bfloat16).cuda()
        n_tiles = pv.shape[0]

        with torch.no_grad():
            # visual embeddings: (n_tiles * num_image_token, hidden)
            vit_out = model.extract_feature(pv)    # (n_tiles, num_image_token, hidden)
            vis_emb = vit_out.reshape(-1, vit_out.shape[-1])  # (n_tiles*num_image_token, H)

        # build conversation text (same as InternVL chat() internals)
        image_tokens = (IMG_START_TOKEN
                        + IMG_CONTEXT_TOKEN * num_image_token * n_tiles
                        + IMG_END_TOKEN)
        question = image_tokens + "\n" + prompt
        conv = get_conv_template(model.config.template)
        conv.system_message = getattr(model, "system_message",
                                      conv.system_message)
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        text = conv.get_prompt()

        input_ids = tokenizer(text, return_tensors="pt")["input_ids"].cuda()
        with torch.no_grad():
            text_emb = embed_fn(input_ids)          # (1, seq, hidden)

        # splice visual embeddings in at IMG_CONTEXT positions
        mask = (input_ids[0] == img_ctx_id)         # (seq,)
        if mask.sum() != vis_emb.shape[0]:
            print(f"  [warn] token count mismatch: {mask.sum()} ctx slots vs "
                  f"{vis_emb.shape[0]} vis tokens — skipping", flush=True)
            continue
        text_emb[0][mask] = vis_emb.to(text_emb.dtype)

        attn = torch.ones(input_ids.shape, dtype=torch.long, device="cuda")
        batches.append({
            "inputs_embeds": text_emb.cpu(),
            "attention_mask": attn.cpu(),
        })

    return batches


# ---------------------------------------------------------------------------
# Modelopt quantization + TRT-LLM export
# ---------------------------------------------------------------------------
def _quantize_with_modelopt(qwen2_model, batches, out_dir, dtype_str):
    import modelopt.torch.quantization as mtq

    quant_cfg = mtq.INT8_SMOOTHQUANT_CFG
    fwd_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    def forward_loop(m):
        m.eval()
        for batch in batches:
            ids_emb = batch["inputs_embeds"].to(device="cuda", dtype=fwd_dtype)
            attn    = batch["attention_mask"].cuda()
            with torch.no_grad():
                m(inputs_embeds=ids_emb, attention_mask=attn)

    print("[modelopt] quantizing with visual-prefill calibration …", flush=True)
    mtq.quantize(qwen2_model, quant_cfg, forward_loop=forward_loop)
    print("[modelopt] quantization done", flush=True)

    # Try TRT-LLM export (API varies by version)
    os.makedirs(out_dir, exist_ok=True)
    try:
        from tensorrt_llm.quantization.utils import export_model_config
        export_model_config(qwen2_model, "qwen2", dtype_str, out_dir)
        print(f"[modelopt] checkpoint -> {out_dir}", flush=True)
        return True
    except ImportError:
        pass
    try:
        from tensorrt_llm._utils import modelopt_to_unified_ckpt
        modelopt_to_unified_ckpt(qwen2_model, out_dir, dtype=dtype_str,
                                 model_type="qwen2")
        print(f"[modelopt] checkpoint -> {out_dir}", flush=True)
        return True
    except (ImportError, Exception) as e:
        print(f"[modelopt] export failed ({e}); try tensorrt_llm.quantization.quantize_and_export", flush=True)
    try:
        from tensorrt_llm.quantization import quantize_and_export
        quantize_and_export(
            model=qwen2_model,
            qformat="int8_sq",
            dtype=dtype_str,
            output_dir=out_dir,
        )
        print(f"[modelopt] checkpoint -> {out_dir}", flush=True)
        return True
    except (ImportError, Exception) as e:
        print(f"[modelopt] all export paths failed: {e}", flush=True)
        return False


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--internvl_dir", required=True,
                    help="merged InternVL checkpoint dir (output of merge_lora.py)")
    ap.add_argument("--llm_dir", default=None,
                    help="standalone Qwen2.5 HF dir (output of export_llm.py); "
                         "required for modelopt mode")
    ap.add_argument("--labels",     required=True, help="labels.json path")
    ap.add_argument("--image_root", required=True, help="image root dir")
    ap.add_argument("--prompt",     required=True, help="inference prompt (must match train)")
    ap.add_argument("--out_dir",    required=True,
                    help="output dir for TRT-LLM checkpoint (modelopt mode) "
                         "or act_scales.pt (fallback mode)")
    ap.add_argument("--calib_n",  type=int, default=64, help="calibration image count")
    ap.add_argument("--alpha",    type=float, default=0.5, help="SmoothQuant alpha")
    ap.add_argument("--max_num",  type=int, default=1, help="ViT tiling max tiles (match train/inference)")
    ap.add_argument("--dtype",    default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--no_modelopt", action="store_true",
                    help="skip modelopt even if available; only save act_scales.pt")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    # expose internvl_dir for _build_prefill_embeds
    global _INTERNVL_DIR
    _INTERNVL_DIR = os.path.abspath(args.internvl_dir)
    sys.path.insert(0, _INTERNVL_DIR)

    from transformers import AutoModel, AutoTokenizer
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    print(f"[load] InternVL model from {_INTERNVL_DIR}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        _INTERNVL_DIR, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(
        _INTERNVL_DIR, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=False, trust_remote_code=True,
    ).eval().cuda()

    from finetune.dataset import IMG_CONTEXT_TOKEN
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.config.use_cache = False

    with open(args.labels) as f:
        records = json.load(f)
    print(f"[calib] {len(records)} records, using first {args.calib_n}", flush=True)

    # ---- Step 1: collect activation maxima ----
    print("[calib] collecting visual-prefill activation maxima …", flush=True)
    act_max = collect_act_max(model, tokenizer, records, args.image_root,
                              args.prompt, args.max_num, args.calib_n)
    print(f"[calib] collected {len(act_max)} linear activation tensors", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    scales_path = os.path.join(args.out_dir, "act_scales.pt")
    torch.save(act_max, scales_path)
    print(f"[saved] act_scales.pt -> {scales_path}", flush=True)

    # ---- Step 2: modelopt quantization (if available and requested) ----
    if args.no_modelopt:
        print("[skip] --no_modelopt set, stopping after act_scales.pt", flush=True)
        _print_fallback(args)
        return

    try:
        import modelopt.torch.quantization  # noqa: F401
        has_modelopt = True
    except ImportError:
        has_modelopt = False

    if not has_modelopt:
        print("[warn] modelopt not available — only act_scales.pt saved", flush=True)
        _print_fallback(args)
        return

    if args.llm_dir is None:
        print("[warn] --llm_dir not provided — cannot run modelopt mode", flush=True)
        _print_fallback(args)
        return

    print("[calib] building visual-prefill embedding batches for modelopt …", flush=True)
    batches = _build_prefill_embeds(model, tokenizer, records, args.image_root,
                                    args.prompt, args.max_num, args.calib_n)
    print(f"[calib] {len(batches)} calibration batches built", flush=True)

    # free InternVL memory before loading standalone Qwen2
    del model
    torch.cuda.empty_cache()

    print(f"[load] standalone Qwen2.5 LLM from {args.llm_dir}", flush=True)
    from transformers import AutoModelForCausalLM
    qwen2 = AutoModelForCausalLM.from_pretrained(
        args.llm_dir, torch_dtype=dtype, low_cpu_mem_usage=True,
    ).eval().cuda()

    ckpt_dir = os.path.join(args.out_dir, "trt_ckpt_w8a8_sq_visual")
    ok = _quantize_with_modelopt(qwen2, batches, ckpt_dir, args.dtype)
    if ok:
        print(f"\n[done] TRT-LLM checkpoint -> {ckpt_dir}")
        print(f"[next] trtllm-build --checkpoint_dir {ckpt_dir} --output_dir <engine_dir> ...")
    else:
        print(f"\n[done] act_scales.pt saved; TRT-LLM checkpoint export failed")
        _print_fallback(args)


def _print_fallback(args):
    scales_path = os.path.join(args.out_dir, "act_scales.pt")
    print(f"""
[fallback] act_scales.pt saved at {scales_path}
  Keys: (layer_idx, 'attn'|'mlp', proj_name) -> per-in-channel float tensor
  To use: load act_scales.pt and pass to convert_checkpoint.py if it supports
  --act_range_path, or use it to manually pre-smooth the Qwen2 LLM weights
  before calling convert_checkpoint.py (see trtllm/convert_and_build.sh).
  For reference: visual-calibrated scales vs text-calibrated may differ most
  on the early attention layers (q/k/v) where ViT embeddings are most active.
""")


if __name__ == "__main__":
    main()
