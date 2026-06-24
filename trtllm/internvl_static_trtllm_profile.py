#!/usr/bin/env python3
"""Hybrid static InternVL profile:

PyTorch:
  image -> static 448 resize -> InternVL vision_model -> mlp1

TensorRT-LLM:
  Qwen2 language_model engine, with the 256 visual embeddings injected through
  PTuning/prompt_table virtual token ids.

Run this inside the TensorRT-LLM container after building the standalone LLM
engine with scripts/build_internvl3_2b_llm_w8a8_trtllm.sh.
"""

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean, pvariance

import torch
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import intern_profile as base  # noqa: E402
import intern_profile_static as static_base  # noqa: E402


MODEL_NAME = "internvl3_2b_instruct_static_trtllm_w8a8"
RECEIPT_TOTAL_PROMPT = (
    "What is the total price on this receipt? Answer with only the amount."
)
AMOUNT_RE = re.compile(r"\d+(?:[,.]\d+)*")


def cuda_sync_if_needed(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def get_runner_class():
    try:
        from tensorrt_llm.runtime import ModelRunnerCpp

        return ModelRunnerCpp
    except Exception:
        from tensorrt_llm.runtime import ModelRunner

        return ModelRunner


class VisualTRTEngine:
    def __init__(self, engine_path: str, device: str = "cuda"):
        import tensorrt as trt

        self.trt = trt
        self.device = device
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as file:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(file.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.use_v3 = hasattr(self.context, "execute_async_v3")
        self.input_name = "pixel_values"
        self.output_name = "visual_embeds"

    def _run_v3(self, pixel_values):
        pixel_values = pixel_values.contiguous()
        if hasattr(self.context, "set_input_shape"):
            self.context.set_input_shape(self.input_name, tuple(pixel_values.shape))
        output_shape = tuple(self.context.get_tensor_shape(self.output_name))
        output = torch.empty(output_shape, device=pixel_values.device, dtype=pixel_values.dtype)
        self.context.set_tensor_address(self.input_name, int(pixel_values.data_ptr()))
        self.context.set_tensor_address(self.output_name, int(output.data_ptr()))
        stream = torch.cuda.current_stream(pixel_values.device).cuda_stream
        ok = self.context.execute_async_v3(stream)
        if not ok:
            raise RuntimeError("TensorRT visual engine execute_async_v3 failed")
        return output

    def _run_v2(self, pixel_values):
        pixel_values = pixel_values.contiguous()
        bindings = [0] * self.engine.num_bindings
        input_idx = self.engine.get_binding_index(self.input_name)
        output_idx = self.engine.get_binding_index(self.output_name)
        if self.engine.binding_is_input(input_idx):
            self.context.set_binding_shape(input_idx, tuple(pixel_values.shape))
        output_shape = tuple(self.context.get_binding_shape(output_idx))
        output = torch.empty(output_shape, device=pixel_values.device, dtype=pixel_values.dtype)
        bindings[input_idx] = int(pixel_values.data_ptr())
        bindings[output_idx] = int(output.data_ptr())
        stream = torch.cuda.current_stream(pixel_values.device).cuda_stream
        ok = self.context.execute_async_v2(bindings=bindings, stream_handle=stream)
        if not ok:
            raise RuntimeError("TensorRT visual engine execute_async_v2 failed")
        return output

    def __call__(self, pixel_values):
        if self.use_v3:
            return self._run_v3(pixel_values)
        return self._run_v2(pixel_values)


def get_llm_vocab_size(model):
    if hasattr(model, "language_model"):
        return int(model.language_model.config.vocab_size)
    llm_config = getattr(model.config, "llm_config", None)
    if llm_config is None:
        raise AttributeError("Cannot locate LLM vocab_size on model or model.config.llm_config")
    if isinstance(llm_config, dict):
        return int(llm_config["vocab_size"])
    return int(llm_config.vocab_size)


def output_to_token_list(output, input_len: int, eos_id):
    if isinstance(output, dict):
        for key in ("output_ids", "outputs", "sequences"):
            if key in output:
                output = output[key]
                break

    if isinstance(output, torch.Tensor):
        tensor = output.detach().cpu()
        if tensor.ndim == 3:
            ids = tensor[0, 0].tolist()
        elif tensor.ndim == 2:
            ids = tensor[0].tolist()
        else:
            ids = tensor.tolist()
    elif isinstance(output, (list, tuple)):
        first = output[0]
        if isinstance(first, torch.Tensor):
            return output_to_token_list(first, input_len, eos_id)
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], torch.Tensor):
            return output_to_token_list(first[0], input_len, eos_id)
        if isinstance(first, (list, tuple)):
            ids = list(first[0] if first and isinstance(first[0], (list, tuple)) else first)
        else:
            ids = list(output)
    else:
        raise TypeError(f"Unsupported TRT-LLM output type: {type(output)!r}")

    ids = [int(x) for x in ids]
    if len(ids) > input_len:
        ids = ids[input_len:]
    if eos_id is not None and eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    return ids


def generate_with_prompt_table(runner, input_ids, prompt_table, max_new_tokens, eos_id, pad_id, dtype):
    table = prompt_table.to(dtype).contiguous()
    ids = input_ids.to(torch.int32).contiguous()

    kwargs = {
        "max_new_tokens": max_new_tokens,
        "end_id": int(eos_id),
        "pad_id": int(pad_id),
    }

    attempts = [
        {
            "prompt_table": table.unsqueeze(0),
            "prompt_tasks": "0",
        },
        {
            "prompt_table": table.unsqueeze(0),
            "prompt_tasks": [0],
        },
        {
            "prompt_embedding_table": table.unsqueeze(0),
            "tasks": [0],
        },
    ]

    last_error = None
    for extra in attempts:
        try:
            return runner.generate([ids], **extra, **kwargs)
        except TypeError as exc:
            last_error = exc
    raise last_error


def normalize_amount(text: str):
    value = str(text or "").strip()
    value = re.sub(r"[^\d,.]", "", value)
    if not value:
        return ""

    if "," in value and "." in value:
        last_sep = max(value.rfind(","), value.rfind("."))
        int_part = re.sub(r"\D", "", value[:last_sep])
        frac_part = re.sub(r"\D", "", value[last_sep + 1 :])
        if len(frac_part) == 2:
            digits = int_part
        else:
            digits = int_part + frac_part
    elif "," in value or "." in value:
        sep = "," if "," in value else "."
        parts = value.split(sep)
        if len(parts) > 2 and len(parts[-1]) == 2:
            digits = "".join(re.sub(r"\D", "", part) for part in parts[:-1])
        elif len(parts) == 2 and len(parts[1]) == 2 and len(parts[0].replace(sep, "")) > 3:
            digits = re.sub(r"\D", "", parts[0])
        else:
            digits = re.sub(r"\D", "", value)
    else:
        digits = re.sub(r"\D", "", value)

    digits = digits.lstrip("0")
    return digits or ("0" if re.search(r"\d", str(text or "")) else "")


def extract_receipt_total(text: str):
    raw = str(text or "").strip()
    raw = raw.replace("```text", "").replace("```json", "").replace("```JSON", "").replace("```", "").strip()
    raw = re.sub(r"^(?:정답|답|결과|출력|총액|합계|결제\s*금액)\s*[:：]\s*", "", raw).strip()
    matches = AMOUNT_RE.findall(raw)
    if not matches:
        return {"total_price": "", "total_price_norm": ""}, False
    # The model is prompted to output only one value. If it still emits several
    # numbers, the final amount is usually the last currency-like number.
    value = matches[-1].strip()
    return {"total_price": value, "total_price_norm": normalize_amount(value)}, True


def judge_receipt_total(pred, gt, answer_key: str):
    gt_value = str(gt.get(answer_key, gt.get("total_price", "")) or "")
    pred_norm = normalize_amount(pred.get("total_price", ""))
    gt_norm = normalize_amount(gt_value)
    correct = int(bool(pred_norm) and pred_norm == gt_norm)
    return {
        "total_price_correct": correct,
        "field_score": float(correct),
        "pred_total_price_norm": pred_norm,
        "gt_total_price_norm": gt_norm,
    }


def extract_prediction_for_task(raw_output: str, task: str):
    if task == "receipt_total":
        return extract_receipt_total(raw_output)
    return base.extract_prediction(raw_output)


def judge_for_task(pred, gt, task: str, answer_key: str):
    if task == "receipt_total":
        return judge_receipt_total(pred, gt, answer_key)
    return base.judge_fields(pred, gt)


def numeric_values(rows, key: str):
    values = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, bool):
            values.append(float(value))
        elif isinstance(value, (int, float)):
            values.append(float(value))
    return values


def summarize_receipt_rows(rows):
    summary = {
        "model": MODEL_NAME,
        "num_images": len(rows),
        "json_parse_success_rate": mean(numeric_values(rows, "json_parse_success")) if rows else 0.0,
        "total_price_accuracy_mean": mean(numeric_values(rows, "total_price_correct")) if rows else 0.0,
        "field_score_mean": mean(numeric_values(rows, "field_score")) if rows else 0.0,
    }

    skip = {
        "json_parse_success",
        "total_price_correct",
        "field_score",
        "task",
        "model",
        "image",
        "raw_output",
        "pred_total_price",
        "gt_total_price",
        "pred_total_price_norm",
        "gt_total_price_norm",
    }
    for key in rows[0].keys() if rows else []:
        if key in skip:
            continue
        values = numeric_values(rows, key)
        if not values:
            continue
        summary[f"{key}_mean"] = mean(values)
        summary[f"{key}_max"] = max(values)
        summary[f"{key}_variance"] = pvariance(values) if len(values) > 1 else 0.0
    return summary


@torch.no_grad()
def build_static_ptuning_inputs(model, tokenizer, pixel_values, prompt, device):
    chat_inputs = base.build_static_chat_inputs(
        model,
        tokenizer,
        prompt,
        device,
        num_patches=1,
    )
    input_ids = chat_inputs["input_ids"][0]

    vit_embeds, timing = base.extract_visual_features_profile(model, pixel_values, device)
    prompt_table = vit_embeds.reshape(-1, vit_embeds.shape[-1])

    selected = input_ids == model.img_context_token_id
    if int(selected.sum().item()) != int(prompt_table.shape[0]):
        raise RuntimeError(
            f"IMG_CONTEXT count {int(selected.sum().item())} != visual embeds {prompt_table.shape[0]}"
        )

    vocab_size = get_llm_vocab_size(model)
    virtual_ids = torch.arange(
        vocab_size,
        vocab_size + prompt_table.shape[0],
        device=input_ids.device,
        dtype=input_ids.dtype,
    )
    trt_input_ids = input_ids.clone()
    trt_input_ids[selected] = virtual_ids

    timing["original_visual_tokens"] = int(prompt_table.shape[0])
    timing["kept_visual_tokens"] = int(prompt_table.shape[0])
    timing["kept_visual_tokens_mean"] = float(prompt_table.shape[0])
    timing["kept_visual_ratio"] = 1.0
    timing["llm_input_tokens"] = int(trt_input_ids.shape[0])

    return trt_input_ids, prompt_table, chat_inputs, timing


@torch.no_grad()
def build_static_ptuning_inputs_with_visual_trt(
    model,
    tokenizer,
    visual_engine,
    pixel_values,
    prompt,
    device,
):
    chat_inputs = base.build_static_chat_inputs(
        model,
        tokenizer,
        prompt,
        device,
        num_patches=1,
    )
    input_ids = chat_inputs["input_ids"][0]

    cuda_sync_if_needed(device)
    t0 = base.now()
    prompt_table = visual_engine(pixel_values)
    cuda_sync_if_needed(device)
    t1 = base.now()

    prompt_table = prompt_table.reshape(-1, prompt_table.shape[-1])
    selected = input_ids == model.img_context_token_id
    if int(selected.sum().item()) != int(prompt_table.shape[0]):
        raise RuntimeError(
            f"IMG_CONTEXT count {int(selected.sum().item())} != visual embeds {prompt_table.shape[0]}"
        )

    vocab_size = get_llm_vocab_size(model)
    virtual_ids = torch.arange(
        vocab_size,
        vocab_size + prompt_table.shape[0],
        device=input_ids.device,
        dtype=input_ids.dtype,
    )
    trt_input_ids = input_ids.clone()
    trt_input_ids[selected] = virtual_ids

    timing = {
        "visual_trt_ms": base.ms(t0, t1),
        "vit_ms": base.ms(t0, t1),
        "mlp_ms": 0.0,
        "original_visual_tokens": int(prompt_table.shape[0]),
        "kept_visual_tokens": int(prompt_table.shape[0]),
        "kept_visual_tokens_mean": float(prompt_table.shape[0]),
        "kept_visual_ratio": 1.0,
        "llm_input_tokens": int(trt_input_ids.shape[0]),
    }
    return trt_input_ids, prompt_table, chat_inputs, timing


def _ndarray_to_pixel_values(frame_bgr: "np.ndarray", input_size: int):
    """Convert a BGR numpy frame to the pixel_values tensor expected by InternVL."""
    import cv2 as _cv2
    from PIL import Image as _Image

    t0 = base.now()
    rgb = _cv2.cvtColor(frame_bgr, _cv2.COLOR_BGR2RGB)
    image = _Image.fromarray(rgb)
    t1 = base.now()

    t2 = base.now()
    transform = static_base.build_static_transform(input_size)
    pixel_values = transform(image).unsqueeze(0)
    t3 = base.now()

    timing = {
        "image_open_ms": base.ms(t0, t1),
        "image_transform_ms": base.ms(t2, t3),
        "image_width": image.width,
        "image_height": image.height,
        "input_size": input_size,
        "num_patches": 1,
        "tile_grid_cols": 1,
        "tile_grid_rows": 1,
    }
    return pixel_values, timing


def run_one_ndarray(
    model,
    tokenizer,
    runner,
    frame_bgr: "np.ndarray",
    device: str,
    dtype,
    max_new_tokens: int,
    input_size: int,
    output_mode: str,
    prompt: str,
    task: str,
    visual_engine=None,
):
    """Like run_one_image but accepts a BGR numpy array instead of a file path."""
    total_t0 = base.now()
    timing = {}

    pixel_values, image_timing = _ndarray_to_pixel_values(frame_bgr, input_size)
    timing.update(image_timing)

    t0 = base.now()
    pixel_values = pixel_values.to(
        device=base.get_model_device(model, device),
        dtype=dtype,
        non_blocking=True,
    )
    cuda_sync_if_needed(device)
    t1 = base.now()
    timing["tensor_to_gpu_ms"] = base.ms(t0, t1)

    t2 = base.now()
    if visual_engine is None:
        trt_input_ids, prompt_table, chat_inputs, prep_timing = build_static_ptuning_inputs(
            model, tokenizer, pixel_values, prompt, device,
        )
    else:
        trt_input_ids, prompt_table, chat_inputs, prep_timing = build_static_ptuning_inputs_with_visual_trt(
            model, tokenizer, visual_engine, pixel_values, prompt, device,
        )
    cuda_sync_if_needed(device)
    t3 = base.now()
    timing.update(prep_timing)
    timing["trt_input_build_ms"] = base.ms(t2, t3)

    eos_id = chat_inputs["eos_token_id"]
    pad_id = tokenizer.pad_token_id or eos_id

    t4 = base.now()
    output = generate_with_prompt_table(
        runner, trt_input_ids, prompt_table,
        max_new_tokens=max_new_tokens, eos_id=eos_id, pad_id=pad_id, dtype=dtype,
    )
    cuda_sync_if_needed(device)
    t5 = base.now()
    timing["trt_llm_ms"] = base.ms(t4, t5)

    gen_ids = output_to_token_list(output, input_len=int(trt_input_ids.shape[0]), eos_id=eos_id)
    timing["llm_generated_tokens"] = len(gen_ids)
    timing["llm_ms"] = timing["trt_llm_ms"]
    timing["llm_ms_per_token"] = timing["trt_llm_ms"] / max(1, len(gen_ids))
    timing["model_chat_ms"] = timing["trt_input_build_ms"] + timing["trt_llm_ms"]

    vocab_size = get_llm_vocab_size(model)
    raw_output = tokenizer.decode(
        [token_id for token_id in gen_ids if 0 <= token_id < vocab_size],
        skip_special_tokens=True,
    )
    if task == "receipt_total":
        raw_output = raw_output.strip()
    else:
        raw_output = base.trim_after_phone(raw_output)

    pred, parse_ok = extract_prediction_for_task(raw_output, task)

    if device.startswith("cuda"):
        timing["vram_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024 / 1024
        timing["vram_reserved_mb"] = torch.cuda.max_memory_reserved() / 1024 / 1024
    else:
        timing["vram_allocated_mb"] = 0.0
        timing["vram_reserved_mb"] = 0.0

    total_t1 = base.now()
    timing["total_wall_ms"] = base.ms(total_t0, total_t1)
    timing["latency_ms"] = timing["model_chat_ms"]
    timing["raw_output_len"] = len(raw_output)

    return pred, raw_output, parse_ok, timing


def run_one_image(
    model,
    tokenizer,
    runner,
    image_path: Path,
    device: str,
    dtype,
    max_new_tokens: int,
    input_size: int,
    output_mode: str,
    prompt: str,
    task: str,
    visual_engine=None,
):
    total_t0 = base.now()
    timing = {}

    pixel_values, image_timing = static_base.load_image_for_static_profile(
        image_path,
        input_size=input_size,
    )
    timing.update(image_timing)

    t0 = base.now()
    pixel_values = pixel_values.to(
        device=base.get_model_device(model, device),
        dtype=dtype,
        non_blocking=True,
    )
    cuda_sync_if_needed(device)
    t1 = base.now()
    timing["tensor_to_gpu_ms"] = base.ms(t0, t1)

    t2 = base.now()
    if visual_engine is None:
        trt_input_ids, prompt_table, chat_inputs, prep_timing = build_static_ptuning_inputs(
            model,
            tokenizer,
            pixel_values,
            prompt,
            device,
        )
    else:
        trt_input_ids, prompt_table, chat_inputs, prep_timing = build_static_ptuning_inputs_with_visual_trt(
            model,
            tokenizer,
            visual_engine,
            pixel_values,
            prompt,
            device,
        )
    cuda_sync_if_needed(device)
    t3 = base.now()
    timing.update(prep_timing)
    timing["trt_input_build_ms"] = base.ms(t2, t3)

    eos_id = chat_inputs["eos_token_id"]
    pad_id = tokenizer.pad_token_id or eos_id

    t4 = base.now()
    output = generate_with_prompt_table(
        runner,
        trt_input_ids,
        prompt_table,
        max_new_tokens=max_new_tokens,
        eos_id=eos_id,
        pad_id=pad_id,
        dtype=dtype,
    )
    cuda_sync_if_needed(device)
    t5 = base.now()
    timing["trt_llm_ms"] = base.ms(t4, t5)

    gen_ids = output_to_token_list(output, input_len=int(trt_input_ids.shape[0]), eos_id=eos_id)
    timing["llm_generated_tokens"] = len(gen_ids)
    timing["llm_ms"] = timing["trt_llm_ms"]
    timing["llm_ms_per_token"] = timing["trt_llm_ms"] / max(1, len(gen_ids))
    timing["model_chat_ms"] = timing["trt_input_build_ms"] + timing["trt_llm_ms"]

    vocab_size = get_llm_vocab_size(model)
    raw_output = tokenizer.decode(
        [token_id for token_id in gen_ids if 0 <= token_id < vocab_size],
        skip_special_tokens=True,
    )
    if task == "receipt_total":
        raw_output = raw_output.strip()
    else:
        raw_output = base.trim_after_phone(raw_output)

    t6 = base.now()
    pred, parse_ok = extract_prediction_for_task(raw_output, task)
    t7 = base.now()
    timing["json_parse_ms"] = base.ms(t6, t7)

    if device.startswith("cuda"):
        timing["vram_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024 / 1024
        timing["vram_reserved_mb"] = torch.cuda.max_memory_reserved() / 1024 / 1024
    else:
        timing["vram_allocated_mb"] = 0.0
        timing["vram_reserved_mb"] = 0.0

    total_t1 = base.now()
    timing["total_wall_ms"] = base.ms(total_t0, total_t1)
    timing["latency_ms"] = timing["model_chat_ms"]
    timing["raw_output_len"] = len(raw_output)

    return pred, raw_output, parse_ok, timing


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="/workspace/models/InternVL3-2B-Instruct")
    parser.add_argument("--engine_dir", default="/workspace/trtllm_out/internvl3_2b_llm_w8a8_sq/engine")
    parser.add_argument("--visual_engine", default=None)
    parser.add_argument("--image_dir", default="/workspace/dataset/real_case")
    parser.add_argument("--label_path", default="/workspace/dataset/real_case/labels.json")
    parser.add_argument("--out_dir", default="/workspace/results_profile_compare/original_static_trtllm_w8a8")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--input_size", type=int, default=448)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--output_mode", default="compact", choices=["compact", "json", "full"])
    parser.add_argument("--task", default="invoice_unit", choices=["invoice_unit", "receipt_total"])
    parser.add_argument("--answer_key", default="total_price")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--kv_cache_fraction", type=float, default=0.3)
    args = parser.parse_args()

    if args.device.startswith("cuda"):
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    prompt = RECEIPT_TOTAL_PROMPT if args.task == "receipt_total" else base.PROMPTS[args.output_mode]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading PyTorch InternVL vision/mlp: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True, use_fast=False)
    model = AutoModel.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        use_flash_attn=False,
    ).eval()
    base.configure_image_token_count(model, args.input_size)
    llm_vocab_size = get_llm_vocab_size(model)
    if hasattr(model, "language_model"):
        del model.language_model
        gc.collect()
    model = model.to(args.device)
    model.llm_vocab_size_for_trt = llm_vocab_size
    # Only vision_model + mlp1 stay in PyTorch VRAM. The decoder weights live in
    # the TensorRT-LLM engine.

    print(f"[INFO] Loading TensorRT-LLM engine: {args.engine_dir}")
    Runner = get_runner_class()
    try:
        runner = Runner.from_dir(
            engine_dir=args.engine_dir,
            rank=0,
            kv_cache_free_gpu_memory_fraction=args.kv_cache_fraction,
        )
    except TypeError:
        runner = Runner.from_dir(engine_dir=args.engine_dir, rank=0)

    visual_engine = None
    if args.visual_engine:
        print(f"[INFO] Loading TensorRT visual engine: {args.visual_engine}")
        visual_engine = VisualTRTEngine(args.visual_engine, device=args.device)

    labels = base.load_labels(Path(args.label_path))
    items = [(name, gt) for name, gt in labels.items() if (Path(args.image_dir) / name).exists()]
    if args.limit:
        items = items[: args.limit]

    if args.warmup and items:
        image_name, _ = items[0]
        print(f"[INFO] Warmup with {image_name} x {args.warmup}")
        for _ in range(args.warmup):
            _ = run_one_image(
                model,
                tokenizer,
                runner,
                Path(args.image_dir) / image_name,
                args.device,
                dtype,
                max_new_tokens=4,
                input_size=args.input_size,
                output_mode=args.output_mode,
                prompt=prompt,
                task=args.task,
                visual_engine=visual_engine,
            )

    rows = []
    predictions = []
    for image_name, gt in items:
        image_path = Path(args.image_dir) / image_name
        print(f"\n[INFO] Running {image_name}", flush=True)
        pred, raw_output, parse_ok, timing = run_one_image(
            model,
            tokenizer,
            runner,
            image_path,
            args.device,
            dtype,
            max_new_tokens=args.max_new_tokens,
            input_size=args.input_size,
            output_mode=args.output_mode,
            prompt=prompt,
            task=args.task,
            visual_engine=visual_engine,
        )
        judge_t0 = base.now()
        judged = judge_for_task(pred, gt, args.task, args.answer_key)
        judge_t1 = base.now()
        timing["judge_ms"] = base.ms(judge_t0, judge_t1)

        row = {
            "model": MODEL_NAME,
            "image": image_name,
            "task": args.task,
            "json_parse_success": int(parse_ok),
            **judged,
            **timing,
            "raw_output": raw_output.replace("\n", "\\n"),
        }
        if args.task == "receipt_total":
            row.update(
                {
                    "pred_total_price": pred.get("total_price", ""),
                    "gt_total_price": gt.get(args.answer_key, gt.get("total_price", "")),
                }
            )
        else:
            row.update(
                {
                    "pred_name": pred.get("name", ""),
                    "gt_name": gt.get("name", ""),
                    "pred_address": base.first_nonempty(pred.get("address"), pred.get("room_number")),
                    "gt_address": base.first_nonempty(gt.get("address"), gt.get("room_number")),
                    "pred_room_number": pred.get("room_number", ""),
                    "gt_room_number": base.first_nonempty(gt.get("room_number"), gt.get("address")),
                    "pred_phone": pred.get("phone", ""),
                    "gt_phone": gt.get("phone", ""),
                }
            )
        rows.append(row)
        predictions.append(
            {
                "model": MODEL_NAME,
                "image": image_name,
                "prediction": pred,
                "ground_truth": gt,
                "metrics": judged,
                "timing": timing,
                "raw_output": raw_output,
            }
        )
        print(f"[PRED] {pred}")
        print(f"[GT]   {gt}")
        print(
            "[TIMING] "
            f"total={timing['total_wall_ms']:.2f} ms | "
            f"vit={timing.get('vit_ms', 0.0):.2f} ms | "
            f"trt={timing['trt_llm_ms']:.2f} ms | "
            f"tokens={timing['llm_generated_tokens']} | "
            f"visual={timing['kept_visual_tokens']}/{timing['original_visual_tokens']}"
        )

    detail_csv = out_dir / f"{MODEL_NAME}_per_image_profile_2.csv"
    summary_csv = out_dir / f"{MODEL_NAME}_summary_profile_2.csv"
    pred_json = out_dir / f"{MODEL_NAME}_predictions_profile_2.json"

    write_csv(detail_csv, rows)
    if args.task == "receipt_total":
        summary = summarize_receipt_rows(rows)
    else:
        summary = base.summarize(rows)
    summary.update(
        {
            "model": MODEL_NAME,
            "dtype": str(dtype),
            "engine_dir": args.engine_dir,
            "visual_engine": args.visual_engine or "",
            "task": args.task,
            "answer_key": args.answer_key,
            "output_mode": args.output_mode,
            "input_size": args.input_size,
            "static_resize": 1,
            "image_tokens": 256,
            "max_new_tokens": args.max_new_tokens,
        }
    )
    write_csv(summary_csv, [summary])
    pred_json.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n==== SUMMARY ====")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\n[SAVED] {detail_csv}")
    print(f"[SAVED] {summary_csv}")
    print(f"[SAVED] {pred_json}")


if __name__ == "__main__":
    main()
