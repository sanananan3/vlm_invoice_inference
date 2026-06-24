import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

import intern_profile as base


MODEL_ID = base.MODEL_ID
MODEL_NAME = base.MODEL_NAME


def build_static_transform(input_size):
    return transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=base.IMAGENET_MEAN, std=base.IMAGENET_STD),
        ]
    )


def load_image_for_static_profile(image_path: Path, input_size=448):
    timing = {}

    t0 = base.now()
    image = Image.open(image_path).convert("RGB")
    t1 = base.now()
    timing["image_open_ms"] = base.ms(t0, t1)

    t2 = base.now()
    transform = build_static_transform(input_size)
    pixel_values = transform(image).unsqueeze(0)
    t3 = base.now()
    timing["image_transform_ms"] = base.ms(t2, t3)

    timing["image_width"] = image.width
    timing["image_height"] = image.height
    timing["input_size"] = input_size
    timing["num_patches"] = 1
    timing["tile_grid_cols"] = 1
    timing["tile_grid_rows"] = 1
    return pixel_values, timing


def run_one_image_static_profile(
    model,
    tokenizer,
    image_path: Path,
    device: str,
    inference_dtype,
    max_new_tokens: int,
    min_new_tokens: int,
    input_size: int,
    chat_backend: str,
    chat_inputs,
    early_stop: bool,
    output_mode: str,
    prompt: str,
):
    total_t0 = base.now()
    timing = {}

    pixel_values, image_timing = load_image_for_static_profile(
        image_path,
        input_size=input_size,
    )
    timing.update(image_timing)

    t0 = base.now()
    if device.startswith("cuda"):
        pixel_values = pixel_values.to(
            device=base.get_model_device(model, device),
            dtype=inference_dtype,
            non_blocking=True,
        )
        base.cuda_sync_if_needed(device)
    else:
        pixel_values = pixel_values.to(torch.float32)
    t1 = base.now()
    timing["tensor_to_gpu_ms"] = base.ms(t0, t1)

    t2 = base.now()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        base.cuda_sync_if_needed(device)
    t3 = base.now()
    timing["cuda_reset_sync_ms"] = base.ms(t2, t3)

    generation_config = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": False,
        "num_beams": 1,
    }
    if early_stop:
        generation_config["stopping_criteria"] = base.StoppingCriteriaList(
            [base.StopAfterFieldsCriteria(tokenizer, output_mode=output_mode)]
        )

    t4 = base.now()
    with torch.inference_mode():
        if chat_backend == "generate":
            raw_output, generation_timing = base.fast_generate_chat_profile(
                model,
                tokenizer,
                pixel_values,
                chat_inputs,
                generation_config,
                device,
            )
            timing.update(generation_timing)
        else:
            raw_output = model.chat(
                tokenizer,
                pixel_values,
                prompt,
                generation_config,
            )
    base.cuda_sync_if_needed(device)
    t5 = base.now()
    timing["model_chat_ms"] = base.ms(t4, t5)
    timing.setdefault("vit_ms", 0.0)
    timing.setdefault("mlp_ms", 0.0)
    timing.setdefault("embed_inject_ms", 0.0)
    timing.setdefault("llm_ms", 0.0)
    timing.setdefault("llm_input_tokens", 0)
    timing.setdefault("llm_generated_tokens", 0)
    timing.setdefault("llm_ms_per_token", 0.0)
    raw_output = base.trim_after_phone(raw_output)

    t6 = base.now()
    pred, json_parse_success = base.extract_prediction(raw_output)
    t7 = base.now()
    timing["json_parse_ms"] = base.ms(t6, t7)

    if device.startswith("cuda"):
        peak_allocated_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        peak_reserved_mb = torch.cuda.max_memory_reserved() / 1024 / 1024
    else:
        peak_allocated_mb = 0.0
        peak_reserved_mb = 0.0

    total_t1 = base.now()
    timing["total_wall_ms"] = base.ms(total_t0, total_t1)
    timing["raw_output_len"] = len(raw_output)
    timing["vram_allocated_mb"] = peak_allocated_mb
    timing["vram_reserved_mb"] = peak_reserved_mb

    return pred, raw_output, json_parse_success, timing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, default="dataset/real_case/")
    parser.add_argument("--label_path", type=str, default="dataset/real_case/labels.json")
    parser.add_argument("--out_dir", type=str, default="results_profile_static")
    parser.add_argument("--model_id", type=str, default=MODEL_ID)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--quantization", type=str, default="none", choices=["none", "8bit", "4bit"])
    parser.add_argument("--flash_attn", type=str, default="auto", choices=["auto", "on", "off"])
    parser.add_argument("--chat_backend", type=str, default="generate", choices=["generate", "chat"])
    parser.add_argument("--speed_preset", type=str, default="none", choices=["none", "aggressive", "extreme"])
    parser.add_argument("--output_mode", type=str, default="compact", choices=["compact", "json", "full"])
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--min_new_tokens", type=int, default=4)
    parser.add_argument("--input_size", type=int, default=448)
    parser.add_argument("--disable_early_stop", action="store_true")
    parser.add_argument("--llm_layers", type=int, default=0, help="Keep only the first N LLM layers; 0 keeps all.")
    parser.add_argument("--vision_layers", type=int, default=0, help="Keep only the first N vision layers; 0 keeps all.")
    parser.add_argument("--address_threshold", type=float, default=0.88)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--sleep_sec", type=float, default=0.0)
    args = parser.parse_args()

    base.apply_speed_preset(args)
    base.configure_cuda_runtime(args.device)
    inference_dtype = base.resolve_dtype(args.dtype, args.device)
    prompt = base.PROMPTS[args.output_mode]

    image_dir = Path(args.image_dir)
    label_path = Path(args.label_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = base.load_labels(label_path)

    print(f"[INFO] Loading tokenizer/model: {args.model_id}")
    load_t0 = base.now()

    tokenizer_t0 = base.now()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        use_fast=False,
    )
    tokenizer_t1 = base.now()

    model_t0 = base.now()
    quant_kwargs = base.build_quantization_config(args.quantization, inference_dtype, args.device)
    use_flash_attn = base.should_use_flash_attn(args.flash_attn, args.device)
    model_kwargs = {
        "torch_dtype": inference_dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "use_flash_attn": use_flash_attn,
        **quant_kwargs,
    }
    model = AutoModel.from_pretrained(args.model_id, **model_kwargs).eval()
    base.maybe_prune_layers(model, args.llm_layers, args.vision_layers)
    num_image_token = base.configure_image_token_count(model, args.input_size)
    model_t1 = base.now()

    to_device_t0 = base.now()
    if args.device.startswith("cuda") and args.quantization == "none":
        model = model.cuda()
        base.cuda_sync_if_needed(args.device)
    elif args.quantization == "none":
        model = model.to(args.device)
    to_device_t1 = base.now()

    load_t1 = base.now()
    chat_inputs = base.build_static_chat_inputs(
        model,
        tokenizer,
        prompt,
        args.device,
        num_patches=1,
    )

    print("[LOAD TIMING]")
    print(f"  tokenizer_load_ms : {base.ms(tokenizer_t0, tokenizer_t1):.2f}")
    print(f"  model_load_cpu_ms : {base.ms(model_t0, model_t1):.2f}")
    print(f"  model_to_device_ms: {base.ms(to_device_t0, to_device_t1):.2f}")
    print(f"  total_load_ms     : {base.ms(load_t0, load_t1):.2f}")
    print("[FAST CONFIG]")
    print(f"  dtype             : {inference_dtype}")
    print(f"  quantization      : {args.quantization}")
    print(f"  flash_attn        : {use_flash_attn}")
    print(f"  chat_backend      : {args.chat_backend}")
    print(f"  speed_preset      : {args.speed_preset}")
    print(f"  output_mode       : {args.output_mode}")
    print(f"  input_size        : {args.input_size}")
    print("  static_resize     : True")
    print(f"  image_tokens      : {num_image_token}")
    print(f"  max_new_tokens    : {args.max_new_tokens}")
    print(f"  min_new_tokens    : {args.min_new_tokens}")
    print(f"  early_stop        : {not args.disable_early_stop}")

    rows = []
    predictions = []

    valid_images = [(name, gt) for name, gt in labels.items() if (image_dir / name).exists()]
    if args.warmup > 0 and valid_images:
        warmup_name, _ = valid_images[0]
        print(f"[INFO] Warmup with {warmup_name} x {args.warmup}")
        for _ in range(args.warmup):
            _ = run_one_image_static_profile(
                model=model,
                tokenizer=tokenizer,
                image_path=image_dir / warmup_name,
                device=args.device,
                inference_dtype=inference_dtype,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                input_size=args.input_size,
                chat_backend=args.chat_backend,
                chat_inputs=chat_inputs,
                early_stop=not args.disable_early_stop,
                output_mode=args.output_mode,
                prompt=prompt,
            )

    for image_name, gt in labels.items():
        image_path = image_dir / image_name
        if not image_path.exists():
            print(f"[WARN] Missing image: {image_path}")
            continue

        print(f"\n[INFO] Running {image_name}")

        pred, raw_output, json_ok, timing = run_one_image_static_profile(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            device=args.device,
            inference_dtype=inference_dtype,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            input_size=args.input_size,
            chat_backend=args.chat_backend,
            chat_inputs=chat_inputs,
            early_stop=not args.disable_early_stop,
            output_mode=args.output_mode,
            prompt=prompt,
        )

        judge_t0 = base.now()
        judged = base.judge_fields(pred, gt, address_threshold=args.address_threshold)
        judge_t1 = base.now()
        timing["judge_ms"] = base.ms(judge_t0, judge_t1)
        timing["latency_ms"] = timing["model_chat_ms"]

        row = {
            "model": MODEL_NAME,
            "image": image_name,
            "json_parse_success": int(json_ok),
            "pred_name": pred.get("name", ""),
            "gt_name": gt.get("name", ""),
            "pred_address": base.first_nonempty(pred.get("address"), pred.get("room_number")),
            "gt_address": base.first_nonempty(gt.get("address"), gt.get("room_number")),
            "pred_room_number": pred.get("room_number", ""),
            "gt_room_number": base.first_nonempty(gt.get("room_number"), gt.get("address")),
            "pred_phone": pred.get("phone", ""),
            "gt_phone": gt.get("phone", ""),
            **judged,
            **timing,
            "raw_output": raw_output.replace("\n", "\\n"),
        }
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
        base.print_timing_breakdown(image_name, timing)

        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    detail_csv = out_dir / f"{MODEL_NAME}_per_image_profile_2.csv"
    summary_csv = out_dir / f"{MODEL_NAME}_summary_profile_2.csv"
    pred_json = out_dir / f"{MODEL_NAME}_predictions_profile_2.json"

    base.write_csv(detail_csv, rows)

    summary = base.summarize(rows)
    summary.update(
        {
            "tokenizer_load_ms": base.ms(tokenizer_t0, tokenizer_t1),
            "model_load_cpu_ms": base.ms(model_t0, model_t1),
            "model_to_device_ms": base.ms(to_device_t0, to_device_t1),
            "total_load_ms": base.ms(load_t0, load_t1),
            "dtype": str(inference_dtype),
            "quantization": args.quantization,
            "flash_attn": int(use_flash_attn),
            "chat_backend": args.chat_backend,
            "speed_preset": args.speed_preset,
            "output_mode": args.output_mode,
            "input_size": args.input_size,
            "static_resize": 1,
            "image_tokens": num_image_token,
            "max_new_tokens": args.max_new_tokens,
            "min_new_tokens": args.min_new_tokens,
            "early_stop": int(not args.disable_early_stop),
            "llm_layers": args.llm_layers,
            "vision_layers": args.vision_layers,
        }
    )

    base.write_csv(summary_csv, [summary])

    with open(pred_json, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print("\n==== SUMMARY ====")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print(f"\n[SAVED] {detail_csv}")
    print(f"[SAVED] {summary_csv}")
    print(f"[SAVED] {pred_json}")


if __name__ == "__main__":
    main()
