import argparse
import csv
import importlib.util
import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, pvariance
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoTokenizer, AutoModel, StoppingCriteria, StoppingCriteriaList

try:
    from transformers import BitsAndBytesConfig
except ImportError:
    BitsAndBytesConfig = None


MODEL_ID = "/workspace/invoice_vlm/models/InternVL3-2B-Instruct"
MODEL_NAME = "internvl3_2b_instruct_fast_profile"


# PROMPTS = {
#     "compact": """운송장 이미지에서 받는 분의 주소의 호실 또는 동호수만 추출하세요. (출력 형식: *동 *호, 혹은 *호. example: 118동 ABC호, 1234호, 2011동 815호, G720호) 모르겠다면 아무것도 출력하지 마세요.
# 다른 말은 절대 추가하지 마세요""",
#     "json": """
# 택배 송장에서 받는 분의 1.이름, 2.주소 전체 말고. 주소에서 몇 호인지 (ex, 동대문구 왕산로 ****호 -> ****호) 3. 전화번호 추출해줘. 
# 다른 말은 절대 하지 마.

# 출력 형식:
# {
#   "name": "",
#   "room_number": "",
#   "phone": ""
# }

# """,
#     "full": "받는사람 이름,주소,전화번호만 한 줄로 출력: NAME:|ADDR:주소|PHONE:전화번호\n다른 말 금지.",
# }

PROMPTS = {
    "compact": """이 택배 송장에는 보내는 사람과 받는 사람(수취인) 정보가 모두 있습니 다. 보내는 사람·영업소·전화번호는 무시하고, 받는 사람 주소의 맨 끝에 있는 호수만 출력하세요. 호수는 '호'로 끝나는 숫자이며, 동 번호가 함께 있으면 '*동 *호'로 답하세요. 이 때, *는 각각 '동'과 '호'으로 끝나는 숫자입니다.""",
    "json": """
택배 송장에서 받는 분의 1.이름, 2.주소 전체 말고. 주소에서 몇 호인지 (ex, 동대문구 왕산로 ****호 -> ****호) 3. 전화번호 추출해줘. 
다른 말은 절대 하지 마.

출력 형식:
{
  "name": "",
  "room_number": "",
  "phone": ""
}

""",
    "full": "받는사람 이름,주소,전화번호만 한 줄로 출력: NAME:|ADDR:주소|PHONE:전화번호\n다른 말 금지.",
}

PHONE_VALUE_PATTERN = (
    r"\(?\s*(?:010|050[234578]|8210|82[-\s]?10)"
    r"[-\s.)]*(?:\d|\*){4}[-\s.]*(?:\d|\*){4}\)?"
)
PHONE_VALUE_RE = re.compile(PHONE_VALUE_PATTERN, flags=re.IGNORECASE)
PHONE_DONE_RE = re.compile(
    r"PHONE\s*:\s*" + PHONE_VALUE_PATTERN,
    flags=re.IGNORECASE,
)
ROOM_WITH_HO_RE = re.compile(
    r"(?:(?P<dong>[A-Za-z]?\d{1,4})\s*동\s*)?(?P<room>[A-Za-z]?\d{2,4})\s*호",
    flags=re.IGNORECASE,
)
BARE_ROOM_RE = re.compile(r"(?<!\d)([A-Za-z]?\d{2,4})(?!\d)", flags=re.IGNORECASE)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def now():
    return time.perf_counter()


def ms(t0, t1):
    return (t1 - t0) * 1000.0


def cuda_sync_if_needed(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


class StopAfterFieldsCriteria(StoppingCriteria):
    def __init__(self, tokenizer, output_mode: str, min_tokens: int = 6):
        self.tokenizer = tokenizer
        self.output_mode = output_mode
        self.min_tokens = min_tokens

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[-1] < self.min_tokens:
            return False

        for row in input_ids:
            text = self.tokenizer.decode(row[-96:], skip_special_tokens=True)
            if self.output_mode == "compact":
                lines = [clean_compact_line(line) for line in text.splitlines()]
                compact_lines = [line for line in lines if line.count("|") >= 2]
                if PHONE_DONE_RE.search(text):
                    continue
                if compact_lines and PHONE_VALUE_RE.search(compact_lines[-1].rsplit("|", 1)[-1]):
                    continue
                return False
            if self.output_mode == "json":
                if "}" in text:
                    continue
                return False
            if not PHONE_DONE_RE.search(text):
                return False
        return True


def trim_after_phone(text: str):
    m = PHONE_DONE_RE.search(text)
    if not m:
        return text.strip()
    return text[:m.end()].strip()


def resolve_dtype(dtype_name: str, device: str):
    if not device.startswith("cuda"):
        return torch.float32
    if dtype_name == "auto":
        if (
            torch.cuda.is_available()
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        ):
            return torch.bfloat16
        return torch.float16
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]


def get_cuda_device_index(device: str):
    if not device.startswith("cuda"):
        return None
    if ":" in device:
        return int(device.split(":", 1)[1])
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def get_model_device(model, fallback_device: str):
    try:
        return model.device
    except Exception:
        return torch.device(fallback_device)


def configure_cuda_runtime(device: str):
    if not device.startswith("cuda"):
        return
    cuda_idx = get_cuda_device_index(device)
    if cuda_idx is not None and torch.cuda.is_available():
        torch.cuda.set_device(cuda_idx)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def should_use_flash_attn(mode: str, device: str):
    if mode == "off" or not device.startswith("cuda"):
        return False
    if mode == "on":
        return True
    if importlib.util.find_spec("flash_attn") is None:
        return False
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(get_cuda_device_index(device))
        return major >= 8
    return True


def build_quantization_config(quantization: str, dtype, device: str):
    if quantization == "none":
        return {}
    if not device.startswith("cuda"):
        raise ValueError("bitsandbytes quantization needs a CUDA device.")
    if BitsAndBytesConfig is None:
        raise ImportError("transformers.BitsAndBytesConfig is unavailable; upgrade transformers or use --quantization none.")

    cuda_idx = get_cuda_device_index(device)
    kwargs = {"device_map": {"": cuda_idx}}
    if quantization == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        raise ValueError(f"Unsupported quantization: {quantization}")
    return kwargs


def configure_image_token_count(model, input_size: int):
    patch_size = int(getattr(model, "patch_size", model.config.vision_config.patch_size))
    downsample_ratio = float(getattr(model, "downsample_ratio", model.config.downsample_ratio))
    patch_grid = input_size // patch_size

    if input_size % patch_size != 0:
        raise ValueError(f"--input_size must be divisible by patch_size={patch_size}.")
    if int(patch_grid * downsample_ratio) != patch_grid * downsample_ratio:
        raise ValueError(
            f"--input_size makes an invalid downsampled grid: {patch_grid} * {downsample_ratio}."
        )

    model.num_image_token = int((patch_grid ** 2) * (downsample_ratio ** 2))
    return model.num_image_token


def apply_speed_preset(args):
    if args.speed_preset == "none":
        return

    presets = {
        "aggressive": {
            "input_size": 224,
            "max_new_tokens": 128,
            "min_new_tokens": 0,
            "llm_layers": 24,
        },
        "extreme": {
            "input_size": 224,
            "max_new_tokens": 24,
            "min_new_tokens": 0,
            "llm_layers": 8,
        },
    }
    for key, value in presets[args.speed_preset].items():
        setattr(args, key, value)


def maybe_prune_layers(model, llm_layers: int, vision_layers: int):
    if llm_layers > 0:
        layers = model.language_model.model.layers
        original = len(layers)
        if llm_layers >= original:
            print(f"[INFO] LLM pruning skipped: keep {llm_layers} >= original {original}")
        else:
            model.language_model.model.layers = nn.ModuleList(list(layers[:llm_layers]))
            model.language_model.config.num_hidden_layers = llm_layers
            model.config.llm_config.num_hidden_layers = llm_layers
            print(f"[INFO] Pruned LLM layers: {original} -> {llm_layers}")

    if vision_layers > 0:
        layers = model.vision_model.encoder.layers
        original = len(layers)
        if vision_layers >= original:
            print(f"[INFO] Vision pruning skipped: keep {vision_layers} >= original {original}")
        else:
            model.vision_model.encoder.layers = nn.ModuleList(list(layers[:vision_layers]))
            model.vision_model.config.num_hidden_layers = vision_layers
            model.config.vision_config.num_hidden_layers = vision_layers
            print(f"[INFO] Pruned vision layers: {original} -> {vision_layers}")


def build_static_chat_inputs(model, tokenizer, prompt: str, device: str, num_patches: int = 1):
    question = prompt if "<image>" in prompt else f"<image>\n{prompt}"
    template = model.conv_template.copy()
    template.system_message = model.system_message
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()

    img_context_token = "<IMG_CONTEXT>"
    image_tokens = "<img>" + img_context_token * model.num_image_token * num_patches + "</img>"
    query = query.replace("<image>", image_tokens, 1)

    model.img_context_token_id = tokenizer.convert_tokens_to_ids(img_context_token)
    model_inputs = tokenizer(query, return_tensors="pt")
    target_device = get_model_device(model, device)
    return {
        "input_ids": model_inputs["input_ids"].to(target_device),
        "attention_mask": model_inputs["attention_mask"].to(target_device),
        "sep": template.sep.strip(),
        "eos_token_id": tokenizer.convert_tokens_to_ids(template.sep.strip()),
    }


def fast_generate_chat(model, tokenizer, pixel_values, chat_inputs, generation_config):
    generation_config = dict(generation_config)
    generation_config["eos_token_id"] = chat_inputs["eos_token_id"]
    generation_output = model.generate(
        pixel_values=pixel_values,
        input_ids=chat_inputs["input_ids"],
        attention_mask=chat_inputs["attention_mask"],
        **generation_config,
    )
    response = tokenizer.batch_decode(generation_output, skip_special_tokens=True)[0]
    return response.split(chat_inputs["sep"])[0].strip()


def model_supports_visual_pruning(model):
    return (
        hasattr(model, "patch_classifier")
        and hasattr(model, "_keep_mask")
        and hasattr(model, "_rewrite_visual_context")
    )


def extract_visual_features_profile(model, pixel_values, device: str):
    timing = {}

    cuda_sync_if_needed(device)
    t0 = now()
    if model.select_layer == -1:
        vit_embeds = model.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state
    else:
        vit_embeds = model.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states[model.select_layer]
    cuda_sync_if_needed(device)
    t1 = now()
    timing["vit_ms"] = ms(t0, t1)

    cuda_sync_if_needed(device)
    t2 = now()
    vit_embeds = vit_embeds[:, 1:, :]
    h = w = int(vit_embeds.shape[1] ** 0.5)
    vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
    vit_embeds = model.pixel_shuffle(vit_embeds, scale_factor=model.downsample_ratio)
    vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
    vit_embeds = model.mlp1(vit_embeds)
    cuda_sync_if_needed(device)
    t3 = now()
    timing["mlp_ms"] = ms(t2, t3)

    return vit_embeds, timing


def extract_pruned_visual_features_profile(model, pixel_values, device: str):
    vit_embeds, timing = extract_visual_features_profile(model, pixel_values, device)

    cuda_sync_if_needed(device)
    t0 = now()
    scores = model.patch_classifier(pixel_values.to(model.patch_classifier.conv.weight.dtype))
    cuda_sync_if_needed(device)
    t1 = now()
    timing["patch_classifier_ms"] = ms(t0, t1)

    cuda_sync_if_needed(device)
    t2 = now()
    if not getattr(model, "pruning_enabled", True):
        keep = torch.ones(scores.shape, dtype=torch.bool, device=scores.device)
    else:
        keep = model._keep_mask(scores)
    features = [embed[row_keep] for embed, row_keep in zip(vit_embeds, keep)]
    cuda_sync_if_needed(device)
    t3 = now()
    timing["prune_mask_ms"] = ms(t2, t3)

    kept = [int(row_keep.sum().item()) for row_keep in keep]
    original_tokens = int(len(kept) * model.num_image_token)
    kept_tokens = int(sum(kept))
    timing["original_visual_tokens"] = original_tokens
    timing["kept_visual_tokens"] = kept_tokens
    timing["kept_visual_tokens_mean"] = kept_tokens / max(1, len(kept))
    timing["kept_visual_ratio"] = kept_tokens / max(1, original_tokens)
    model.last_pruning_stats = {
        "num_images": len(kept),
        "original_tokens_per_image": int(model.num_image_token),
        "kept_tokens_per_image": kept,
        "kept_tokens": kept_tokens,
        "original_tokens": original_tokens,
    }
    return features, timing


def fast_generate_chat_profile(model, tokenizer, pixel_values, chat_inputs, generation_config, device: str):
    generation_config = dict(generation_config)
    generation_config["eos_token_id"] = chat_inputs["eos_token_id"]

    input_ids = chat_inputs["input_ids"]
    attention_mask = chat_inputs["attention_mask"]

    if model_supports_visual_pruning(model):
        visual_features, timing = extract_pruned_visual_features_profile(model, pixel_values, device)

        cuda_sync_if_needed(device)
        t0 = now()
        input_embeds = model.language_model.get_input_embeddings()(input_ids)
        input_ids, input_embeds, attention_mask, _ = model._rewrite_visual_context(
            input_ids=input_ids,
            input_embeds=input_embeds,
            attention_mask=attention_mask,
            labels=None,
            visual_features=visual_features,
        )
        cuda_sync_if_needed(device)
        t1 = now()
        timing["embed_inject_ms"] = ms(t0, t1)
    else:
        vit_embeds, timing = extract_visual_features_profile(model, pixel_values, device)

        cuda_sync_if_needed(device)
        t0 = now()
        input_embeds = model.language_model.get_input_embeddings()(input_ids)
        batch_size, seq_len, hidden_size = input_embeds.shape
        input_embeds = input_embeds.reshape(batch_size * seq_len, hidden_size)

        flat_input_ids = input_ids.reshape(batch_size * seq_len)
        selected = flat_input_ids == model.img_context_token_id
        input_embeds[selected] = vit_embeds.reshape(-1, hidden_size).to(input_embeds.device)
        input_embeds = input_embeds.reshape(batch_size, seq_len, hidden_size)
        cuda_sync_if_needed(device)
        t1 = now()
        timing["embed_inject_ms"] = ms(t0, t1)

        original_visual_tokens = int(pixel_values.shape[0] * model.num_image_token)
        timing["original_visual_tokens"] = original_visual_tokens
        timing["kept_visual_tokens"] = original_visual_tokens
        timing["kept_visual_tokens_mean"] = float(model.num_image_token)
        timing["kept_visual_ratio"] = 1.0

    timing["llm_input_tokens"] = int(input_embeds.shape[1])

    cuda_sync_if_needed(device)
    t2 = now()
    generation_output = model.language_model.generate(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        use_cache=True,
        **generation_config,
    )
    cuda_sync_if_needed(device)
    t3 = now()
    timing["llm_ms"] = ms(t2, t3)
    timing["llm_generated_tokens"] = int(generation_output.shape[-1])
    timing["llm_ms_per_token"] = timing["llm_ms"] / max(1, timing["llm_generated_tokens"])

    response = tokenizer.batch_decode(generation_output, skip_special_tokens=True)[0]
    return response.split(chat_inputs["sep"])[0].strip(), timing


def clean_compact_line(line: str):
    line = line.strip()
    line = re.sub(r"^(?:형식|출력|답|정답|결과)\s*[:：]\s*", "", line).strip()
    return line


def first_nonempty(*values):
    for value in values:
        if value is None:
            continue
        value = str(value).strip()
        if value:
            return value
    return ""


def format_room_match(match):
    dong = (match.group("dong") or "").strip()
    room = (match.group("room") or "").strip()
    if not room:
        return ""
    if dong:
        return f"{dong}동 {room}호"
    return f"{room}호"


def extract_room_like_address(text: str):
    raw = clean_compact_line(text).strip()
    raw = raw.replace("```text", "").replace("```json", "").replace("```JSON", "").replace("```", "").strip()
    if not raw or PHONE_VALUE_RE.fullmatch(raw):
        return ""

    explicit = [format_room_match(match) for match in ROOM_WITH_HO_RE.finditer(raw)]
    explicit = [value for value in explicit if value]
    if explicit:
        return explicit[0]

    line = re.sub(r"\s+", " ", raw).strip(" .,;:|/()[]{}")
    if not line or "-" in line:
        return ""
    if len(line) > 32:
        return ""

    lowered = line.lower()
    lowered = re.sub(r"\b(?:room|room_number|addr|address|호수)\b\s*[:：]?", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip(" .,;:|/()[]{}")
    candidates = BARE_ROOM_RE.findall(lowered)
    if not candidates:
        return ""
    return f"{candidates[-1]}호"


def load_labels(label_path: Path):
    with open(label_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    return {item["image"]: item["answer"] for item in labels}

def extract_prediction(text: str):
    """
    지원 출력 형식:
    1) NAME:이름|ADDR:주소|PHONE:전화번호
    2) NAME: 이름 | ADDR: 주소 | PHONE: 전화번호
    3) NAME: 이름
       ADDR: 주소
       PHONE: 전화번호
    4) 이름|동호수|전화번호
    5) JSON fallback
    """
    raw = text.strip()
    raw = raw.replace("```text", "").replace("```json", "").replace("```JSON", "").replace("```", "").strip()

    # 1) pipe 형식
    one = raw.replace("\n", " ").strip()
    m = re.search(
        r"NAME\s*:\s*(?P<name>.*?)\s*\|\s*ADDR\s*:\s*(?P<address>.*?)\s*\|\s*PHONE\s*:\s*(?P<phone>.*)$",
        one,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return {
            "name": m.group("name").strip(),
            "address": m.group("address").strip(),
            "phone": m.group("phone").strip(),
        }, True

    # 2) 줄바꿈 형식: NAME: ... ADDR: ... PHONE: ...
    m = re.search(
        r"NAME\s*:\s*(?P<name>.*?)\s*ADDR\s*:\s*(?P<address>.*?)\s*PHONE\s*:\s*(?P<phone>.*)$",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return {
            "name": m.group("name").strip().rstrip("|"),
            "address": m.group("address").strip().rstrip("|"),
            "phone": m.group("phone").strip().rstrip("|"),
        }, True

    # 3) compact key 형식: NAME:이름|ROOM:호수|PHONE:전화번호
    m = re.search(
        r"NAME\s*:\s*(?P<name>.*?)\s*\|\s*ROOM\s*:\s*(?P<room>.*?)\s*\|\s*PHONE\s*:\s*(?P<phone>.*)$",
        one,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return {
            "name": m.group("name").strip(),
            "room_number": m.group("room").strip(),
            "phone": m.group("phone").strip(),
        }, True

    # 4) compact label-less 형식: 이름|동호수|전화번호
    compact_lines = [
        clean_compact_line(line)
        for line in raw.splitlines()
        if "|" in line and not re.search(r"\b(NAME|ADDR|PHONE)\s*:", line, flags=re.IGNORECASE)
    ]
    if compact_lines:
        line = compact_lines[-1]
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            return {
                "name": parts[0],
                "address": parts[1],
                "room_number": parts[1],
                "phone": parts[2],
            }, True

    # 5) compact address-only 형식: 852호, 852, 313동 703호 등
    compact_address = extract_room_like_address(raw)
    if compact_address:
        return {
            "name": "",
            "address": compact_address,
            "room_number": compact_address,
            "phone": "",
        }, True

    # 6) 느슨한 라벨 fallback: 받는사람명/호수/전화번호
    name_m = re.search(r"(?:받는\s*사람\s*명|받는\s*사람|이름|명)\s*[:：]\s*(?P<name>[^\n|,]+)", raw)
    room_m = re.search(r"(?:동\s*호수|호수|ROOM|room_number)\s*[:：]\s*(?P<room>[^\n|,]+)", raw, flags=re.IGNORECASE)
    phone_m = re.search(PHONE_VALUE_PATTERN, raw, flags=re.IGNORECASE)
    if name_m or room_m or phone_m:
        room = room_m.group("room").strip(" -*") if room_m else ""
        return {
            "name": name_m.group("name").strip(" -*") if name_m else "",
            "address": room,
            "room_number": room,
            "phone": phone_m.group(0).strip() if phone_m else "",
        }, bool(name_m or room_m or phone_m)

    # 7) JSON fallback
    jm = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if jm:
        try:
            obj = json.loads(jm.group(0))
            room_number = str(obj.get("room_number", obj.get("unit", "")) or "")
            return {
                "name": str(obj.get("name", obj.get("recipient_name", "")) or ""),
                "address": str(obj.get("address", obj.get("recipient_address", room_number)) or ""),
                "room_number": room_number,
                "phone": str(obj.get("phone", obj.get("recipient_phone", "")) or ""),
            }, True
        except Exception:
            pass

    return {"name": "", "address": "", "room_number": "", "phone": ""}, False

def extract_json_object(text: str):
    raw = text.strip()  

    raw = raw.replace("```json", "```").replace("```JSON", "```")
    if "```" in raw:
        parts = raw.split("```")
        candidates = [p.strip() for p in parts if "{" in p and "}" in p]
    else:
        candidates = [raw]

    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        candidates.insert(0, m.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            room_number = str(obj.get("room_number", obj.get("unit", "")) or "")
            return {
                "name": str(obj.get("name", obj.get("recipient_name", "")) or ""),
                "address": str(obj.get("address", obj.get("recipient_address", room_number)) or ""),
                "room_number": room_number,
                "phone": str(obj.get("phone", obj.get("recipient_phone", "")) or ""),
            }, True
        except Exception:
            continue

    return {"name": "", "address": "", "room_number": "", "phone": ""}, False


def normalize_basic(s: str):
    if s is None:
        return ""
    return str(s).strip()


def normalize_name(s: str):
    s = normalize_basic(s)
    return re.sub(r"\s+", "", s)


def normalize_address(s: str):
    s = normalize_basic(s)
    s = s.lower()
    s = re.sub(r"[\s,.\-_/()\[\]{}]", "", s)
    s = s.replace("서울특별시", "서울").replace("경기도", "경기")
    return s


def normalize_phone(s: str):
    if not s:
        return ""

    s = str(s).strip().replace(" ", "")
    s = s.replace(".", "-").replace("(", "").replace(")", "")

    m = re.search(r"(010)-?(\d{4})-?(\*{4})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

    m = re.search(r"(050[234578])-?(\d{4})-?(\*{4})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

    digits = re.sub(r"\D", "", s)

    if digits.startswith("8210") and len(digits) == 12:
        digits = "0" + digits[2:]

    if digits.startswith("010") and len(digits) == 11:
        return f"{digits[:3]}-{digits[3:7]}-{digits[7:]}"

    if len(digits) == 12 and digits[:4] in ["0502", "0503", "0504", "0505", "0507", "0508"]:
        return f"{digits[:4]}-{digits[4:8]}-{digits[8:]}"

    return ""


def room_number_candidates(s: str):
    raw = normalize_basic(s)
    candidates = set()
    for match in ROOM_WITH_HO_RE.finditer(raw):
        room = (match.group("room") or "").strip().lower()
        if room:
            candidates.add(room)
    if not candidates:
        compact = re.sub(r"\s+", " ", raw).strip()
        if len(compact) <= 16 and "-" not in compact:
            for room in BARE_ROOM_RE.findall(compact):
                candidates.add(room.lower())
    return candidates


def address_similarity(pred: str, gt: str):
    pred_rooms = room_number_candidates(pred)
    gt_rooms = room_number_candidates(gt)
    if pred_rooms and gt_rooms and pred_rooms & gt_rooms:
        return 1.0

    p = normalize_address(pred)
    g = normalize_address(gt)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    return SequenceMatcher(None, p, g).ratio()


def judge_fields(pred, gt, address_threshold=0.88):
    pred_name = normalize_name(pred.get("name", ""))
    gt_name = normalize_name(gt.get("name", ""))

    pred_phone = normalize_phone(pred.get("phone", ""))
    gt_phone = normalize_phone(gt.get("phone", ""))

    pred_room_or_address = first_nonempty(pred.get("room_number"), pred.get("address"))
    gt_room_or_address = first_nonempty(gt.get("room_number"), gt.get("address"))
    addr_sim = address_similarity(pred_room_or_address, gt_room_or_address)

    name_correct = int(pred_name == gt_name)
    phone_correct = int(pred_phone == gt_phone)
    address_correct = int(addr_sim >= address_threshold)

    field_score = (name_correct + address_correct + phone_correct) / 3.0

    return {
        "name_correct": name_correct,
        "address_correct": address_correct,
        "phone_correct": phone_correct,
        "field_score": field_score,
        "address_similarity": addr_sim,
        "pred_name_norm": pred_name,
        "gt_name_norm": gt_name,
        "pred_phone_norm": pred_phone,
        "gt_phone_norm": gt_phone,
    }


def build_transform(input_size):
    return transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    cols, rows = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * cols
    target_height = image_size * rows
    resized_img = image.resize((target_width, target_height))
    blocks = cols * rows

    processed_images = []
    for index in range(blocks):
        box = (
            (index % cols) * image_size,
            (index // cols) * image_size,
            ((index % cols) + 1) * image_size,
            ((index // cols) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and blocks != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images, (cols, rows)


def load_image_for_internvl_profile(image_path: Path, input_size=448, max_num=6, use_thumbnail=True):
    timing = {}

    t0 = now()
    image = Image.open(image_path).convert("RGB")
    t1 = now()
    timing["image_open_ms"] = ms(t0, t1)

    t2 = now()
    transform = build_transform(input_size)
    tiles, tile_grid = dynamic_preprocess(
        image,
        image_size=input_size,
        max_num=max_num,
        use_thumbnail=use_thumbnail,
    )
    pixel_values = torch.stack([transform(tile) for tile in tiles])
    t3 = now()
    timing["image_transform_ms"] = ms(t2, t3)

    timing["image_width"] = image.width
    timing["image_height"] = image.height
    timing["input_size"] = input_size
    timing["num_patches"] = int(pixel_values.shape[0])
    timing["tile_grid_cols"] = int(tile_grid[0])
    timing["tile_grid_rows"] = int(tile_grid[1])

    return pixel_values, timing


def run_one_image_profile(
    model,
    tokenizer,
    image_path: Path,
    device: str,
    inference_dtype,
    max_new_tokens: int,
    min_new_tokens: int,
    input_size: int,
    max_num: int,
    use_thumbnail: bool,
    chat_backend: str,
    early_stop: bool,
    output_mode: str,
    prompt: str,
):
    total_t0 = now()
    timing = {}

    pixel_values, image_timing = load_image_for_internvl_profile(
        image_path,
        input_size=input_size,
        max_num=max_num,
        use_thumbnail=use_thumbnail,
    )
    timing.update(image_timing)
    num_patches = int(pixel_values.shape[0])

    chat_t0 = now()
    chat_inputs = build_static_chat_inputs(
        model,
        tokenizer,
        prompt,
        device,
        num_patches=num_patches,
    )
    chat_t1 = now()
    timing["chat_input_build_ms"] = ms(chat_t0, chat_t1)

    t0 = now()
    if device.startswith("cuda"):
        pixel_values = pixel_values.to(
            device=get_model_device(model, device),
            dtype=inference_dtype,
            non_blocking=True,
        )
        cuda_sync_if_needed(device)
    else:
        pixel_values = pixel_values.to(torch.float32)
    t1 = now()
    timing["tensor_to_gpu_ms"] = ms(t0, t1)

    t2 = now()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        cuda_sync_if_needed(device)
    t3 = now()
    timing["cuda_reset_sync_ms"] = ms(t2, t3)

    generation_config = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": False,
        "num_beams": 1,
    }
    if early_stop:
        generation_config["stopping_criteria"] = StoppingCriteriaList([
            StopAfterFieldsCriteria(tokenizer, output_mode=output_mode),
        ])

    t4 = now()
    with torch.inference_mode():
        if chat_backend == "generate":
            raw_output, generation_timing = fast_generate_chat_profile(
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
                num_patches_list=[num_patches],
            )
    cuda_sync_if_needed(device)
    t5 = now()
    timing["model_chat_ms"] = ms(t4, t5)
    timing.setdefault("vit_ms", 0.0)
    timing.setdefault("mlp_ms", 0.0)
    timing.setdefault("embed_inject_ms", 0.0)
    timing.setdefault("llm_ms", 0.0)
    timing.setdefault("llm_generated_tokens", 0)
    timing.setdefault("llm_ms_per_token", 0.0)
    raw_output = trim_after_phone(raw_output)

    t6 = now()
    pred, json_parse_success = extract_prediction(raw_output)
    t7 = now()
    timing["json_parse_ms"] = ms(t6, t7)

    if device.startswith("cuda"):
        peak_allocated_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        peak_reserved_mb = torch.cuda.max_memory_reserved() / 1024 / 1024
    else:
        peak_allocated_mb = 0.0
        peak_reserved_mb = 0.0

    total_t1 = now()
    timing["total_wall_ms"] = ms(total_t0, total_t1)
    timing["raw_output_len"] = len(raw_output)
    timing["vram_allocated_mb"] = peak_allocated_mb
    timing["vram_reserved_mb"] = peak_reserved_mb

    return pred, raw_output, json_parse_success, timing


def summarize(rows):
    def vals(key):
        return [float(r[key]) for r in rows if key in r and r[key] != ""]

    latency_keys = [
        "image_open_ms",
        "image_transform_ms",
        "chat_input_build_ms",
        "num_patches",
        "tensor_to_gpu_ms",
        "cuda_reset_sync_ms",
        "model_chat_ms",
        "vit_ms",
        "mlp_ms",
        "patch_classifier_ms",
        "prune_mask_ms",
        "embed_inject_ms",
        "llm_ms",
        "llm_input_tokens",
        "llm_generated_tokens",
        "llm_ms_per_token",
        "original_visual_tokens",
        "kept_visual_tokens",
        "kept_visual_tokens_mean",
        "kept_visual_ratio",
        "json_parse_ms",
        "judge_ms",
        "total_wall_ms",
        "latency_ms",
        "vram_allocated_mb",
        "vram_reserved_mb",
        "raw_output_len",
    ]

    summary = {
        "model": MODEL_NAME,
        "num_images": len(rows),
        "json_parse_success_rate": mean(vals("json_parse_success")) if rows else 0.0,

        "field_score_mean": mean(vals("field_score")) if rows else 0.0,
        "field_score_variance": pvariance(vals("field_score")) if len(rows) > 1 else 0.0,

        "name_accuracy_mean": mean(vals("name_correct")) if rows else 0.0,
        "address_accuracy_mean": mean(vals("address_correct")) if rows else 0.0,
        "phone_accuracy_mean": mean(vals("phone_correct")) if rows else 0.0,
        "address_similarity_mean": mean(vals("address_similarity")) if rows else 0.0,
    }

    for k in latency_keys:
        v = vals(k)
        if v:
            summary[f"{k}_mean"] = mean(v)
            summary[f"{k}_max"] = max(v)
            summary[f"{k}_variance"] = pvariance(v) if len(v) > 1 else 0.0

    return summary


def write_csv(path: Path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)

    # 모든 row의 key union을 fieldnames로 사용
    fieldnames = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_timing_breakdown(image_name, timing):
    total = timing.get("total_wall_ms", 0.0)
    model_chat = timing.get("model_chat_ms", 0.0)
    transform = timing.get("image_transform_ms", 0.0)
    to_gpu = timing.get("tensor_to_gpu_ms", 0.0)

    def pct(x):
        return 0.0 if total <= 0 else 100.0 * x / total

    print("\n[TIMING]", image_name)
    print(f"  total_wall_ms      : {total:.2f} ms")
    print(f"  image_open_ms      : {timing.get('image_open_ms', 0.0):.2f} ms")
    print(f"  image_transform_ms : {transform:.2f} ms ({pct(transform):.1f}%)")
    print(f"  num_patches        : {timing.get('num_patches', 0)}")
    print(f"  chat_input_build_ms: {timing.get('chat_input_build_ms', 0.0):.2f} ms")
    print(f"  tensor_to_gpu_ms   : {to_gpu:.2f} ms ({pct(to_gpu):.1f}%)")
    print(f"  cuda_reset_sync_ms : {timing.get('cuda_reset_sync_ms', 0.0):.2f} ms")
    print(f"  model_chat_ms      : {model_chat:.2f} ms ({pct(model_chat):.1f}%)")
    print(f"    vit_ms           : {timing.get('vit_ms', 0.0):.2f} ms")
    print(f"    mlp_ms           : {timing.get('mlp_ms', 0.0):.2f} ms")
    if "patch_classifier_ms" in timing:
        print(f"    patch_cls_ms     : {timing.get('patch_classifier_ms', 0.0):.2f} ms")
        print(f"    prune_mask_ms    : {timing.get('prune_mask_ms', 0.0):.2f} ms")
    print(f"    embed_inject_ms  : {timing.get('embed_inject_ms', 0.0):.2f} ms")
    print(f"    llm_ms           : {timing.get('llm_ms', 0.0):.2f} ms")
    print(f"    llm_input_tokens : {timing.get('llm_input_tokens', 0)}")
    print(f"    llm_tokens       : {timing.get('llm_generated_tokens', 0)}")
    print(f"    llm_ms_per_token : {timing.get('llm_ms_per_token', 0.0):.2f} ms")
    if "kept_visual_ratio" in timing:
        print(f"    visual_tokens    : {timing.get('kept_visual_tokens', 0)} / {timing.get('original_visual_tokens', 0)} ({100.0 * timing.get('kept_visual_ratio', 0.0):.1f}%)")
    print(f"  json_parse_ms      : {timing.get('json_parse_ms', 0.0):.2f} ms")
    print(f"  judge_ms           : {timing.get('judge_ms', 0.0):.2f} ms")
    print(f"  raw_output_len     : {timing.get('raw_output_len', 0)}")
    print(f"  vram_allocated_mb  : {timing.get('vram_allocated_mb', 0.0):.1f} MB")
    print(f"  vram_reserved_mb   : {timing.get('vram_reserved_mb', 0.0):.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, default="dataset/real_case/")
    parser.add_argument("--label_path", type=str, default="dataset/real_case/labels.json")
    parser.add_argument("--out_dir", type=str, default="results_profile")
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
    parser.add_argument("--max_num", type=int, default=6, help="Max InternVL dynamic tiles per image.")
    parser.add_argument("--no_thumbnail", action="store_true", help="Disable InternVL thumbnail tile.")
    parser.add_argument("--disable_early_stop", action="store_true")
    parser.add_argument("--llm_layers", type=int, default=0, help="Keep only the first N LLM layers; 0 keeps all.")
    parser.add_argument("--vision_layers", type=int, default=0, help="Keep only the first N vision layers; 0 keeps all.")
    parser.add_argument("--address_threshold", type=float, default=0.88)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--sleep_sec", type=float, default=0.0)
    args = parser.parse_args()
    apply_speed_preset(args)
    configure_cuda_runtime(args.device)
    inference_dtype = resolve_dtype(args.dtype, args.device)
    prompt = PROMPTS[args.output_mode]
    use_thumbnail = not args.no_thumbnail

    image_dir = Path(args.image_dir)
    label_path = Path(args.label_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(label_path)

    print(f"[INFO] Loading tokenizer/model: {args.model_id}")
    load_t0 = now()

    tokenizer_t0 = now()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        use_fast=False,
    )
    tokenizer_t1 = now()

    model_t0 = now()
    quant_kwargs = build_quantization_config(args.quantization, inference_dtype, args.device)
    use_flash_attn = should_use_flash_attn(args.flash_attn, args.device)
    model_kwargs = {
        "torch_dtype": inference_dtype,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "use_flash_attn": use_flash_attn,
        **quant_kwargs,
    }
    model = AutoModel.from_pretrained(args.model_id, **model_kwargs).eval()
    maybe_prune_layers(model, args.llm_layers, args.vision_layers)
    num_image_token = configure_image_token_count(model, args.input_size)
    model_t1 = now()

    to_device_t0 = now()
    if args.device.startswith("cuda") and args.quantization == "none":
        model = model.cuda()
        cuda_sync_if_needed(args.device)
    elif args.quantization == "none":
        model = model.to(args.device)
    to_device_t1 = now()

    load_t1 = now()

    print("[LOAD TIMING]")
    print(f"  tokenizer_load_ms : {ms(tokenizer_t0, tokenizer_t1):.2f}")
    print(f"  model_load_cpu_ms : {ms(model_t0, model_t1):.2f}")
    print(f"  model_to_device_ms: {ms(to_device_t0, to_device_t1):.2f}")
    print(f"  total_load_ms     : {ms(load_t0, load_t1):.2f}")
    print("[FAST CONFIG]")
    print(f"  dtype             : {inference_dtype}")
    print(f"  quantization      : {args.quantization}")
    print(f"  flash_attn        : {use_flash_attn}")
    print(f"  chat_backend      : {args.chat_backend}")
    print(f"  speed_preset      : {args.speed_preset}")
    print(f"  output_mode       : {args.output_mode}")
    print(f"  input_size        : {args.input_size}")
    print(f"  max_num           : {args.max_num}")
    print(f"  use_thumbnail     : {use_thumbnail}")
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
            _ = run_one_image_profile(
                model=model,
                tokenizer=tokenizer,
                image_path=image_dir / warmup_name,
                device=args.device,
                inference_dtype=inference_dtype,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                input_size=args.input_size,
                max_num=args.max_num,
                use_thumbnail=use_thumbnail,
                chat_backend=args.chat_backend,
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

        pred, raw_output, json_ok, timing = run_one_image_profile(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            device=args.device,
            inference_dtype=inference_dtype,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            input_size=args.input_size,
            max_num=args.max_num,
            use_thumbnail=use_thumbnail,
            chat_backend=args.chat_backend,
            early_stop=not args.disable_early_stop,
            output_mode=args.output_mode,
            prompt=prompt,
        )

        judge_t0 = now()
        judged = judge_fields(pred, gt, address_threshold=args.address_threshold)
        judge_t1 = now()
        timing["judge_ms"] = ms(judge_t0, judge_t1)

        # 기존 코드 compatibility용
        timing["latency_ms"] = timing["model_chat_ms"]

        row = {
            "model": MODEL_NAME,
            "image": image_name,
            "json_parse_success": int(json_ok),

            "pred_name": pred.get("name", ""),
            "gt_name": gt.get("name", ""),
            "pred_address": first_nonempty(pred.get("address"), pred.get("room_number")),
            "gt_address": first_nonempty(gt.get("address"), gt.get("room_number")),
            "pred_room_number": pred.get("room_number", ""),
            "gt_room_number": first_nonempty(gt.get("room_number"), gt.get("address")),
            "pred_phone": pred.get("phone", ""),
            "gt_phone": gt.get("phone", ""),

            **judged,
            **timing,

            "raw_output": raw_output.replace("\n", "\\n"),
        }

        rows.append(row)

        predictions.append({
            "model": MODEL_NAME,
            "image": image_name,
            "prediction": pred,
            "ground_truth": gt,
            "metrics": judged,
            "timing": timing,
            "raw_output": raw_output,
        })

        print(f"[PRED] {pred}")
        print(f"[GT]   {gt}")
        print_timing_breakdown(image_name, timing)

        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)


    detail_csv = out_dir / f"{MODEL_NAME}_per_image_profile_2.csv"
    summary_csv = out_dir / f"{MODEL_NAME}_summary_profile_2.csv"
    pred_json = out_dir / f"{MODEL_NAME}_predictions_profile_2.json"

    write_csv(detail_csv, rows)

    summary = summarize(rows)
    summary.update({
        "tokenizer_load_ms": ms(tokenizer_t0, tokenizer_t1),
        "model_load_cpu_ms": ms(model_t0, model_t1),
        "model_to_device_ms": ms(to_device_t0, to_device_t1),
        "total_load_ms": ms(load_t0, load_t1),
        "dtype": str(inference_dtype),
        "quantization": args.quantization,
        "flash_attn": int(use_flash_attn),
        "chat_backend": args.chat_backend,
        "speed_preset": args.speed_preset,
        "output_mode": args.output_mode,
        "input_size": args.input_size,
        "max_num": args.max_num,
        "use_thumbnail": int(use_thumbnail),
        "image_tokens": num_image_token,
        "max_new_tokens": args.max_new_tokens,
        "min_new_tokens": args.min_new_tokens,
        "early_stop": int(not args.disable_early_stop),
        "llm_layers": args.llm_layers,
        "vision_layers": args.vision_layers,
    })

    write_csv(summary_csv, [summary])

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
