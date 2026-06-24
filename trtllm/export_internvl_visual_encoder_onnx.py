#!/usr/bin/env python3
"""Export InternVL visual encoder to ONNX.

The exported module includes:
  vision_model -> CLS removal -> pixel_shuffle -> mlp1

So the TensorRT engine returns the exact visual embeddings consumed by the
Qwen2 decoder: [batch, 256, 1536] for static 448x448 inputs.
"""

import argparse
import gc
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel


class InternVLVisualEncoder(nn.Module):
    def __init__(self, internvl_model):
        super().__init__()
        self.vision_model = internvl_model.vision_model
        self.mlp1 = internvl_model.mlp1
        self.select_layer = internvl_model.select_layer
        self.downsample_ratio = internvl_model.downsample_ratio
        self.ps_version = internvl_model.ps_version

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(
            n,
            int(h * scale_factor),
            int(w * scale_factor),
            int(c / (scale_factor * scale_factor)),
        )
        if self.ps_version != "v1":
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True,
            ).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            ).hidden_states[self.select_layer]

        vit_embeds = vit_embeds[:, 1:, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        return self.mlp1(vit_embeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="/workspace/models/InternVL3-2B-Instruct")
    parser.add_argument("--out", default="/workspace/trtllm_out/internvl3_2b_visual/visual_encoder.onnx")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic_batch", action="store_true")
    args = parser.parse_args()

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    model = AutoModel.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        use_flash_attn=False,
    ).eval()

    if hasattr(model, "language_model"):
        del model.language_model
        gc.collect()

    visual_encoder = InternVLVisualEncoder(model).eval().to(args.device)
    dummy = torch.randn(1, 3, 448, 448, device=args.device, dtype=dtype)

    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {
            "pixel_values": {0: "batch"},
            "visual_embeds": {0: "batch"},
        }

    with torch.inference_mode():
        output = visual_encoder(dummy)
        print(f"[export] output shape: {tuple(output.shape)} dtype={output.dtype}")
        torch.onnx.export(
            visual_encoder,
            dummy,
            str(out),
            input_names=["pixel_values"],
            output_names=["visual_embeds"],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
        )

    print(f"[export] saved ONNX: {out}")


if __name__ == "__main__":
    main()
