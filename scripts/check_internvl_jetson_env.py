#!/usr/bin/env python3
import importlib.util
import platform


def has_module(name):
    return importlib.util.find_spec(name) is not None


def main():
    print("python:", platform.python_version())
    for name in [
        "numpy",
        "PIL",
        "torch",
        "torchvision",
        "transformers",
        "accelerate",
        "tensorrt",
        "tensorrt_llm",
        "bitsandbytes",
        "flash_attn",
    ]:
        print(f"{name}: {has_module(name)}")

    if has_module("torch"):
        import torch

        print("torch version:", torch.__version__)
        print("torch cuda version:", torch.version.cuda)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("cuda device count:", torch.cuda.device_count())
            print("cuda device 0:", torch.cuda.get_device_name(0))

    if has_module("tensorrt"):
        import tensorrt

        print("tensorrt version:", tensorrt.__version__)


if __name__ == "__main__":
    main()
