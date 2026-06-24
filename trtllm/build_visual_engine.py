#!/usr/bin/env python3
"""Build the exported InternVL visual ONNX as a TensorRT engine."""

import argparse
from pathlib import Path

import tensorrt as trt


def parse_shape(value: str):
    try:
        shape = tuple(int(part) for part in value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid shape: {value}") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError(f"Invalid shape: {value}")
    return shape


def set_workspace(config, workspace_mb: int):
    workspace_bytes = int(workspace_mb) * 1024 * 1024
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    else:
        config.max_workspace_size = workspace_bytes


def build_engine(args):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    onnx_path = Path(args.onnx)
    with onnx_path.open("rb") as file:
        parsed = parser.parse(file.read())
    if not parsed:
        for idx in range(parser.num_errors):
            print(parser.get_error(idx))
        raise RuntimeError(f"Failed to parse ONNX: {onnx_path}")

    config = builder.create_builder_config()
    set_workspace(config, args.workspace_mb)

    if args.fp16:
        if not builder.platform_has_fast_fp16:
            print("[WARN] Platform does not report fast FP16 support; enabling FP16 anyway.")
        config.set_flag(trt.BuilderFlag.FP16)

    input_tensor = network.get_input(0)
    print(f"[build] input: {input_tensor.name} shape={tuple(input_tensor.shape)} dtype={input_tensor.dtype}")
    for idx in range(network.num_outputs):
        output_tensor = network.get_output(idx)
        print(f"[build] output: {output_tensor.name} shape={tuple(output_tensor.shape)} dtype={output_tensor.dtype}")

    has_dynamic_dim = any(dim < 0 for dim in tuple(input_tensor.shape))
    if has_dynamic_dim or args.force_profile:
        profile = builder.create_optimization_profile()
        profile.set_shape(input_tensor.name, args.min_shape, args.opt_shape, args.max_shape)
        config.add_optimization_profile(profile)
        print(
            "[build] profile:"
            f" min={args.min_shape} opt={args.opt_shape} max={args.max_shape}"
        )

    print("[build] building serialized TensorRT engine...")
    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
    else:
        engine = builder.build_engine(network, config)
        serialized = None if engine is None else engine.serialize()

    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")

    engine_path = Path(args.engine)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    print(f"[build] saved engine: {engine_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--workspace_mb", type=int, default=4096)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--force_profile", action="store_true")
    parser.add_argument("--min_shape", type=parse_shape, default=parse_shape("1x3x448x448"))
    parser.add_argument("--opt_shape", type=parse_shape, default=parse_shape("1x3x448x448"))
    parser.add_argument("--max_shape", type=parse_shape, default=parse_shape("1x3x448x448"))
    args = parser.parse_args()
    build_engine(args)


if __name__ == "__main__":
    main()
