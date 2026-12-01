"""Build and validate a TensorRT engine for the exported AnyLoc DINOv1 ONNX model."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np


def _read_reference(path: Path, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.load(path)
    if array.dtype != np.float32 or array.shape != expected_shape:
        raise ValueError(f"{name} must be float32 {expected_shape}, got {array.dtype} {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return np.ascontiguousarray(array)


def _network_io(engine, trt):
    if hasattr(engine, "num_io_tensors"):
        values = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            mode = engine.get_tensor_mode(name)
            values[name] = (
                tuple(engine.get_tensor_shape(name)),
                engine.get_tensor_dtype(name),
                "input" if mode == trt.TensorIOMode.INPUT else "output",
            )
        return values

    values = {}
    for index in range(engine.num_bindings):
        name = engine.get_binding_name(index)
        values[name] = (
            tuple(engine.get_binding_shape(index)),
            engine.get_binding_dtype(index),
            "input" if engine.binding_is_input(index) else "output",
        )
    return values


def _build_plan(onnx_path: Path, precision: str, workspace_mb: int, trt):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if builder is None:
        raise RuntimeError("TensorRT could not create a builder")

    flags = 0
    if int(trt.__version__.split(".", 1)[0]) < 10:
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with onnx_path.open("rb") as model_file:
        if not parser.parse(model_file.read()):
            messages = [
                parser.get_error(index).desc()
                for index in range(parser.num_errors)
            ]
            raise RuntimeError("TensorRT could not parse ONNX:\n" + "\n".join(messages))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print("warning: this GPU does not report fast FP16 support", file=sys.stderr)
        config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        pinned = _keep_final_descriptor_ops_fp32(network, trt)
        print(f"constrained {pinned} final descriptor layers to FP32 where possible")

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build the engine")
    return bytes(plan)


def _keep_final_descriptor_ops_fp32(network, trt) -> int:
    """Keep float-valued layers after the final matrix multiply in FP32, when supported."""
    matrix_multiply = getattr(trt.LayerType, "MATRIX_MULTIPLY", None)
    if matrix_multiply is None:
        return 0
    last_matmul = max(
        (index for index in range(network.num_layers) if network.get_layer(index).type == matrix_multiply),
        default=-1,
    )
    pinned = 0
    for index in range(last_matmul + 1, network.num_layers):
        layer = network.get_layer(index)
        if layer.type == trt.LayerType.CONSTANT:
            continue
        outputs = [layer.get_output(output) for output in range(layer.num_outputs)]
        if outputs and all(output.dtype == trt.float32 for output in outputs):
            layer.precision = trt.float32
            for output_index in range(layer.num_outputs):
                layer.set_output_type(output_index, trt.float32)
            pinned += 1
    return pinned


def _run_engine(engine, context, image: np.ndarray, trt, torch):
    io = _network_io(engine, trt)
    if set(io) != {"image", "patch_descriptors"}:
        raise ValueError(f"unexpected engine I/O tensors: {sorted(io)}")
    image_shape, input_dtype, input_mode = io["image"]
    output_shape, output_dtype, output_mode = io["patch_descriptors"]
    if input_mode != "input" or output_mode != "output":
        raise ValueError("engine I/O tensor directions do not match expected names")
    if image_shape != tuple(image.shape):
        raise ValueError(f"engine input shape {image_shape} != reference input {image.shape}")

    input_np_dtype = np.dtype(trt.nptype(input_dtype))
    output_np_dtype = np.dtype(trt.nptype(output_dtype))
    device = torch.device("cuda", torch.cuda.current_device())
    input_tensor = torch.from_numpy(image.astype(input_np_dtype, copy=False)).to(device)
    output_tensor = torch.empty(output_shape, dtype=torch.from_numpy(np.empty((), dtype=output_np_dtype)).dtype,
                                device=device)
    stream = torch.cuda.Stream(device=device)

    if hasattr(context, "set_tensor_address") and hasattr(context, "execute_async_v3"):
        if not context.set_tensor_address("image", input_tensor.data_ptr()):
            raise RuntimeError("could not bind TensorRT input tensor")
        if not context.set_tensor_address("patch_descriptors", output_tensor.data_ptr()):
            raise RuntimeError("could not bind TensorRT output tensor")
        execute = lambda: context.execute_async_v3(stream.cuda_stream)
    else:
        bindings = [0] * engine.num_bindings
        bindings[engine.get_binding_index("image")] = input_tensor.data_ptr()
        bindings[engine.get_binding_index("patch_descriptors")] = output_tensor.data_ptr()
        execute = lambda: context.execute_async_v2(bindings, stream.cuda_stream)

    with torch.cuda.device(device), torch.cuda.stream(stream):
        stream.synchronize()
        if not execute():
            raise RuntimeError("TensorRT inference failed on warm-up run")
        stream.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            if not execute():
                raise RuntimeError("TensorRT inference failed")
        stream.synchronize()
        milliseconds = (time.perf_counter() - start) * 100

    return output_tensor.float().cpu().numpy(), milliseconds, output_shape


def _compare(actual: np.ndarray, expected: np.ndarray, minimum_mean: float, minimum_patch: float):
    if actual.shape != expected.shape:
        raise ValueError(f"engine output shape {actual.shape} != reference {expected.shape}")
    if not np.isfinite(actual).all():
        raise ValueError("TensorRT output contains NaN or infinite values")
    actual64 = actual.astype(np.float64, copy=False)
    expected64 = expected.astype(np.float64, copy=False)
    dots = np.sum(actual64 * expected64, axis=-1)
    norms = np.linalg.norm(actual64, axis=-1) * np.linalg.norm(expected64, axis=-1)
    cosine = dots / np.maximum(norms, 1e-12)
    mean_cosine = float(cosine.mean())
    worst_cosine = float(cosine.min())
    max_abs_diff = float(np.abs(actual64 - expected64).max())
    print(
        f"TensorRT vs PyTorch over {actual.shape[1]} patches: "
        f"mean cosine {mean_cosine:.6f}, worst {worst_cosine:.6f}, "
        f"max abs diff {max_abs_diff:.3e}"
    )
    if mean_cosine < minimum_mean or worst_cosine < minimum_patch:
        raise RuntimeError(
            f"engine validation failed: require mean cosine >= {minimum_mean:.3f} "
            f"and worst-patch cosine >= {minimum_patch:.3f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--reference-input", type=Path, required=True)
    parser.add_argument("--reference-output", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--workspace-mb", type=int, default=1024)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--expect-sm", type=int, default=0,
                        help="optional expected compute capability, e.g. 75 (GTX 1650) or 87 (Orin)")
    parser.add_argument("--min-mean-cosine", type=float, default=0.999)
    parser.add_argument("--min-patch-cosine", type=float, default=0.99)
    args = parser.parse_args(argv)

    for path in (args.onnx, args.reference_input, args.reference_output):
        if not path.is_file():
            raise FileNotFoundError(f"required file not found: {path}")
    if args.workspace_mb <= 0:
        parser.error("--workspace-mb must be positive")

    try:
        import tensorrt as trt
        import torch
    except ImportError as error:
        raise RuntimeError(
            "The active Python environment needs NVIDIA TensorRT Python bindings and CUDA-enabled PyTorch"
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to PyTorch; run this on the GPU that should build the engine")
    if not 0 <= args.gpu_index < torch.cuda.device_count():
        raise ValueError(f"GPU index {args.gpu_index} is not available")
    torch.cuda.set_device(args.gpu_index)
    properties = torch.cuda.get_device_properties(args.gpu_index)
    sm = properties.major * 10 + properties.minor
    print(f"building for {properties.name}, sm_{sm}, TensorRT {trt.__version__}")
    if args.expect_sm and sm != args.expect_sm:
        raise RuntimeError(f"requested sm_{args.expect_sm}, but selected GPU is sm_{sm}")

    image = _read_reference(args.reference_input, (1, 3, 224, 298), "reference input")
    expected = _read_reference(args.reference_output, (1, 4015, 384), "reference output")
    if args.precision == "fp16":
        print("FP16 enabled; final descriptor operations are constrained to FP32 where possible")

    plan = _build_plan(args.onnx, args.precision, args.workspace_mb, trt)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("TensorRT could not deserialize the newly built engine")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("TensorRT could not create an execution context")
    actual, latency_ms, output_shape = _run_engine(engine, context, image, trt, torch)
    _compare(actual, expected, args.min_mean_cosine, args.min_patch_cosine)
    print(f"output shape {output_shape}; average inference {latency_ms:.2f} ms")

    output = args.engine
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        temporary.write_bytes(plan)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
