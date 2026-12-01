# DINOv1 TensorRT export for AnyLoc

This exporter targets the DINOv1 configuration supplied for this project:

- model: `dino_vits8`
- patch size / stride: 8 / 4 (overlapping patches)
- descriptor: block 9, key projection
- fixed image tensor: `[1, 3, 224, 298]`
- output: `[1, 4015, 384]` raw key descriptors (no L2 normalization)

The Python implementation is in [`export_dinov1_key.py`](./export_dinov1_key.py).
It takes the pretrained model from the same DINOv1 Torch Hub entry point as
[`dino_extractor.py`](../../dino_extractor.py), retains blocks 0 through 8 and
only block 9's norm and key-projection weights, then checks the result against
the original AnyLoc-style attention hook and ONNX's reference evaluator.
The key channels are flattened in the same head/dimension order as
`ViTExtractor.extract_descriptors`; they are not simply the fused QKV key slice.

The model expects input pixels already converted to the tensor values used by
the caller. Preprocessing is deliberately not baked into ONNX. Pass a
preprocessed float32 `.npy` tensor as the reference if you want TensorRT's build
check to use a real input; otherwise a deterministic random tensor is used.

```bash
python deployment/dinov1_tensorrt/export_dinov1_key.py \
    --output anyloc_dinov1_vits8_l9_key_224x298.onnx \
    --reference-input /path/to/already_preprocessed_input.npy \
    --save-reference-input reference_input.npy \
    --reference-output reference_output.npy
```

Omit `--reference-input` and `--save-reference-input` to use and save a
deterministic random input instead. The saved input and output arrays are
exactly what the TensorRT builder's reference check consumes.

## Test the ONNX export

Run the test from the AnyLoc repository root, using the Python environment that
has PyTorch, ONNX, and NumPy installed:

```bash
python deployment/dinov1_tensorrt/test_export_dinov1.py -v
```

By default it reads the ONNX model and `.npy` references in this folder. Pass
`--onnx`, `--reference-input`, or `--reference-output` to use files elsewhere.
It checks the reference arrays, validates the ONNX graph and fixed input/output
shapes, compares ONNX inference with the saved PyTorch output, and checks the
reduced PyTorch model against the original DINOv1 hook. It uses ONNX Runtime
when installed; otherwise it runs ONNX's reference evaluator.

## Build and validate a TensorRT engine

The Python builder needs CUDA-enabled PyTorch and the TensorRT Python bindings
for the TensorRT version installed with the NVIDIA software stack on the
machine. Install TensorRT using the method supported for that machine (on
Jetson, normally through JetPack), not by installing an arbitrary TensorRT
wheel that may not match the system libraries.

Build and validate an FP16 engine on the currently selected GPU:

```bash
python deployment/dinov1_tensorrt/build_engine.py \
    --onnx deployment/dinov1_tensorrt/anyloc_dinov1_vits8_l9_key_224x298.onnx \
    --engine deployment/dinov1_tensorrt/anyloc_dinov1_vits8_l9_key_224x298_fp16.engine \
    --reference-input deployment/dinov1_tensorrt/reference_input.npy \
    --reference-output deployment/dinov1_tensorrt/reference_output.npy \
    --precision fp16
```

The builder checks that CUDA is available, builds for the selected GPU, runs
the engine on the saved input, and compares every patch with the saved PyTorch
reference. It only writes the engine after the comparison passes (mean cosine
similarity at least 0.999 and worst-patch cosine at least 0.99 by default).
For a strict FP32 baseline, use `--precision fp32`. To assert which GPU
architecture is selected, add `--expect-sm 75` for a GTX 1650 or
`--expect-sm 87` for an Orin GPU. `--gpu-index` selects among multiple
installed GPUs.

An engine is specific to the GPU architecture and TensorRT version used to
build it. Export ONNX once, then build a separate engine on each target—for
example, one on the GTX 1650 laptop and another on the Jetson. The Jetson engine
must be built on the Jetson (or a compatible target environment), not copied
from the laptop. The TensorRT engine produces patch descriptors only; the
cuVSLAM V2 runtime still needs adapting to consume these DINOv1 descriptors.

## Alternative: cuVSLAM's C++ engine builder

The ONNX graph uses input name `image` and output name `patch_descriptors`,
which the generic cuVSLAM engine builder also accepts. If you already built
cuVSLAM with TensorRT enabled, you can use its C++ builder instead of the
Python builder above:

```bash
anyloc_engine_builder \
    --onnx=anyloc_dinov1_vits8_l9_key_224x298.onnx \
    --engine=anyloc_dinov1_vits8_l9_key_224x298_fp16.engine \
    --reference_input=reference_input.npy \
    --reference_output=reference_output.npy
```

The existing cuVSLAM runtime is wired for the DINOv2 engine/backend contract;
this ONNX and engine are not a drop-in replacement there. Its image dimensions,
descriptor dimension, patch layout, and descriptor aggregation must also be
updated to consume `[1, 4015, 384]` DINOv1 keys. The C++ engine builder itself
does not need model-specific changes.

For compatibility with AnyLoc's current `ViTExtractor`, the exporter preserves
its positional-interpolation convention for non-square inputs. Although that
helper names its arguments `w, h`, DINOv1 calls it with image height first and
width second; the exporter follows that call order so a 224x298 image gets a
55x73 positional grid rather than a transposed 73x55 grid.
