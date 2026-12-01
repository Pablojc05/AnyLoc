"""Export AnyLoc's DINOv1 ViT-S/8 layer-9 key descriptors to a fixed-shape ONNX model."""

import argparse
import copy
import inspect
import math
import types
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MODEL_TYPE = "dino_vits8"
STRIDE = 4
LAYER = 9
HEIGHT = 224
WIDTH = 298
OPSET = 17
TOLERANCE = 1e-4


def _legacy_interpolate_pos_encoding(patch_size: int, stride_hw: tuple[int, int]):
    """Match ViTExtractor; its DINOv1 caller supplies image height before width."""

    def interpolate(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        num_patches = x.shape[1] - 1
        base_patches = self.pos_embed.shape[1] - 1
        if num_patches == base_patches and height == width:
            return self.pos_embed

        class_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        grid_h = 1 + (height - patch_size) // stride_hw[0]
        grid_w = 1 + (width - patch_size) // stride_hw[1]
        if grid_h * grid_w != num_patches:
            raise ValueError(
                f"input {height}x{width} produces {num_patches} patches, "
                f"expected {grid_h}x{grid_w}"
            )

        base_size = math.sqrt(base_patches)
        grid_h_scale = grid_h + 0.1
        grid_w_scale = grid_w + 0.1
        patch_pos = F.interpolate(
            patch_pos.reshape(1, int(base_size), int(base_size), dim).permute(0, 3, 1, 2),
            scale_factor=(grid_h_scale / base_size, grid_w_scale / base_size),
            mode="bicubic",
            align_corners=False,
            recompute_scale_factor=False,
        )
        if int(grid_h_scale) != patch_pos.shape[-2] or int(grid_w_scale) != patch_pos.shape[-1]:
            raise ValueError("DINOv1 positional interpolation returned an unexpected grid")
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos, patch_pos), dim=1)

    return interpolate


def prepare_dino_v1(model: nn.Module, stride: int) -> nn.Module:
    patch = model.patch_embed.patch_size
    if isinstance(patch, tuple):
        if patch[0] != patch[1]:
            raise ValueError(f"expected square patches, got {patch}")
        patch = patch[0]
    if stride <= 0 or patch % stride:
        raise ValueError(f"stride {stride} must divide patch size {patch}")
    model.patch_embed.proj.stride = (stride, stride)
    model.interpolate_pos_encoding = types.MethodType(
        _legacy_interpolate_pos_encoding(patch, (stride, stride)), model
    )
    return model.eval()


class _StaticBlock(nn.Module):
    """A DINOv1 transformer block with its inference-time dropout branches retained."""

    def __init__(self, block: nn.Module, tokens: int):
        super().__init__()
        attention = block.attn
        self.tokens = tokens
        self.heads = attention.num_heads
        self.head_dim = attention.qkv.in_features // attention.num_heads
        self.scale = getattr(attention, "scale", self.head_dim**-0.5)
        self.norm1 = copy.deepcopy(block.norm1)
        self.qkv = copy.deepcopy(attention.qkv)
        self.attn_drop = copy.deepcopy(attention.attn_drop)
        self.proj = copy.deepcopy(attention.proj)
        self.proj_drop = copy.deepcopy(attention.proj_drop)
        self.drop_path = copy.deepcopy(block.drop_path)
        self.norm2 = copy.deepcopy(block.norm2)
        self.fc1 = copy.deepcopy(block.mlp.fc1)
        self.act = copy.deepcopy(block.mlp.act)
        self.mlp_drop = copy.deepcopy(block.mlp.drop)
        self.fc2 = copy.deepcopy(block.mlp.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(self.norm1(x)).reshape(
            1, self.tokens, 3, self.heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        weights = ((query * self.scale) @ key.transpose(-2, -1)).softmax(dim=-1)
        attended = self.attn_drop(weights) @ value
        attended = attended.transpose(1, 2).reshape(1, self.tokens, -1)
        x = x + self.drop_path(self.proj_drop(self.proj(attended)))
        mlp = self.fc1(self.norm2(x))
        mlp = self.mlp_drop(self.act(mlp))
        mlp = self.mlp_drop(self.fc2(mlp))
        return x + self.drop_path(mlp)


class AnyLocDinoV1Key(nn.Module):
    """The weights and operations required for AnyLoc's DINOv1 key descriptors."""

    def __init__(self, dino: nn.Module, layer: int, height: int, width: int):
        super().__init__()
        if not 0 <= layer < len(dino.blocks):
            raise ValueError(f"layer {layer} is outside 0..{len(dino.blocks) - 1}")
        patch = dino.patch_embed.patch_size
        if isinstance(patch, tuple):
            patch = patch[0]
        stride_h, stride_w = dino.patch_embed.proj.stride
        grid_h = 1 + (height - patch) // stride_h
        grid_w = 1 + (width - patch) // stride_w
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError(f"input {height}x{width} is smaller than the patch size {patch}")

        dim = dino.embed_dim
        patch_weight = dino.patch_embed.proj.weight.detach()
        token_count = 1 + grid_h * grid_w
        with torch.no_grad():
            position = dino.interpolate_pos_encoding(
                torch.zeros(1, token_count, dim), height, width
            )[0]
        if dino.patch_embed.proj.bias is None:
            raise ValueError("DINOv1 patch embedding must have a bias")
        self.patch = patch
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.register_buffer("patch_kernel", patch_weight.reshape(dim, -1).t().contiguous())
        self.register_buffer(
            "patch_bias",
            (dino.patch_embed.proj.bias.detach() + position[1:]).contiguous(),
        )
        self.register_buffer(
            "cls_token",
            (dino.cls_token.detach().reshape(dim) + position[0]).reshape(1, 1, dim),
        )
        self.blocks = nn.ModuleList(
            _StaticBlock(dino.blocks[index], token_count) for index in range(layer)
        )

        target = dino.blocks[layer]
        qkv = target.attn.qkv
        self.heads = target.attn.num_heads
        self.key_norm = copy.deepcopy(target.norm1)
        self.key = nn.Linear(dim, dim, bias=qkv.bias is not None)
        with torch.no_grad():
            self.key.weight.copy_(qkv.weight[dim : 2 * dim])
            if qkv.bias is not None:
                self.key.bias.copy_(qkv.bias[dim : 2 * dim])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patch = image.unfold(2, self.patch, self.stride_h).unfold(3, self.patch, self.stride_w)
        patch = patch.permute(0, 2, 3, 1, 4, 5).reshape(
            1, self.grid_h * self.grid_w, -1
        )
        tokens = torch.cat(
            (self.cls_token, patch @ self.patch_kernel + self.patch_bias), dim=1
        )
        for block in self.blocks:
            tokens = block(tokens)
        key = self.key(self.key_norm(tokens.narrow(1, 1, self.grid_h * self.grid_w)))
        key = key.reshape(1, self.grid_h * self.grid_w, self.heads, -1)
        return key.permute(0, 1, 3, 2).reshape(1, self.grid_h * self.grid_w, -1)


def hook_reference(dino: nn.Module, layer: int, image: torch.Tensor) -> torch.Tensor:
    """Read the same key rows as AnyLoc's ViTExtractor at block `layer`."""
    captured = []

    def capture(attention: nn.Module, inputs, _output):
        captured.append(attention.qkv(inputs[0]))

    handle = dino.blocks[layer].attn.register_forward_hook(capture)
    try:
        with torch.no_grad():
            dino(image)
    finally:
        handle.remove()
    dim = captured[0].shape[-1] // 3
    heads = dino.blocks[layer].attn.num_heads
    head_dim = dim // heads
    key = captured[0][:, 1:, dim : 2 * dim].reshape(
        image.shape[0], -1, heads, head_dim
    )
    return key.permute(0, 1, 3, 2).reshape(image.shape[0], -1, dim)


def load_model() -> nn.Module:
    """Load the same pretrained DINOv1 model family used by dino_extractor.py."""
    model = torch.hub.load("facebookresearch/dino:main", MODEL_TYPE)
    return prepare_dino_v1(model, STRIDE)


def _export(model: nn.Module, image: torch.Tensor, output: Path) -> None:
    export_options = {
        "input_names": ["image"],
        "output_names": ["patch_descriptors"],
        "opset_version": OPSET,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_options["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            model,
            (image,),
            str(output),
            **export_options,
        )


def _reference_input(path: Path | None) -> torch.Tensor:
    if path is None:
        generator = torch.Generator().manual_seed(0)
        return torch.randn(1, 3, HEIGHT, WIDTH, generator=generator)
    array = np.load(path)
    expected_shape = (1, 3, HEIGHT, WIDTH)
    if array.shape != expected_shape or array.dtype != np.float32:
        raise ValueError(f"reference input must be float32 {expected_shape}, got {array.shape} {array.dtype}")
    return torch.from_numpy(np.ascontiguousarray(array))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("anyloc_dinov1_vits8_l9_key_224x298.onnx"))
    parser.add_argument(
        "--reference-input",
        type=Path,
        help="optional preprocessed float32 [1,3,224,298] .npy; random input otherwise",
    )
    parser.add_argument("--save-reference-input", type=Path, default=None)
    parser.add_argument("--reference-output", type=Path, default=None)
    args = parser.parse_args(argv)

    dino = load_model()
    image = _reference_input(args.reference_input)
    reference_input = args.save_reference_input or (
        args.reference_input or args.output.with_name(args.output.stem + "_reference_input.npy")
    )
    reference_output = args.reference_output or args.output.with_name(
        args.output.stem + "_reference_output.npy"
    )
    model = AnyLocDinoV1Key(dino, LAYER, HEIGHT, WIDTH).eval()
    with torch.no_grad():
        expected = hook_reference(dino, LAYER, image)
        actual = model(image)
    if tuple(actual.shape) != (1, 4015, dino.embed_dim):
        raise ValueError(f"expected output shape (1, 4015, {dino.embed_dim}), got {tuple(actual.shape)}")
    drift = (expected - actual).abs().max().item()
    print(f"wrapper vs DINOv1 hook: max abs diff {drift:.3e}, output {tuple(actual.shape)}")
    if not drift <= TOLERANCE:
        raise RuntimeError(f"wrapper does not match the AnyLoc hook (tolerance {TOLERANCE:g})")

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        _export(model, image, temporary)
        from onnx.reference import ReferenceEvaluator

        evaluated = ReferenceEvaluator(str(temporary)).run(None, {"image": image.numpy()})[0]
        onnx_drift = float(np.abs(evaluated - actual.numpy()).max())
        print(f"ONNX reference evaluator vs PyTorch: max abs diff {onnx_drift:.3e}")
        if not onnx_drift <= TOLERANCE:
            raise RuntimeError(f"ONNX output differs from PyTorch (tolerance {TOLERANCE:g})")

        reference_input.parent.mkdir(parents=True, exist_ok=True)
        reference_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(reference_input, np.ascontiguousarray(image.numpy(), dtype=np.float32))
        np.save(reference_output, np.ascontiguousarray(expected.numpy(), dtype=np.float32))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {reference_input} and {reference_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
