"""Validate the exported DINOv1 ONNX model against its saved PyTorch references."""

import argparse
import sys
import unittest
from pathlib import Path

import numpy as np

from export_dinov1_key import (
    AnyLocDinoV1Key,
    HEIGHT,
    LAYER,
    TOLERANCE,
    WIDTH,
    hook_reference,
    load_model,
)

DEFAULT_DIR = Path(__file__).resolve().parent
EXPECTED_INPUT_SHAPE = (1, 3, HEIGHT, WIDTH)
EXPECTED_OUTPUT_SHAPE = (1, 4015, 384)
ONNX_TOLERANCE = 1e-4
ONNX_PATH = DEFAULT_DIR / "anyloc_dinov1_vits8_l9_key_224x298.onnx"
INPUT_PATH = DEFAULT_DIR / "reference_input.npy"
OUTPUT_PATH = DEFAULT_DIR / "reference_output.npy"


class TestDinoV1Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.onnx_path = ONNX_PATH
        cls.input_path = INPUT_PATH
        cls.output_path = OUTPUT_PATH
        for path in (cls.onnx_path, cls.input_path, cls.output_path):
            if not path.is_file():
                raise FileNotFoundError(f"required test artifact not found: {path}")
        cls.image = np.load(cls.input_path)
        cls.expected = np.load(cls.output_path)

    def test_reference_arrays_have_expected_shape_dtype_and_finite_values(self):
        self.assertEqual(self.image.shape, EXPECTED_INPUT_SHAPE)
        self.assertEqual(self.image.dtype, np.float32)
        self.assertTrue(np.isfinite(self.image).all())
        self.assertEqual(self.expected.shape, EXPECTED_OUTPUT_SHAPE)
        self.assertEqual(self.expected.dtype, np.float32)
        self.assertTrue(np.isfinite(self.expected).all())

    def test_onnx_model_is_valid_and_has_expected_fixed_io(self):
        import onnx

        model = onnx.load(str(self.onnx_path))
        onnx.checker.check_model(model)
        initializer_names = {tensor.name for tensor in model.graph.initializer}
        inputs = [value for value in model.graph.input if value.name not in initializer_names]
        self.assertEqual([value.name for value in inputs], ["image"])
        self.assertEqual([value.name for value in model.graph.output], ["patch_descriptors"])

        def shape(value):
            return tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)

        self.assertEqual(shape(inputs[0]), EXPECTED_INPUT_SHAPE)
        self.assertEqual(shape(model.graph.output[0]), EXPECTED_OUTPUT_SHAPE)

    def test_onnx_inference_matches_saved_pytorch_reference(self):
        try:
            import onnxruntime as ort
        except ImportError:
            from onnx.reference import ReferenceEvaluator

            actual = ReferenceEvaluator(str(self.onnx_path)).run(None, {"image": self.image})[0]
            runtime = "ONNX reference evaluator"
        else:
            providers = ort.get_available_providers()
            preferred = ["CPUExecutionProvider"] if "CPUExecutionProvider" in providers else providers
            session = ort.InferenceSession(str(self.onnx_path), providers=preferred)
            actual = session.run(["patch_descriptors"], {"image": self.image})[0]
            runtime = "ONNX Runtime CPU"

        self.assertEqual(actual.shape, EXPECTED_OUTPUT_SHAPE)
        self.assertTrue(np.isfinite(actual).all())
        max_abs_diff = float(np.abs(actual - self.expected).max())
        print(f"\n{runtime} vs PyTorch reference: max abs diff {max_abs_diff:.3e}")
        self.assertLessEqual(max_abs_diff, ONNX_TOLERANCE)

    def test_reduced_pytorch_model_matches_original_dinov1_hook(self):
        import torch

        dino = load_model()
        wrapper = AnyLocDinoV1Key(dino, LAYER, HEIGHT, WIDTH).eval()
        image = torch.from_numpy(np.ascontiguousarray(self.image))
        with torch.no_grad():
            expected = hook_reference(dino, LAYER, image)
            actual = wrapper(image)

        self.assertEqual(tuple(actual.shape), EXPECTED_OUTPUT_SHAPE)
        drift = (expected - actual).abs().max().item()
        print(f"\nreduced model vs DINOv1 hook: max abs diff {drift:.3e}")
        self.assertLessEqual(drift, TOLERANCE)
        np.testing.assert_allclose(actual.numpy(), self.expected, atol=TOLERANCE, rtol=0)


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(add_help=False)
    argument_parser.add_argument("--onnx", type=Path, default=ONNX_PATH)
    argument_parser.add_argument("--reference-input", type=Path, default=INPUT_PATH)
    argument_parser.add_argument("--reference-output", type=Path, default=OUTPUT_PATH)
    arguments, test_arguments = argument_parser.parse_known_args()
    ONNX_PATH = arguments.onnx
    INPUT_PATH = arguments.reference_input
    OUTPUT_PATH = arguments.reference_output
    unittest.main(argv=[sys.argv[0], *test_arguments])
