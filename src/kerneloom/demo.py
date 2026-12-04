"""Synthetic, untrained fixtures for software validation, not sensor research results."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .architectures import ARCHITECTURES, extended_encoder
from .contracts import output_directory, write_json


def create_demo(destination, architecture="mlp"):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {ARCHITECTURES}")
    rng = np.random.default_rng(7)
    with output_directory(destination) as root:
        # Same public contract across graph families for pipeline coverage.
        inputs = [
            helper.make_tensor_value_info("signal", TensorProto.FLOAT, [1, 128, 6]),
            helper.make_tensor_value_info("present", TensorProto.BOOL, [1]),
        ]
        outputs = [
            helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 32]),
            helper.make_tensor_value_info("valid", TensorProto.BOOL, [1]),
        ]
        initializers = [
            numpy_helper.from_array(np.array([1], np.int64), "axis"),
            numpy_helper.from_array(np.zeros((1, 32), np.float32), "zero"),
        ]
        if architecture == "mlp":
            initializers += [
                numpy_helper.from_array(rng.normal(0, 0.02, (768, 128)).astype("f4"), "w1"),
                numpy_helper.from_array(rng.normal(0, 0.05, (128, 32)).astype("f4"), "w2"),
            ]
            nodes = [
                helper.make_node("Flatten", ["signal"], ["flat"], axis=1, name="flatten"),
                helper.make_node("MatMul", ["flat", "w1"], ["hidden"], name="encoder"),
                helper.make_node("Relu", ["hidden"], ["relu"], name="activation"),
                helper.make_node("MatMul", ["relu", "w2"], ["embedding"], name="projection"),
            ]
        elif architecture == "conv":
            initializers += [
                numpy_helper.from_array(rng.normal(0, 0.04, (64, 6, 5)).astype("f4"), "conv_w"),
                numpy_helper.from_array(rng.normal(0, 0.05, (64, 32)).astype("f4"), "w2"),
            ]
            nodes = [
                helper.make_node(
                    "Transpose", ["signal"], ["channels"], perm=[0, 2, 1], name="layout"
                ),
                helper.make_node(
                    "Conv", ["channels", "conv_w"], ["hidden"], name="encoder", pads=[2, 2]
                ),
                helper.make_node("Relu", ["hidden"], ["relu"], name="activation"),
                helper.make_node("GlobalAveragePool", ["relu"], ["pooled"], name="pool"),
                helper.make_node("Flatten", ["pooled"], ["flat"], axis=1, name="flatten"),
                helper.make_node("MatMul", ["flat", "w2"], ["embedding"], name="projection"),
            ]
        else:
            nodes, encoder_weights = extended_encoder(architecture, rng)
            initializers += encoder_weights
        nodes += [
            helper.make_node("Unsqueeze", ["present", "axis"], ["mask"], name="mask"),
            helper.make_node(
                "Where", ["mask", "embedding", "zero"], ["values"], name="valid_values"
            ),
            helper.make_node("Identity", ["present"], ["valid"], name="validity"),
        ]
        model = helper.make_model(
            helper.make_graph(nodes, "synthetic_untrained", inputs, outputs, initializers),
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.checker.check_model(model)
        onnx.save(model, root / "model.onnx")
        for split, n in [("calibration", 48), ("validation", 24), ("test", 24)]:
            x = rng.normal(size=(n, 1, 128, 6)).astype("f4")
            present = np.ones((n, 1), dtype=bool)
            samples = []
            for i in range(n):
                condition = ["normal", "low_amplitude", "noisy", "missing"][i % 4]
                if condition == "low_amplitude":
                    x[i] *= 0.1
                elif condition == "noisy":
                    x[i] *= 2
                elif condition == "missing":
                    present[i] = False
                samples.append(
                    {
                        "id": f"{split}-{i}",
                        "group": f"{split}-person-{i // 4}",
                        "condition": condition,
                    }
                )
            np.savez_compressed(root / f"{split}.npz", signal=x, present=present)
            write_json(
                root / f"{split}.json", {"version": 1, "arrays": f"{split}.npz", "samples": samples}
            )
        (root / "README.txt").write_text(
            "Random untrained synthetic ONNX fixture. "
            "Not a pretrained sensor encoder or real-world benchmark.\n"
        )
    return Path(destination)
