"""Small untrained architecture fixtures; no pretrained-model compatibility claims."""

import numpy as np
from onnx import helper, numpy_helper

ARCHITECTURES = ("mlp", "conv", "tcn", "lstm", "attention")


def extended_encoder(architecture, rng):
    initializers = []

    def weight(name, shape, scale=0.05):
        initializers.append(numpy_helper.from_array(rng.normal(0, scale, shape).astype("f4"), name))
        return name

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    if architecture == "tcn":
        # A residual dilated temporal convolution block plus pooling/projection.
        weight("stem_w", (32, 6, 3))
        weight("dilated_w", (32, 32, 3), 0.025)
        weight("block_w", (32, 32, 1), 0.025)
        weight("projection_w", (32, 32))
        nodes = [
            helper.make_node("Transpose", ["signal"], ["channels"], perm=[0, 2, 1], name="layout"),
            helper.make_node("Conv", ["channels", "stem_w"], ["stem"], pads=[1, 1], name="stem"),
            helper.make_node("Relu", ["stem"], ["activated"], name="activation"),
            helper.make_node(
                "Conv",
                ["activated", "dilated_w"],
                ["dilated"],
                pads=[2, 2],
                dilations=[2],
                name="dilated_conv",
            ),
            helper.make_node("Relu", ["dilated"], ["hidden"], name="block_activation"),
            helper.make_node("Conv", ["hidden", "block_w"], ["block"], name="pointwise_conv"),
            helper.make_node("Add", ["activated", "block"], ["residual"], name="residual"),
            helper.make_node("GlobalAveragePool", ["residual"], ["pooled"], name="pool"),
            helper.make_node("Flatten", ["pooled"], ["flat"], axis=1, name="flatten"),
            helper.make_node("MatMul", ["flat", "projection_w"], ["embedding"], name="projection"),
        ]
    elif architecture == "lstm":
        # Native ONNX recurrence stays FP32 in the current recipes; the head can quantize.
        weight("lstm_w", (1, 256, 6))
        weight("lstm_r", (1, 256, 64), 0.025)
        constant("lstm_b", np.zeros((1, 512), dtype="f4"))
        weight("projection_w", (64, 32))
        nodes = [
            helper.make_node("Transpose", ["signal"], ["sequence"], perm=[1, 0, 2], name="layout"),
            helper.make_node(
                "LSTM",
                ["sequence", "lstm_w", "lstm_r", "lstm_b"],
                ["", "final_hidden"],
                hidden_size=64,
                name="recurrence",
            ),
            helper.make_node("Flatten", ["final_hidden"], ["flat"], axis=1, name="flatten"),
            helper.make_node("MatMul", ["flat", "projection_w"], ["embedding"], name="projection"),
        ]
    elif architecture == "attention":
        # Single-head self-attention, residuals, layer norms and an MLP. This is an
        # operator-coverage fixture, not a named architecture or a trained transformer.
        for name, shape in [
            ("input_w", (6, 32)),
            ("query_w", (32, 32)),
            ("key_w", (32, 32)),
            ("value_w", (32, 32)),
            ("out_w", (32, 32)),
            ("ff1_w", (32, 64)),
            ("ff2_w", (64, 32)),
        ]:
            weight(name, shape)
        constant("attention_scale", np.array(1 / np.sqrt(32), dtype="f4"))
        constant("norm_scale", np.ones((32,), dtype="f4"))
        constant("norm_bias", np.zeros((32,), dtype="f4"))
        constant("pool_axis", np.array([1], dtype="int64"))
        nodes = [
            helper.make_node("MatMul", ["signal", "input_w"], ["tokens"], name="input_projection"),
            helper.make_node("MatMul", ["tokens", "query_w"], ["q"], name="query"),
            helper.make_node("MatMul", ["tokens", "key_w"], ["k"], name="key"),
            helper.make_node("MatMul", ["tokens", "value_w"], ["v"], name="value"),
            helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1], name="key_transpose"),
            helper.make_node("MatMul", ["q", "kt"], ["scores"], name="attention_scores"),
            helper.make_node("Mul", ["scores", "attention_scale"], ["scaled"], name="scale"),
            helper.make_node("Softmax", ["scaled"], ["probabilities"], axis=-1, name="softmax"),
            helper.make_node(
                "MatMul", ["probabilities", "v"], ["context"], name="attention_values"
            ),
            helper.make_node("MatMul", ["context", "out_w"], ["attended"], name="attention_output"),
            helper.make_node(
                "Add", ["tokens", "attended"], ["residual"], name="attention_residual"
            ),
            helper.make_node(
                "LayerNormalization",
                ["residual", "norm_scale", "norm_bias"],
                ["normalized"],
                axis=-1,
                name="norm1",
            ),
            helper.make_node("MatMul", ["normalized", "ff1_w"], ["ff_hidden"], name="ff1"),
            helper.make_node("Relu", ["ff_hidden"], ["ff_relu"], name="activation"),
            helper.make_node("MatMul", ["ff_relu", "ff2_w"], ["ff"], name="ff2"),
            helper.make_node("Add", ["normalized", "ff"], ["ff_residual"], name="ff_residual"),
            helper.make_node(
                "LayerNormalization",
                ["ff_residual", "norm_scale", "norm_bias"],
                ["encoded"],
                axis=-1,
                name="norm2",
            ),
            helper.make_node(
                "ReduceMean", ["encoded", "pool_axis"], ["embedding"], keepdims=0, name="pool"
            ),
        ]
    else:
        raise ValueError(f"unknown extended architecture: {architecture}")
    return nodes, initializers
