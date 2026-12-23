"""Build the ONNX graph directly from the folded layer list.

``torch.onnx.export`` changes its output between torch versions. This network
needs five op types, so building the graph by hand is short, and it gives stable
node names for quantization and debugging.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import onnx
from onnx import TensorProto, helper, numpy_helper

from waferlens.constants import IMAGE_SIZE
from waferlens.fold import LayerSpec

OPSET = 17
IR_VERSION = 8  # the IR released with opset 17; readable by older runtimes


def build_onnx(
    layers: Sequence[LayerSpec], metadata: Mapping[str, str] | None = None
) -> onnx.ModelProto:
    """Return a checked model: ``input`` (N, 3, 64, 64) to ``logits`` (N, classes)."""
    nodes, initializers = [], []
    current = "input"

    def add(op: str, name: str, inputs: list[str], **attributes) -> None:
        nonlocal current
        current = f"{name}_out"
        nodes.append(helper.make_node(op, inputs, [current], name=name, **attributes))

    for i, layer in enumerate(layers):
        name = f"{layer.op}_{i}"
        inputs = [current]
        if layer.weight is not None:
            for kind, value in (("weight", layer.weight), ("bias", layer.bias)):
                initializers.append(numpy_helper.from_array(value, f"{name}.{kind}"))
                inputs.append(f"{name}.{kind}")
        if layer.op == "conv2d":
            add(
                "Conv",
                name,
                inputs,
                kernel_shape=[layer.kernel] * 2,
                strides=[layer.stride] * 2,
                pads=[layer.padding] * 4,
            )
        elif layer.op == "global_avg_pool":
            add("GlobalAveragePool", name, inputs)
            add("Flatten", f"flatten_{i}", [current], axis=1)
        elif layer.op == "linear":
            add("Gemm", name, inputs, transB=1)
        else:
            raise ValueError(f"Unknown op {layer.op!r}")
        if layer.relu:
            add("Relu", f"relu_{i}", [current])
    nodes[-1].output[0] = "logits"

    shape_in = ["N", layers[0].in_channels, IMAGE_SIZE, IMAGE_SIZE]
    graph = helper.make_graph(
        nodes,
        "wafernet_mini",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape_in)],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", layers[-1].out_channels])],
        initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="waferlens",
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=IR_VERSION,
    )
    helper.set_model_props(model, dict(metadata or {}))
    onnx.checker.check_model(model, full_check=True)
    return model
