"""Per-layer quantization noise, measured against the golden tensors.

    python -m waferlens.quant.sqnr --out artifacts

``SQNR = 10 log10(sum(x^2) / sum((x - x_int8)^2))`` in decibels, higher is better.

* ``cumulative_db``: this layer's output inside the real INT8 model. It includes
  the noise of all layers before it.
* ``weight_only_db`` and ``isolated_db``: this layer alone, fed with exact golden
  input, with INT8 weights and then also INT8 outputs.
* ``logits_db_if_only_this_layer``: the logits when only this layer is INT8.
  This is the sensitivity ranking.
"""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from waferlens.export import check_parity
from waferlens.fold import FoldedNet, LayerSpec
from waferlens.quant.common import METHODS, int8_path, load_metadata
from waferlens.quant.qdq import QuantizedLayer, fake_quant, read_quantized_layers
from waferlens.reports import write_report
from waferlens.wlbin import read_wlbin


def sqnr_db(reference: np.ndarray, actual: np.ndarray) -> float | None:
    """Signal-to-quantization-noise ratio, or None if there is no noise."""
    reference = np.asarray(reference, dtype=np.float64)
    noise = np.square(reference - actual).sum()
    if noise == 0:
        return None
    return float(10 * np.log10(np.square(reference).sum() / noise))


def run_quantized(
    layers: Sequence[LayerSpec],
    quantized: Sequence[QuantizedLayer],
    x: np.ndarray,
    which: Collection[int],
    outputs: bool = True,
) -> list[np.ndarray]:
    """All layer outputs with the layers in ``which`` emulated as INT8.

    ``outputs=False`` quantizes only their weights.
    """
    results = []
    for i, (spec, q) in enumerate(zip(layers, quantized, strict=True)):
        if i in which and q.weight is not None:
            spec = dataclasses.replace(
                spec, weight=q.weight.astype(np.float32), bias=q.bias.astype(np.float32)
            )
        y = FoldedNet([spec])(torch.from_numpy(x)).numpy()
        if i in which and outputs and q.output is not None:
            y = fake_quant(y, q.output).astype(np.float32)
        results.append(y)
        x = y
    return results


def real_layer_outputs(path: Path, quantized: Sequence[QuantizedLayer], x: np.ndarray) -> list[np.ndarray]:
    """Layer outputs of the INT8 model as ONNX Runtime computes them."""
    model = onnx.load(path)
    existing = {o.name for o in model.graph.output}
    names = [q.output_tensor for q in quantized]
    for name in names:
        if name not in existing:
            model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(names, {"input": x})


def analyse(path: Path, layers: Sequence[LayerSpec], golden: dict) -> dict:
    quantized = read_quantized_layers(onnx.load(path))
    n = len(golden["layers"][0])
    x = golden["inputs"]
    real = real_layer_outputs(path, quantized, x[:n])
    rows = []
    for i, spec in enumerate(layers):
        clean_input = x[:n] if i == 0 else golden["layers"][i - 1]
        one, one_q = layers[i : i + 1], quantized[i : i + 1]
        reference = golden["layers"][i]
        alone = run_quantized(layers, quantized, x, {i})[-1]
        rows.append(
            {
                "layer": f"{i}_{spec.op}",
                "cumulative_db": sqnr_db(reference, real[i].reshape(reference.shape)),
                "weight_only_db": sqnr_db(reference, run_quantized(one, one_q, clean_input, {0}, False)[0]),
                "isolated_db": sqnr_db(reference, run_quantized(one, one_q, clean_input, {0})[0]),
                "logits_db_if_only_this_layer": sqnr_db(golden["logits"], alone),
            }
        )
    noisy = [r for r in rows if r["logits_db_if_only_this_layer"] is not None]
    noisy.sort(key=lambda r: r["logits_db_if_only_this_layer"])
    logits = ort.InferenceSession(str(path)).run(["logits"], {"input": x})[0]
    return {
        "logits_db": sqnr_db(golden["logits"], logits),
        "most_sensitive_first": [r["layer"] for r in noisy],
        "layers": rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferlens.quant.sqnr", description=__doc__)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args(argv)
    out = Path(args.out)
    _, layers = read_wlbin(out / "models" / "wafernet.wlbin")
    folder = out / "golden"
    golden = {
        "inputs": np.load(folder / "inputs.npy"),
        "logits": np.load(folder / "logits.npy"),
        "layers": [np.load(folder / f"layer_{i}_{s.op}.npy") for i, s in enumerate(layers)],
    }
    # The golden files and the weights must belong together.
    logits = FoldedNet(layers)(torch.from_numpy(golden["inputs"])).numpy()
    check_parity("wafernet.wlbin vs golden logits", logits, golden["logits"], bound=1e-4)

    # The C++ tests compare their INT8 logits with these.
    for method in METHODS:
        session = ort.InferenceSession(str(int8_path(out, method)))
        np.save(folder / f"int8_{method}_logits.npy", session.run(["logits"], {"input": golden["inputs"]})[0])

    variants = {m: analyse(int8_path(out, m), layers, golden) for m in METHODS}
    source = load_metadata(onnx.load(out / "models" / "wafernet.onnx"))["data_source"]
    payload = {
        "layer_samples": len(golden["layers"][0]),
        "logit_samples": len(golden["inputs"]),
        "variants": variants,
    }
    print(f"wrote {write_report(out, 'quant_sqnr_report', payload, source)}")
    for method, v in variants.items():
        print(f"\n{method}: logits {v['logits_db']:.1f} dB")
        print("  layer               cumulative  weights  isolated  logits-if-alone")
        for r in v["layers"]:
            cells = [r[k] for k in list(r)[1:]]
            print(f"  {r['layer']:18s}" + "".join(f"{'exact' if c is None else f'{c:.1f}':>10s}" for c in cells))


if __name__ == "__main__":
    main()
