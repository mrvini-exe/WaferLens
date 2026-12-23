import json

import onnx
import pytest
import torch

from waferlens import export
from waferlens.quant import infer, report
from waferlens.quant.common import (
    METHODS,
    VARIANTS,
    fp32_path,
    graph_digest,
    int8_path,
    load_metadata,
    set_metadata,
)
from waferlens.provenance import StaleArtifactError


@pytest.fixture(scope="module")
def quant_run(smoke_run, tmp_path_factory):
    """A finished smoke run whose "INT8" models are ORT-quantized stand-ins.

    The reports must work without Quark installed, and only need valid models.
    """
    import shutil

    from onnxruntime.quantization import CalibrationMethod, QuantType, quantize_static

    from waferlens.quant.reader import WaferCalibrationReader

    out = tmp_path_factory.mktemp("quant") / "run"
    shutil.copytree(smoke_run, out)
    export.main(["--out", str(out)])
    maps = out / "calibration" / "calib_maps.npz"
    for method, calibrate in zip(METHODS, (CalibrationMethod.MinMax, CalibrationMethod.Percentile, CalibrationMethod.Entropy)):
        quantize_static(
            fp32_path(out), int8_path(out, method), WaferCalibrationReader(maps),
            per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            calibrate_method=calibrate,
        )  # fmt: skip
        model = onnx.load(int8_path(out, method))
        # The old temperature must be replaced, not kept.
        digest = graph_digest(onnx.load(fp32_path(out)))
        set_metadata(model, {"fp32_digest": digest, "temperature": 123.0})
        onnx.save(model, int8_path(out, method))
    infer.main(["--out", str(out)])
    return out


def _load(out, name):
    return json.loads((out / "reports" / f"{name}.json").read_text())


def test_fp32_logits_through_onnxruntime_reproduce_the_evaluate_stage(quant_run):
    report.main(["--out", str(quant_run)])
    quant, evaluated = _load(quant_run, "quant_report"), _load(quant_run, "eval_report")
    assert quant["variants"]["fp32"]["macro_f1"] == pytest.approx(evaluated["test"]["macro_f1"], abs=1e-9)
    assert quant["variants"]["fp32"]["ece"]["uncalibrated"] == pytest.approx(
        evaluated["calibration"]["ece_before"], abs=1e-5
    )


def test_report_covers_every_variant_and_measure(quant_run):
    report.main(["--out", str(quant_run)])
    quant = _load(quant_run, "quant_report")
    assert list(quant["variants"]) == list(VARIANTS)
    for name, entry in quant["variants"].items():
        assert set(entry["ece"]) == {"uncalibrated", "fp32_temperature", "refit_temperature"}
        assert entry["file_bytes"] == (fp32_path(quant_run) if name == "fp32" else int8_path(quant_run, name)).stat().st_size
    fp32 = quant["variants"]["fp32"]
    assert fp32["vs_fp32"] == {"predictions_changed": 0, "wrong_to_right": 0, "right_to_wrong": 0}
    assert quant["variants"]["minmax"]["size_ratio"] > 1


def test_changed_predictions_explain_the_accuracy_difference(quant_run):
    report.main(["--out", str(quant_run)])
    variants = _load(quant_run, "quant_report")["variants"]
    n = _load(quant_run, "quant_report")["test_wafers"]
    for entry in variants.values():
        moved = entry["vs_fp32"]
        gain = (moved["wrong_to_right"] - moved["right_to_wrong"]) / n
        assert entry["accuracy"] - variants["fp32"]["accuracy"] == pytest.approx(gain)


def test_logits_of_an_old_model_are_refused(quant_run, tmp_path):
    import shutil

    out = tmp_path / "stale"
    shutil.copytree(quant_run, out)
    model = onnx.load(int8_path(out, "minmax"))
    model.graph.initializer[0].raw_data = bytes(len(model.graph.initializer[0].raw_data))
    onnx.save(model, int8_path(out, "minmax"))
    with pytest.raises(StaleArtifactError, match="minmax"):
        infer.load_logits(out)


def test_cached_labels_mark_donut(quant_run):
    cached = infer.load_logits(quant_run)
    assert (cached.labels["ood_test"] == -1).all()
    assert (cached.labels["test"] >= 0).all()
    assert cached.logits["fp32"]["calib"].shape[1] == 8
    assert cached.logits["fp32"]["calib"].dtype == torch.float32


def test_int8_models_of_another_fp32_model_are_refused(quant_run, tmp_path):
    import shutil

    out = tmp_path / "mixed"
    shutil.copytree(quant_run, out)
    model = onnx.load(int8_path(out, "entropy"))
    set_metadata(model, load_metadata(model) | {"fp32_digest": "something else"})
    onnx.save(model, int8_path(out, "entropy"))
    with pytest.raises(StaleArtifactError, match="entropy"):
        infer.main(["--out", str(out)])


def test_each_model_carries_its_own_operating_point(quant_run):
    report.main(["--out", str(quant_run)])
    variants = _load(quant_run, "quant_report")["variants"]
    calibration = json.loads((quant_run / "models" / "calibration.json").read_text())
    stored = {"fp32": load_metadata(onnx.load(fp32_path(quant_run)))}
    stored |= {m: load_metadata(onnx.load(int8_path(quant_run, m))) for m in METHODS}
    for name, meta in stored.items():
        assert meta["temperature"] == pytest.approx(variants[name]["temperature"], rel=1e-3)
        assert 0 < meta["msp_threshold"] < 1
    assert stored["fp32"]["energy_threshold"] == calibration["energy_threshold"]
    assert all(stored[m]["temperature"] != stored["fp32"]["temperature"] for m in METHODS)
