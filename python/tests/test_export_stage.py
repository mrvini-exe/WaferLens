import json

import numpy as np
import pytest
import torch

from waferlens import export
from waferlens.export import ParityError, check_parity
from waferlens.train import load_checkpoint
from waferlens.wlbin import read_wlbin


@pytest.fixture(scope="module")
def exported(smoke_run):
    export.main(["--out", str(smoke_run)])
    return smoke_run


def test_report_shows_every_parity_gate_passing(exported):
    parity = json.loads((exported / "reports/export_report.json").read_text())["parity"]
    assert parity["folded_vs_unfolded_float64"]["max_abs_diff"] < 1e-6
    assert parity["onnxruntime_vs_folded_float32"]["max_abs_diff"] < 1e-5
    assert "folded_vs_unfolded_float32" in parity


def test_golden_set_has_32_samples_that_match_the_model(exported):
    golden = exported / "golden"
    x, logits = np.load(golden / "inputs.npy"), np.load(golden / "logits.npy")
    assert x.shape == (32, 3, 64, 64) and logits.shape == (32, 8)
    assert x.dtype == logits.dtype == np.dtype("<f4")
    model, _ = load_checkpoint(exported / "models/wafernet.pth")
    with torch.no_grad():
        assert np.abs(model(torch.from_numpy(x)).numpy() - logits).max() < 1e-5


def test_golden_set_covers_every_known_class(exported):
    assert set(np.load(exported / "golden/labels.npy")) == set(range(8))


def test_golden_layer_outputs_are_listed_in_the_manifest(exported):
    golden = exported / "golden"
    manifest = json.loads((golden / "manifest.json").read_text())
    assert manifest["data_source"] == "synthetic"
    assert len(manifest["layers"]) == 8
    for entry in manifest["layers"]:
        assert list(np.load(golden / entry["file"]).shape) == entry["shape"]
        assert entry["shape"][0] == manifest["layer_samples"] == 4
    last = np.load(golden / manifest["layers"][-1]["file"])
    assert np.abs(last - np.load(golden / "logits.npy")[:4]).max() < 1e-5


def test_thresholds_travel_with_the_model(exported):
    saved = json.loads((exported / "models/calibration.json").read_text())
    header, _ = read_wlbin(exported / "models/wafernet.wlbin")
    assert header["temperature"] == pytest.approx(saved["temperature"], rel=1e-6)
    assert header["energy_threshold"] == pytest.approx(saved["energy_threshold"], rel=1e-6)
    metadata = json.loads((exported / "models/metadata.json").read_text())
    assert metadata["classes"][0] == "none" and metadata["data_source"] == "synthetic"


def test_int8_calibration_maps_come_from_the_calib_split(exported):
    maps = np.load(exported / "calibration/calib_maps.npz")["maps"]
    assert maps.dtype == np.uint8 and maps.shape[1:] == (64, 64) and len(maps) > 8


def test_a_failed_gate_stops_the_export():
    with pytest.raises(ParityError, match="demo"):
        check_parity("demo", np.zeros(3), np.array([0.0, 0.0, 1e-3]), bound=1e-5)
    assert check_parity("ok", np.zeros(3), np.zeros(3), bound=1e-5)["max_abs_diff"] == 0.0


def test_nan_does_not_pass_a_gate():
    with pytest.raises(ParityError):
        check_parity("nan", np.array([np.nan]), np.array([np.nan]), bound=1e-5)
