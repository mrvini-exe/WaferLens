import json

import pytest
import torch

from waferlens import prepare, train
from waferlens.data.dataset import build_arrays
from waferlens.data.dedup import deduplicate
from waferlens.data.splits import split_by_lot
from waferlens.reports import write_report
from waferlens.train import TrainConfig, fit, load_checkpoint, predict_logits, save_checkpoint


@pytest.fixture(scope="module")
def arrays(clean_frame):
    df = split_by_lot(deduplicate(clean_frame)[0], seed=0)
    return {s: build_arrays(df[df["split"] == s]) for s in ("train", "val")}


FAST = TrainConfig(epochs=2, batch_size=64, seed=0)


@pytest.fixture(scope="module")
def result(arrays):
    return fit(arrays["train"], arrays["val"], FAST, "cpu", log=lambda _: None)


def test_training_reduces_the_loss(arrays):
    config = TrainConfig(epochs=5, batch_size=64, seed=0)
    history = fit(arrays["train"], arrays["val"], config, "cpu", log=lambda _: None).history
    assert history[-1]["train_loss"] < 0.6 * history[0]["train_loss"]


def test_returned_model_is_the_best_epoch_not_the_last(arrays, result):
    best = max(result.history, key=lambda h: h["val_macro_f1"])
    assert result.best_epoch == best["epoch"]
    assert result.best_val_macro_f1 == best["val_macro_f1"]
    assert not result.model.training


def test_same_seed_gives_identical_weights(arrays, result):
    again = fit(arrays["train"], arrays["val"], FAST, "cpu", log=lambda _: None)
    for a, b in zip(result.model.state_dict().values(), again.model.state_dict().values()):
        assert torch.equal(a, b)


def test_training_refuses_the_open_set_class(arrays):
    bad = arrays["train"].labels.clone()
    bad[0] = -1
    with pytest.raises(ValueError, match="Donut"):
        fit(type(arrays["train"])(arrays["train"].maps, bad), arrays["val"], FAST, "cpu")


def test_checkpoint_round_trip(arrays, result, tmp_path):
    save_checkpoint(tmp_path / "m.pth", result, FAST, "abc")
    model, meta = load_checkpoint(tmp_path / "m.pth")
    assert meta["config"]["seed"] == 0 and meta["best_epoch"] == result.best_epoch
    assert torch.equal(predict_logits(model, arrays["val"]), predict_logits(result.model, arrays["val"]))


def test_prediction_does_not_depend_on_batch_size(arrays, result):
    a = predict_logits(result.model, arrays["val"], batch_size=7)
    b = predict_logits(result.model, arrays["val"], batch_size=64)
    assert torch.allclose(a, b, atol=1e-5)


def test_prepare_then_train_from_the_command_line(tmp_path):
    out = str(tmp_path)
    prepare.main(["--synthetic", "--out", out])
    train.main(["--out", out, "--epochs", "1", "--device", "cpu"])
    data = json.loads((tmp_path / "reports/data_report.json").read_text())
    training = json.loads((tmp_path / "reports/train_report.json").read_text())
    assert data["data_source"] == training["data_source"] == "synthetic"
    assert data["dedup"]["duplicates_removed"] > 0
    assert (tmp_path / "models/wafernet.pth").is_file()


def test_synthetic_data_needs_an_explicit_output_folder():
    # Smoke-test numbers must not land in artifacts/ by accident.
    with pytest.raises(SystemExit):
        prepare.main(["--synthetic"])


def test_reports_must_name_their_data_source(tmp_path):
    with pytest.raises(ValueError, match="data_source"):
        write_report(tmp_path, "x", {"acc": 1.0}, data_source="")
