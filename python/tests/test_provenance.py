"""Stages must refuse files that do not belong together."""

import shutil

import pytest

from waferlens import evaluate, explain, export, prepare, train
from waferlens.provenance import StaleArtifactError


@pytest.fixture
def run_copy(smoke_run, tmp_path):
    for name in ("cache", "models"):
        shutil.copytree(smoke_run / name, tmp_path / name)
    return str(tmp_path)


@pytest.mark.parametrize("stage", [evaluate, explain, export])
def test_a_checkpoint_from_another_split_is_refused(run_copy, stage):
    # A new split can put this checkpoint's training wafers into the test set.
    prepare.main(["--synthetic", "--out", run_copy, "--seed", "7"])
    with pytest.raises(StaleArtifactError, match="train"):
        stage.main(["--out", run_copy])


def test_export_refuses_thresholds_from_another_model(run_copy):
    train.main(["--out", run_copy, "--epochs", "1", "--seed", "3", "--device", "cpu"])
    with pytest.raises(StaleArtifactError, match="evaluate"):
        export.main(["--out", run_copy])


def test_repeating_prepare_with_the_same_seed_keeps_the_checkpoint_valid(run_copy):
    prepare.main(["--synthetic", "--out", run_copy])
    evaluate.main(["--out", run_copy, "--device", "cpu"])
