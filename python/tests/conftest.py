import numpy as np
import pandas as pd
import pytest

from waferlens import evaluate, prepare, train
from waferlens.data.loader import normalize_frame
from waferlens.data.synthetic import make_synthetic_lswmd


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    """Synthetic wafers in the raw LSWMD schema, quirks included."""
    return make_synthetic_lswmd(num_lots=80, wafers_per_lot=10, seed=0)


@pytest.fixture(scope="session")
def clean_frame(raw_frame) -> pd.DataFrame:
    return normalize_frame(raw_frame)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture(scope="session")
def smoke_run(tmp_path_factory):
    """Output folder after prepare, train and evaluate on synthetic wafers."""
    out = tmp_path_factory.mktemp("smoke")
    prepare.main(["--synthetic", "--out", str(out)])
    train.main(["--out", str(out), "--epochs", "8", "--batch-size", "64", "--device", "cpu"])
    evaluate.main(["--out", str(out), "--device", "cpu"])
    return out
