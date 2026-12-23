import numpy as np
import pandas as pd
import pytest

from waferlens.constants import KNOWN_CLASSES, OOD_CLASS
from waferlens.data.dedup import deduplicate
from waferlens.data.splits import (
    LeakageError,
    SplitFractions,
    assert_no_leakage,
    split_by_lot,
    split_report,
)

ID_SPLITS = ("train", "val", "calib", "test")


@pytest.fixture(scope="module")
def split_frame(clean_frame):
    return split_by_lot(deduplicate(clean_frame)[0], seed=42)


def test_every_wafer_is_assigned(split_frame):
    assert set(split_frame["split"]) == {*ID_SPLITS, "ood_test"}


def test_lots_never_cross_train_val_calib_test(split_frame):
    known = split_frame[split_frame["split"] != "ood_test"]
    assert known.groupby("lot_name")["split"].nunique().max() == 1


def test_maps_never_cross_splits(split_frame):
    assert split_frame.groupby("map_hash")["split"].nunique().max() == 1


def test_donut_is_only_and_always_in_ood_test(split_frame):
    is_donut = split_frame["label"] == OOD_CLASS
    assert is_donut.any()
    assert (split_frame.loc[is_donut, "split"] == "ood_test").all()
    assert (split_frame.loc[~is_donut, "split"] != "ood_test").all()


def test_lot_mates_of_donut_wafers_go_to_test(split_frame):
    donut_lots = set(split_frame.loc[split_frame["label"] == OOD_CLASS, "lot_name"])
    mates = split_frame[
        split_frame["lot_name"].isin(donut_lots) & (split_frame["label"] != OOD_CLASS)
    ]
    assert len(mates) > 0
    assert (mates["split"] == "test").all()


@pytest.mark.parametrize("lost_to", ["duplicate", "conflict"])
def test_a_lot_stays_on_the_test_side_after_losing_its_only_donut(clean_frame, lost_to):
    # Deduplication can remove a lot's only Donut wafer. The lot still shares
    # its process history with an unknown-class wafer.
    base = clean_frame[clean_frame["label"] != OOD_CLASS]
    lot = base["lot_name"].iloc[0]
    donut = clean_frame[clean_frame["label"] == OOD_CLASS].iloc[0]
    first = donut.copy()
    if lost_to == "conflict":
        first["label"] = "Loc"
    first["lot_name"], donut["lot_name"] = "another_lot", lot
    df = pd.concat([pd.DataFrame([first]), base, pd.DataFrame([donut])], ignore_index=True)
    unique, _ = deduplicate(df)
    assert not ((unique["lot_name"] == lot) & (unique["label"] == OOD_CLASS)).any()
    for seed in range(5):
        out = split_by_lot(unique, seed=seed)
        assert set(out.loc[out["lot_name"] == lot, "split"]) == {"test"}


def test_split_sizes_follow_the_requested_fractions(split_frame):
    share = split_frame.loc[split_frame["split"] != "ood_test", "split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.65, abs=0.05)
    assert share["val"] == pytest.approx(0.10, abs=0.04)
    assert share["calib"] == pytest.approx(0.10, abs=0.04)
    assert share["test"] == pytest.approx(0.15, abs=0.06)


def test_every_known_class_reaches_every_split(split_frame):
    for split in ID_SPLITS:
        assert set(split_frame.loc[split_frame["split"] == split, "label"]) == set(KNOWN_CLASSES)


def test_assignment_is_deterministic_and_ignores_row_order(split_frame):
    shuffled = split_frame.drop(columns="split").sample(frac=1, random_state=7)
    again = split_by_lot(shuffled, seed=42).sort_index()
    assert np.array_equal(again["split"], split_frame["split"])


def test_seed_changes_the_assignment(split_frame):
    other = split_by_lot(split_frame.drop(columns="split"), seed=1)
    assert not np.array_equal(other["split"], split_frame["split"])


def test_split_requires_deduplicated_input(clean_frame):
    with pytest.raises(ValueError, match="deduplicate"):
        split_by_lot(clean_frame, seed=0)


def test_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        SplitFractions(train=0.9, val=0.2, calib=0.1, test=0.1)


# The guard itself has to be able to fail.
def test_guard_detects_a_lot_in_two_splits(split_frame):
    bad = split_frame.copy()
    lot = bad.loc[bad["split"] == "train", "lot_name"].iloc[0]
    bad.loc[bad.index[bad["lot_name"] == lot][0], "split"] = "test"
    with pytest.raises(LeakageError, match="lot"):
        assert_no_leakage(bad)


def test_guard_detects_a_map_in_two_splits(split_frame):
    bad = split_frame.copy()
    train_hash = bad.loc[bad["split"] == "train", "map_hash"].iloc[0]
    bad.loc[bad.index[bad["split"] == "test"][0], "map_hash"] = train_hash
    with pytest.raises(LeakageError, match="map"):
        assert_no_leakage(bad)


def test_guard_detects_donut_outside_ood_test(split_frame):
    bad = split_frame.copy()
    bad.loc[bad["label"] == OOD_CLASS, "split"] = "test"
    with pytest.raises(LeakageError, match="Donut"):
        assert_no_leakage(bad)


def test_guard_detects_training_on_a_donut_lot(split_frame):
    bad = split_frame.copy()
    lots = bad.loc[bad["label"] == OOD_CLASS, "lot_name"].unique()
    bad.loc[bad["lot_name"].isin(lots) & (bad["label"] != OOD_CLASS), "split"] = "train"
    with pytest.raises(LeakageError, match="Donut lot"):
        assert_no_leakage(bad)


def test_report_counts_match_the_frame(split_frame):
    report = split_report(split_frame)
    assert sum(sum(c.values()) for c in report["class_counts"].values()) == len(split_frame)
    assert report["lots_per_split"]["train"] == (
        split_frame.loc[split_frame["split"] == "train", "lot_name"].nunique()
    )
