import numpy as np
import pandas as pd

from waferlens.data.dedup import deduplicate, hash_wafer_map


def frame(*rows):
    return pd.DataFrame(
        {
            "wafer_map": [r[0] for r in rows],
            "lot_name": [r[1] for r in rows],
            "wafer_index": range(len(rows)),
            "label": [r[2] for r in rows],
        }
    )


A = np.array([[0, 1], [2, 1]], np.uint8)
B = np.array([[1, 1], [2, 1]], np.uint8)
C = np.array([[1, 1], [1, 1]], np.uint8)


def test_hash_depends_on_content_only():
    assert hash_wafer_map(A) == hash_wafer_map(A.copy())
    assert hash_wafer_map(A) != hash_wafer_map(B)
    assert hash_wafer_map(A) == hash_wafer_map(A.astype(np.int64))
    # A transposed view has a different memory order but equal values.
    assert hash_wafer_map(np.asfortranarray(A)) == hash_wafer_map(A)


def test_hash_distinguishes_shapes_with_equal_bytes():
    flat = np.ones(12, np.uint8)
    assert hash_wafer_map(flat.reshape(3, 4)) != hash_wafer_map(flat.reshape(4, 3))


def test_duplicates_across_lots_keep_the_first():
    out, report = deduplicate(frame((A, "lot1", "none"), (B, "lot1", "Loc"), (A, "lot2", "none")))
    assert list(out["lot_name"]) == ["lot1", "lot1"]
    assert report.duplicates_removed == 1
    assert report.conflicting_removed == 0


def test_conflicting_labels_drop_the_whole_group():
    out, report = deduplicate(frame((A, "lot1", "Loc"), (A, "lot2", "Scratch"), (B, "lot3", "none")))
    assert list(out["label"]) == ["none"]
    assert report.conflicting_removed == 2
    assert report.duplicates_removed == 0


def test_maps_that_the_model_cannot_tell_apart_are_duplicates():
    # Downsampling 200 -> 64 skips most dies, so different native maps can
    # become the same network input.
    a = np.ones((200, 200), np.uint8)
    b = a.copy()
    b[0, 0] = 2  # row 0 is never sampled
    assert hash_wafer_map(a) != hash_wafer_map(b)
    out, report = deduplicate(frame((a, "lot1", "none"), (b, "lot2", "none")))
    assert len(out) == 1 and report.duplicates_removed == 1


def test_donut_lots_are_remembered_when_their_donut_wafer_is_dropped():
    out, _ = deduplicate(
        frame((A, "lot1", "Donut"), (A, "lot2", "Donut"), (B, "lot2", "none"), (C, "lot3", "none"))
    )
    assert dict(zip(out["lot_name"], out["donut_lot"])) == {"lot1": True, "lot2": True, "lot3": False}


def test_synthetic_frame_contains_and_loses_its_duplicates(clean_frame):
    out, report = deduplicate(clean_frame)
    assert report.duplicates_removed > 0
    assert report.input_rows == len(clean_frame)
    assert report.output_rows == len(out) == out["map_hash"].nunique()
