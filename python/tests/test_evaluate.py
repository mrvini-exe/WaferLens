import json

from waferlens.constants import KNOWN_CLASSES


def read(out, name):
    return json.loads((out / "reports" / f"{name}.json").read_text())


def test_eval_report_covers_every_known_class(smoke_run):
    report = read(smoke_run, "eval_report")
    assert set(report["test"]["per_class"]) == set(KNOWN_CLASSES)
    assert report["data_source"] == "synthetic"
    assert report["test"]["macro_f1"] > 0.5  # the synthetic task is learnable


def test_calibration_report_compares_before_and_after(smoke_run):
    calibration = read(smoke_run, "eval_report")["calibration"]
    assert calibration["temperature"] > 0
    assert {"ece_before", "ece_after"} <= calibration.keys()


def test_ood_report_separates_none_from_defects(smoke_run):
    # "none" is most of the real test set, so the overall AUROC could look good
    # even if Donut were indistinguishable from the other defects.
    report = read(smoke_run, "ood_report")
    for score in ("energy", "max_softmax"):
        assert {"auroc", "auroc_vs_defects_only", "fpr_at_95_tpr"} <= report[score].keys()
    assert set(report["known_kept_per_class"]) == set(KNOWN_CLASSES)
    assert 0 <= report["donut_flagged"] <= 1


def test_thresholds_are_saved_for_export(smoke_run):
    saved = json.loads((smoke_run / "models/calibration.json").read_text())
    assert saved["temperature"] == read(smoke_run, "eval_report")["calibration"]["temperature"]
    assert saved["energy_threshold"] == read(smoke_run, "ood_report")["energy_threshold"]
