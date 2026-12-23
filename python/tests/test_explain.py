import json

from waferlens import explain


def test_explain_stage_writes_figure_and_audit(smoke_run):
    explain.main(["--out", str(smoke_run), "--per-class", "20", "--device", "cpu"])
    report = json.loads((smoke_run / "reports/shortcut_report.json").read_text())
    assert report["data_source"] == "synthetic"
    assert 0 <= report["spatial_retention"]
    assert report["gradcam_focus"]["Center"] > 0
    png = (smoke_run / "reports/gradcam.png").read_bytes()
    assert png.startswith(b"\x89PNG") and len(png) > 10_000
