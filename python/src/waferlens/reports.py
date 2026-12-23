"""Write JSON reports that always say where their numbers came from."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy
import pandas
import torch


def write_report(out: str | Path, name: str, payload: dict, data_source: str) -> Path:
    """Save ``payload`` as ``<out>/reports/<name>.json``.

    ``data_source`` is ``"wm811k"`` or ``"synthetic"``. Synthetic numbers are
    smoke-test output, never results.
    """
    if not data_source:
        raise ValueError("Every report needs a data_source")
    path = Path(out) / "reports" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "data_source": data_source,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
        },
        **payload,
    }
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path
