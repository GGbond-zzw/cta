"""Compare a new replay with the December 9 report account."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SEVEN_OUTPUT", ROOT / "results/replay"))
ACCOUNT = OUT / "accounts/equal_weight7"


def fingerprint(frame):
    # RQAlpha allocates transaction identifiers afresh in each process.
    frame = frame.drop(columns=["exec_id", "order_id"], errors="ignore")
    frame = frame.copy()
    for column in frame.select_dtypes("float"):
        frame[column] = frame[column].fillna(np.nan).round(9) + 0.0
    values = pd.util.hash_pandas_object(frame, index=True)
    return hashlib.sha256(values.to_numpy().tobytes()).hexdigest()


def test_report_metrics():
    expected = json.loads((ROOT / "tests/expected.json").read_text())
    result = json.loads((ACCOUNT / "complete.json").read_text())
    for key, value in expected.items():
        if isinstance(value, (float, int)):
            np.testing.assert_allclose(result[key], value, rtol=1e-10, atol=1e-10)
    assert len(result["annual"]) == len(expected["annual"])
    for row, reference in zip(result["annual"], expected["annual"]):
        for key, value in reference.items():
            np.testing.assert_allclose(row[key], value, rtol=1e-10, atol=1e-10)


def test_report_series():
    expected = json.loads((ROOT / "tests/fingerprints.json").read_text())
    for filename, digest in expected.items():
        path = OUT / filename if filename == "signals.parquet" else ACCOUNT / filename
        assert fingerprint(pd.read_parquet(path)) == digest, filename


def test_seven_packages():
    import sys
    sys.path.insert(0, str(ROOT))
    from china_cta.factors.qualified import BUILDERS, PARAMETERS, PACKAGES
    protocol = json.loads((ROOT / "config/seven.json").read_text(encoding="utf-8"))
    assert len(PACKAGES) == len(BUILDERS) == 7
    assert list(BUILDERS) == list(protocol["members"])
    assert PARAMETERS == protocol["members"]
    assert protocol["weights"] == {name: 1/7 for name in BUILDERS}
    for module in PACKAGES:
        directory = Path(module.__file__).parent
        assert directory.is_relative_to(ROOT)
        for filename in ("README.md", "parameters.json", "factor.py", "__init__.py"):
            assert (directory / filename).is_file()
    volume = PACKAGES[3].factor.SETTINGS
    tree = volume["expression_tree"]
    corr = tree["args"][0]
    assert [tree["window"], corr["window"], *(node["window"] for node in corr["args"])] == [55, 15, 30, 55]
    assert volume["direction"] == -1
