"""Build this factor dynamically from its frozen original mining formula."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from china_cta.factors.mined_expression import build_expression

PARAMETERS = json.loads(
    Path(__file__).with_name("parameters.json").read_text(encoding="utf-8")
)
FACTOR_NAME = PARAMETERS["name"]
DIRECTION = PARAMETERS["direction"]
SIGNAL_SCALE = PARAMETERS["scale"]


def build(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the standard five-column table without reading a signal pack."""
    return build_expression(inputs, PARAMETERS)
