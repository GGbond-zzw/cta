import json
from pathlib import Path

SETTINGS = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
FACTOR_NAME = SETTINGS["name"]
PARAMETERS = SETTINGS["parameters"]

from china_cta.factors.cta_common import mapped_signal, scaled_carry


def build(inputs, params=None):
    q = {**PARAMETERS, **(params or {})}
    eligible = inputs["eligible"]
    raw = scaled_carry(inputs, q)
    return mapped_signal(raw, eligible, FACTOR_NAME, q["scale"])
