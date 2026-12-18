import json
from pathlib import Path

SETTINGS = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
FACTOR_NAME = SETTINGS["name"]
PARAMETERS = SETTINGS["parameters"]

from china_cta.factors.cta_common import mapped_signal


def build(inputs, params=None):
    q = {**PARAMETERS, **(params or {})}
    eligible = inputs["component_eligible"]
    price = inputs["close"]
    fast = q["f"]
    slow = 4 * fast
    spread = (price.ewm(span=fast, adjust=True, min_periods=fast).mean()
              - price.ewm(span=slow, adjust=True, min_periods=slow).mean())
    volatility = price.diff().rolling(q["v"]).std()
    volatility = volatility.where(volatility.gt(0))
    k = q["k"]
    raw = spread.shift(k)*(1/volatility-1/volatility.shift(k))
    return mapped_signal(raw, eligible, FACTOR_NAME, q["scale"])
