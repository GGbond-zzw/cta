import json
from pathlib import Path

SETTINGS = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
FACTOR_NAME = SETTINGS["name"]
PARAMETERS = SETTINGS["parameters"]

from copy import deepcopy
from china_cta.factors.panel_features import compute_features, evaluate, panel_frame, to_long
from china_cta.factors.schema import make_factor_table


def build(inputs, params=None):
    q = {**PARAMETERS, **(params or {})}
    features = compute_features(panel_frame(inputs["mining_panel"]))
    tree = deepcopy(SETTINGS["expression_tree"])
    tree["window"] = q["smoothing_window"]
    corr = tree["args"][0]
    corr["window"] = q["correlation_window"]
    corr["args"][0]["window"] = q["delta_window"]
    corr["args"][1]["window"] = q["volatility_mean_window"]
    raw = evaluate(tree, features) * SETTINGS["direction"]
    return make_factor_table(to_long(raw, factor_name=FACTOR_NAME), inputs["universe"],
                             factor_name=FACTOR_NAME, signal_scale=q["signal_scale"])
