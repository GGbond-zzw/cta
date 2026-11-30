"""Frozen mined formulas: dynamic inputs, exact aggregated liquidity, no signal packs."""
import numpy as np
import pandas as pd
from china_cta.factors.panel_features import panel_frame, compute_features, evaluate, to_long
from china_cta.factors.schema import make_factor_table


def build_expression(inputs, params):
    panel = inputs.get('mining_panel')
    if panel is None:
        raise ValueError('mining_panel required: ratio-adjusted OHLC plus ALL real-contract aggregated volume/turnover/OI; dominant-only input cannot reproduce this factor')
    if panel.attrs.get('liquidity_scope') != 'all_real_contracts_aggregated':
        raise ValueError('mining_panel must declare all_real_contracts_aggregated liquidity_scope')
    if panel.attrs.get('adjust_type') != 'pre' or panel.attrs.get('adjust_method') != 'prev_close_ratio':
        raise ValueError('mining_panel must use pre/prev_close_ratio prices')
    frame = panel_frame(panel)
    if frame.duplicated(['trading_date','instrument']).any():
        raise ValueError('duplicate mining panel keys')
    required = ['close','high','low','volume','total_turnover','open_interest']
    if set(required)-set(frame):
        raise ValueError('mining_panel missing price/liquidity fields')
    universe = inputs['universe']
    active = universe.loc[universe.eligible, ['trading_date','instrument']].copy()
    active['trading_date'] = pd.to_datetime(active.trading_date)
    available = frame[['trading_date','instrument']]
    if active.merge(available,how='left',indicator=True,on=['trading_date','instrument'])._merge.eq('left_only').any():
        raise ValueError('mining_panel does not cover current universe: refresh aggregated inputs before building signals')
    # Recompute on each call: append/update must never reuse stale feature attrs.
    features = compute_features(frame)
    raw = evaluate(params['expression_tree'], features) * params['direction']
    table = make_factor_table(to_long(raw, factor_name=params['name']), universe,
                              factor_name=params['name'], signal_scale=params['scale'])
    table.attrs.update(computation='frozen_formula_dynamic_panel',liquidity_scope='all_real_contracts_aggregated',
                       direction=params['direction'],original_factor_name=params['original_factor_name'])
    return table
