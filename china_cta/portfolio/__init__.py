from __future__ import annotations
import math
from typing import Mapping
import pandas as pd
import numpy as np

def combine_sleeves(
    sleeve_signals: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    capital_share: float = 1.0,
) -> pd.DataFrame:
    """Turn per-sleeve signals into one signed capital exposure per product.

    A sleeve holds ``signal`` units of notional per instrument, spread evenly
    across the instruments it trades that day; the sleeve itself gets ``weight``
    of capital.  This mirrors the research engine's "mean of instrument returns"
    convention, which is what keeps the two layers comparable.
    """

    frame = sleeve_signals.loc[sleeve_signals["signal"].ne(0)].copy()
    if frame.empty:
        return pd.DataFrame(columns=["trading_date", "product", "exposure"])
    counts = (
        frame.groupby(["trading_date", "sleeve"], observed=True)["signal"]
        .size()
        .rename("sleeve_size")
        .reset_index()
    )
    frame = frame.merge(counts, on=["trading_date", "sleeve"], how="left")
    frame["weight"] = (
        frame["sleeve"].map(dict(weights)).fillna(0.0).astype(float)
        * capital_share
        * frame["signal"].astype(float)
        / frame["sleeve_size"].astype(float)
    )
    return (
        frame.groupby(["trading_date", "product"], observed=True)["weight"]
        .sum()
        .rename("exposure")
        .reset_index()
    )


def reserve_all_signal_slots(signals, eligible, members):
    keys = ['trading_date', 'instrument']
    result = signals.copy()
    if result.duplicated(keys+['sleeve']).any():
        raise ValueError('Duplicate factor slots')
    if 'model_signal' not in result:
        result['model_signal'] = result.signal
    expected = eligible[keys].drop_duplicates()
    dates = expected.trading_date.unique()
    audits = []
    retained = []
    for factor in members:
        part = result.loc[result.sleeve.eq(factor)].copy()
        grid = expected.copy()
        if factor == 'historical_skewness_252d':
            first = part.loc[np.isfinite(part.model_signal)].groupby('instrument').trading_date.min()
            grid = grid.loc[grid.trading_date.ge(grid.instrument.map(first))]
        slots = grid.merge(part[keys+['model_signal']], on=keys, how='left', indicator=True, validate='one_to_one')
        slots['status'] = np.select(
            [slots['_merge'].eq('left_only'), ~np.isfinite(slots.model_signal), slots.model_signal.eq(0)],
            ['missing_row', 'invalid_signal', 'zero_signal'], default='active_signal')
        slots['factor'] = factor
        audits.append(slots.drop(columns='_merge'))
        part = part.loc[~part.trading_date.isin(dates)].copy()
        included = result.loc[result.sleeve.eq(factor)].merge(grid, on=keys, how='inner', validate='one_to_one')
        active = slots.loc[slots.status.eq('active_signal')].groupby('trading_date').size()
        counts = slots.groupby('trading_date').size()
        fraction = included.trading_date.map(active).fillna(0)/included.trading_date.map(counts)
        included['signal'] = included.model_signal.where(np.isfinite(included.model_signal), 0)*fraction
        retained.extend([part, included])
    return pd.concat(retained, ignore_index=True), pd.concat(audits, ignore_index=True)



