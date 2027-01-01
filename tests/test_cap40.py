from pathlib import Path
import ast
import copy
import runpy

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY
MODULE = runpy.run_path(str(STUDY/'scripts/70_native_backtest.py'))


def warm_frame(index, volatility=.0001):
    return pd.DataFrame({'net_return':np.where(np.arange(len(index)) % 2, volatility, -volatility)}, index=index)


def test_warm_protected_cap_and_no_increase():
    index = pd.bdate_range('2012-01-01', periods=5)
    records = [dict(trading_date=stamp, raw_leverage=value, no_increase=blocked)
               for stamp, value, blocked in zip(index, [20, 20, 20, 0, 20], [False, False, True, True, False])]
    result = MODULE['cap20_warm_multiplier'](records)
    assert records[2]['raw_leverage'] == 10
    assert result.iloc[2] <= 10 and result.iloc[3] == 0
    assert result.ge(0).all() and result.le(20).all()


def test_final_cap_allows40():
    index = pd.bdate_range('2012-01-01', periods=260)
    raw = pd.Series(20., index=index)
    raw.iloc[-1] = 5.
    warm_index = pd.bdate_range(end=index[-1], periods=len(index)+260)
    final = MODULE['cap40_calibrated_multiplier'](warm_frame(warm_index), raw, .1, [])
    assert final.iloc[-2] == 40
    assert final.iloc[-1] == 25
    assert final.le(40).all()


def test_existing_calibration_when_cap_not_binding():
    from china_cta.risk import calibrate
    index = pd.bdate_range('2012-01-01', periods=320)
    raw = pd.Series(np.linspace(1, 5, len(index)), index=index)
    warm = warm_frame(index, .01)
    blocked = [index[20], index[290]]
    expected = calibrate(warm, raw, .1, no_increase_dates=blocked, final_smoothing=15, decrease_span=3)
    actual = MODULE['cap40_calibrated_multiplier'](warm, raw, .1, blocked)
    pd.testing.assert_series_equal(expected, actual, check_exact=True)


def test_final_protected_does_not_increase_and_keeps_zero():
    index = pd.bdate_range('2012-01-01', periods=260)
    raw = pd.Series(20., index=index)
    raw.iloc[-2:] = [10, 0]
    final = MODULE['cap40_calibrated_multiplier'](warm_frame(index), raw, .1, index[-2:])
    assert final.iloc[-2] <= 10 and final.iloc[-1] == 0


def test_calibration_prefix_and_future_perturbation():
    index = pd.bdate_range('2012-01-01', periods=400)
    raw = pd.Series(np.linspace(2, 20, len(index)), index=index)
    warm = warm_frame(index, .006)
    full = MODULE['cap40_calibrated_multiplier'](warm, raw, .1, [])
    prefix = MODULE['cap40_calibrated_multiplier'](warm.iloc[:330], raw.iloc[:330], .1, [])
    pd.testing.assert_series_equal(prefix, full.iloc[:330], check_exact=True)
    warm.iloc[330:, 0] *= 99
    changed = MODULE['cap40_calibrated_multiplier'](warm, raw, .1, [])
    pd.testing.assert_series_equal(changed.iloc[:330], prefix, check_exact=True)


def test_warm_multiplier_prefix():
    index = pd.bdate_range('2012-01-01', periods=10)
    records = [dict(trading_date=stamp, raw_leverage=float(position*3), no_increase=False)
               for position, stamp in enumerate(index)]
    full = MODULE['cap20_warm_multiplier'](copy.deepcopy(records))
    prefix = MODULE['cap20_warm_multiplier'](copy.deepcopy(records[:7]))
    pd.testing.assert_series_equal(prefix, full.iloc[:7], check_exact=True)


