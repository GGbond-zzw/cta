from types import SimpleNamespace
import json

import pandas as pd
import pytest

from china_cta.formal_backtest.minute_execution import (
    MinuteExecutionPolicy, OpeningWindowExecutor, minute_liquidity, plan_slice,
    RQDataOpeningWindows,
    OutstandingOrder, opening_budget,
    exceptional_window_price,
)


def test_opening_mean_executor_adverse_ticks_and_missing_tick():
    from china_cta.formal_backtest.minute_execution import OpeningMeanExecutor
    actual = {'A2005': 2}
    submitted = []
    stamp = pd.Timestamp('2020-01-02 09:15')
    def submit(contract, planned, allowed, price, timestamp):
        submitted.append((allowed, price))
        actual[contract] = actual.get(contract, 0)+allowed
        return allowed
    executor = OpeningMeanExecutor(lambda contract, date: (100., stamp), {'A2005': 2}, 1)
    executor.execute('2020-01-02', {'A2005': -3}, lambda: actual.copy(), submit)
    assert submitted == [(-2, 98.), (-3, 98.)]
    executor.execute('2020-01-03', {'A2005': 1}, lambda: actual.copy(), submit)
    assert submitted[-2:] == [(3, 102.), (1, 102.)]
    assert all(row['reference_price'] == 100 for row in executor.audit)
    missing = OpeningMeanExecutor(lambda contract, date: (100., stamp), slippage_ticks=1)
    with pytest.raises(ValueError, match='tick size'):
        missing.execute('2020-01-04', {}, lambda: actual.copy(), submit)


def test_opening_mean_is_arithmetic_includes_first_and_ignores_volume():
    from china_cta.formal_backtest.minute_execution import opening_close_mean
    dates = pd.date_range('2020-01-02 21:01', periods=16, freq='min')
    frame = pd.DataFrame(dict(datetime=dates, close=list(range(100, 116)), volume=[0]*16))
    value, stamp = opening_close_mean(frame, [[str(dates[0]), str(dates[-1])]])
    assert value == 107 and stamp == dates[14]
    frame.loc[15, 'close'] = 1000000
    assert opening_close_mean(frame, [[str(dates[0]), str(dates[-1])]])[0] == 107
    with pytest.raises(ValueError):
        opening_close_mean(frame.drop(2), [[str(dates[0]), str(dates[-1])]])


def test_opening_mean_executor_closes_before_reversal_and_has_no_volume_gate():
    from china_cta.formal_backtest.minute_execution import OpeningMeanExecutor
    actual = {'A2005': 100}
    submitted = []
    def submit(contract, planned, allowed, price, stamp):
        actual[contract] = actual.get(contract, 0)+allowed
        submitted.append((contract, allowed, price))
        return allowed
    executor = OpeningMeanExecutor(lambda contract, date:(107., pd.Timestamp('2020-01-02 21:15')))
    executor.execute(pd.Timestamp('2020-01-03'), {'A2005': -50}, lambda:actual, submit)
    assert submitted == [('A2005', -100, 107.), ('A2005', -50, 107.)]
    assert actual['A2005'] == -50


def test_opening_mean_executor_does_not_spend_next_morning_close_before_night_open():
    from china_cta.formal_backtest.minute_execution import OpeningMeanExecutor
    actual = {'C2005': 10}
    submitted = []
    def prices(contract, date):
        return 100., pd.Timestamp('2020-01-02 21:15' if contract == 'AU2006' else '2020-01-03 09:15')
    def submit(contract, planned, allowed, price, stamp):
        actual[contract] = actual.get(contract, 0)+allowed
        submitted.append(contract)
        return allowed
    OpeningMeanExecutor(prices).execute(pd.Timestamp('2020-01-03'), {'AU2006': 10}, lambda:actual, submit)
    assert submitted == ['AU2006', 'C2005']


@pytest.mark.parametrize('turnover',[0.,float('nan'),1e12])
@pytest.mark.parametrize('side',[1,-1])
def test_minute_close_price_ignores_turnover_and_keeps_cap_and_slippage(turnover,side):
    bar = window([11]).iloc[0].copy()
    bar['high'],bar['low'],bar['close'],bar['total_turnover'] = 2510.,2490.,2505.,turnover
    policy = MinuteExecutionPolicy(price_method='minute_close',participation_rate=.5,exclude_unverified_first_minute=False)
    assert minute_liquidity(bar,10,1,side,policy) == (5,2505.+side,'minute_close')


def test_minute_close_does_not_force_fill_bad_data_or_special_flags():
    data = window([10]*30)
    data['total_turnover'] = float('nan')
    data['special_settlement'] = True
    data.loc[data.index[2],'volume'] = float('nan')
    data.loc[data.index[3],'close'] = float('nan')
    policy = MinuteExecutionPolicy(price_method='minute_close',window_minutes=15,participation_rate=.5,continue_until_complete=True,exclude_unverified_first_minute=False)
    result = replay(data,policy,target=100)
    assert result.filled.abs().le(5).all()
    assert result.loc[result.datetime.isin(data.index[[2,3]]),'filled'].eq(0).all()
    assert not result.special_settlement.any()
    assert not result.liquidity_cap_overridden.any()
    assert result.remaining.iloc[-1] == 0


def test_minute_close_disallows_legacy_exception_policy():
    with pytest.raises(ValueError,match='forbids'):
        MinuteExecutionPolicy(price_method='minute_close',quality_error_settlement=True)


def test_invalid_ohlc_cannot_replace_known_risk_mark():
    data = window([0]*15)
    data.loc[data.index[5],'close'] = 1e9
    provider = SimpleNamespace(get=lambda contract,date:data,
        multipliers=pd.Series({'MA2505':10}),tick_sizes={'MA2505':1},
        reference_notionals=lambda contracts,date:{contract:25000. for contract in contracts})
    executor = OpeningWindowExecutor(provider,MinuteExecutionPolicy(price_method='minute_close',window_minutes=15))
    executor.execute('2025-01-02',{'MA2505':2},lambda:{'MA2505':1},lambda *args:0)
    invalid = pd.DataFrame(executor.audit).loc[lambda frame:frame.datetime.eq(data.index[5])].iloc[0]
    assert invalid.reason == 'invalid_minute_ohlcv'
    marks = pd.DataFrame(executor.actual_risk_positions)
    stale = marks.loc[marks.datetime.eq(data.index[5])].iloc[0]
    assert stale.unit_notional == 25000.
    assert stale.price_known_at == str(data.index[4])
    assert not stale.valuation_is_current_minute


def test_fully_closed_product_emits_explicit_zero_risk_snapshot():
    data = window([100]*15)
    provider = SimpleNamespace(get=lambda contract,date:data,
        multipliers=pd.Series({'MA2505':10}),tick_sizes={'MA2505':1},
        reference_notionals=lambda contracts,date:{contract:25000. for contract in contracts})
    actual = {'MA2505':1}
    def submit(contract,planned,allowed,price,stamp):
        actual[contract] += allowed
        return allowed
    executor = OpeningWindowExecutor(provider,MinuteExecutionPolicy(price_method='minute_close',window_minutes=15,participation_rate=.5,continue_until_complete=True,exclude_unverified_first_minute=False))
    executor.execute('2025-01-02',{},lambda:actual.copy(),submit)
    final = pd.DataFrame(executor.risk_audit).iloc[-1]
    assert final.actual_gross_notional == 0
    assert final.actual_signed_notional == 0
    assert not final.actual_product_outside_target
    assert final.actual_contract_quantities_match_target


@pytest.mark.parametrize('allowlisted',[False,True])
def test_only_allowlisted_close_sessions_force_settle_and_keep_real_marks(tmp_path,allowlisted):
    date = pd.Timestamp('2025-01-02')
    frame = window([0]*30,prices=list(range(2400,2430))).reset_index(names='datetime')
    frame['trading_date'] = date
    frame['order_book_id'] = 'MA2505'
    key = 'MA2505_20250102'
    frame.to_parquet(tmp_path/(key+'.parquet'),index=False)
    (tmp_path/(key+'_sessions.json')).write_text(json.dumps([['2025-01-02 09:01','2025-01-02 09:30']]))
    policy = MinuteExecutionPolicy(price_method='minute_close',window_minutes=15,participation_rate=.5,
        continue_until_complete=True,quality_exception_sessions=('MA2505|2025-01-02',) if allowlisted else ())
    provider = RQDataOpeningWindows(pd.DataFrame([dict(trading_date=date,order_book_id='MA2505',prev_close=2400,limit_up=3000,limit_down=2000)]),pd.DataFrame([dict(order_book_id='MA2505',contract_multiplier=10)]),{'MA2505':1},policy,tmp_path)
    actual = {}
    def submit(contract,planned,allowed,price,stamp):
        actual[contract] = actual.get(contract,0)+allowed
        return allowed
    executor = OpeningWindowExecutor(provider,policy)
    executor.execute(date,{'MA2505':100},lambda:actual.copy(),submit)
    log = pd.DataFrame(executor.audit)
    if allowlisted:
        assert actual['MA2505'] == 100
        fill = log.loc[log.filled.ne(0)].iloc[0]
        assert fill.datetime == pd.Timestamp('2025-01-02 09:15')
        assert fill.execution_price == 2407.
        assert fill.special_settlement
        assert fill.liquidity_cap_overridden
        risk = pd.DataFrame(executor.actual_risk_positions).iloc[-1]
        assert risk.unit_notional == 2414.*10
        assert risk.unit_notional != fill.execution_price*10
    else:
        assert actual.get('MA2505',0) == 0
        assert not log.special_settlement.any()


def test_fifteen_minute_half_volume_continues_until_target_complete():
    policy = MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True,exclude_unverified_first_minute=False)
    result = replay(window([10]*30),policy,target=100)
    assert result.filled.le(5).all()
    assert result.remaining.iloc[-1] == 0
    assert result.extended_execution.any()
    assert result.datetime.max() > pd.Timestamp('2025-01-02 09:15')
    assert result.filled.sum() == 100


@pytest.mark.parametrize('target,extension_reads', [(10,0),(100,1)])
def test_lazy_opening_reads_extension_only_when_unfinished(target, extension_reads):
    frame = window([10]*30)
    reads = []
    provider = SimpleNamespace(
        get_opening=lambda contract,date:frame.iloc[:15],
        get=lambda contract,date:reads.append(contract) or frame,
        multipliers=pd.Series({'MA2505':10}),tick_sizes={'MA2505':1},
        reference_notionals=lambda contracts,date:{contract:25000. for contract in contracts})
    actual = {}
    def submit(contract,planned,allowed,price,stamp):
        actual[contract] = actual.get(contract,0)+allowed
        return allowed
    policy = MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True,exclude_unverified_first_minute=False)
    executor = OpeningWindowExecutor(provider,policy)
    executor.execute('2025-01-02',{'MA2505':target},lambda:actual.copy(),submit)
    assert len(reads) == extension_reads
    pd.testing.assert_frame_equal(pd.DataFrame(executor.audit), replay(frame,policy,target=target))


def test_opening_only_cache_read_does_not_load_remaining_rows(tmp_path, monkeypatch):
    date = pd.Timestamp('2025-01-02')
    frame = window([10]*30).reset_index(names='datetime')
    frame['trading_date'] = date
    frame['order_book_id'] = 'MA2505'
    key = 'MA2505_20250102'
    frame.to_parquet(tmp_path/(key+'.parquet'),index=False)
    (tmp_path/(key+'_sessions.json')).write_text(json.dumps([['2025-01-02 09:01','2025-01-02 09:30']]))
    provider = RQDataOpeningWindows(pd.DataFrame([dict(trading_date=date,order_book_id='MA2505',prev_close=2500,limit_up=3000,limit_down=2000)]),pd.DataFrame([dict(order_book_id='MA2505',contract_multiplier=10)]),{'MA2505':1},MinuteExecutionPolicy(window_minutes=15,continue_until_complete=True),tmp_path)
    original = pd.read_parquet
    calls = []
    def tracked(path, **kwargs):
        result = original(path, **kwargs)
        calls.append((kwargs,len(result)))
        return result
    monkeypatch.setattr(pd,'read_parquet',tracked)
    assert len(provider.get_opening('MA2505',date)) == 15
    assert calls[0][0]['filters']
    assert calls[0][1] == 15
    assert (tmp_path/(key+'_opening15.parquet')).exists()


def test_lazy_windows_preserve_order_when_contract_sessions_differ():
    early = window([10]*30)
    late = window([10]*30)
    late.index = late.index+pd.Timedelta(hours=1)
    frames = {'MA2505':early,'MA2509':late}
    policy = MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True,exclude_unverified_first_minute=False)
    logs = []
    for lazy in [False,True]:
        provider = SimpleNamespace(get=lambda contract,date:frames[contract],
            multipliers=pd.Series({'MA2505':10,'MA2509':10}),tick_sizes={'MA2505':1,'MA2509':1},
            reference_notionals=lambda contracts,date:{contract:25000. for contract in contracts})
        if lazy:
            provider.get_opening = lambda contract,date:frames[contract].iloc[:15]
        actual = {}
        def submit(contract,planned,allowed,price,stamp):
            actual[contract] = actual.get(contract,0)+allowed
            return allowed
        executor = OpeningWindowExecutor(provider,policy)
        executor.execute('2025-01-02',{'MA2505':100,'MA2509':100},lambda:actual.copy(),submit)
        assert actual == {'MA2505':100,'MA2509':100}
        logs.append(pd.DataFrame(executor.audit))
    pd.testing.assert_frame_equal(*logs)


def test_extension_cannot_force_fill_zero_liquidity():
    policy = MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True)
    result = replay(window([0]*20),policy,target=100)
    assert result.filled.eq(0).all()
    assert result.remaining.iloc[-1] == 100


def test_special_price_is_vwap_when_valid_and_explicit_proxy_without_turnover():
    frame = window([10]*15,prices=list(range(2400,2415)))
    price,method = exceptional_window_price(frame,10)
    assert price == pytest.approx(2407)
    assert method == 'first_window_turnover_vwap'
    frame['total_turnover'] = 0.
    assert exceptional_window_price(frame,10) == (2407.,'volume_weighted_minute_close_proxy')
    frame['close'] = float('nan')
    with pytest.raises(ValueError,match='No valid'):
        exceptional_window_price(frame,10)


def test_bad_cached_first_window_full_settlement_is_flagged_and_delayed(tmp_path):
    date = pd.Timestamp('2025-01-02')
    frame = window([10]*30).reset_index(names='datetime')
    frame['trading_date'] = date
    frame['order_book_id'] = 'MA2505'
    frame['total_turnover'] = 0.
    key = 'MA2505_20250102'
    frame.to_parquet(tmp_path/(key+'.parquet'),index=False)
    (tmp_path/(key+'_sessions.json')).write_text(json.dumps([['2025-01-02 09:01','2025-01-02 09:30']]))
    policy = MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True,quality_error_settlement=True)
    provider = RQDataOpeningWindows(pd.DataFrame([dict(trading_date=date,order_book_id='MA2505',prev_close=2500,limit_up=3000,limit_down=2000)]),pd.DataFrame([dict(order_book_id='MA2505',contract_multiplier=10)]),{'MA2505':1},policy,tmp_path)
    actual = {}
    def submit(contract,planned,allowed,price,stamp):
        actual[contract] = actual.get(contract,0)+allowed
        return allowed
    executor = OpeningWindowExecutor(provider,policy)
    executor.execute(date,{'MA2505':100},lambda:actual.copy(),submit)
    log = pd.DataFrame(executor.audit)
    assert actual['MA2505'] == 100
    assert log.datetime.min() == pd.Timestamp('2025-01-02 09:15')
    assert log.special_settlement.all()
    assert log.liquidity_cap_overridden.all()
    assert log.special_price_method.eq('volume_weighted_minute_close_proxy').all()
    assert executor.completion_audit[0]['complete']


def test_later_quality_fault_uses_only_known_first_fifteen_price():
    frame = window([10]*30)
    frame.loc[frame.index[16],'total_turnover'] = 0.
    policy = MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True,quality_error_settlement=True,exclude_unverified_first_minute=False)
    result = replay(frame,policy,target=100)
    special = result.loc[result.special_settlement]
    assert not special.empty
    assert special.special_price_asof.iloc[0] == str(frame.index[14])
    assert special.execution_price.iloc[0] == 2500.
    assert result.remaining.iloc[-1] == 0


def test_extended_roll_releases_old_actual_positions_before_new_opening():
    old,new = window([2]*40),window([10000]*40)
    provider = SimpleNamespace(get=lambda contract,date:old if contract=='MA2501' else new,
        multipliers=pd.Series({'MA2501':10,'MA2505':10}),tick_sizes={'MA2501':1,'MA2505':1},
        reference_notionals=lambda contracts,date:{key:25000. for key in contracts})
    actual = {'MA2501':20}
    def submit(contract,planned,allowed,price,stamp):
        actual[contract] = actual.get(contract,0)+allowed
        return allowed
    executor = OpeningWindowExecutor(provider,MinuteExecutionPolicy(window_minutes=15,participation_rate=.5,continue_until_complete=True,exclude_unverified_first_minute=False))
    executor.execute('2025-01-02',{'MA2505':20},lambda:actual.copy(),submit)
    assert actual == {'MA2501':0,'MA2505':20}
    assert all(row['complete'] for row in executor.completion_audit)
    assert any(row['extended_execution'] and row['filled'] for row in executor.audit)


def window(volumes, prices=None):
    prices = prices or [2500] * len(volumes)
    return pd.DataFrame([
        dict(open=price, high=price, low=price, close=price, volume=volume,
             total_turnover=volume*price*10, limit_up=3000, limit_down=2000,
             first_minute=number == 0, minute_number=number)
        for number, (volume, price) in enumerate(zip(volumes, prices))
    ], index=pd.date_range('2025-01-02 09:01', periods=len(volumes), freq='min'))


def replay(frame, policy, target=500, actual=0):
    provider = SimpleNamespace(
        get=lambda contract, date: frame, multipliers=pd.Series({'MA2505': 10}),
        tick_sizes={'MA2505': 1},
        reference_notionals=lambda contracts,date: {key:25000. for key in contracts},
    )
    positions = {'MA2505': actual}
    def submit(contract, submitted, allowed, price, stamp):
        positions[contract] += allowed
        return allowed
    executor = OpeningWindowExecutor(provider, policy)
    executor.execute('2025-01-02', {'MA2505': target}, lambda: positions.copy(), submit)
    return pd.DataFrame(executor.audit)


def test_document_500_lot_example():
    frame = window([300, 600, 250, 0, 900, 800, 700, 600, 720, 400])
    result = replay(frame, MinuteExecutionPolicy(participation_rate=.1, exclude_unverified_first_minute=False))
    assert result.submitted.tolist() == [50, 53, 53, 56, 66, 66, 65, 65, 68, 67]
    assert result.filled.tolist() == [30, 53, 25, 0, 66, 66, 65, 60, 68, 40]
    assert result.filled.sum() == 473
    assert result.remaining.iloc[-1] == 27


def test_current_volume_does_not_change_current_order():
    policy = MinuteExecutionPolicy(exclude_unverified_first_minute=False)
    original = window([20] * 10)
    modified = original.copy()
    modified.loc[modified.index[3], ['volume', 'total_turnover']] *= 100
    left, right = replay(original, policy), replay(modified, policy)
    pd.testing.assert_frame_equal(left.iloc[:3], right.iloc[:3])
    assert left.submitted.iloc[3] == right.submitted.iloc[3]
    assert left.filled.iloc[3] != right.filled.iloc[3]


def test_future_bars_do_not_change_prefix():
    original = window([200] * 10)
    modified = original.copy()
    modified.iloc[5:, modified.columns.get_loc('volume')] *= 10
    modified.iloc[5:, modified.columns.get_loc('total_turnover')] *= 10
    pd.testing.assert_frame_equal(replay(original, MinuteExecutionPolicy()).iloc[:5], replay(modified, MinuteExecutionPolicy()).iloc[:5])


def test_floor_not_round():
    bar = window([326]).iloc[0]
    capacity, price, reason = minute_liquidity(bar, 10, 1, 1, MinuteExecutionPolicy(exclude_unverified_first_minute=False))
    assert capacity == 81
    assert price == 2501


def test_zero_volume_no_price_fill():
    assert minute_liquidity(window([0]).iloc[0], 10, 1, 1, MinuteExecutionPolicy())[:2] == (0, None)


@pytest.mark.parametrize('field', ['volume', 'close', 'total_turnover'])
def test_missing_minute_fails(field):
    bar = window([100]).iloc[0].copy()
    bar[field] = float('nan')
    with pytest.raises(ValueError, match='Missing/nonfinite'):
        minute_liquidity(bar, 10, 1, 1, MinuteExecutionPolicy())


def test_turnover_unit_mismatch_fails():
    bar = window([100]).iloc[0].copy()
    with pytest.raises(ValueError, match='units'):
        minute_liquidity(bar, 20, 1, 1, MinuteExecutionPolicy())


def test_positive_volume_zero_turnover_is_data_fault():
    bar = window([10]).iloc[0].copy()
    bar['total_turnover'] = 0
    with pytest.raises(ValueError, match='VWAP unavailable'):
        minute_liquidity(bar, 10, 1, 1, MinuteExecutionPolicy())


def test_first_minute_is_not_treated_as_pure_continuous_volume():
    result = replay(window([1000] * 10), MinuteExecutionPolicy())
    assert result.filled.iloc[0] == 0
    assert result.reason.iloc[0] == 'auction_unverified_first_minute_excluded'


def test_close_before_reversal():
    assert plan_slice(5, -500, 10) == -5
    assert plan_slice(-5, 500, 10) == 5


def test_sealed_limit_zero_fill_stress():
    bar = window([100]).iloc[0].copy()
    bar['limit_up'] = 2500
    assert minute_liquidity(bar, 10, 1, -1, MinuteExecutionPolicy(exclude_unverified_first_minute=False))[0] == 0


def test_latest_target_replaces_stale_remaining():
    first = replay(window([10]*10), MinuteExecutionPolicy(), target=500)
    second = replay(window([1000]*10), MinuteExecutionPolicy(), target=0, actual=int(first.after.iloc[-1]))
    assert second.target.eq(0).all()
    assert second.after.iloc[-1] == 0


def test_roll_does_not_open_new_while_old_contract_remains():
    frame = window([0]*10)
    provider = SimpleNamespace(get=lambda contract, date: frame,
        multipliers=pd.Series({'MA2501': 10, 'MA2505': 10}),
        tick_sizes={'MA2501': 1, 'MA2505': 1},
        reference_notionals=lambda contracts,date:{key:25000. for key in contracts})
    executor = OpeningWindowExecutor(provider, MinuteExecutionPolicy())
    executor.execute('2025-01-02', {'MA2505': 20}, lambda: {'MA2501': 20}, lambda *args: 0)
    new = pd.DataFrame(executor.audit).query("order_book_id == 'MA2505'")
    assert new.submitted.eq(0).all()


@pytest.mark.parametrize('date,start', [('2022-05-12','2022-05-11 21:01'),('2024-10-08','2024-10-08 09:01')])
def test_provider_uses_dated_official_sessions_not_guessed_night(date, start, tmp_path):
    frame = window([100]*15)
    frame.index = pd.date_range(start, periods=15, freq='min')
    frame = frame.reset_index(names='datetime')
    frame['trading_date'] = pd.Timestamp(date)
    frame['order_book_id'] = 'MA2505'
    key = 'MA2505_'+pd.Timestamp(date).strftime('%Y%m%d')
    frame.to_parquet(tmp_path/(key+'.parquet'),index=False)
    (tmp_path/(key+'_sessions.json')).write_text(json.dumps([[start,str(frame.datetime.iloc[-1])]]))
    provider = RQDataOpeningWindows(
        pd.DataFrame([dict(trading_date=pd.Timestamp(date),order_book_id='MA2505',limit_up=3000,limit_down=2000)]),
        pd.DataFrame([dict(order_book_id='MA2505',contract_multiplier=10)]),
        {'MA2505':1},MinuteExecutionPolicy(),tmp_path)
    result = provider.get('MA2505',date)
    assert result.index[0] == pd.Timestamp(start)
    assert len(result) == 10
    frame.drop(index=3).to_parquet(tmp_path/(key+'.parquet'),index=False)
    with pytest.raises(ValueError,match='Missing opening minutes'):
        provider.get('MA2505',date)


@pytest.mark.parametrize('closed,expected', [(100,100),(30,30),(0,0)])
@pytest.mark.parametrize('sign', [1,-1])
def test_document_roll_allocation_table(closed, expected, sign):
    allowance = opening_budget('MA2505', {'MA2505':sign*100},
        {'MA2501':sign*(100-closed)}, {'MA2501':1.,'MA2505':1.})
    assert allowance['max_open_lots'] == expected


def test_pending_cancel_still_reserves_eight_lots():
    units = {'MA2501':1.,'MA2505':1.}
    actual = {'MA2501':70,'MA2505':10}
    pending = [OutstandingOrder('MA2505',8)]
    assert opening_budget('MA2505',{'MA2505':100},actual,units,pending)['max_open_lots'] == 12
    assert opening_budget('MA2505',{'MA2505':100},actual,units,[])['max_open_lots'] == 20


def test_different_contract_values_are_not_counted_as_equal_lots():
    allowance = opening_budget('MA2505',{'MA2505':100}, {'MA2501':70,'MA2505':10},
        {'MA2501':2.,'MA2505':3.}, [OutstandingOrder('MA2505',8)])
    assert allowance['available_notional'] == 106
    assert allowance['max_open_lots'] == 35


def test_pending_old_close_does_not_release_budget():
    allowance = opening_budget('MA2505',{'MA2505':100},{'MA2501':100},
        {'MA2501':1.,'MA2505':1.},[OutstandingOrder('MA2501',-30,'CLOSE')])
    assert allowance['max_open_lots'] == 0


def test_excess_old_position_and_reverse_direction_block_opening():
    units = {'MA2501':1.,'MA2505':1.}
    assert opening_budget('MA2505',{'MA2505':100},{'MA2501':120},units)['max_open_lots'] == 0
    assert opening_budget('MA2505',{'MA2505':-100},{'MA2501':10},units)['max_open_lots'] == 0


def roll_replay(minutes=10, old_volume=120, old_quantity=100, target=100):
    old, new = window([old_volume]*minutes), window([10000]*minutes)
    provider = SimpleNamespace(get=lambda contract,date:old if contract == 'MA2501' else new,
        multipliers=pd.Series({'MA2501':10,'MA2505':10}),tick_sizes={'MA2501':1,'MA2505':1},
        reference_notionals=lambda contracts,date:{key:25000. for key in contracts})
    actual = {'MA2501':old_quantity}
    def submit(contract, planned, allowed, price, stamp):
        actual[contract] = actual.get(contract,0)+allowed
        return allowed
    executor = OpeningWindowExecutor(provider,MinuteExecutionPolicy(window_minutes=minutes,exclude_unverified_first_minute=False))
    executor.execute('2025-01-02',{'MA2505':target},lambda:actual.copy(),submit)
    return executor


@pytest.mark.parametrize('minutes',[5,10,15])
def test_partial_roll_allows_new_while_old_remains_and_never_duplicates_budget(minutes):
    executor = roll_replay(minutes=minutes)
    log = pd.DataFrame(executor.audit)
    opening = log.query("order_book_id == 'MA2505'")
    assert opening.submitted.iloc[0] == 0
    assert opening.submitted.iloc[1] > 0
    assert opening.actual_gross_before.iloc[1] < 2_500_000
    assert opening.potential_notional_after_submission.le(2_500_000+1e-6).all()
    risk = pd.DataFrame(executor.risk_audit)
    assert risk.gross_excess_over_budget.eq(0).all()
    positions = pd.DataFrame(executor.actual_risk_positions)
    assert positions.query("order_book_id == 'MA2501'").in_actual_risk_book.all()
    assert not risk.actual_contract_quantities_match_target.all()


def test_zero_fill_keeps_old_position_visible_to_actual_risk():
    executor = roll_replay(old_volume=0)
    positions = pd.DataFrame(executor.actual_risk_positions)
    risk = pd.DataFrame(executor.risk_audit)
    assert positions.order_book_id.eq('MA2501').all()
    assert positions.quantity.eq(100).all()
    assert risk.residual_old_contracts.eq(1).all()
    assert risk.actual_gross_notional.eq(2_500_000).all()
    assert not risk.actual_contract_quantities_match_target.any()


def test_two_new_orders_share_one_product_room():
    units = {'MA2501':1.,'MA2505':1.,'MA2509':1.}
    actual, targets = {'MA2501':195},{'MA2505':100,'MA2509':100}
    first = opening_budget('MA2505',targets,actual,units)
    assert first['max_open_lots'] == 5
    second = opening_budget('MA2509',targets,actual,units,[OutstandingOrder('MA2505',5)])
    assert second['max_open_lots'] == 0


def test_pending_cancel_is_released_only_after_report_processed():
    frame = window([10000]*10)
    provider = SimpleNamespace(get=lambda contract,date:frame,
        multipliers=pd.Series({'MA2501':10,'MA2505':10}),tick_sizes={'MA2501':1,'MA2505':1},
        reference_notionals=lambda contracts,date:{key:25000. for key in contracts})
    actual = {'MA2501':70,'MA2505':10}
    pending = [OutstandingOrder('MA2505',8)]
    def submit(contract, planned, allowed, price, stamp):
        if contract == 'MA2505':
            actual[contract] += allowed
            return allowed
        return 0
    def process_reports(stamp):
        if stamp >= pd.Timestamp('2025-01-02 09:03'):
            pending.clear()
    executor = OpeningWindowExecutor(provider,MinuteExecutionPolicy(exclude_unverified_first_minute=False))
    executor.execute('2025-01-02',{'MA2505':100},lambda:actual.copy(),submit,
        pending_orders=lambda:list(pending),process_reports=process_reports)
    new = pd.DataFrame(executor.audit).query("order_book_id == 'MA2505'")
    assert new.loc[new.datetime.lt('2025-01-02 09:04'),'after'].max() <= 22
    assert new.loc[new.datetime.lt('2025-01-02 09:04'),'cancelled'].isna().all()
    assert new.after.iloc[-1] == 30


def test_future_day_session_does_not_change_previous_night_orders():
    night, day = window([100]*10),window([100]*10)
    night.index = pd.date_range('2025-01-02 21:01',periods=10,freq='min')
    day.index = pd.date_range('2025-01-03 09:31',periods=10,freq='min')
    def run(day_frame):
        provider = SimpleNamespace(get=lambda contract,date:night if contract == 'AG2506' else day_frame,
            multipliers=pd.Series({'AG2506':10,'IF2506':10}),tick_sizes={'AG2506':1,'IF2506':1},
            reference_notionals=lambda contracts,date:{key:25000. for key in contracts})
        actual = {}
        def submit(contract,planned,allowed,price,stamp):
            actual[contract] = actual.get(contract,0)+allowed
            return allowed
        executor = OpeningWindowExecutor(provider,MinuteExecutionPolicy(exclude_unverified_first_minute=False))
        executor.execute('2025-01-03',{'AG2506':100,'IF2506':100},lambda:actual.copy(),submit)
        return pd.DataFrame(executor.audit).query("order_book_id == 'AG2506'").reset_index(drop=True)
    modified = day.copy()
    modified['volume'] *= 100
    modified['total_turnover'] *= 100
    pd.testing.assert_frame_equal(run(day),run(modified))


def test_research_close_lead_releases_room_before_last_minute():
    frame = window([10000]*10)
    provider = SimpleNamespace(get=lambda contract,date:frame,
        multipliers=pd.Series({'MA2501':10,'MA2505':10}),tick_sizes={'MA2501':1,'MA2505':1},
        reference_notionals=lambda contracts,date:{key:25000. for key in contracts})
    actual = {'MA2501':100}
    def submit(contract,planned,allowed,price,stamp):
        actual[contract] = actual.get(contract,0)+allowed
        return allowed
    policy = MinuteExecutionPolicy(exclude_unverified_first_minute=False,roll_close_lead_minutes=1)
    executor = OpeningWindowExecutor(provider,policy)
    executor.execute('2025-01-02',{'MA2505':100},lambda:actual.copy(),submit)
    assert actual == {'MA2501':0,'MA2505':100}
    log = pd.DataFrame(executor.audit)
    assert log[log.order_book_id.eq('MA2501')].after.iloc[-2] == 0
    assert pd.DataFrame(executor.risk_audit).gross_excess_over_budget.eq(0).all()
    assert MinuteExecutionPolicy().roll_close_lead_minutes == 0


def test_research_close_lead_can_finish_reverse_close_before_final_open():
    frame = window([10000]*10)
    result = replay(frame,MinuteExecutionPolicy(roll_close_lead_minutes=1),target=2,actual=-38)
    assert result.after.iloc[-2] == 0
    assert result.after.iloc[-1] == 2
    assert result.filled.iloc[-1] == 2


def test_prepared_session_reuse_and_invalidation(tmp_path):
    date = pd.Timestamp('2025-01-02')
    frame = window([10]*30).reset_index(names='datetime')
    frame['trading_date'] = date
    frame['order_book_id'] = 'MA2505'
    key = 'MA2505_20250102'
    frame.to_parquet(tmp_path/(key+'.parquet'),index=False)
    (tmp_path/(key+'_sessions.json')).write_text(json.dumps([['2025-01-02 09:01','2025-01-02 09:30']]))
    provider = RQDataOpeningWindows(pd.DataFrame([dict(trading_date=date,order_book_id='MA2505',prev_close=2500,limit_up=3000,limit_down=2000)]),pd.DataFrame([dict(order_book_id='MA2505',contract_multiplier=10)]),{'MA2505':1},MinuteExecutionPolicy(window_minutes=15,continue_until_complete=True),tmp_path)
    database = tmp_path/'sessions.sqlite'
    provider.enable_prepared_cache(database)
    first = provider.get('MA2505', date)
    provider.close_cache()
    provider.enable_prepared_cache(database)
    second = provider.get('MA2505', date)
    pd.testing.assert_frame_equal(first,second,check_exact=True,check_freq=False)
    assert provider.cache_hits == 1
    frame.loc[2,'volume'] *= 2
    frame.loc[2,'total_turnover'] *= 2
    frame.to_parquet(tmp_path/(key+'.parquet'),index=False)
    third = provider.get('MA2505',date)
    assert third.volume.iloc[2] == 2*first.volume.iloc[2]
    assert provider.cache_writes == 2
    provider.close_cache()


def test_compact_calibration_matches_full_fills():
    def run(compact):
        data = window([10]*30)
        provider = SimpleNamespace(get=lambda c,t:data, multipliers=pd.Series({'MA2505':10}),
            tick_sizes={'MA2505':1}, reference_notionals=lambda cs,t:{c:25000. for c in cs})
        executor = OpeningWindowExecutor(provider, MinuteExecutionPolicy(window_minutes=15,
            participation_rate=.5,continue_until_complete=True))
        executor.compact_calibration = compact
        actual, fills = {}, []
        def submit(c,planned,allowed,price,stamp):
            actual[c] = actual.get(c,0)+allowed
            fills.append((c,planned,allowed,price,stamp))
            return allowed
        executor.execute('2025-01-02',{'MA2505':100},lambda:actual.copy(),submit)
        if compact:
            assert not executor.audit and not executor.actual_risk_positions and not executor.risk_audit
        return fills, actual, executor.completion_audit
    assert run(True) == run(False)
