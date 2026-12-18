"""Rebuild ten formula signals and replay annual accounts at 10% target volatility."""
import argparse
import base64
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT))
from china_cta.formal_backtest import native_account as native
NATIVE_SOURCE_PATH = Path(native.__file__).resolve()
from china_cta.data.annual_backtest import ensure_flat_sessions
from china_cta.runtime_paths import require_rqalpha_bundle_path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def resolve_target_volatility(requested, source, saved=None):
    target = float(requested if requested is not None else source['target_volatility'])
    if not np.isfinite(target) or not 0 < target <= 1:
        raise ValueError('Target volatility must be finite and in (0, 1]')
    if saved is not None and saved['target_volatility'] != target:
        raise ValueError('Resume target volatility differs from saved batch')
    return target


def load_year_checkpoint(directory, span, calendar, capital):
    directory = Path(directory)
    if not (directory/'complete.json').exists():
        return None
    required = ['daily.parquet', 'trades.parquet', 'positions.parquet', 'targets.parquet',
                'sizing.parquet', 'minute_execution.parquet', 'roll_risk_audit.parquet',
                'actual_risk_exposures.parquet', 'execution_completion.csv',
                'special_settlement_fills.csv', 'minute_sources.json']
    for name in required:
        if not (directory/name).is_file():
            raise ValueError(f'Incomplete committed checkpoint: {directory/name}')
    hashes = directory/'checkpoint_hashes.json'
    if hashes.exists():
        for name, digest in read(hashes).items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Checkpoint hash mismatch: {directory/name}')
    summary = read(directory/'complete.json')
    frame = pd.read_parquet(directory/'daily.parquet')
    trades = pd.read_parquet(directory/'trades.parquet')
    positions = pd.read_parquet(directory/'positions.parquet')
    expected = calendar[(calendar >= span['start']) & (calendar <= span['end'])]
    if not frame.index.equals(expected) or not frame.year.eq(span['year']).all():
        raise ValueError(f'Checkpoint calendar mismatch: {directory}')
    if summary['year'] != span['year'] or summary['complete_year'] != bool(span['complete']):
        raise ValueError(f'Checkpoint year mismatch: {directory}')
    np.testing.assert_allclose(summary['initial_capital'], capital)
    np.testing.assert_allclose(summary['ending_equity'], frame.equity.iloc[-1])
    np.testing.assert_allclose(frame.net_return, frame.equity/frame.equity.shift().fillna(capital)-1, atol=1e-12)
    closure = None
    if span['complete'] and not trades.empty:
        quantities = (trades.last_quantity*np.where(trades.side.eq('BUY'), 1, -1)).groupby(trades.order_book_id).sum()
        if quantities.ne(0).any():
            raise ValueError(f'Checkpoint has year-end positions: {directory}')
        dates = pd.to_datetime(trades.trading_datetime)
        close_fills = trades[dates.dt.normalize().eq(span['end']) & dates.dt.hour.eq(15)]
        closure = dict(year=span['year'], date=str(span['end'].date()), close_fills=len(close_fills), remaining_contracts=0, exact_close_verified=True)
    if not hashes.exists():
        save(hashes, {name: hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in [*required, 'complete.json']})
    return frame, summary, trades, positions, closure


def write_delivery_report(report_path, special_fills):
    report_path = Path(report_path)
    if len(special_fills) <= 500:
        return report_path
    report = report_path.read_text(encoding='utf-8')
    methods = special_fills.special_price_method.value_counts().rename_axis('price_method').reset_index(name='fill_rows')
    overview = (f'<p>特殊结算成交记录共 {len(special_fills):,} 条。为控制附件大小，本版展示前200条；'
                '完整逐笔记录与原始完整版报告保留在本地批次目录。特殊结算尤其代理价格不等于真实可成交证据，'
                '不能据此认定数据问题已消除。</p>'+methods.to_html(index=False)+special_fills.head(200).to_html(index=False))
    replaced = False
    def replace_table(match):
        nonlocal replaced
        if '<th>special_settlement</th>' in match.group() and '<th>special_price_method</th>' in match.group():
            replaced = True
            return overview
        return match.group()
    delivery = re.sub(r'<table\b.*?</table>', replace_table, report, flags=re.DOTALL)
    if not replaced:
        raise ValueError('Cannot locate special-settlement table for delivery report')
    destination = report_path.with_stem(report_path.stem+'（精简展示版）')
    destination.write_text(delivery, encoding='utf-8')
    return destination


def annual_spans(calendar, start, end):
    dates = pd.DatetimeIndex(calendar).sort_values().unique()
    selected = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    return [dict(year=int(year), start=part.min(), end=part.max(), complete=year < pd.Timestamp(end).year) for year in sorted(set(selected.year)) for part in [selected[selected.year == year]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--execution-policy', type=Path, default=ROOT/'config/opening_execution.json')
    parser.add_argument('--window-minutes', type=int, choices=[15])
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--compact-calibration',action='store_true')
    parser.add_argument('--prepare-signals-only',action='store_true')
    parser.set_defaults(performance_baseline=None,prepared_cache_source=None,target_volatility=None)
    parser.add_argument('--calibration-only',action='store_true')
    args=parser.parse_args()
    baseline=None
    from time import perf_counter
    from china_cta.research.ten import load_inputs, signals as rebuild
    if args.output.resolve().is_relative_to(ROOT/'results'):
        raise ValueError('Keep the reference results immutable')
    output = args.output.resolve()
    output.relative_to(ROOT)
    if not args.prepare_signals_only and not args.calibration_only:
        for key in ('raw_file','normalized_file'):
            path=ROOT/read(ROOT/'config/benchmark.json')[key]
            if not path.exists():
                raise FileNotFoundError(f'Missing benchmark input {path}. See docs/DATA.md')
    if args.resume and not (output/'previous_latest_strategy.json').is_file():
        raise ValueError('Resume requires an existing batch with saved inputs')
    output.mkdir(parents=True, exist_ok=args.resume)
    source = read(output/'previous_latest_strategy.json') if args.resume else read(baseline/'previous_latest_strategy.json' if baseline else ROOT/'config/latest_strategy.json')
    if not args.resume:
        save(output/'previous_latest_strategy.json', source)
    settings_path = output/'run_settings.json'
    target_volatility = resolve_target_volatility(args.target_volatility, source, read(settings_path) if settings_path.exists() else None)
    save(settings_path, dict(target_volatility=target_volatility, risk_model='unchanged_constant_correlation_60d_smoothing15_account_calibration250'))
    execution_settings = read(args.execution_policy)
    if args.window_minutes is not None:
        execution_settings['window_minutes'] = args.window_minutes
    if execution_settings['mode'] != 'causal_minute_window':
        raise ValueError('Latest annual account requires causal minute execution')
    execution_settings.setdefault('roll_close_lead_minutes',0)
    from china_cta.formal_backtest.minute_execution import MinuteExecutionPolicy, RQDataOpeningWindows, OpeningWindowExecutor
    execution_policy = MinuteExecutionPolicy(**{key: execution_settings[key] for key in (
        'window_minutes', 'participation_rate', 'slippage_ticks',
        'exclude_unverified_first_minute', 'sealed_limit_zero_fill','roll_close_lead_minutes',
        'continue_until_complete','quality_error_settlement','quality_exception_sessions','price_method') if key in execution_settings})
    if baseline and execution_settings != read(baseline/'opening_execution_policy.json'):
        raise ValueError('Reference execution policy mismatch')
    if args.resume and read(output/'opening_execution_policy.json') != execution_settings:
        raise ValueError('Resume execution policy differs from saved batch')
    if not args.resume:
        save(output/'opening_execution_policy.json', execution_settings)
    protocol = read(ROOT/source['protocol'])
    data, market, calendar = load_inputs(args.inputs,source['evaluation_end'])
    members = ['our_close_carry_smooth5','cta_vol_scaled_carry','cta_relative_carry']
    combined, slots = rebuild(data,market,calendar,read(ROOT/'config/annual_pools.json'),protocol['members'])
    extra=pd.read_parquet(args.inputs/'native_bars_44.parquet')
    market['bars']=pd.concat([market['bars'],extra]).drop_duplicates(['trading_date','order_book_id'])
    calendar=pd.DatetimeIndex(sorted(market['bars'].trading_date.unique()))
    if args.resume:
        pd.testing.assert_frame_equal(pd.read_parquet(output/'signal_slot_status.parquet'), slots)
        pd.testing.assert_frame_equal(pd.read_parquet(output/'portfolio_signals.parquet'), combined)
    else:
        slots.to_parquet(output/'signal_slot_status.parquet', index=False)
    assert np.isfinite(combined.signal).all()
    assert not combined.duplicated(['trading_date', 'instrument', 'sleeve']).any()
    if not args.resume:
        combined.to_parquet(output/'portfolio_signals.parquet', index=False)
    if args.prepare_signals_only:
        save(output/'configured_protocol.json', dict(protocol, status='signals_only_account_not_replayed'))
        save(output/'progress.json', dict(status='signals_prepared_account_not_run', account_replayed=False,
                                         signal_rows=len(combined), factor_count=combined.sleeve.nunique()))
        print(json.dumps(dict(status='signals_prepared_account_not_run', output=str(output),
                              signal_rows=len(combined), account_replayed=False)), flush=True)
        return
    from china_cta.formal_backtest import minute_execution
    input_paths=[ROOT/source['protocol'], SCRIPT_PATH,ROOT/'config/annual_pools.json',*sorted((ROOT/'china_cta').rglob('*.py'))]
    signature={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths}
    for p in sorted(args.inputs.glob('*.parquet')):
        signature[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest_path = output/'resume_inputs.json'
    if manifest_path.exists() and read(manifest_path)['hashes'] != signature:
        raise ValueError('Resume inputs or execution engine changed')
    if not manifest_path.exists():
        save(manifest_path, dict(hashes=signature, adopted_legacy_checkpoints=bool(args.resume),
                                legacy_validation='Saved policy and regenerated signals matched; historical engine hashes were not recorded before adoption.'))
    if baseline:
        pd.testing.assert_frame_equal(combined,pd.read_parquet(baseline/'portfolio_signals.parquet'),check_exact=True)
    weights = protocol['weights']
    exposures = native.combine_sleeves(combined.rename(columns={'instrument': 'product'}), weights)
    dominant = data['dominant_map'].rename(columns={'underlying_symbol': 'product'})
    capital = 50_000_000.0
    bundle = require_rqalpha_bundle_path('annual account replay')
    market['terms']=native.load_future_info(bundle)
    ticks = market['terms'].set_index('product').tick_size
    tick_map = {row.order_book_id: float(ticks.get(row.product, 0)) for row in market['instruments'].itertuples()}
    nights = native.night_products(market['instruments'])
    end = source['evaluation_end']
    spans = annual_spans(calendar, '2012-01-01', end)
    base_leverage = native.ex_ante_leverage(exposures.rename(columns={'exposure': 'capital_units'}), market, dominant, target=target_volatility, window=60, min_periods=40, cap=10, smoothing=15, prices=data['continuous_prices'])
    def replay(stage, leverage):
        stage_dir = output/stage
        stage_dir.mkdir(exist_ok=True)
        cfg = native.NativeAccountConfig('2012-01-01', end, bundle, stage_dir, log_level='error')
        targets = native.build_target_exposures(exposures, dominant, market, leverage, cfg)
        saved_leverage = stage_dir/'checkpoint_leverage.parquet'
        leverage_frame = leverage.rename('leverage').to_frame()
        if saved_leverage.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(saved_leverage), leverage_frame, check_freq=False)
        else:
            leverage_frame.to_parquet(saved_leverage)
        series, annual, all_trades, all_positions, closures = [], [], [], [], []
        for span in spans:
            if stage == 'annual_accounts' and span['year'] < 2013:
                continue
            directory = stage_dir/str(span['year'])
            directory.mkdir(exist_ok=True)
            checkpoint = load_year_checkpoint(directory, span, calendar, capital) if args.resume else None
            if checkpoint is not None:
                frame, saved_annual, trades, positions, closure = checkpoint
                if closure is not None:
                    dates = pd.to_datetime(trades.trading_datetime)
                    closing = trades[dates.dt.normalize().eq(span['end']) & dates.dt.hour.eq(15)]
                    quotes = market['bars'].set_index(['trading_date', 'order_book_id']).close
                    quoted = quotes.reindex(pd.MultiIndex.from_arrays([[span['end']]*len(closing), closing.order_book_id]))
                    np.testing.assert_allclose(closing.last_price, quoted.to_numpy(), atol=1e-10)
                    closures.append(closure)
                series.append(frame)
                annual.append(saved_annual)
                all_trades.append(trades)
                all_positions.append(positions)
                print(stage, span['year'], 'checkpoint reused', flush=True)
                continue
            if any(directory.iterdir()):
                archive = directory/'interrupted_attempts'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f')
                archive.mkdir(parents=True)
                for partial in list(directory.iterdir()):
                    if partial.is_file():
                        partial.rename(archive/partial.name)
            save(output/'progress.json', dict(stage=stage, year=span['year'], status='running', updated_at=pd.Timestamp.now().isoformat()))
            first, last = str(span['start'].date()), str(span['end'].date())
            account_cfg = native.NativeAccountConfig(first, last, bundle, directory, log_level='error', liquidate_at_end_close=span['complete'])
            planned = ensure_flat_sessions(targets, calendar, first, last)
            planned = planned[planned.trading_date.between(first, last)]
            print(stage, span['year'], 'running', flush=True)
            started = perf_counter()
            provider = RQDataOpeningWindows(market['bars'], market['instruments'], tick_map, execution_policy, ROOT/execution_settings['minute_cache'])
            executor = OpeningWindowExecutor(provider, execution_policy)
            if baseline or args.compact_calibration:
                cache_path = output/f"prepared_{span['year']}.sqlite"
                if args.prepared_cache_source and not cache_path.exists():
                    seed = args.prepared_cache_source/cache_path.name
                    if seed.is_file():
                        import shutil
                        shutil.copyfile(seed, cache_path)
                provider.enable_prepared_cache(cache_path)
                executor.compact_calibration = stage == "calibration"
            result = native.run_native_account_dynamic(planned, account_cfg, tick_sizes=tick_map, night_products=nights, session_calendar=list(calendar), minute_executor=executor)
            provider.close_cache()
            replay_seconds = perf_counter()-started
            if result['unprocessed_dates']:
                raise RuntimeError(result['unprocessed_dates'])
            equity = native.daily_equity(result).sort_index()
            assert equity.index.equals(calendar[(calendar >= span['start']) & (calendar <= span['end'])])
            returns = equity/equity.shift().fillna(capital)-1
            frame = pd.DataFrame(dict(equity=equity, net_return=returns, year=span['year']))
            trades = result['trades'].copy()
            positions = result['positions'].copy()
            if not trades.empty:
                trade_dates = pd.to_datetime(trades.trading_datetime).dt.normalize()
                signs = np.where(trades.side.eq('BUY'), 1, -1)
                final_quantities = (trades.last_quantity*signs).groupby(trades.order_book_id).sum()
                if span['complete']:
                    assert final_quantities.eq(0).all(), (span['year'], final_quantities[final_quantities.ne(0)])
                close_trades = trades[trade_dates.eq(span['end']) & pd.to_datetime(trades.trading_datetime).dt.hour.eq(15)]
                quotes = market['bars'].set_index(['trading_date', 'order_book_id']).close
                if span['complete']:
                    quoted = quotes.reindex(pd.MultiIndex.from_arrays([[span['end']]*len(close_trades), close_trades.order_book_id]))
                    np.testing.assert_allclose(close_trades.last_price, quoted.to_numpy(), atol=1e-10)
                    closures.append(dict(year=span['year'], date=last, close_fills=len(close_trades), remaining_contracts=int(final_quantities.ne(0).sum()), exact_close_verified=True))
                multipliers = market['instruments'].drop_duplicates('order_book_id').set_index('order_book_id').contract_multiplier
                amounts = trades.last_quantity*trades.last_price*trades.order_book_id.map(multipliers)
                turnover = amounts.groupby(trade_dates).sum().reindex(equity.index, fill_value=0)/equity.shift().fillna(capital)
                frame['turnover'] = turnover
            else:
                frame['turnover'] = 0.0
            annual.append(dict(year=span['year'], first_date=first, last_date=last, complete_year=bool(span['complete']), initial_capital=capital, ending_equity=float(equity.iloc[-1]), net_pnl=float(equity.iloc[-1]-capital), return_pct=float((equity.iloc[-1]/capital-1)*100), volatility_pct=float(returns.std()*np.sqrt(252)*100), sharpe=float(returns.mean()/returns.std()*np.sqrt(252)) if returns.std()>0 else None, max_drawdown_pct=float((1-equity/equity.cummax().clip(lower=capital)).max()*100), commission=float(trades.commission.sum()) if not trades.empty else 0))
            frame.to_parquet(directory/'daily.parquet')
            trades.to_parquet(directory/'trades.parquet', index=False)
            positions.to_parquet(directory/'positions.parquet', index=False)
            result['targets'].to_parquet(directory/'targets.parquet', index=False)
            result['sizing'].to_parquet(directory/'sizing.parquet', index=False)
            result['minute_execution'].to_parquet(directory/'minute_execution.parquet', index=False)
            result['roll_risk_audit'].to_parquet(directory/'roll_risk_audit.parquet', index=False)
            result['actual_risk_exposures'].to_parquet(directory/'actual_risk_exposures.parquet', index=False)
            pd.DataFrame(executor.completion_audit).to_csv(directory/'execution_completion.csv',index=False,encoding='utf-8-sig')
            minute_log = result['minute_execution']
            exceptions = minute_log.loc[minute_log.special_settlement.eq(True) & minute_log.filled.ne(0)] if not minute_log.empty else minute_log
            exceptions.to_csv(directory/'special_settlement_fills.csv',index=False,encoding='utf-8-sig')
            save(directory/'minute_sources.json', {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in set(provider.sources)})
            if baseline:
                ref = baseline/stage/directory.name
                save(directory/'timing.json',dict(replay_seconds=replay_seconds,
                    read_seconds=provider.read_seconds, cache_hits=provider.cache_hits,
                    cache_writes=provider.cache_writes,compact_calibration=executor.compact_calibration,
                    through_export_seconds=perf_counter()-started))
                for name in ('daily','positions','trades','targets','sizing'):
                    def frame_from(folder):
                        table = pd.read_parquet(folder/(name+'.parquet'))
                        return table.drop(columns=['exec_id','order_id'],errors='ignore') if name=='trades' else table
                    pd.testing.assert_frame_equal(frame_from(directory),frame_from(ref),check_exact=True)
                for name in ('execution_completion.csv','special_settlement_fills.csv'):
                    if (directory/name).read_bytes() != (ref/name).read_bytes():
                        # Compact calibration omits unrelated rows that previously widened zeros to floats.
                        schema = {'pending_open_notional': 'float64'} if name == 'special_settlement_fills.csv' else None
                        pd.testing.assert_frame_equal(pd.read_csv(directory/name,dtype=schema),
                                                      pd.read_csv(ref/name,dtype=schema),check_exact=True)
                save(directory/'parity.json',dict(exact=True, excluded_ids=['exec_id','order_id']))
            save(directory/'complete.json', annual[-1])
            load_year_checkpoint(directory, span, calendar, capital)
            save(output/'progress.json', dict(stage=stage, year=span['year'], status='year_completed', updated_at=pd.Timestamp.now().isoformat()))
            series.append(frame)
            all_trades.append(trades)
            all_positions.append(positions)
        total = pd.concat(series).sort_index()
        return total, annual, pd.concat(all_trades, ignore_index=True), pd.concat(all_positions, ignore_index=True), closures
    warm, _, _, _, _ = replay('calibration', base_leverage)
    from china_cta.risk import calibrate
    leverage=calibrate(warm,base_leverage,target_volatility)
    leverage.rename('leverage').to_frame().to_parquet(output/'leverage.parquet')
    if args.calibration_only:
        save(output/'progress.json',dict(status='calibrated'))
        return
    if baseline:
        pd.testing.assert_frame_equal(pd.read_parquet(output/'leverage.parquet'),pd.read_parquet(baseline/'leverage.parquet'),check_exact=True)
    days, annual, trades, positions, closures = replay('annual_accounts', leverage)
    previous_end = days.equity.shift()
    first_rows = ~days.year.eq(days.year.shift())
    days['external_cash_flow'] = 0.0
    days.loc[first_rows, 'external_cash_flow'] = capital-previous_end.loc[first_rows].fillna(capital)
    days['net_pnl'] = days.equity-(previous_end+days.external_cash_flow).fillna(capital)
    np.testing.assert_allclose(days.net_return, days.net_pnl/(previous_end+days.external_cash_flow).fillna(capital), atol=1e-12)
    aggregate = output/'account'
    aggregate.mkdir(exist_ok=args.resume)
    days.to_parquet(aggregate/'daily.parquet')
    trades.to_parquet(aggregate/'trades.parquet', index=False)
    positions.to_parquet(aggregate/'positions.parquet', index=False)
    leverage.rename('leverage').to_frame().to_parquet(aggregate/'leverage.parquet')
    pd.DataFrame(annual).to_csv(output/'annual_summary.csv', index=False, encoding='utf-8-sig')
    summary = dict(account_mode='annual_reset_50m', target_volatility=target_volatility, total_net_pnl=float(days.net_pnl.sum()), daily_return_sharpe=float(days.net_return.mean()/days.net_return.std()*np.sqrt(252)), maximum_within_year_drawdown_pct=max(row['max_drawdown_pct'] for row in annual), annual=annual, year_end_closures=closures, no_cross_year_return_from_capital_reset=True, final_year_partial=True)
    save(aggregate/'complete.json', summary)
    policy = dict(protocol, task='10因子Carry缺失预算留现金与年度5000万元账户回测', account_mode='annual_reset_50m', carry_missing_policy='Reserve missing slots alongside active slots; valid-zero treatment unchanged. Stored signal is model_signal*active/(active+missing). Both risk targets are 10%.', carry_members=members, yearly_initial_capital=capital, within_year_sizing='live_equity', final_close='Complete years at exact final-session close, actual commission, no exit slippage or volume/price-limit restriction for the explicitly requested forced-close accounting assumption; regular trades retain original constraints.', first_signal='Previous official session close, including prior-year last session.', risk_calibration='250-session net account returns, annual capital flows excluded; no artificial reset returns.', partial_2026='Data ends2026-10-21; no fictitious year-end liquidation.', parent=source)
    policy['task'] = f"单轮10因子目标波动率{target_volatility:.0%}年度5000万元与{execution_policy.window_minutes}分钟撮合全周期回测"
    policy['target_volatility'] = target_volatility
    policy['risk_model'] = 'Unchanged constant-correlation estimate,60-session history,15-session leverage smoothing;250-session account calibration uses the same target.'
    policy['opening_execution'] = execution_settings
    policy['slot_policy'] = 'all_factors_eligible_zero_missing_invalid_reserved'
    policy['carry_missing_policy'] = 'Superseded: every eligible ready product has a slot; zero, missing and invalid slots are not redistributed'
    save(output/'configured_protocol.json', policy)
    benchmark_config = read(ROOT/'config/benchmark.json')
    benchmark = pd.read_parquet(ROOT/benchmark_config['normalized_file']).close.sort_index().pct_change(fill_method=None).reindex(days.index)
    assert benchmark.notna().all()
    benchmark_annual = [dict(year=int(year), nanhua_return_pct=float(((1+part).prod()-1)*100)) for year, part in benchmark.groupby(benchmark.index.year)]
    annual_table = pd.DataFrame(annual).merge(pd.DataFrame(benchmark_annual), on='year')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'], 'axes.unicode_minus':False})
    title = policy['task']
    figure, axes = plt.subplots(2,1,figsize=(14,9))
    axes[0].plot(days.index, days.net_pnl.cumsum()/1e6, label='累计已实现及期末盯市净损益，百万元')
    axes[0].legend()
    axes[1].bar(annual_table.year-.18, annual_table.return_pct, width=.36, label='年度5000万元策略')
    axes[1].bar(annual_table.year+.18, annual_table.nanhua_return_pct, width=.36, label='南华NH0100')
    axes[1].set_ylabel('年度区间收益 %')
    axes[1].legend()
    figure.suptitle(title)
    figure.tight_layout()
    chart = output/(title+'.png')
    figure.savefig(chart,dpi=140)
    plt.close(figure)
    report = '<meta charset="utf-8"><title>'+title+'</title><style>body{font:15px/1.9 Microsoft YaHei;margin:30px}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px}pre{white-space:pre-wrap}img{max-width:100%}</style><h1>'+title+'</h1><p>每个完整年度第一个交易日从空仓与5000万元开始，用前一年最后交易日收盘信号开仓。年内按实时权益调整，最后交易日仍正常开盘调仓，收盘强平。年度之间收益转出、亏损补足，不让复利资金滚入次年。年末按用户指定收盘价全量平仓，计原生手续费；这是年度强平核算假设，平仓不受普通量限和涨跌停约束、未另加滑点。普通交易仍保留原生约束与1跳滑点。</p><p>Carry缺失槽位保留在分配分母中，资金留现金，已有有效零信号政策不变。因子公式未改，冲突因子根据新的9因子敞口方向重算。组合风险目标仍为20%，现金保留指因子预算分配层，不代表整体风险倍数固定不变。偏度完整历史预热及就绪入池规则继续沿用。</p><p>2026数据截至10月21日，仅列部分年度盯市表现，没有把该日假装为年末强平。收益与重置现金流分开核算。累计损益图不代表跨年复利账户，报告不把年度重置后的权益直接拼接计算CAGR。南华仅作比较，保留首日前收盘，不补缺行情。</p><img src="data:image/png;base64,'+base64.b64encode(chart.read_bytes()).decode()+'"><h2>逐年结果</h2>'+annual_table.to_html(index=False,float_format=lambda value:f'{value:.4f}')+'<h2>总损益与年度强平核验</h2><pre>'+json.dumps(summary,ensure_ascii=False,indent=2)+'</pre>'
    special_parts = [pd.read_csv(path) for path in sorted((output/'annual_accounts').glob('*/special_settlement_fills.csv')) if path.stat().st_size>3]
    special_fills = pd.concat(special_parts,ignore_index=True) if special_parts else pd.DataFrame()
    completion_parts = [pd.read_csv(path) for path in sorted((output/'annual_accounts').glob('*/execution_completion.csv'))]
    completion = pd.concat(completion_parts,ignore_index=True) if completion_parts else pd.DataFrame()
    special_fills.to_csv(output/'special_settlement_fills.csv',index=False,encoding='utf-8-sig')
    execution_description = '分钟收盘价加买入/减卖出1跳滑点；每分钟容量为实际成交量50%向下取整。成交额不参与定价，缺失或异常成交额不触发特殊结算。OHLCV无效的分钟跳过，保留真实仓位与最后已知有效估值。' if execution_policy.price_method == 'minute_close' else '分钟VWAP及历史异常结算政策，特殊结算须与正常成交分开审阅。'
    if execution_policy.quality_exception_sessions:
        execution_description += '唯一的数据异常结算白名单为：'+', '.join(execution_policy.quality_exception_sessions)+'。这些合约日期在前15分钟完成后按区间均价/明确标记的代理均价结算，豁免量限和滑点，但保留实际持仓、预算和保证金约束；真实风险行情不被特殊成交价覆盖。'
    report += '<h2>15分钟/50%参与率与延长执行</h2><p>'+execution_description+'首段固定15分钟，超时剩余订单继续后续官方交易时段；封板、收盘或资金约束仍可能留有未成交，不伪造成交。</p>'+special_fills.to_html(index=False)+'<h3>交易日结束仍未完成的目标</h3>'+(completion.loc[~completion.complete].to_html(index=False) if len(completion) else '<p>无执行记录。</p>')
    report_path = output/(title+'.html')
    report = report.replace('组合风险目标仍为20%', f'组合风险目标为{target_volatility:.0%}')
    report_path.write_text(report,encoding='utf-8')
    source_paths = [output/'portfolio_signals.parquet', SCRIPT_PATH, NATIVE_SOURCE_PATH]
    from china_cta.formal_backtest import minute_execution
    source_paths.extend([Path(minute_execution.__file__), args.execution_policy])
    save(output/'verification.json',dict(summary=summary, source_hashes={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}, benchmark_missing=0))
    latest = dict(source,version='current10_carry_cash_annual50m', signals=str((output/'portfolio_signals.parquet').relative_to(ROOT)), protocol=str((output/'configured_protocol.json').relative_to(ROOT)), account=str(aggregate.relative_to(ROOT)), account_mode='annual_reset_50m', annual_account_directory=str((output/'annual_accounts').relative_to(ROOT)), previous_baseline=source, note='Latest10 with Carry missing-slot cash reservation, readiness skew, yearly50m reset and complete-year exact-close liquidation. Read daily returns with external cash flows; raw equity is not a cross-year compounding account.')
    latest['target_volatility'] = target_volatility
    latest['target_volatility_status'] = 'full_account_replay_completed_for_current_target'
    if source.get('relative_carry_freshness'):
        latest['signal_update_status'] = 'freshness_signals_and_account_replay_completed'
        latest['account_result_status'] = 'completed_for_current_signals'
        latest['account_signal_source'] = latest['signals']
    latest.update(version='current10_carry_cash_annual50m_minute', account_execution=execution_settings,
                  execution_migration_status='full_replay_completed', note=latest['note']+' Opening execution uses causal minute slices, not daily volume.')
    latest.update(version='current10_all_factor_slots_cash_annual50m_minute', allocation_policy=policy['slot_policy'])
    latest.pop('next_allocation_policy', None)
    delivery_path = write_delivery_report(report_path, special_fills)
    import subprocess
    comparison_output = output/'benchmark_comparison'
    subprocess.run([sys.executable,str(ROOT/'scripts/compare_nanhua_indices.py'),
                    '--account',str(aggregate),'--strategy-label',f'单轮10因子目标波动率{target_volatility:.0%}',
                    '--task-name',f'单轮10因子目标波动率{target_volatility:.0%}全周期绩效与南华指数完整对比',
                    '--output',str(comparison_output)],check=True)
    delivery_path = next(comparison_output.glob('*.html'))
    save(output/'progress.json', dict(status='completed',report=str(delivery_path)))
    print(delivery_path)

if __name__=='__main__':
    main()
