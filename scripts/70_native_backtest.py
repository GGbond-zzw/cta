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


def cap20_warm_multiplier(audit):
    from china_cta.risk import smooth_leverage
    frame = pd.DataFrame(audit).set_index('trading_date')
    raw = frame.raw_leverage.astype(float).copy()
    raw.loc[frame.no_increase] = raw.loc[frame.no_increase].clip(upper=10.)
    raw = raw.clip(upper=20.)
    if not np.isfinite(raw).all() or raw.lt(0).any():
        raise ValueError('Invalid bounded raw multiplier')
    blocked = frame.index[frame.no_increase]
    warm = smooth_leverage(raw, increase_span=15, decrease_span=3, blocked=blocked).clip(upper=20.)
    for record in audit:
        record['raw_leverage'] = float(raw.loc[record['trading_date']])
        record['smoothed_leverage'] = float(warm.loc[record['trading_date']])
    return warm


def cap40_calibrated_multiplier(warm, raw, target, blocked_dates):
    from china_cta.risk import calibration_multiplier, smooth_leverage
    correction = calibration_multiplier(warm, raw.index, target)
    blocked = set(blocked_dates)
    proposal = raw*correction
    protected = proposal.index.isin(blocked)
    proposal.loc[protected] = np.minimum(proposal.loc[protected], raw.loc[protected])
    proposal = proposal.clip(upper=40.)
    final = smooth_leverage(proposal, increase_span=15, decrease_span=3, blocked=blocked)
    previous = None
    for stamp in final.index:
        if stamp in blocked:
            final.loc[stamp] = min(final.loc[stamp], raw.loc[stamp], previous if previous is not None else raw.loc[stamp])
        previous = float(final.loc[stamp])
    if not np.isfinite(final).all() or final.lt(0).any() or final.gt(40.+1e-12).any():
        raise ValueError('Final research multiplier outside [0,40]')
    return final


def normal_state_uncapped_multiplier(audit, target):
    if not np.isfinite(target) or target <= 0:
        raise ValueError('Invalid research target')
    frame = pd.DataFrame(audit).set_index('trading_date')
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Research risk dates must be unique and ordered')
    raw = frame.raw_leverage.astype(float).copy()
    if not np.isfinite(raw).all() or raw.lt(0).any():
        raise ValueError('Invalid original raw multiplier')
    normal = ~frame.no_increase & frame.active_products.gt(0)
    sigma = frame.loc[normal, 'predicted_volatility']
    if not np.isfinite(sigma).all() or sigma.le(1e-12).any():
        raise ValueError('Normal state requires valid positive risk')
    raw.loc[normal] = target/sigma
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite uncapped research multiplier')
    return raw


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


def candidate_signals(data, market, calendar, pools, book, single_factor=None):
    import runpy
    from china_cta.research.ten import prepare_inputs
    from china_cta.factors.qualified import BUILDERS, PARAMETERS
    from china_cta.portfolio import reserve_all_signal_slots, combine_sleeves
    if set(book) != set(PARAMETERS):
        raise ValueError('Candidate book must contain exactly the original ten factors')
    inputs = prepare_inputs(data, market, calendar, pools)
    eligible = data['universe'].loc[data['universe'].eligible.eq(True)]
    if single_factor is not None:
        module = runpy.run_path(str(ROOT/'scripts/single_context.py'))
        proposal = read(ROOT/'config/single_factor_search_proposal.json')
        context = module['factor_context'](single_factor, inputs, data, market, proposal['factors'][single_factor]['ranges'])
        table = module['trial_signal_table'](single_factor, inputs, book[single_factor], context)
        return reserve_all_signal_slots(table, eligible, [single_factor])
    tables = []
    for factor, builder in BUILDERS.items():
        if factor == 'liquidation_conflict_factor':
            break
        table = builder(inputs, book[factor])
        if factor == 'cta_acceleration':
            inputs['component_eligible'] = table.pivot(index='trading_date', columns='instrument', values='signal').reindex_like(inputs['close']).notna()
        tables.append(table.assign(sleeve=factor))
    names = sorted(set(book)-{'liquidation_conflict_factor'})
    nine, _ = reserve_all_signal_slots(pd.concat(tables, ignore_index=True), eligible, names)
    net = combine_sleeves(nine.rename(columns={'instrument': 'product'}), {factor: 1/9 for factor in names})
    context = dict(data=data, market=market, eligible=inputs['component_eligible'],
                   baseline=net.pivot(index='trading_date', columns='product', values='exposure'))
    conflict = BUILDERS['liquidation_conflict_factor'](context, book['liquidation_conflict_factor']).assign(sleeve='liquidation_conflict_factor')
    counts = conflict.groupby('trading_date').signal.size()
    active = conflict.loc[conflict.signal.ne(0)].groupby('trading_date').size()
    fraction = conflict.trading_date.map(active).fillna(0)/conflict.trading_date.map(counts)
    conflict['model_signal'] = conflict.signal
    conflict['signal'] *= fraction.fillna(0)
    return reserve_all_signal_slots(pd.concat([nine, conflict], ignore_index=True), eligible, sorted(book))


def save_candidate_raw_account(output, days, annual, trades, positions, closures, leverage, args):
    capital = 50_000_000.
    prior = days.equity.shift()
    first = ~days.year.eq(days.year.shift())
    days['external_cash_flow'] = 0.
    days.loc[first, 'external_cash_flow'] = capital-prior.loc[first].fillna(capital)
    denominator = (prior+days.external_cash_flow).fillna(capital)
    days['net_pnl'] = days.equity-denominator
    np.testing.assert_allclose(days.net_return, days.net_pnl/denominator, atol=1e-12)
    account = output/'account'
    account.mkdir(exist_ok=args.resume)
    days.to_parquet(account/'daily.parquet')
    trades.to_parquet(account/'trades.parquet', index=False)
    positions.to_parquet(account/'positions.parquet', index=False)
    leverage.rename('leverage').to_frame().to_parquet(account/'leverage.parquet')
    save(account/'complete.json', dict(account_mode='annual_reset_50m', annual=annual,
        year_end_closures=closures, total_net_pnl=float(days.net_pnl.sum()), risk_calculation=False,
        fixed_multiplier=1, final_year_partial=True, parameter_adoption=False))
    save(output/'configured_protocol.json', dict(task='最新训练候选单因子固定1倍原始信号全周期回测',
        single_factor=args.single_factor, risk_calculation=False, calibration=False,
        fixed_multiplier=1, dependency_reference='same_frozen_eligibility_and_nine_factor_reference_as_single_factor_search',
        candidate_parameters=str(args.candidate_parameters), parameter_adoption=False))
    import subprocess
    names = read(ROOT/'config/factor_display_names.json')['factors']
    label = names[args.single_factor]['name']+'·固定1倍'
    comparison = output/'benchmark_comparison'
    subprocess.run([sys.executable, str(ROOT/'scripts/compare_nanhua_indices.py'), '--account', str(account),
        '--strategy-label', label, '--task-name', label+'全周期与南华基准对比', '--output', str(comparison)], check=True)
    save(output/'progress.json', dict(status='completed', report=str(next(comparison.glob('*.html')))))


def init_year(state):
    global shared
    shared=state

def run_year(span):
    from time import perf_counter
    from china_cta.formal_backtest.minute_execution import RQDataOpeningWindows,OpeningWindowExecutor
    stage_dir,stage,calendar,capital,market,bundle,targets,tick_map,nights,execution_settings,execution_policy,args,output=shared
    baseline=None
    series,annual,all_trades,all_positions,closures=[],[],[],[],[]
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
        return span["year"]
    if any(directory.iterdir()):
        archive = directory/'interrupted_attempts'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f')
        archive.mkdir(parents=True)
        for partial in list(directory.iterdir()):
            if partial.is_file():
                partial.rename(archive/partial.name)
    save(stage_dir/(str(span['year'])+'.json'), dict(stage=stage, year=span['year'], status='running', updated_at=pd.Timestamp.now().isoformat()))
    first, last = str(span['start'].date()), str(span['end'].date())
    account_cfg = native.NativeAccountConfig(first, last, bundle, directory, log_level='error', liquidate_at_end_close=span['complete'])
    planned = ensure_flat_sessions(targets, calendar, first, last)
    planned = planned[planned.trading_date.between(first, last)]
    print(stage, span['year'], 'running', flush=True)
    started = perf_counter()
    import os
    cache_root = Path(os.environ.get("CTA_MARKET_ROOT", ROOT)).resolve()
    provider = RQDataOpeningWindows(market['bars'], market['instruments'], tick_map, execution_policy, cache_root/execution_settings['minute_cache'])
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
    annual.append(dict(year=span['year'], first_date=first, last_date=last, complete_year=bool(span['complete']), initial_capital=capital, ending_equity=float(equity.iloc[-1]), net_pnl=float(equity.iloc[-1]-capital), return_pct=float((equity.iloc[-1]/capital-1)*100), volatility_pct=float(returns.std()*np.sqrt(243)*100), sharpe=float(returns.mean()/returns.std()*np.sqrt(243)) if returns.std()>0 else None, max_drawdown_pct=float((1-equity/equity.cummax().clip(lower=capital)).max()*100), commission=float(trades.commission.sum()) if not trades.empty else 0))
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
    save(directory/'minute_sources.json', {str(path.relative_to(cache_root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in set(provider.sources)})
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
    save(stage_dir/(str(span['year'])+'.json'), dict(stage=stage, year=span['year'], status='year_completed', updated_at=pd.Timestamp.now().isoformat()))
    series.append(frame)
    all_trades.append(trades)
    all_positions.append(positions)
    return span['year']

def research_response_settings(response):
    settings = {'direct': (None, None), 'symmetric15': (15, None), 'down3_up15': (15, 3)}
    if response not in settings:
        raise ValueError('Unknown research final response')
    return settings[response]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--candidate-parameters', type=Path)
    parser.add_argument('--factor-weights', type=Path)
    parser.add_argument('--portfolio-signal-source', type=Path)
    parser.add_argument('--single-factor')
    parser.add_argument('--fixed-unit-exposure', action='store_true')
    parser.add_argument('--execution-policy', type=Path, default=ROOT/'config/opening_execution.json')
    parser.add_argument('--window-minutes', type=int, choices=[15])
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--compact-calibration',action='store_true')
    parser.add_argument('--prepared-cache-source', type=Path)
    parser.add_argument('--prepare-signals-only',action='store_true')
    parser.set_defaults(performance_baseline=None,prepared_cache_source=None,target_volatility=None)
    parser.add_argument('--calibration-only',action='store_true')
    parser.add_argument('--risk-variant', choices=['baseline', 'guarded', 'guarded_down3', 'guarded_down0', 'guarded_lw', 'guarded_sample', 'guarded_sector', 'guarded_lw_final15', 'guarded_lw_final_down3'], default='baseline')
    parser.add_argument('--sector-groups', type=Path, default=ROOT/'config/sector_risk_groups.json')
    parser.add_argument('--reuse-account-source', type=Path)
    parser.add_argument('--calibration-source', type=Path)
    parser.add_argument('--bias-calibration-design', type=Path)
    parser.add_argument('--normal-state-uncapped', action='store_true')
    parser.add_argument('--research-realized-target-cap40', action='store_true')
    parser.add_argument('--research-final-response', choices=['direct', 'symmetric15', 'down3_up15'])
    parser.add_argument('--original-lw-study', choices=['down0_up15', 'down3_up15', 'ceiling'])
    parser.add_argument('--prediction-ceiling', type=float)
    parser.add_argument('--workers', type=int, default=5)
    args=parser.parse_args()
    if bool(args.single_factor) != bool(args.fixed_unit_exposure) or (args.single_factor and not args.candidate_parameters):
        raise ValueError('Single-factor candidate accounts require fixed1x and an explicit candidate book')
    if args.fixed_unit_exposure and (args.risk_variant != 'baseline' or args.calibration_only):
        raise ValueError('Raw single-factor accounts cannot use risk calibration')
    if (args.factor_weights or args.portfolio_signal_source) and (not args.candidate_parameters or args.single_factor):
        raise ValueError('Custom weights and frozen combination signals require a candidate combination account')
    if bool(args.factor_weights) != bool(args.portfolio_signal_source):
        raise ValueError('Custom weights require an explicit unchanged portfolio signal source')
    if args.research_realized_target_cap40 and (args.risk_variant != 'guarded_lw_final_down3'
            or not args.factor_weights or args.calibration_source or args.bias_calibration_design
            or args.normal_state_uncapped or args.original_lw_study or args.research_final_response):
        raise ValueError('Cap40 study requires own-calibration neighborhood combination and no other controller')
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
    sector_groups = None
    if args.risk_variant == 'guarded_sector':
        sector_spec = read(args.sector_groups)
        sector_groups = {}
        for sector, products in sector_spec['groups'].items():
            for product in products:
                if product in sector_groups:
                    raise ValueError(f'Duplicate sector assignment: {product}')
                sector_groups[product] = sector
        if args.resume and read(output/'sector_groups.json') != sector_spec:
            raise ValueError('Resume sector grouping differs from saved batch')
        if not args.resume:
            save(output/'sector_groups.json', sector_spec)
    risk_settings = dict(variant=args.risk_variant, safety=args.risk_variant != 'baseline',
                         covariance_model={'guarded_lw': 'ledoit_wolf_correlation', 'guarded_lw_final15': 'ledoit_wolf_correlation',
                                           'guarded_lw_final_down3': 'ledoit_wolf_correlation', 'guarded_sample': 'sample_correlation',
                                           'guarded_sector': 'sector_block_correlation'}.get(args.risk_variant, 'constant_correlation'),
                         decrease_span={'guarded_down3': 3, 'guarded_down0': 0, 'guarded_lw_final_down3': 3}.get(args.risk_variant),
                         increase_span=15, history_window=60, calibration_window=250,
                         stale_quote_policy='No leverage when latest required return is missing; incomplete fresh history uses gross-risk bound and prohibits increases.')
    final_stage = args.risk_variant in ('guarded_lw_final15', 'guarded_lw_final_down3')
    if final_stage:
        risk_settings['smoothing_stage'] = 'after_account_calibration'
        risk_settings['warm_account'] = 'Single smoothing of raw LW multiplier without calibration; final account smooths raw times its own warm-account correction once.'
    if args.research_realized_target_cap40:
        risk_settings.update(research_realized_target_cap40=True, raw_multiplier_cap=20,
            protected_raw_multiplier_cap=10, final_multiplier_cap=40, calibration_cap=2,
            cap_stage='before single final smoother; no hidden unclipped smoothing state',
            realized_volatility_target_mode='own_uncalibrated_account_rolling250_soft10',
            forecast_risk_ceiling=None)
    calibration_source = args.calibration_source.resolve() if args.calibration_source else None
    bias_design = args.bias_calibration_design.resolve() if args.bias_calibration_design else None
    if args.original_lw_study is not None:
        if (args.risk_variant != 'guarded_lw' or calibration_source is None or bias_design is not None
                or args.normal_state_uncapped or args.research_final_response is not None):
            raise ValueError('Original LW study requires capped original LW and shared A calibration only')
        if args.reuse_account_source is None or args.reuse_account_source.resolve() != calibration_source:
            raise ValueError('Original LW study must reuse the original A warm account exactly')
        risk_settings['original_lw_study'] = args.original_lw_study
        if args.original_lw_study != 'ceiling':
            final_stage = True
            risk_settings['smoothing_stage'] = 'after_account_calibration'
            risk_settings['final_response_span'] = 15
            risk_settings['final_response_decrease_span'] = 0 if args.original_lw_study == 'down0_up15' else 3
        else:
            if args.prediction_ceiling is None or not np.isfinite(args.prediction_ceiling) or args.prediction_ceiling <= 0:
                raise ValueError('Ceiling study requires a finite positive prediction ceiling')
            risk_settings['prediction_ceiling'] = args.prediction_ceiling
            risk_settings['ceiling_recovery'] = 'Recheck unchanged A proposal every signal date; no added recovery smoother; abnormal no-increase uses previous capped result.'
    if args.prediction_ceiling is not None and args.original_lw_study != 'ceiling':
        raise ValueError('Prediction ceiling is only available in the original A ceiling study')
    if args.research_final_response is not None:
        if not args.normal_state_uncapped or bias_design is None or args.risk_variant != 'guarded_lw_final15':
            raise ValueError('Response control requires the uncapped E unit-reference calibration framework')
        final_response_span, final_response_decrease = research_response_settings(args.research_final_response)
        risk_settings['research_final_response'] = args.research_final_response
        risk_settings['final_response_span'] = final_response_span
        risk_settings['final_response_decrease_span'] = final_response_decrease
        risk_settings['response_study_control'] = 'E risk estimates, raw multipliers and unit-reference correction unchanged; B warm controls unchanged.'
    if args.normal_state_uncapped:
        if bias_design is None or args.risk_variant != 'guarded_lw_final15':
            raise ValueError('Normal-state cap study requires the unchanged D bias-calibration control')
        risk_settings['normal_state_cap_policy'] = 'uncapped_valid_risk_only'
        risk_settings['protected_state_raw_cap'] = 10
        risk_settings['warm_account_role'] = 'Unchanged capped B warm controls only; not an uncapped warm replay.'
    if bias_design is not None:
        if calibration_source is not None or args.risk_variant != 'guarded_lw_final15':
            raise ValueError('Bias-calibration research only replaces B calibration, without a second controller')
        bias_design.relative_to(ROOT)
        if args.reuse_account_source is None or args.reuse_account_source.resolve() != ROOT/'runs/unused_reference':
            raise ValueError('Bias-calibration research requires verified B controls')
        risk_settings.update(bias_calibration_design=str(bias_design.relative_to(ROOT)),
                             calibration_mode='unit_reference_bias_research_account',
                             missing_policy='graded', minimum_valid_fraction=.95, recovery_sessions=20,
                             warm_account='B warm account reused for controls only, not used to estimate correction.',
                             correction_timing='Observation-close coefficient affects following-session execution; no extra shift.')
    if calibration_source is not None:
        if not calibration_source.is_relative_to(ROOT) or calibration_source == output:
            raise ValueError('Calibration reference must be a different account inside this project')
        reference_settings = read(calibration_source/'run_settings.json')
        if reference_settings['risk_variant'] != 'guarded_lw' or risk_settings['covariance_model'] != 'ledoit_wolf_correlation':
            raise ValueError('Shared calibration study requires the original global LW reference')
        if reference_settings['target_volatility'] != target_volatility or read(calibration_source/'progress.json')['status'] != 'completed':
            raise ValueError('Calibration reference must be completed at the same target')
        risk_settings['calibration_source'] = str(calibration_source.relative_to(ROOT))
        risk_settings['calibration_mode'] = 'shared_reference_counterfactual_account'
        risk_settings['warm_account'] = 'Own warm account retained for controls only; correction uses the original LW reference warm account, not candidate realized volatility.'
    if sector_groups is not None:
        risk_settings['sector_groups'] = sector_groups
        risk_settings['sector_target'] = sector_spec['method']
    if settings_path.exists() and read(settings_path).get('risk_variant', 'baseline') != args.risk_variant:
        raise ValueError('Resume risk variant differs from saved batch')
    if settings_path.exists() and read(settings_path).get('risk_policy', {}).get('calibration_source') != risk_settings.get('calibration_source'):
        raise ValueError('Resume calibration reference differs from saved batch')
    if settings_path.exists() and read(settings_path).get('risk_policy', {}) != risk_settings:
        raise ValueError('Resume research risk policy differs from saved batch')
    if args.workers < 1:
        raise ValueError('Workers must be positive')
    save(settings_path, dict(annualization=243,target_volatility=target_volatility,
                            risk_model='unchanged_constant_correlation_60d_smoothing15_account_calibration250' if args.risk_variant == 'baseline' else args.risk_variant,
                            risk_variant=args.risk_variant, risk_policy=risk_settings))
    if args.fixed_unit_exposure:
        save(settings_path, dict(annualization=243, target_volatility=None, risk_model='none_fixed1x',
            risk_calculation=False, calibration=False, fixed_multiplier=1, single_factor=args.single_factor))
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
    if args.candidate_parameters:
        candidate = read(args.candidate_parameters)
        protocol = dict(protocol, members=candidate['members'], weights={args.single_factor: 1.} if args.single_factor else {name: .1 for name in candidate['members']})
        if args.factor_weights:
            weight_spec = read(args.factor_weights)
            weights = weight_spec['weights']
            if (set(weights) != set(candidate['members']) or not all(np.isfinite(value) and value > 0 for value in weights.values())
                    or not np.isclose(sum(weights.values()), 1., atol=1e-12, rtol=0)):
                raise ValueError('Factor weights must be positive, finite and sum to one across exactly ten candidates')
            if weight_spec.get('daily_weights_file'):
                daily_path = (ROOT/weight_spec['daily_weights_file']).resolve()
                daily_path.relative_to(ROOT)
                daily_weights = pd.read_parquet(daily_path)
                if (not isinstance(daily_weights.index, pd.DatetimeIndex) or not daily_weights.index.is_unique
                        or not daily_weights.index.is_monotonic_increasing or set(daily_weights.columns) != set(weights)
                        or not np.isfinite(daily_weights.to_numpy()).all() or daily_weights.le(0).any().any()
                        or not np.allclose(daily_weights.sum(axis=1), 1., atol=1e-12, rtol=0)):
                    raise ValueError('Daily factor budgets must be positive and sum to one on a unique ordered signal calendar')
            signal_source = args.portfolio_signal_source.resolve()
            signal_source.relative_to(ROOT)
            if (read(signal_source/'candidate_parameters.json') != candidate or
                    read(signal_source/'progress.json')['status'] not in ['completed', 'signals_prepared_account_not_run']):
                raise ValueError('Frozen portfolio signals must match the completed candidate parameter book')
            combined = pd.read_parquet(signal_source/'portfolio_signals.parquet')
            slots = pd.read_parquet(signal_source/'signal_slot_status.parquet')
            if set(combined.sleeve.unique()) != set(weights):
                raise ValueError('Frozen signal factor set mismatch')
            protocol = dict(protocol, weights=weights, factor_weighting=weight_spec,
                signal_source=str(signal_source.relative_to(ROOT)), conflict_reference='unchanged candidate nine-factor equal-budget reference')
            if weight_spec.get('daily_weights_file'):
                protocol['weights_role'] = 'Initialization only; actual dated budgets are in factor_weighting.daily_weights_file'
            save(output/'factor_weights.json', weight_spec)
        else:
            combined, slots = candidate_signals(data, market, calendar, read(ROOT/'config/annual_pools.json'), candidate['members'], args.single_factor)
        save(output/'candidate_parameters.json', candidate)
    else:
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
    if args.candidate_parameters:
        input_paths.extend([args.candidate_parameters.resolve(), ROOT/'scripts/single_context.py', ROOT/'config/single_factor_search_proposal.json'])
    if args.factor_weights:
        input_paths.extend([args.factor_weights.resolve(), *[args.portfolio_signal_source.resolve()/name for name in
            ['portfolio_signals.parquet', 'signal_slot_status.parquet', 'candidate_parameters.json', 'progress.json']]])
        if weight_spec.get('daily_weights_file'):
            input_paths.append((ROOT/weight_spec['daily_weights_file']).resolve())
    if bias_design is not None:
        input_paths.extend(bias_design/name for name in ['design_protocol.json', 'coverage_diagnostic.json',
                           'graded_missing_protocol.json', 'unit_reference_forecast_observation_pairs.parquet'])
        input_paths.extend((bias_design/'graded_missing_validation'/name) for name in [
                           'validation_results.json', '滚动250日偏差校准_仅诊断路径.parquet'])
    for reference in [calibration_source, args.reuse_account_source.resolve() if args.reuse_account_source else None]:
        if reference is not None:
            if not reference.is_relative_to(ROOT):
                raise ValueError('Reference must stay inside the project')
            input_paths.extend(reference/name for name in ['portfolio_signals.parquet', 'opening_execution_policy.json', 'run_settings.json', 'resume_inputs.json', 'calibration/checkpoint_leverage.parquet'])
            input_paths.extend(sorted((reference/'calibration').glob('20??/daily.parquet')))
    if sector_groups is not None:
        input_paths.append(args.sector_groups.resolve())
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
    if args.factor_weights and weight_spec.get('daily_weights_file'):
        weights = daily_weights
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
    risk_audit = []
    base_leverage = pd.Series(1., index=calendar) if args.fixed_unit_exposure else native.ex_ante_leverage(exposures.rename(columns={'exposure': 'capital_units'}), market, dominant, target=target_volatility, window=60, min_periods=40, cap=20 if args.research_realized_target_cap40 else 10, smoothing=15, prices=data['continuous_prices'],
                                           safety=risk_settings['safety'], decrease_span=risk_settings['decrease_span'], audit=risk_audit,
                                           covariance_model=risk_settings['covariance_model'], sector_groups=sector_groups)
    if args.research_realized_target_cap40:
        base_leverage = cap20_warm_multiplier(risk_audit)
    if risk_audit:
        pd.DataFrame(risk_audit).to_parquet(output/'risk_estimation_audit.parquet', index=False)
    reuse_source = args.reuse_account_source.resolve() if args.reuse_account_source else None
    if reuse_source:
        if reuse_source == output or not reuse_source.is_relative_to(ROOT):
            raise ValueError('Invalid reuse source')
        pd.testing.assert_frame_equal(combined, pd.read_parquet(reuse_source/'portfolio_signals.parquet'), check_exact=True)
        if execution_settings != read(reuse_source/'opening_execution_policy.json'):
            raise ValueError('Reuse source execution policy differs')
        reference_hashes = read(reuse_source/'resume_inputs.json')['hashes']
        for name, digest in reference_hashes.items():
            if name in ('scripts\\70_native_backtest.py', 'china_cta\\risk\\__init__.py'):
                continue
            if signature.get(name) != digest:
                raise ValueError(f'Reuse source input mismatch: {name}')
    def replay(stage, leverage):
        stage_dir = output/stage
        stage_dir.mkdir(exist_ok=True)
        reference_leverage = reuse_source/('calibration/checkpoint_leverage.parquet' if stage == 'calibration' else 'account/leverage.parquet') if reuse_source else None
        if reference_leverage and reference_leverage.exists():
            reference_series = pd.read_parquet(reference_leverage).leverage
            if leverage.index.equals(reference_series.index) and np.array_equal(leverage.to_numpy(), reference_series.to_numpy()):
                provenance_path = output/'reused_stages.json'
                provenance = read(provenance_path) if provenance_path.exists() else {}
                provenance[stage] = dict(source=str(reuse_source), exact_leverage=True, exact_signals=True,
                                         execution_and_data_hashes_verified=True)
                save(provenance_path, provenance)
                leverage.rename('leverage').to_frame().to_parquet(stage_dir/'checkpoint_leverage.parquet')
                print(stage, 'exact existing account reused', flush=True)
                if stage == 'calibration':
                    frames = [pd.read_parquet(path) for path in sorted((reuse_source/stage).glob('20??/daily.parquet'))]
                    return pd.concat(frames).sort_index(), [], pd.DataFrame(), pd.DataFrame(), []
                reference_account = reuse_source/'account'
                summary = read(reference_account/'complete.json')
                return (pd.read_parquet(reference_account/'daily.parquet'), summary['annual'],
                        pd.read_parquet(reference_account/'trades.parquet'),
                        pd.read_parquet(reference_account/'positions.parquet'), summary['year_end_closures'])
        cfg = native.NativeAccountConfig('2012-01-01', end, bundle, stage_dir, log_level='error')
        targets = native.build_target_exposures(exposures, dominant, market, leverage, cfg)
        saved_leverage = stage_dir/'checkpoint_leverage.parquet'
        leverage_frame = leverage.rename('leverage').to_frame()
        if saved_leverage.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(saved_leverage), leverage_frame, check_freq=False)
        else:
            leverage_frame.to_parquet(saved_leverage)
        series, annual, all_trades, all_positions, closures = [], [], [], [], []
        from concurrent.futures import ProcessPoolExecutor
        jobs=[span for span in spans if stage=='calibration' or span['year']>=2013]
        state=(stage_dir,stage,calendar,capital,market,bundle,targets,tick_map,nights,execution_settings,execution_policy,args,output)
        save(output/'progress.json',dict(stage=stage,status='running'))
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init_year,initargs=(state,)) as pool:
            for year in pool.map(run_year,reversed(jobs)):
                print(stage,year,'validated',flush=True)
        for span in jobs:
            frame,record,trades,positions,closure=load_year_checkpoint(stage_dir/str(span['year']),span,calendar,capital)
            series.append(frame)
            annual.append(record)
            all_trades.append(trades)
            all_positions.append(positions)
            if closure:closures.append(closure)
        total = pd.concat(series).sort_index()
        return total, annual, pd.concat(all_trades, ignore_index=True), pd.concat(all_positions, ignore_index=True), closures
    if args.fixed_unit_exposure:
        days, annual, trades, positions, closures = replay('annual_accounts', base_leverage)
        return save_candidate_raw_account(output, days, annual, trades, positions, closures, base_leverage, args)
    warm, _, _, _, _ = replay('calibration', base_leverage)
    from china_cta.risk import calibrate, calibration_multiplier, rolling_bias_diagnostic
    if calibration_source is not None:
        pd.testing.assert_frame_equal(combined, pd.read_parquet(calibration_source/'portfolio_signals.parquet'), check_exact=True)
        if execution_settings != read(calibration_source/'opening_execution_policy.json'):
            raise ValueError('Calibration reference execution settings differ')
        for name, digest in read(calibration_source/'resume_inputs.json')['hashes'].items():
            if name not in ('scripts\\70_native_backtest.py', 'china_cta\\risk\\__init__.py') and signature.get(name) != digest:
                raise ValueError(f'Calibration reference input mismatch: {name}')
        warm = pd.concat([pd.read_parquet(path) for path in sorted((calibration_source/'calibration').glob('20??/daily.parquet'))]).sort_index()
        warm.to_parquet(output/'reference_calibration_daily.parquet')
    calibration_base = pd.DataFrame(risk_audit).set_index('trading_date').raw_leverage.reindex(base_leverage.index) if final_stage else base_leverage
    if final_stage:
        calibration_base.rename('leverage').to_frame().to_parquet(output/'raw_leverage.parquet')
    research_correction = None
    if bias_design is not None:
        validated = read(bias_design/'graded_missing_validation/validation_results.json')
        for name, digest in validated['hashes'].items():
            if Path(name) == ROOT/'scripts/compare_nanhua_indices.py':
                continue
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Frozen bias design input changed: {name}')
        archived = pd.read_parquet(bias_design/'graded_missing_validation/滚动250日偏差校准_仅诊断路径.parquet')
        pairs = pd.read_parquet(bias_design/'unit_reference_forecast_observation_pairs.parquet')
        official = pd.DatetimeIndex(sorted(data['continuous_prices'].trading_date.unique()))
        expected_calendar = official[(official >= '2012-01-01') & (official <= pd.Timestamp(end))]
        pd.testing.assert_index_equal(archived.index, expected_calendar, check_names=False)
        diagnostic = rolling_bias_diagnostic(pairs, expected_calendar, missing_policy='graded')
        pd.testing.assert_series_equal(diagnostic.held_correction, archived.held_correction, check_exact=True)
        strict = rolling_bias_diagnostic(pairs, expected_calendar)
        pd.testing.assert_series_equal(diagnostic.held_correction, strict.held_correction, check_exact=True)
        reference = ROOT/read(bias_design/'design_protocol.json')['reference']
        pd.testing.assert_frame_equal(combined, pd.read_parquet(reference/'portfolio_signals.parquet'), check_exact=True)
        prior_audit = pd.read_parquet(reference/'risk_estimation_audit.parquet')
        current_audit = pd.DataFrame(risk_audit)
        for column in ['trading_date', 'predicted_volatility', 'raw_leverage', 'no_increase']:
            pd.testing.assert_series_equal(current_audit[column], prior_audit[column], check_exact=True)
        diagnostic.to_parquet(output/'bias_calibration_observation_ledger.parquet')
        research_correction = diagnostic.held_correction.reindex(base_leverage.index)
        before_start = base_leverage.index < diagnostic.index.min()
        research_correction.loc[before_start] = 1.
        if research_correction.isna().any():
            raise ValueError('Missing official observation-close correction; do not forward-fill gaps')
        save(output/'bias_calibration_controls.json', dict(strict_and_graded_exact=True,
             original_LW_raw_risk_exact=True, B_warm_control_only=True, no_full_sample_fit=True,
             first_ready_close=str(diagnostic.index[diagnostic.full_window_ready][0].date()),
             reference=str(reference), coefficient_not_account_PnL=True))
    if args.normal_state_uncapped:
        calibration_base = normal_state_uncapped_multiplier(risk_audit, target_volatility).reindex(base_leverage.index)
        calibration_base.rename('leverage').to_frame().to_parquet(output/'raw_leverage.parquet')
    correction = calibration_multiplier(warm, base_leverage.index, target_volatility) if research_correction is None else research_correction
    correction.rename('calibration').to_frame().to_parquet(output/'calibration_multiplier.parquet')
    if args.research_realized_target_cap40:
        leverage = cap40_calibrated_multiplier(warm, calibration_base, target_volatility,
            [record['trading_date'] for record in risk_audit if record['no_increase']])
    else:
        leverage=calibrate(warm,calibration_base,target_volatility,
                           no_increase_dates=[record['trading_date'] for record in risk_audit if record['no_increase']] if risk_settings['safety'] else None,
                           final_smoothing=risk_settings.get('final_response_span', 15 if final_stage else None),
                           decrease_span=risk_settings.get('final_response_decrease_span', risk_settings['decrease_span']),
                           research_correction=research_correction)
    if args.original_lw_study == 'ceiling':
        from china_cta.risk import final_prediction_ceiling
        leverage, ceiling_ledger = final_prediction_ceiling(leverage, risk_audit, args.prediction_ceiling)
        ceiling_ledger.to_parquet(output/'prediction_ceiling_ledger.parquet')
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
    summary = dict(account_mode='annual_reset_50m', target_volatility=target_volatility, total_net_pnl=float(days.net_pnl.sum()), daily_return_sharpe=float(days.net_return.mean()/days.net_return.std()*np.sqrt(243)), maximum_within_year_drawdown_pct=max(row['max_drawdown_pct'] for row in annual), annual=annual, year_end_closures=closures, no_cross_year_return_from_capital_reset=True, final_year_partial=True)
    save(aggregate/'complete.json', summary)
    policy = dict(protocol, task='10因子Carry缺失预算留现金与年度5000万元账户回测', account_mode='annual_reset_50m', carry_missing_policy='Reserve missing slots alongside active slots; valid-zero treatment unchanged. Stored signal is model_signal*active/(active+missing). Both risk targets are 10%.', carry_members=members, yearly_initial_capital=capital, within_year_sizing='live_equity', final_close='Complete years at exact final-session close, actual commission, no exit slippage or volume/price-limit restriction for the explicitly requested forced-close accounting assumption; regular trades retain original constraints.', first_signal='Previous official session close, including prior-year last session.', risk_calibration='250-session net account returns, annual capital flows excluded; no artificial reset returns.', partial_2026='Data ends2026-10-21; no fictitious year-end liquidation.', parent=source)
    policy['task'] = f"243日年化单轮10因子目标波动率{target_volatility:.0%}年度5000万元与{execution_policy.window_minutes}分钟撮合全周期回测"
    policy['target_volatility'] = target_volatility
    policy['risk_model'] = 'Unchanged constant-correlation estimate,60-session history,15-session leverage smoothing;250-session account calibration uses the same target.'
    policy['risk_policy'] = risk_settings
    if final_stage:
        policy['risk_model'] = args.risk_variant
    if args.risk_variant != 'baseline':
        policy['risk_model'] = args.risk_variant
        policy['task'] = '风险异常保护与非对称杠杆_'+args.risk_variant+'_243日十因子全周期回测'
    if args.risk_variant == 'guarded_lw':
        policy['task'] = '收缩相关矩阵与独立250日杠杆校准_243日十因子全周期回测'
    if args.risk_variant == 'guarded_sample':
        policy['task'] = '完整样本相关矩阵不收缩与独立杠杆校准_243日十因子全周期回测'
    if args.risk_variant == 'guarded_sector':
        policy['task'] = '静态板块分组收缩与独立杠杆校准_243日十因子全周期回测'
    if calibration_source is not None:
        policy['task'] = '全局LW共用A校准系数_'+args.risk_variant+'_243日十因子全周期机制对照'
        policy['risk_calibration'] = 'Shared original LW warm-account correction; controlled account replay, not independently calibrated candidate performance.'
    if bias_design is not None:
        policy['task'] = '全局LW单位参考偏差校准与B账户控制_243日十因子全周期研究'
        policy['risk_calibration'] = 'Replace B account-target calibration with causal unit-reference standardized-return sample deviation; graded missing-window policy, not an additional calibration or target fit.'
    if args.original_lw_study is not None:
        policy['task'] = '原LW共用A校准_杠杆响应与最终预测风险复核_'+args.original_lw_study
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
    execution_audit_source = reuse_source if reuse_source and (output/'reused_stages.json').exists() and 'annual_accounts' in read(output/'reused_stages.json') else output
    special_parts = [pd.read_csv(path) for path in sorted((execution_audit_source/'annual_accounts').glob('*/special_settlement_fills.csv')) if path.stat().st_size>3]
    special_fills = pd.concat(special_parts,ignore_index=True) if special_parts else pd.DataFrame()
    completion_parts = [pd.read_csv(path) for path in sorted((execution_audit_source/'annual_accounts').glob('*/execution_completion.csv'))]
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
                    '--account',str(aggregate),'--strategy-label',f'243日十因子{args.risk_variant}目标波动率{target_volatility:.0%}',
                    '--task-name',f'243日十因子{args.risk_variant}全周期绩效与南华指数完整对比',
                    '--output',str(comparison_output)],check=True)
    delivery_path = next(comparison_output.glob('*.html'))
    save(output/'progress.json', dict(status='completed',report=str(delivery_path)))
    print(delivery_path)

if __name__=='__main__':
    main()
