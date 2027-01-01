"""Compare the original-scale native account against available RQData NH indices."""
from pathlib import Path
import json, hashlib, html, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def configured_comparison():
    import argparse
    import base64
    import re
    import shutil
    import openpyxl
    from datetime import datetime, timezone

    parser=argparse.ArgumentParser(description='Compare a frozen native account with the configured user-supplied Nanhua benchmark.')
    parser.add_argument('--account',type=Path,required=True)
    parser.add_argument('--task-name',required=True)
    parser.add_argument('--strategy-label',default='单轮10因子组合')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--benchmark-config',type=Path,default=ROOT/'config/benchmark.json')
    parser.add_argument('--register-source',type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True,exist_ok=True)
    title=args.task_name.strip()
    if not title:raise ValueError('A concrete task name is required')
    filename=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',title)
    report_path=output/(filename+'.html')
    if report_path.exists():raise FileExistsError('Preserve prior report: '+str(report_path))
    config_path=args.benchmark_config.resolve()
    config_path.relative_to(ROOT)
    if args.register_source:
        digest=hashlib.sha256(args.register_source.read_bytes()).hexdigest()
        raw=ROOT/'data/benchmarks/nanhua'/('NH0100_NHF_'+digest[:12]+'.xlsx')
        raw.parent.mkdir(parents=True,exist_ok=True)
        if raw.exists():assert hashlib.sha256(raw.read_bytes()).hexdigest()==digest
        else:shutil.copyfile(args.register_source,raw)
    else:
        config=json.loads(config_path.read_text(encoding='utf-8'))
        raw=ROOT/config['raw_file'];digest=config['source_sha256']
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==digest
    with raw.open('rb') as stream:
        workbook=openpyxl.load_workbook(stream,read_only=True,data_only=True)
        sheet=workbook.active;sheet_name=sheet.title
        records=list(sheet.iter_rows(values_only=True));workbook.close()
    headers=list(records[0])
    assert headers[2]=='日期' and headers[6]=='收盘价(元)',headers
    valid=[];skipped=[]
    for number,row in enumerate(records[1:],2):
        if row[0]!='NH0100.NHF':
            if any(value is not None for value in row) and not str(row[0]).startswith('数据来源'):
                raise ValueError('Unexpected non-benchmark row '+str(number))
            skipped.append(dict(excel_row=number,values=[str(value) if value is not None else None for value in row]));continue
        stamp=pd.Timestamp(row[2])
        close=float(row[6])
        if pd.isna(stamp) or stamp!=stamp.normalize() or not np.isfinite(close) or close<=0:raise ValueError('Invalid benchmark date/close at '+str(number))
        valid.append(dict(trading_date=stamp,close=close,excel_row=number,published_return=float(row[7]) if row[7] is not None else None))
    benchmark=pd.DataFrame(valid).sort_values('trading_date').set_index('trading_date')
    assert not benchmark.index.duplicated().any()
    normalized=raw.parent/(raw.stem+'.parquet')
    if normalized.exists():pd.testing.assert_frame_equal(pd.read_parquet(normalized),benchmark)
    else:benchmark.to_parquet(normalized)
    if args.register_source:
        config=dict(name='南华商品综合指数',code='NH0100.NHF',raw_file=raw.relative_to(ROOT).as_posix(),normalized_file=normalized.relative_to(ROOT).as_posix(),source_sha256=digest,
            source='用户上传的历史Excel，表尾标注数据来源：Wind；仅作比较基准，策略行情仍使用米筐',sheet=sheet_name,date_column='C',close_column='G',
            first_date=str(benchmark.index.min().date()),last_date=str(benchmark.index.max().date()),rows=len(benchmark),annualization=243,risk_free_rate=0,
            alignment='Strict account-session coverage; benchmark close-to-close returns including prior close before first account session; no forward fill or interpolation.',
            report_naming='Each report filename, heading and chart title includes a concrete task name.')
        if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=config:raise FileExistsError('Existing benchmark configuration differs; preserve it before replacement')
        config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    account=args.account.resolve()
    daily=pd.read_parquet(account/'daily.parquet').sort_index()
    daily.index=pd.DatetimeIndex(daily.index).normalize()
    assert not daily.index.duplicated().any() and len(daily)>1
    annual_reset='external_cash_flow' in daily
    cash_flow=daily.external_cash_flow if annual_reset else pd.Series(0.,index=daily.index)
    denominator=(daily.equity.shift()+cash_flow).fillna(50_000_000.)
    expected=daily.equity/denominator-1
    np.testing.assert_allclose(expected,daily.net_return,atol=1e-12)
    missing=daily.index.difference(benchmark.index)
    pd.Series(missing,name='missing_benchmark_date').to_csv(output/'missing_benchmark_dates.csv',index=False)
    if len(missing):raise ValueError('Benchmark missing '+str(len(missing))+' account sessions; no filling permitted')
    previous=benchmark.index[benchmark.index<daily.index.min()]
    if not len(previous):raise ValueError('Prior benchmark close required to retain first account-session return')
    anchor=previous[-1]
    window=benchmark.loc[anchor:daily.index.max()]
    extra=window.index.difference(daily.index.union(pd.DatetimeIndex([anchor])))
    if len(extra):raise ValueError('Benchmark has extra sessions inside account period; inspect calendars rather than discard returns')
    benchmark_returns=window.close.pct_change(fill_method=None).reindex(daily.index)
    assert benchmark_returns.notna().all()
    returns=pd.DataFrame(dict(strategy=daily.net_return,benchmark=benchmark_returns))
    nav=(1+returns).cumprod()
    anchor_frame=pd.DataFrame(dict(strategy=[1.],benchmark=[1.]),index=pd.DatetimeIndex([anchor]))
    chart_nav=pd.concat([anchor_frame,nav])
    if annual_reset:
        np.testing.assert_allclose(daily.net_pnl,daily.equity-denominator,atol=1e-6)
        for year,part in daily.groupby(daily.index.year):
            np.testing.assert_allclose((1+part.net_return).prod(),part.equity.iloc[-1]/50_000_000.,atol=1e-10)
    else:
        np.testing.assert_allclose(nav.strategy,daily.equity/50_000_000.,atol=1e-10)
    np.testing.assert_allclose(nav.benchmark,window.close.reindex(daily.index)/window.close.loc[anchor],atol=1e-12)
    account_copy=output/'account_source';account_copy.mkdir(exist_ok=True)
    for name in ['daily.parquet','complete.json','parameters.json','leverage.parquet']:
        if (account/name).exists():shutil.copyfile(account/name,account_copy/name)
    def stats(values):
        wealth=(1+values).cumprod();vol=float(values.std(ddof=1)*np.sqrt(243))
        drawdown=1-wealth/wealth.cummax().clip(lower=1)
        trough=drawdown.idxmax()
        peak_value=max(1.,float(wealth.loc[:trough].max()))
        peak=str(wealth.loc[:trough].idxmax().date()) if wealth.loc[:trough].max()>=1 else '区间期初'
        recovered=wealth.loc[trough:][wealth.loc[trough:]>=peak_value-1e-12]
        annual_return=float(wealth.iloc[-1]**(243/len(values))-1)
        return dict(observations=len(values),total_return=float(wealth.iloc[-1]-1),annualized_return=float(wealth.iloc[-1]**(243/len(values))-1),
            annualized_volatility=vol,sharpe=float(values.mean()/values.std(ddof=1)*np.sqrt(243)) if vol else None,
            annualized_arithmetic_return=float(values.mean()*243),
            max_drawdown=float(drawdown.max()),calmar=annual_return/float(drawdown.max()) if drawdown.max()>0 else None,
            drawdown_peak=peak,drawdown_trough=str(trough.date()),drawdown_recovery=str(recovered.index[0].date()) if len(recovered) else '区间内未修复')
    periods=[('全周期',returns),('2013—2023开发期',returns.loc[:'2023-12-31']),('2024年后已见测试',returns.loc['2024-01-01':])]
    metrics=[]
    for period,frame in periods:
        if len(frame)<2:continue
        for series,label in [('strategy',args.strategy_label),('benchmark','南华商品综合指数')]:
            metrics.append(dict(period=period,series=series,name=label,start=str(frame.index.min().date()),end=str(frame.index.max().date()),**stats(frame[series])))
    annual=[]
    annual_metrics=[]
    for year,frame in returns.groupby(returns.index.year):
        strategy=float((1+frame.strategy).prod()-1);index_return=float((1+frame.benchmark).prod()-1)
        annual.append(dict(year=int(year),start=str(frame.index.min().date()),end=str(frame.index.max().date()),days=len(frame),strategy_return=strategy,benchmark_return=index_return,return_difference_pp=100*(strategy-index_return)))
        for series,label in [('strategy',args.strategy_label),('benchmark','南华商品综合指数')]:
            annual_metrics.append(dict(year=int(year),name=label,start=str(frame.index.min().date()),end=str(frame.index.max().date()),**stats(frame[series])))
    relative=returns.strategy-returns.benchmark
    tracking=float(relative.std(ddof=1)*np.sqrt(243))
    comparison=dict(daily_return_correlation=float(returns.strategy.corr(returns.benchmark)),annualized_tracking_error=tracking,
        information_ratio=float(relative.mean()*243/tracking) if tracking else None,
        relative_wealth_return=float(nav.strategy.iloc[-1]/nav.benchmark.iloc[-1]-1),
        calendar_years_outperforming=sum(row['strategy_return']>row['benchmark_return'] for row in annual),years=len(annual))
    manifest=dict(task_name=title,created_utc=datetime.now(timezone.utc).isoformat(),account=str(account),account_sha256=hashlib.sha256((account/'daily.parquet').read_bytes()).hexdigest(),
        benchmark_config=str(config_path),benchmark_source_sha256=digest,benchmark_rows=len(benchmark),benchmark_start=str(benchmark.index.min().date()),benchmark_end=str(benchmark.index.max().date()),
        comparison_start=str(daily.index.min().date()),comparison_end=str(daily.index.max().date()),prior_close_date=str(anchor.date()),first_day_included=True,missing_dates=0,extra_dates=0,
        skipped_excel_rows=skipped,source_sheet=sheet_name,source_range=f'A2:K{max(row["excel_row"] for row in valid)}',
        account_reused_without_refit=True,strategy_parameters_changed=False,annualization=243,risk_free_rate=0,annual_reset=annual_reset,strategy_label=args.strategy_label,source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        comparison='Strategy is a native long/short account after costs; the target is documented in the account batch run_settings.json. Benchmark is the supplied published index level, without matched leverage/costs. Returns and relative wealth are historical comparisons, not isolated alpha.')
    check=dict(status='passed',benchmark_dates_unique=True,full_account_calendar=True,first_day_return_retained=True,account_equity_reconciled=True,index_nav_reconciled=True,
        max_published_return_rounding_difference=float((benchmark.close.pct_change(fill_method=None)-benchmark.published_return).abs().max()))
    for name,values in [('metrics',metrics),('annual',annual),('annual_metrics',annual_metrics),('comparison',comparison),('manifest',manifest),('verification',check)]:
        (output/(name+'.json')).write_text(json.dumps(values,ensure_ascii=False,indent=2),encoding='utf-8')
    returns.to_csv(output/(filename+'_逐日收益.csv'),encoding='utf-8-sig');chart_nav.to_csv(output/(filename+'_对齐净值.csv'),encoding='utf-8-sig')
    pd.DataFrame(annual).to_csv(output/(filename+'_年度对比.csv'),index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,1,figsize=(13,12),sharex=True,layout='constrained')
    labels={'strategy':args.strategy_label,'benchmark':'南华商品综合指数'}
    for series in labels:
        axes[0].plot(chart_nav.index,chart_nav[series],label=labels[series])
        axes[1].plot(chart_nav.index,100*(chart_nav[series]/chart_nav[series].cummax()-1),label=labels[series])
    axes[0].set_yscale('log');axes[0].set_ylabel('时间加权参考净值（对数）' if annual_reset else '净值（对数）');axes[0].legend()
    axes[1].set_ylabel('回撤（%）')
    axes[2].plot(chart_nav.index,chart_nav.strategy/chart_nav.benchmark,color='#178070',label='策略净值 / 指数净值');axes[2].axhline(1,color='grey',ls='--');axes[2].set_ylabel('相对财富比');axes[2].legend()
    for axis in axes:axis.grid(alpha=.2);axis.axvline(pd.Timestamp('2024-01-01'),color='grey',ls=':',lw=.8)
    fig.suptitle(title+'｜共同区间净值、回撤与相对财富');chart=output/(filename+'_净值回撤.png');fig.savefig(chart,dpi=150);plt.close(fig)
    fig,axis=plt.subplots(figsize=(14,5),layout='constrained');positions=np.arange(len(annual));width=.38
    axis.bar(positions-width/2,[row['strategy_return']*100 for row in annual],width,label=labels['strategy'])
    axis.bar(positions+width/2,[row['benchmark_return']*100 for row in annual],width,label=labels['benchmark'])
    axis.set_xticks(positions,[str(row['year'])+('（截至10/21）' if row['year']==2026 else '') for row in annual],rotation=30);axis.set_ylabel('年度收益（%）');axis.axhline(0,color='grey',lw=.8);axis.legend();axis.grid(axis='y',alpha=.2);axis.set_title(title+'｜年度收益')
    annual_chart=output/(filename+'_年度收益.png');fig.savefig(annual_chart,dpi=150);plt.close(fig)
    def table(values):return '<div class="scroll">'+pd.DataFrame(values).to_html(index=False,float_format=lambda value:f'{value:.4f}')+'</div>'
    displayed=[dict(区间=row['period'],名称=row['name'],累计时间加权收益=f"{row['total_return']:.2%}",几何年化收益=f"{row['annualized_return']:.2%}",算术年化收益=f"{row['annualized_arithmetic_return']:.2%}",年化波动=f"{row['annualized_volatility']:.2%}",夏普=f"{row['sharpe']:.3f}" if row['sharpe'] is not None else '不适用',最大回撤=f"{row['max_drawdown']:.2%}",卡玛=f"{row['calmar']:.3f}" if row['calmar'] is not None else '不适用') for row in metrics]
    yearly_display=[dict(年份=row['year'],名称=row['name'],期间收益=f"{row['total_return']:.2%}",年化波动=f"{row['annualized_volatility']:.2%}",夏普=f"{row['sharpe']:.3f}" if row['sharpe'] is not None else '不适用',最大回撤=f"{row['max_drawdown']:.2%}",卡玛=f"{row['calmar']:.3f}" if row['calmar'] is not None else '不适用',回撤峰值日=row['drawdown_peak'],回撤谷底日=row['drawdown_trough'],修复日=row['drawdown_recovery'],交易日=row['observations'],起日=row['start'],止日=row['end']) for row in annual_metrics]
    drawdown_display=[dict(区间=row['period'],名称=row['name'],峰值日=row['drawdown_peak'],谷底日=row['drawdown_trough'],修复日=row['drawdown_recovery']) for row in metrics]
    annual_display=[dict(年份=row['year'],策略收益=f"{row['strategy_return']:.2%}",指数收益=f"{row['benchmark_return']:.2%}",收益差百分点=f"{row['return_difference_pp']:+.2f}",起日=row['start'],止日=row['end']) for row in annual]
    images=''.join('<img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">' for path in [chart,annual_chart])
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>body{font:16px Microsoft YaHei;margin:30px auto;max-width:1300px;padding:20px;line-height:1.8;color:#20354a}table{border-collapse:collapse}th,td{border:1px solid #cbd5df;padding:8px;white-space:nowrap}th{background:#edf2f7}.scroll{overflow:auto}img{max-width:100%}pre{white-space:pre-wrap;font-size:12px}</style><h1>'+html.escape(title)+'</h1>'
    document+=f'<p>比较区间：{manifest["comparison_start"]}至{manifest["comparison_end"]}，共{len(returns)}个交易日。沿用已完成的{html.escape(args.strategy_label)}账户，不重新调参或回测。指数使用用户提供的历史文件，附件注明Wind来源。文件覆盖至{manifest["benchmark_end"]}，比较仅截止策略最后一日，不延伸策略曲线。</p>'
    if annual_reset:
        actual_pnl=float(daily.net_pnl.sum())
        index_reset_pnl=50_000_000.*sum(row['benchmark_return'] for row in annual)
        document+=f'<h2>年度5000万元重置：实际金额与参考收益分开</h2><p>策略累计净损益为{actual_pnl/1e4:,.2f}万元；不是单笔5000万元跨年复利账户。作为单独参考，若南华指数每年也以5000万元重置，按公布指数收益计算的累计损益为{index_reset_pnl/1e4:,.2f}万元（不是可交易账户，未扣成本）。下方时间加权净值通过剔除年度重置现金流后的逐日收益连乘得到；累计/几何年化收益只表示时间加权参考表现，不表示实际账户跨年复利收益，不可用累计净损益直接冒充累计复利收益。2026仅截至10月21日；未进行虚构年末强平。</p>'
    document+='<h2>同区间指标</h2>'+table(displayed)+f'<p>日收益相关性：{comparison["daily_return_correlation"]:.3f}；年化跟踪误差：{tracking:.2%}；信息比率：{comparison["information_ratio"]:.3f}。相对财富比为两条归一化净值之比，并非净值之差。风险收益统计统一按243日、零无风险利率；2024年以后此前已查看，属于回顾性比较。</p>'+images+'<h2>年度比较</h2>'+table(annual_display)
    document+='<h2>逐年收益、波动率、夏普与回撤完整对比</h2>'+table(yearly_display)+'<h2>最大回撤发生及修复区间</h2>'+table(drawdown_display)+'<p>计算口径：年化波动＝日收益样本标准差×√243；零无风险夏普＝日收益均值÷样本标准差×√243；几何年化＝时间加权累计净值^(243/交易日数)−1；最大回撤从包含期初净值1的历史高点计算；卡玛＝几何年化收益÷最大回撤。全周期回撤不按年份清零；年度回撤按各年独立期初净值1计算。2026期间收益不是全年收益。策略为扣费、含撮合约束的多空账户，南华为未匹配杠杆/成本的公布指数，指标差异不等于可实现alpha。</p>'
    document+=f'<h2>日期与比较口径</h2><p>锚定上一个指数收盘日{anchor:%Y-%m-%d}，策略锚定初始5000万元，均为净值1；保留首个交易日收益，不因归一化丢掉首日盈亏。指数无缺失、无补值、无插值；年度收益由同一逐日收益复利计算，2026仅截至10月21日。策略允许多空，包含实际手续费、1tick滑点、保证金和整数手约束；指数点位不含同口径交易成本与动态杠杆，收益差不直接等于策略alpha。</p>'
    batch = account.parent
    settings_path = batch/'run_settings.json'
    if settings_path.is_file():
        settings = json.loads(settings_path.read_text(encoding='utf-8'))
        risk_variant = settings.get('risk_variant', 'baseline')
        risk_description = '沿用平均相关性、60日历史与双向15日倍数平滑。' if risk_variant == 'baseline' else f'研究对照方案为{html.escape(risk_variant)}：保留常相关风险模型与60日历史，加入缺价覆盖、异常禁止加杠杆及半正定检查；加杠杆15日平滑，降杠杆参数为{settings["risk_policy"]["decrease_span"] if settings["risk_policy"]["decrease_span"] is not None else 15}日（0表示立即下调）。'
        if risk_variant == 'guarded_lw':
            risk_description = '研究候选采用60日标准化收益的Ledoit–Wolf收缩相关矩阵，并还原各品种样本波动率；保留缺价覆盖、异常保护与双向15日倍率平滑，独立重算250日账户校准。'
        if risk_variant in ('guarded_lw_final15', 'guarded_lw_final_down3'):
            speed = '双向15跨度' if risk_variant == 'guarded_lw_final15' else '下降3/上升15跨度'
            risk_description = f'研究候选固定60日全局LW收缩风险模型，将唯一一道常规平滑置于原始倍率乘独立250日校准系数之后，采用{speed}EWM；预热账户只平滑原始倍率一次，异常保护优先于校准及平滑。未新增预测风险硬预算，正式配置未切换。'
        if risk_variant == 'guarded_sample':
            risk_description = '研究候选采用完整样本相关矩阵，不收缩；保留60日历史、缺价覆盖、异常保护与双向15日倍率平滑，独立重算250日账户校准。'
        if risk_variant == 'guarded_sector':
            risk_description = '研究候选按已保存的静态五板块分类构造块对角样本相关目标，沿用全局Ledoit–Wolf系数进行受控分组收缩；组内相关不收缩，跨组相关按1-alpha缩放，不假定板块必然独立。该系数不是板块目标下重新求得的最优参数；保留60日历史、异常保护、双向15日平滑和独立250日校准。不新增板块仓位限额。'
        if settings.get('risk_policy', {}).get('calibration_source'):
            risk_description = '本轮为共用原LW基准A逐日250日校准系数的控制变量账户，不是候选独立校准绩效；保留60日LW及最终倍率下降3/上升15平滑，异常保护优先。校准公式未变，未实施预测—实现偏差校准。'
        if settings.get('risk_policy', {}).get('bias_calibration_design'):
            risk_description = '本轮为单位参考偏差校准研究账户，以B最终双向15平滑账户为控制，仅替换校准系数来源。使用250个官方观察日内标准化单位参考收益的样本标准差倒数，上限2；系数在观察收盘后用于下一交易日执行。缺失分级规则为至少238有效配对及20连续有效配对后仅允许降低系数，完整250窗口才允许双向更新；首次就绪前为1。没有叠加原账户目标校准，没有按全样本拟合常数，也不保证实现10%波动。正式默认配置及LW研究基准未切换。'
        if settings.get('risk_policy', {}).get('normal_state_cap_policy'):
            risk_description = '正常状态原始倍率不截断的研究E：只取消风险有效、非空持仓且无异常标志时的原始倍率10截断，异常状态仍保留原倍率及禁止增加保护。沿用D同一单位参考250日偏差校准、最终双向15平滑及全部资金成交规则；B预热仅为复用控制产物。不构成正式采用，不保证实际波动达到10%。'
        target_description = '固定1倍原始信号，不计算组合风险、不设波动目标，也不使用250日校准。' if settings.get('risk_calculation') is False else f'先验风险倍数及250日账户校准均采用{settings["target_volatility"]:.0%}目标。'
        if settings.get('risk_calculation') is False:
            risk_description = '未按单因子波动率进行额外缩放。'
        if settings.get('risk_policy', {}).get('bias_calibration_design'):
            target_description = f'先验风险倍数采用{settings["target_volatility"]:.0%}软目标；250日校准改为修正单位参考的标准化投影波动尺度，不追踪最终账户至目标。'
        document += f'<h2>本轮风险目标与执行例外</h2><p>{target_description}目标不是实际波动率保证；{risk_description}未实施板块收缩、快速波动叠加或最终总倍率硬上限。普通成交为分钟收盘价加减1跳、每分钟实际成交量50%上限；完整年度年末收盘强平保留原例外。全品种Carry时效与现金槽位规则不变。</p>'
    special_path = batch/'special_settlement_fills.csv'
    if special_path.is_file():
        special = pd.read_csv(special_path)
        document += f'<p>特殊结算实际成交切片共{len(special)}条。此类成交使用标记的代理结算价，不代表按普通量限真实可成交。</p>'
        if len(special):
            columns = [name for name in ['trading_date','datetime','order_book_id','filled','execution_price','special_price_method','special_reason'] if name in special]
            document += table(special[columns].head(200))
    completion_paths = sorted((batch/'annual_accounts').glob('*/execution_completion.csv'))
    if completion_paths:
        completion = pd.concat([pd.read_csv(path) for path in completion_paths], ignore_index=True)
        document += f'<p>常规撮合结束仍未完成的合约交易日目标记录共{int((~completion.complete).sum())}条，不等于相同数量的整日零成交，也不能将未实现目标当作实际持仓。完整年度随后进行的收盘强平另行核对。</p>'
    validation_path = batch/'final_validation.json'
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding='utf-8'))
        document += '<h3>交易账本与两层目标核验</h3><pre>'+html.escape(json.dumps(validation,ensure_ascii=False,indent=2))+'</pre>'
    document+='<h2>基准登记与核验</h2><p>后续回测报告默认使用config/benchmark.json登记的该指数文件；策略行情来源不变。报告文件名、标题和图表均按具体任务区分。</p><pre>'+html.escape(json.dumps(dict(verification=check,comparison=comparison,manifest=manifest),ensure_ascii=False,indent=2))+'</pre></html>'
    report_path.write_text(document,encoding='utf-8')
    assert '\ufffd' not in document
    print(json.dumps(dict(report=str(report_path),metrics=metrics,comparison=comparison,verification=check),ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    if '--account' in sys.argv:
        configured_comparison()
        raise SystemExit(0)

