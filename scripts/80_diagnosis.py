from pathlib import Path
import json, base64, zipfile, html
import numpy as np
import pandas as pd

import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description="Reconcile fills and attribute drawdowns after --singles.")
parser.add_argument('--inputs',type=Path,default=ROOT.parent/'seven_factor_private')
parser.add_argument('--run',type=Path,default=ROOT/'results/replay')
args=parser.parse_args()
SEVEN=args.run
SRC=SEVEN/'accounts'
OUT=SEVEN/'diagnosis'
OUT.mkdir(exist_ok=True)
CAP=50_000_000
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
book=read(ROOT/'config/seven.json')['members']
NAMES=dict(zip(book,['历史偏度','截面动量','平滑收盘Carry','成交量爆发波动反转','相对Carry','波动率归一化Carry','趋势加速度']))
NAMES['equal_weight7']='7因子组合（20%目标）'
paths={n:SRC/n for n in book};paths['equal_weight7']=SEVEN/'accounts/equal_weight7'
def save(n,o):
    (OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')
def records(d):return json.loads(d.to_json(orient='records',date_format='iso',force_ascii=False))
def stat(d):
    r=d.net_return;eq=d.equity
    return dict(sharpe=float(r.mean()/r.std()*np.sqrt(252)),cagr=float((eq.iloc[-1]/CAP)**(252/len(r))-1),vol=float(r.std()*np.sqrt(252)),dd=float((1-eq/eq.cummax().clip(lower=CAP)).max()),pnl=float(eq.iloc[-1]-CAP),turnover=float(d.turnover.mean()))
def episodes(eq,limit=3):
    peak=CAP;peakdate=eq.index[0]-pd.Timedelta(days=1);active=None;out=[]
    for date,val in eq.items():
        if val>=peak:
            if active:
                active['recovery']=date;active['underwater_sessions']=len(eq.loc[active['peak']:date])-1;out.append(active);active=None
            peak=float(val);peakdate=date
        else:
            dd=1-val/peak
            if active is None:active=dict(peak=peakdate,peak_equity=peak,trough=date,trough_equity=float(val),dd=float(dd),recovery=None)
            elif dd>active['dd']:active.update(trough=date,trough_equity=float(val),dd=float(dd))
    if active:
        active['underwater_sessions']=len(eq.loc[active['peak']:])-1;out.append(active)
    return sorted(out,key=lambda x:x['dd'],reverse=True)[:limit]

def main():
    # Native accounts settle against CLOSE. Reconstruct actual signed fills,
    # including round trips, with recorded fill prices (slippage already inside).
    pc=hc=args.inputs
    b1=pd.read_parquet(pc/'native_bars_44.parquet');b2=pd.read_parquet(hc/'native_bars_46.parquet')
    bars=pd.concat([b1[b1.trading_date.le('2023-12-31')],b2[b2.trading_date.le('2026-10-21')],b1[b1.trading_date.le('2026-10-21')]]).drop_duplicates(['trading_date','order_book_id'])
    instruments=pd.concat([pd.read_parquet(pc/'native_instruments_44.parquet'),pd.read_parquet(hc/'native_instruments_46.parquet')]).drop_duplicates('order_book_id').set_index('order_book_id')
    bars=bars.sort_values(['order_book_id','trading_date'])
    bars['prior_close']=bars.groupby('order_book_id').close.shift()
    quotes=bars.set_index(['trading_date','order_book_id'])[['open','close','prior_close']]
    ds={n:pd.read_parquet(p/'daily.parquet') for n,p in paths.items()};idx=next(iter(ds.values())).index
    audits=[];panels={};summaries=[];eps={};annual=[]
    for n,p in paths.items():
        d=ds[n];assert idx.equals(d.index)
        np.testing.assert_allclose(d.equity/d.equity.shift().fillna(CAP)-1,d.net_return,atol=1e-12)
        pos=pd.read_parquet(p/'positions.parquet');t=pd.read_parquet(p/'trades.parquet')
        q=pos.pivot_table(index='trading_date',columns='order_book_id',values='quantity',aggfunc='sum').reindex(idx).fillna(0)
        q.index.name='trading_date'
        prev=q.shift().fillna(0).stack();prev=prev[prev.ne(0)].rename('previous_quantity')
        t['trading_date']=pd.to_datetime(t.trading_datetime).dt.normalize()
        t['signed_quantity']=t.last_quantity*np.where(t.side.eq('BUY'),1,-1)
        t['signed_fill_value']=t.signed_quantity*t.last_price
        t['mult']=t.order_book_id.map(instruments.contract_multiplier)
        assert t.mult.notna().all()
        tq=t.groupby(['trading_date','order_book_id']).agg(signed_quantity=('signed_quantity','sum'),signed_fill_value=('signed_fill_value','sum'),commission=('commission','sum'),traded_quantity=('last_quantity','sum'))
        panel=pd.concat([prev,tq],axis=1).fillna(0).join(quotes)
        panel['mult']=panel.index.get_level_values('order_book_id').map(instruments.contract_multiplier)
        assert panel[['mult','close']].notna().all().all(), panel[panel[['mult','close']].isna().any(axis=1)].head(10).to_string()
        panel['holding_pnl']=panel.previous_quantity*panel.mult*(panel.close-panel.prior_close).fillna(0)
        panel['execution_pnl']=panel.mult*(panel.signed_quantity*panel.close-panel.signed_fill_value)
        panel['net_pnl']=panel.holding_pnl+panel.execution_pnl-panel.commission
        actual=d.equity.diff().fillna(d.equity.iloc[0]-CAP)
        computed=panel.net_pnl.groupby(level=0).sum().reindex(idx,fill_value=0)
        residual=actual-computed
        audits.append(dict(account=n,max_daily_residual_yuan=float(residual.abs().max()),total_residual_yuan=float(residual.sum()),commission=float(t.commission.sum())))
        # Actual quantities must equal signed executions, even across reversals.
        delta=q-q.shift().fillna(0)
        executed=tq.signed_quantity.unstack().reindex(index=idx,columns=q.columns).fillna(0)
        np.testing.assert_allclose(delta,executed,atol=1e-8)
        assert residual.abs().max()<1., (n,residual.abs().nlargest(5))
        panel=panel.reset_index();panel['product']=panel.order_book_id.map(instruments['product'])
        panel['previous_capital']=panel.trading_date.map(d.equity.shift().fillna(CAP))
        panel['daily_return_contribution']=panel.net_pnl/panel.previous_capital
        panel.to_parquet(OUT/(n+'_ledger.parquet'),index=False);panels[n]=panel
        gross=(panel.previous_quantity.abs()*panel.mult*panel.prior_close/panel.previous_capital).groupby(panel.trading_date).sum().reindex(idx,fill_value=0)
        summary=dict(factor=n,name=NAMES[n],**stat(d),commission=float(t.commission.sum()),gross_pnl=float(panel.holding_pnl.sum()+panel.execution_pnl.sum()),mean_previous_gross_notional_ratio=float(gross.mean()),max_previous_gross_notional_ratio=float(gross.max()))
        summaries.append(summary);eps[n]=episodes(d.equity)
        for y,g in d.groupby(d.index.year):
            annual.append(dict(factor=n,name=NAMES[n],year=int(y),return_pct=float(((1+g.net_return).prod()-1)*100),sharpe=float(g.net_return.mean()/g.net_return.std()*np.sqrt(252))))
        print('ledger_ok',n,audits[-1],flush=True)
    save('verification.json',dict(status='passed',accounts=audits,formula='previous_signed_quantity*mult*(close-prior_close)+mult*sum(signed_fill_qty*(close-fill_price))-actual_commission',settlement='close',slippage='already in actual fill prices; not subtracted twice'))
    save('summary.json',summaries);save('drawdown_episodes.json',eps);save('annual.json',annual)
    # PIT research basket: membership from the supplied eligible universe.
    inp=args.inputs
    prices=pd.read_parquet(inp/'continuous_prices.parquet');u=pd.read_parquet(inp/'universe.parquet')
    close=prices.pivot(index='trading_date',columns='underlying_symbol',values='close').sort_index()
    eligible=u.pivot(index='trading_date',columns='instrument',values='eligible').reindex_like(close).fillna(False).astype(bool)
    # The exported trading universe begins in 2013. Extend ONLY the market
    # classifier warmup with the already frozen prior-year liquidity pools.
    pool=read(args.inputs/'pools.json')
    pv=prices.pivot(index='trading_date',columns='underlying_symbol',values='volume').reindex_like(close)
    for y in [2010,2011,2012]:
        rows=close.index.year==y
        eligible.loc[rows]=np.broadcast_to(close.columns.isin(pool[f'{y}_top60']),(int(rows.sum()),len(close.columns))) & pv.loc[rows].gt(0)
    r=close.pct_change(fill_method=None).where(eligible.shift(1).fillna(False))
    market=r.mean(axis=1);log=np.log1p(market)
    # Direction and volatility use only information through t-1.
    trendz=log.rolling(60,min_periods=60).sum()/(log.rolling(60,min_periods=60).std()*np.sqrt(60))
    v=market.rolling(20,min_periods=20).std()*np.sqrt(252)
    qlo=v.shift().rolling(756,min_periods=252).quantile(.3);qhi=v.shift().rolling(756,min_periods=252).quantile(.7)
    reg=pd.DataFrame(dict(basket_return=market,trend_z=trendz.shift(),vol=v.shift(),vol_low=qlo.shift(),vol_high=qhi.shift(),eligible_products=r.notna().sum(axis=1)))
    reg['direction']=np.select([reg.trend_z.gt(1),reg.trend_z.lt(-1)],['上涨趋势','下跌趋势'],default='震荡/弱趋势')
    reg['vol_regime']=np.select([reg.vol.gt(reg.vol_high),reg.vol.lt(reg.vol_low)],['高波动','低波动'],default='中波动')
    reg.loc[reg[['trend_z','vol','vol_low','vol_high']].isna().any(axis=1),['direction','vol_regime']]='不可分类'
    reg=reg.reindex(idx)
    print('classification_missing',reg.isna().sum().to_dict(),reg.direction.value_counts().to_dict(),flush=True)
    assert reg.notna().all().all() and not reg.direction.eq('不可分类').any()
    reg['regime']=reg.direction+' × '+reg.vol_regime
    reg.to_parquet(OUT/'market_regimes.parquet')
    cond=[];product=[];episode_detail=[]
    for n,d in ds.items():
        for kind in ['direction','vol_regime','regime']:
            for label,dates in reg.groupby(kind).groups.items():
                x=d.loc[dates].net_return
                cond.append(dict(factor=n,name=NAMES[n],classification=kind,regime=label,days=len(x),mean_daily_bp=float(x.mean()*10000),conditional_sharpe=float(x.mean()/x.std()*np.sqrt(252)),positive_day_pct=float(x.gt(0).mean()*100),sum_daily_return_pp=float(x.sum()*100)))
        p=panels[n]
        for scope,start,end in [('全周期','2013','2026-10-21'),('2013—2023','2013','2023-12-31'),('2024—2026','2024','2026-10-21')]:
            z=p[p.trading_date.between(start,end)]
            a=z.groupby('product')[['net_pnl','commission','holding_pnl','execution_pnl','daily_return_contribution']].sum().reset_index()
            a['factor']=n;a['scope']=scope;product.extend(records(a))
        for e in eps[n]:
            z=p[p.trading_date.gt(e['peak'])&p.trading_date.le(e['trough'])]
            a=z.groupby('product')[['net_pnl','holding_pnl','execution_pnl','commission']].sum().sort_values('net_pnl')
            assert abs(z.net_pnl.sum()-(e['trough_equity']-e['peak_equity']))<2
            days=reg.loc[(reg.index>e['peak'])&(reg.index<=e['trough'])]
            worst=z.groupby('trading_date').net_pnl.sum().nsmallest(5)
            bad=[]
            for date,val in worst.items():
                zz=z[z.trading_date.eq(date)].nsmallest(3,'net_pnl')
                bad.append(dict(date=date,loss=float(val),contracts=records(zz[['order_book_id','previous_quantity','prior_close','close','holding_pnl','execution_pnl','commission','net_pnl']])))
            episode_detail.append(dict(factor=n,name=NAMES[n],**e,loss_yuan=float(z.net_pnl.sum()),holding_pnl=float(z.holding_pnl.sum()),execution_pnl=float(z.execution_pnl.sum()),commission=float(z.commission.sum()),long_holding_pnl=float(z.loc[z.previous_quantity.gt(0),'holding_pnl'].sum()),short_holding_pnl=float(z.loc[z.previous_quantity.lt(0),'holding_pnl'].sum()),products=records(a.reset_index()),regime_days=days.regime.value_counts().to_dict(),worst_days=bad))
    save('conditional_performance.json',cond);save('product_attribution.json',product);save('episode_attribution.json',episode_detail)
    pd.DataFrame({n:d.net_return for n,d in ds.items()}).to_parquet(OUT/'daily_returns.parquet')
    print('ANALYSIS_READY',flush=True)

if __name__=='__main__':
    main()
