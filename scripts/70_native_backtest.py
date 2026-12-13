"""Replay the seven-factor report from Ricequant data and frozen parameters."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from china_cta.research.seven import signals
from china_cta.data.annual_backtest import ensure_flat_sessions
from china_cta.formal_backtest import native_account as native
CAPITAL=50_000_000.
WARM='2012-01-01'
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda v: v.item()),encoding='utf-8')

def account_metrics(equity, trades, multipliers, capital=50_000_000.):
    equity=equity.sort_index().astype(float)
    prior=equity.shift(1).fillna(capital)
    returns=equity/prior-1
    peak=equity.cummax().clip(lower=capital)
    turnover=pd.Series(0.,index=equity.index)
    if not trades.empty:
        t=trades.copy()
        dates=pd.to_datetime(t['trading_datetime']).dt.normalize()
        sizes=t.order_book_id.map(multipliers)
        if sizes.isna().any():raise ValueError('Missing contract multiplier')
        amounts=(t.last_quantity.abs()*t.last_price.abs()*sizes).groupby(dates).sum()
        if not amounts.index.isin(equity.index).all():raise ValueError('Unmapped trade date')
        turnover=amounts.reindex(equity.index,fill_value=0.)/prior
    sd=returns.std(ddof=1)
    return dict(sharpe=float(returns.mean()/sd*np.sqrt(252)) if sd>0 else None,
                max_drawdown=float((1-equity/peak).max()),turnover=float(turnover.mean()),
                annualized_return=float((equity.iloc[-1]/capital)**(252/len(equity))-1) if equity.iloc[-1]>0 else -1.,
                annualized_volatility=float(sd*np.sqrt(252)),days=len(equity),
                total_return=float(equity.iloc[-1]/capital-1),ending_equity=float(equity.iloc[-1]),
                commission=float(trades.commission.sum()) if not trades.empty else 0.)
def annual_metrics(equity,trades,multipliers):
    rows=[]
    for year,eq in equity.groupby(equity.index.year):
        prior=equity[equity.index<eq.index.min()]
        capital=float(prior.iloc[-1]) if len(prior) else 50_000_000.
        t=trades[pd.to_datetime(trades.trading_datetime).dt.year.eq(year)] if not trades.empty else trades
        rows.append(dict(year=int(year),**account_metrics(eq,t,multipliers,capital)))
    return rows
def correction(equity,target):
    vol=equity.pct_change().rolling(250,min_periods=250).std(ddof=1)*np.sqrt(252)
    return (target/vol.replace(0,np.nan)).clip(upper=2.).fillna(1.)

class Accounts:
    def __init__(self,data,market,calendar):
        self.data=data;self.market=market;self.calendar=list(calendar)
        terms=market['terms'].set_index('product').tick_size
        self.ticks={str(r.order_book_id):float(terms.get(r.product,0) or 0) for r in market['instruments'].itertuples()}
        self.mult=market['instruments'].set_index('order_book_id').contract_multiplier.to_dict()
        self.nights=native.night_products(market['instruments'])
        self.dom=data['dominant_map'].rename(columns={'underlying_symbol':'product'})

    def evaluate(self,name,q,table,target=None,weights=None):
        dest=OUT/'accounts'/name
        if (dest/'complete.json').exists():
            return read(dest/'complete.json'),pd.read_parquet(dest/'daily.parquet'),dest
        dest.mkdir(parents=True,exist_ok=True)
        sig=table[table.trading_date.between(WARM,END)].rename(columns={'instrument':'product'})
        if 'sleeve' not in sig:sig=sig.assign(sleeve=name)
        exposure=native.combine_sleeves(sig,weights or {name:1.})
        if exposure.empty:raise ValueError('No exposure')
        def replay(first,lev):
            cfg=native.NativeAccountConfig(first,END,BUNDLE,dest,strategy_name=name,log_level='error')
            targets=native.build_target_exposures(exposure,self.dom,self.market,lev,cfg)
            targets=ensure_flat_sessions(targets[targets.trading_date.between(first,END)],self.calendar,first,END)
            result=native.run_native_account_dynamic(targets,cfg,tick_sizes=self.ticks,night_products=self.nights,session_calendar=self.calendar)
            if result.get('unprocessed_dates'):raise RuntimeError('Unprocessed sessions')
            return result
        if target is None:result=replay(START,None)
        elif getattr(self,'risk_override',None) is not None:
            result=replay(START,self.risk_override)
        else:
            lev=native.ex_ante_leverage(exposure.rename(columns={'exposure':'capital_units'}),self.market,self.dom,target=target,window=60,cap=10.,min_periods=40,prices=self.data['continuous_prices'],smoothing=15)
            warm=replay(WARM,lev)
            adjust=correction(native.daily_equity(warm),target).reindex(lev.index,method='ffill').fillna(1.)
            final_leverage=lev*adjust
            final_leverage.rename('leverage').to_frame().to_parquet(dest/'leverage.parquet')
            result=replay(START,final_leverage)
        eq=native.daily_equity(result).sort_index();trades=result['trades']
        m=account_metrics(eq,trades,self.mult)
        ret=eq/eq.shift(1).fillna(CAPITAL)-1
        daily=pd.DataFrame(dict(net_return=ret,equity=eq,turnover=0.))
        if not trades.empty:
            mult=trades.order_book_id.map(self.mult);assert mult.notna().all()
            amount=(trades.last_quantity.abs()*trades.last_price.abs()*mult).groupby(pd.to_datetime(trades.trading_datetime).dt.normalize()).sum()
            daily['turnover']=amount.reindex(eq.index,fill_value=0.)/eq.shift(1).fillna(CAPITAL)
        expected=pd.DatetimeIndex(self.calendar);expected=expected[(expected>=START)&(expected<=END)]
        assert eq.index.equals(expected),'Calendar gaps'
        np.testing.assert_allclose(m['sharpe'],ret.mean()/ret.std(ddof=1)*np.sqrt(252),atol=1e-10)
        np.testing.assert_allclose(m['max_drawdown'],(1-eq/eq.cummax().clip(lower=CAPITAL)).max(),atol=1e-10)
        np.testing.assert_allclose(m['turnover'],daily.turnover.mean(),atol=1e-12)
        m.update(active_days=int(ret.abs().gt(1e-12).sum()),positive_years=int(sum((1+r).prod()>1 for _,r in ret.groupby(ret.index.year))),annual=annual_metrics(eq,trades,self.mult),target_volatility=target,first_date=str(eq.index.min().date()),last_date=str(eq.index.max().date()))
        daily.to_parquet(dest/'daily.parquet');trades.to_parquet(dest/'trades.parquet',index=False)
        result['positions'].to_parquet(dest/'positions.parquet',index=False)
        save(dest/'parameters.json',dict(name=name,params=q,target=target,weights=weights,initial_capital=CAPITAL))
        save(dest/'complete.json',m)
        return m,daily,dest

def main():
    global OUT,BUNDLE,START,END
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=ROOT.parent/'seven_factor_private')
    parser.add_argument('--bundle',type=Path,default=ROOT.parent/'china-cta/data/rqalpha_bundle_futures_smoke/bundle')
    parser.add_argument('--out-dir',type=Path,default=ROOT/'results/replay')
    parser.add_argument('--singles',action='store_true',help='Replay each individual unlevered sleeve')
    parser.add_argument('--ablation',action='store_true')
    args=parser.parse_args()
    BUNDLE=args.bundle.resolve()
    source=args.inputs.resolve()
    OUT=args.out_dir.resolve()
    for key,digest in read(ROOT/'config/input_hashes.json').items():
        directory,filename=key.split('/')
        path=(BUNDLE if directory=='bundle' else source)/filename
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                raise ValueError('Different input: '+str(path))
    OUT.mkdir(parents=True,exist_ok=False)
    protocol=read(ROOT/'config/seven.json')
    START,END=protocol['start'],protocol['end']
    book=protocol['members']
    data={k:pd.read_parquet(source/(k+'.parquet')) for k in ['continuous_prices','contract_snapshots','dominant_map','mining_panel','universe']}
    data['continuous_prices'].attrs.update(usage='signal_research_only',cash_pnl_allowed=False,adjust_type='pre',adjust_method='prev_close_ratio')
    cache=pc=source
    b=pd.read_parquet(cache/'native_bars_46.parquet');a=pd.read_parquet(pc/'native_bars_44.parquet');a=a[a.trading_date.le('2023-12-31')]
    bars=pd.concat([a,b[b.trading_date.le(END)]],ignore_index=True).drop_duplicates(['trading_date','order_book_id'],keep='first').sort_values(['trading_date','order_book_id'])
    meta=pd.concat([pd.read_parquet(pc/'native_instruments_44.parquet'),pd.read_parquet(cache/'native_instruments_46.parquet')],ignore_index=True).drop_duplicates('order_book_id',keep='first')
    market=dict(bars=bars,instruments=meta,terms=native.load_future_info(BUNDLE));calendar=pd.DatetimeIndex(sorted(bars.trading_date.unique()))

    print('Building seven factors',flush=True)
    signal=signals(data,market,calendar,read(source/'pools.json'),book)
    signal.to_parquet(OUT/'signals.parquet',index=False)
    engine=Accounts(data,market,calendar)
    print('Replaying native account',flush=True)
    metrics,daily,dest=engine.evaluate('equal_weight7',book,signal,protocol['target'],protocol['weights'])
    print(metrics['ending_equity'],flush=True)
    if args.singles:
        for name,params in book.items():
            engine.evaluate(name,params,signal.loc[signal.sleeve.eq(name)].drop(columns='sleeve'))
    if args.ablation:
        engine.risk_override=pd.read_parquet(dest/'leverage.parquet').leverage
        effects=[]
        for name in book:
            other,_,_=engine.evaluate('without_'+name,book,signal[signal.sleeve.ne(name)],protocol['target'],{n:v for n,v in protocol['weights'].items() if n!=name})
            effects.append(dict(factor=name,sharpe_increment=metrics['sharpe']-other['sharpe'],
                                drawdown_increment=metrics['max_drawdown']-other['max_drawdown'],
                                without_annual_volatility=other['annualized_volatility']))
        save(OUT/'contributions.json',effects)

if __name__=='__main__':
    main()
