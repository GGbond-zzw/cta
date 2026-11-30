"""Build dynamic mined-factor inputs from official adjusted prices and real contract bars."""
import argparse
import json
from pathlib import Path
import hashlib
import h5py
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prices',required=True,help='Official pre/prev_close_ratio continuous_prices.parquet, including warmup')
    p.add_argument('--master',required=True,help='Fresh official full Future metadata JSON')
    p.add_argument('--bundle',required=True)
    p.add_argument('--output',required=True,help='Write mining_panel.parquet in the research input directory')
    a=p.parse_args()
    if Path(a.output).exists(): raise ValueError('use a new output path; verify before replacing old inputs')
    prices=pd.read_parquet(a.prices).rename(columns={'underlying_symbol':'instrument'})
    prices['trading_date']=pd.to_datetime(prices.trading_date)
    master=pd.DataFrame(json.loads(Path(a.master).read_text(encoding='utf-8')))
    master=master[master.type.eq('Future') & ~master.symbol.str.contains('连续',na=False)].copy()
    for k in ['listed_date','de_listed_date']:master[k]=pd.to_datetime(master[k],errors='coerce')
    if master.listed_date.isna().any() or master.order_book_id.duplicated().any():raise ValueError('invalid real contract master')
    fields=['volume','total_turnover','open_interest'];frames=[]
    with h5py.File(Path(a.bundle)/'futures.h5','r') as h:
        for symbol,group in prices.groupby('instrument'):
            contracts=master[master.underlying_symbol.eq(symbol)]
            if contracts.empty:raise ValueError('missing product metadata '+symbol)
            dates=pd.DatetimeIndex(group.trading_date).sort_values()
            sums=pd.DataFrame(0.,index=dates,columns=fields);expected=pd.Series(0,index=dates);observed=expected.copy()
            for row in contracts.itertuples():
                active=dates[(dates>=row.listed_date)&((dates<=row.de_listed_date) if pd.notna(row.de_listed_date) else True)]
                if not len(active):continue
                expected.loc[active]+=1
                if row.order_book_id not in h:raise ValueError('missing real contract '+row.order_book_id)
                arr=h[row.order_book_id][()];ix=pd.DatetimeIndex(pd.to_datetime((arr['datetime']//1000000).astype(str)))
                keep=ix.isin(active);valid=ix[keep]
                if valid.has_duplicates:raise ValueError('duplicate real contract dates')
                values=pd.DataFrame({k:arr[k][keep] for k in fields},index=valid)
                if not np.isfinite(values).all().all() or values.lt(0).any().any():raise ValueError('invalid liquidity')
                sums.loc[valid]+=values;observed.loc[valid]+=1
            if not observed.eq(expected).all():raise ValueError('incomplete real-contract liquidity '+symbol)
            sums.loc[expected.eq(0)]=np.nan
            sums['active_contract_count']=expected;sums['liquidity_complete']=True
            sums['instrument']=symbol;sums.index.name='trading_date';frames.append(sums.reset_index())
    result=prices.drop(columns=fields,errors='ignore').merge(pd.concat(frames),on=['trading_date','instrument'],validate='one_to_one')
    result.attrs.update(liquidity_scope='all_real_contracts_aggregated',adjust_type='pre',adjust_method='prev_close_ratio',
                        source_sha256={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in [a.prices,a.master]})
    result.to_parquet(a.output,index=False)
    print('Saved',a.output,'rows',len(result),'end',result.trading_date.max())


if __name__=='__main__':main()
