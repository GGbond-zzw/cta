import pandas as pd

def load_inputs(source,end):
    data={k:pd.read_parquet(source/(k+'.parquet')) for k in ['continuous_prices','contract_snapshots','dominant_map','mining_panel','universe']}
    data['continuous_prices'].attrs.update(usage='signal_research_only',cash_pnl_allowed=False,adjust_type='pre',adjust_method='prev_close_ratio')
    a,b=[pd.read_parquet(source/f'native_bars_{n}.parquet') for n in (44,46)]
    bars=pd.concat([a[a.trading_date.le('2023-12-31')],b[b.trading_date.le(end)]],ignore_index=True).drop_duplicates(['trading_date','order_book_id']).sort_values(['trading_date','order_book_id'])
    meta=pd.concat([pd.read_parquet(source/f'native_instruments_{n}.parquet') for n in (44,46)],ignore_index=True).drop_duplicates('order_book_id')
    return data,dict(bars=bars,instruments=meta),pd.DatetimeIndex(sorted(bars.trading_date.unique()))
