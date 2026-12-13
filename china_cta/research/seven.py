"""Prepare the common point-in-time universe and dispatch the report sleeves."""
import pandas as pd
from china_cta.data.annual_backtest import mask_annual_universe
from china_cta.factors.qualified import BUILDERS, PARAMETERS


def prepare_inputs(data, market, calendar, pools):
    p=data['continuous_prices'];close=p.pivot(index='trading_date',columns='underlying_symbol',values='close');u=data['universe']
    eligible=u.pivot(index='trading_date',columns='instrument',values='eligible').reindex_like(close).eq(True)
    # Match the research catalog's causal pre2013 universe warmup exactly.
    meta=market['instruments'].set_index('order_book_id');bars=market['bars']
    liq=bars[bars.volume.ge(1000)&bars.open_interest.ge(1000)][['trading_date','order_book_id']].copy()
    liq['instrument']=liq.order_book_id.map(meta['product'])
    liq=liq[['trading_date','instrument']].drop_duplicates().assign(eligible=True)
    first=meta.groupby('product').listed_date.min()
    liq=liq[(liq.trading_date-liq.instrument.map(first)).dt.days.ge(60)]
    picked=pd.DataFrame([dict(holding_year=y,underlying_symbol=n) for y in range(2010,2027) for n in pools[f'{y}_top60']])
    warm=mask_annual_universe(liq,picked,calendar).pivot(index='trading_date',columns='instrument',values='eligible').reindex_like(close).eq(True)
    eligible.loc[eligible.index<pd.Timestamp('2013-01-01')]=warm.loc[warm.index<pd.Timestamp('2013-01-01')]
    return {**data, "close": close, "eligible": eligible}


def signals(data, market, calendar, pools, book):
    if list(book) != list(BUILDERS) or book != PARAMETERS:
        raise ValueError("Frozen factor packages disagree with config/seven.json")
    inputs = prepare_inputs(data, market, calendar, pools)
    tables = []
    for name, builder in BUILDERS.items():
        table = builder(inputs)
        if table.empty or not table.factor_name.eq(name).all():
            raise ValueError(f"Invalid factor table for {name}")
        tables.append(table.assign(sleeve=name))
    return pd.concat(tables, ignore_index=True)
