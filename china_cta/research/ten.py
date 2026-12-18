"""Prepare the common point-in-time universe and dispatch the report sleeves."""
import pandas as pd
import numpy as np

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


from china_cta.portfolio import reserve_all_signal_slots, combine_sleeves
from china_cta.data.inputs import load_inputs

def signals(data, market, calendar, pools, book):
    if book != PARAMETERS:
        raise ValueError('Parameters differ from ten.json')
    inputs = prepare_inputs(data, market, calendar, pools)
    tables = []
    for name, builder in BUILDERS.items():
        if name == 'liquidation_conflict_factor':
            break
        table = builder(inputs)
        if name == 'cta_acceleration':
            inputs['component_eligible'] = table.pivot(index='trading_date', columns='instrument',values='signal').reindex_like(inputs['close']).notna()
        tables.append(table.assign(sleeve=name))
    eligible = data['universe'].query('eligible == True')
    names = sorted(set(book)-{name})
    nine, _ = reserve_all_signal_slots(pd.concat(tables,ignore_index=True),eligible,names)
    net = combine_sleeves(nine.rename(columns={'instrument':'product'}),{n:1/9 for n in names})
    context = dict(data=data,market=market,eligible=inputs['component_eligible'],
                   baseline=net.pivot(index='trading_date',columns='product',values='exposure'))
    last = builder(context).assign(sleeve=name)
    # Pre-universe warm-up dates retain the original active-slot encoding.
    counts=last.groupby('trading_date').signal.size()
    active=last[last.signal.ne(0)].groupby('trading_date').size()
    last['signal'] *= last.trading_date.map(active/counts).fillna(0)
    fraction=last.trading_date.map(active).fillna(0)/last.trading_date.map(counts)
    last['model_signal']=last.signal.div(fraction.where(fraction.gt(0))).fillna(0)
    return reserve_all_signal_slots(pd.concat([nine,last],ignore_index=True),eligible,sorted(book))


