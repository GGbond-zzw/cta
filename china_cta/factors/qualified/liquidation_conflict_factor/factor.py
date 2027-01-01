import json
from pathlib import Path

SETTINGS = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
FACTOR_NAME = SETTINGS["name"]
PARAMETERS = SETTINGS["parameters"]

from china_cta.factors.cta_common import mapped_signal


import pandas as pd
import numpy as np
def conflict_tuning_context(payload,baseline,parameter_ranges=None):
    from china_cta.factors.cta_common import total_open_interest
    eligible=payload['eligible'].copy().astype(bool)
    dates=eligible.index;products=eligible.columns
    dominant=payload['data']['dominant_map'].rename(columns={'underlying_symbol':'instrument'})
    dominant=dominant[dominant.trading_date.isin(dates)&dominant.instrument.isin(products)]
    keys=pd.MultiIndex.from_frame(dominant[['trading_date','instrument']])
    quotes=pd.MultiIndex.from_frame(dominant[['trading_date','dominant_order_book_id']])
    bars=payload['market']['bars'].sort_values(['order_book_id','trading_date']).copy()
    bar_index=pd.MultiIndex.from_frame(bars[['trading_date','order_book_id']]);group=bars.groupby('order_book_id',sort=False)
    close=bars.close.where(bars.close.gt(0));prior=group.close.shift()
    returns=np.log(close/prior.where(prior.gt(0)))
    def select(values):
        selected=pd.Series(values.to_numpy(),index=bar_index).reindex(quotes)
        return pd.Series(selected.to_numpy(),index=keys).unstack().reindex(index=dates,columns=products)
    def zscore(values,window,minimum):
        history=values.shift();return (values-history.rolling(window,min_periods=minimum).mean())/history.rolling(window,min_periods=minimum).std().replace(0,np.nan)
    context=dict(eligible=eligible,baseline=baseline.reindex(index=dates,columns=products).fillna(0),r1=select(returns),returns={},sigma={},volume={},oi={},warrant={})
    ranges=parameter_ranges or {}
    price_windows=sorted(set([1,2,3,5,10]+ranges.get('price_window',{}).get('choices',[])))
    oi_normalizations=sorted(set([40,60,120]+ranges.get('oi_normalization',{}).get('choices',[])))
    for window in price_windows:
        previous=group.close.shift(window);context['returns'][window]=select(np.log(close/previous.where(previous.gt(0))))
    for window in [15,26,40,60]:
        context['sigma'][window]=select(returns.groupby(bars.order_book_id).transform(lambda values:values.rolling(window,min_periods=window).std().shift()))
    context['mu']=select(returns.groupby(bars.order_book_id).transform(lambda values:values.ewm(span=20,adjust=True,min_periods=20).mean().shift()))
    volume=bars.volume*np.where(bars.trading_date.lt('2020-01-01'),.5,1.)
    for window in [5,10,20,40]:
        history=volume.groupby(bars.order_book_id).transform(lambda values:values.shift().rolling(window,min_periods=window).mean())
        context['volume'][window]=select(volume/history.replace(0,np.nan))
    totals=total_open_interest(payload['data']['contract_snapshots'])
    totals['total_open_interest']*=np.where(totals.trading_date.lt('2020-01-01'),.5,1.)
    oi=totals.pivot(index='trading_date',columns='instrument',values='total_open_interest').reindex(index=dates,columns=products)
    for window in [1,2,3,5,10,20]:
        change=np.log(oi.where(oi.gt(0))/oi.shift(window).where(oi.shift(window).gt(0)))
        for normalization in oi_normalizations:context['oi'][(window,normalization)]=zscore(change,normalization,40)
    return context

def conflict_factor_table(name,parameters,context):
    settings=parameters;side=np.sign(context['baseline']);sigma=context['sigma'][settings['vol_window']].replace(0,np.nan)
    price_z=context['returns'][settings['price_window']]/(sigma*np.sqrt(settings['price_window']))
    innovation=(context['r1']-context['mu'])/sigma
    shock=innovation.abs().ge(settings['shock_z'])|(context['volume'][20].ge(2)&context['oi'][(1,60)].abs().ge(1.5))
    gate=shock.rolling(settings['event_life'],min_periods=1).max().eq(1)
    adverse=(-side*price_z/settings['price_scale']).clip(0,1)
    if name == FACTOR_NAME:
        change=context['oi'][(settings['oi_window'],settings['oi_normalization'])]
        sign=-1 if name=='liquidation_conflict_factor' else 1
        confirmation=(sign*change/settings['oi_scale']).clip(0,1)*(context['volume'][settings['volume_window']]/settings['volume_scale']).clip(0,1)
    unit=(-side*confirmation*adverse/settings['scale']).clip(-1,1).where(gate,0).where(context['eligible'])
    rows=context['eligible'].where(context['eligible']).stack().index
    units_table=unit.stack().reindex(rows).fillna(0).rename('unit').reset_index()
    units_table.columns=['trading_date','instrument','unit']
    units_table['factor_name']=name
    return units_table.rename(columns={'unit':'signal'})


def build(inputs, params=None):
    settings=params or PARAMETERS
    ranges={name:dict(choices=[settings[name]]) for name in ['price_window','oi_normalization']}
    context=conflict_tuning_context(inputs,inputs['baseline'],ranges)
    return conflict_factor_table(FACTOR_NAME,settings,context)
