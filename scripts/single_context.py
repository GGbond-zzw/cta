import pandas as pd
from china_cta.factors.qualified import BUILDERS, PARAMETERS
from china_cta.portfolio import reserve_all_signal_slots, combine_sleeves

def factor_context(factor, inputs, data, market, search):
    if factor in ('acc_price', 'acc_vol', 'liquidation_conflict_factor'):
        original = BUILDERS['cta_acceleration'](inputs)
        inputs['component_eligible'] = original.pivot(index='trading_date', columns='instrument',
            values='signal').reindex_like(inputs['close']).notna()
    if factor != 'liquidation_conflict_factor':
        return None
    from china_cta.factors.qualified.liquidation_conflict_factor.factor import conflict_tuning_context
    names = [name for name in PARAMETERS if name != factor]
    tables = [BUILDERS[name](inputs).assign(sleeve=name) for name in names]
    eligible = data['universe'].loc[data['universe'].eligible.eq(True)]
    nine, _ = reserve_all_signal_slots(pd.concat(tables, ignore_index=True), eligible, names)
    net = combine_sleeves(nine.rename(columns={'instrument': 'product'}), {name: 1/9 for name in names})
    baseline = net.pivot(index='trading_date', columns='product', values='exposure')
    payload = dict(data=data, market=market, eligible=inputs['component_eligible'])
    return conflict_tuning_context(payload, baseline, search)


def trial_signal_table(factor, inputs, parameters, context=None):
    if factor != 'liquidation_conflict_factor':
        return BUILDERS[factor](inputs, parameters).assign(sleeve=factor)
    from china_cta.factors.qualified.liquidation_conflict_factor.factor import conflict_factor_table
    table = conflict_factor_table(factor, parameters, context).assign(sleeve=factor)
    counts = table.groupby('trading_date').signal.size()
    active = table.loc[table.signal.ne(0)].groupby('trading_date').size()
    fraction = table.trading_date.map(active).fillna(0)/table.trading_date.map(counts)
    table['model_signal'] = table.signal
    table['signal'] *= fraction.fillna(0)
    return table


