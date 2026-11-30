import numpy as np
import pandas as pd
import pytest
import json
from pathlib import Path
from china_cta.factors.qualified import BUILDERS

NAMES=['volume_burst_vol_reversal_60d','turnover_surprise_channel_ratio',
       'inverse_oi_turnover_surprise_ratio','volume_variability_weighted_reversal']

def inputs(n):
    rng=np.random.default_rng(41);dates=pd.bdate_range('2020-01-01',periods=400)
    close=100*np.exp(np.cumsum(rng.normal(0,.01,400)))
    frame=pd.DataFrame(dict(trading_date=dates,instrument='RB',close=close,high=close*1.02,low=close*.98,
                           volume=rng.uniform(100,500,400),total_turnover=rng.uniform(1000,9000,400),open_interest=rng.uniform(200,800,400))).iloc[:n].copy()
    frame.attrs.update(liquidity_scope='all_real_contracts_aggregated',adjust_type='pre',adjust_method='prev_close_ratio')
    universe=frame[['trading_date','instrument']].copy();universe['eligible']=True
    return dict(mining_panel=frame,universe=universe)

@pytest.mark.parametrize('name',NAMES)
def test_extends_beyond_old_history_without_pack_reads_or_future_leak(name,monkeypatch):
    monkeypatch.setattr(pd,'read_parquet',lambda *a,**k:pytest.fail('builder attempted signal pack read'))
    old=BUILDERS[name](inputs(360));new=BUILDERS[name](inputs(400))
    pd.testing.assert_frame_equal(old,new[new.trading_date.le(old.trading_date.max())].reset_index(drop=True))
    assert new.trading_date.max()>old.trading_date.max()
    assert new.signal.between(-1,1).all()

def test_dominant_only_liquidity_and_stale_panel_refused():
    data=inputs(400);data['mining_panel'].attrs={}
    with pytest.raises(ValueError,match='liquidity_scope'):BUILDERS[NAMES[0]](data)
    data=inputs(400);data['mining_panel']=data['mining_panel'].iloc[:-1].copy()
    with pytest.raises(ValueError,match='does not cover'):BUILDERS[NAMES[0]](data)

@pytest.mark.parametrize('name',NAMES)
def test_package_parameters_match_original_provenance(name):
    folder=Path(__file__).resolve().parents[1]/'china_cta/factors/qualified'/name
    parameters=json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
    provenance=json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
    assert parameters['expression_tree']==provenance['expression_tree']
    assert parameters['direction']==provenance['fitted']['direction']
    assert parameters['scale']==provenance['fitted']['scale']
    assert parameters['historical_signal_reference']['runtime_used'] is False
    assert 'signal_file' not in parameters
