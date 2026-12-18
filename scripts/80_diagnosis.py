from pathlib import Path
import json,hashlib,sys
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from china_cta.factors.qualified import PARAMETERS,BUILDERS
d=root/'results'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def verify():
    cfg=read(root/'config/ten.json')
    assert len(BUILDERS)==10 and PARAMETERS==cfg['members']
    assert cfg['weights']=={n:.1 for n in PARAMETERS}
    assert cfg['target_volatility']==read(d/'validation/run_settings.json')['target_volatility']==.1
    assert read(root/'config/opening_execution.json')==read(d/'validation/opening_execution_policy.json')
    assert read(d/'validation/final_validation.json')['status']=='passed'
    assert digest(next((root/'docs').glob('*.docx')))==read(root/'docs/color_chart_manifest.json')['output_sha256']
    for stage,start in [('annual_accounts',2013),('calibration',2012)]:
        for year in range(start,2027):
            folder=d/stage/str(year)
            for name,h in read(folder/'checkpoint_hashes.json').items():
                assert digest(folder/name)==h,(stage,year,name)
    for name in ['daily','trades','positions']:
        annual=pd.concat([pd.read_parquet(d/'annual_accounts'/str(y)/(name+'.parquet')) for y in range(2013,2027)])
        full=pd.read_parquet(d/'account'/(name+'.parquet'))
        if name!='daily':annual=annual.reset_index(drop=True)
        pd.testing.assert_frame_equal(annual,full[annual.columns],check_exact=True,check_freq=False)
    x=pd.read_parquet(d/'account/daily.parquet')
    assert len(x)==3348 and x.index.is_unique
    r=x.net_return
    v=(1+r).cumprod()
    metrics=[v.iloc[-1]**(252/len(v))-1,r.std()*np.sqrt(252),r.mean()/r.std()*np.sqrt(252),(1-v/v.cummax().clip(lower=1)).max()]
    np.testing.assert_allclose(metrics,[.23258138031766173,.10700455491084403,2.0083931926935814,.1022093138459127],rtol=1e-11)
    assert abs(x.net_pnl.sum()-161011610.2472)<.01
    t=pd.read_csv(d/'account/special_settlement_fills.csv')
    assert len(t)==1 and t.iloc[0].order_book_id=='WS1305' and t.iloc[0].filled==287
    return dict(trading_days=len(r),net_pnl=x.net_pnl.sum(),annual_return=metrics[0],volatility=metrics[1],sharpe=metrics[2],drawdown=metrics[3])
if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
