from pathlib import Path
import sys, argparse, json
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from china_cta.research.ten import load_inputs,signals
p=argparse.ArgumentParser()
p.add_argument('--inputs',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
if args.output.resolve().is_relative_to(root/'results'):
    raise ValueError('Protect the release archive')
read=lambda f:json.loads((root/'config'/f).read_text(encoding='utf8'))
data,market,calendar=load_inputs(args.inputs,read('latest_strategy.json')['evaluation_end'])
x,z=signals(data,market,calendar,read('annual_pools.json'),read('ten.json')['members'])
args.output.mkdir(exist_ok=True,parents=True)
x.to_parquet(args.output/'portfolio_signals.parquet',index=False)
z.to_parquet(args.output/'signal_slot_status.parquet',index=False)
y=pd.read_parquet(root/'results/signals/portfolio_signals.parquet')
key=['sleeve','trading_date','instrument']
a,b=[df.set_index(key).signal.sort_index() for df in (x,y)]
print('Coverage',len(a),len(b),len(a.index.symmetric_difference(b.index)))
print((a-b).abs().groupby(level=0).max())
pd.testing.assert_series_equal(a,b,check_exact=True)
