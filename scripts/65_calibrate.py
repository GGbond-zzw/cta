from pathlib import Path
import argparse, sys, json
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from china_cta.risk import calibrate

parser=argparse.ArgumentParser(description='Recalculate leverage from annual calibration accounts')
parser.add_argument('--source',type=Path,default=root/'results/calibration')
parser.add_argument('--output',type=Path,default=root/'runs/calibrated_leverage.parquet')
args=parser.parse_args()
if args.output.resolve().is_relative_to(root/'results'):
    raise ValueError('Protect the release archive')
base=pd.read_parquet(args.source/'checkpoint_leverage.parquet').leverage
warm=pd.concat([pd.read_parquet(args.source/str(y)/'daily.parquet') for y in range(2012,2027)])
if not warm.index.is_monotonic_increasing or warm.index.has_duplicates:
    raise ValueError('Invalid calibration calendar')
target=json.loads((root/'config/ten.json').read_text(encoding='utf8'))['target_volatility']
lev=calibrate(warm,base,target).rename('leverage')
if args.source.resolve()==root/'results/calibration':
    pd.testing.assert_series_equal(lev,pd.read_parquet(root/'results/account/leverage.parquet').leverage,check_exact=True)
args.output.parent.mkdir(parents=True,exist_ok=True)
lev.to_frame().to_parquet(args.output)
print(len(lev),'leverage values')
