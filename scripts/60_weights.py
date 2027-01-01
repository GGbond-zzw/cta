"""Reconstruct the release budgets from fixed 1x net returns or their archived ledgers."""
import argparse
import io
import json
from pathlib import Path
import runpy
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tools = runpy.run_path(str(ROOT / 'scripts/80_verify.py'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, help='Directory with all ten single-*.zip files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.relative_to(ROOT / 'runs')
    spec = json.loads((ROOT/'config/factor_weights.json').read_text(encoding='utf8'))
    reference = ROOT/'results/weights'
    returns = pd.read_parquet(reference/'factor_return_proxies.parquet')
    if args.assets:
        metadata = json.loads((ROOT/'manifest/assets.json').read_text(encoding='utf8'))
        series = {}
        for k, path in spec['factor_sources'].items():
            archive = args.assets/f'single-{k}.zip'
            if tools['digest'](archive) != metadata[archive.name]['sha256']:
                raise ValueError(f'Invalid archive: {k}')
            with zipfile.ZipFile(archive) as z:
                series[k] = pd.read_parquet(io.BytesIO(z.read(path+'/account/daily.parquet'))).net_return
        actual = pd.DataFrame(series)[returns.columns]
        pd.testing.assert_frame_equal(actual,returns,check_exact=True,check_names=False)
        returns = actual
    frozen = pd.read_parquet(reference/'daily_weights.parquet')
    weights = tools['rolling_weights'](returns, frozen.index)[frozen.columns]
    pd.testing.assert_frame_equal(weights,frozen,check_names=False,rtol=0,atol=1e-12)
    dest.mkdir(parents=True,exist_ok=False)
    weights.to_parquet(dest/'daily_weights.parquet')
    returns.to_parquet(dest/'factor_return_proxies.parquet')
    spec['daily_weights_file'] = (dest/'daily_weights.parquet').relative_to(ROOT).as_posix()
    (dest/'factor_weights.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
    print('Verified budgets for',len(weights),'sessions; pre-trading history included')


if __name__ == '__main__':
    main()
