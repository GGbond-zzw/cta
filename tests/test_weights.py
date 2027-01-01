import runpy
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
weights = runpy.run_path(str(root / "scripts/80_verify.py"))["rolling_weights"]


def test_roll():
    x = pd.read_parquet(root / "results/weights/factor_return_proxies.parquet")
    expected = pd.read_parquet(root / "results/weights/daily_weights.parquet")
    a = weights(x, expected.index)
    np.testing.assert_allclose(a[expected.columns],expected,atol=1e-12,rtol=0)
    assert a.loc[:"2014-01-07"].eq(.1).all().all()
    assert not a.loc["2014-01-08"].eq(.1).all()
    x.iloc[700:] *= 3
    pd.testing.assert_frame_equal(weights(x,a.index).loc[:x.index[699]],a.loc[:x.index[699]])
    x.iloc[500,0] = np.nan
    b = weights(x,x.index)
    np.testing.assert_array_equal(b.iloc[499],b.iloc[500])
