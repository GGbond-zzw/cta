"""Offline checks. All paths resolve from the repository root."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rolling_weights(returns, dates):
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise ValueError("Unordered factor sessions")
    sigma = returns.rolling(243, min_periods=243).std(ddof=1) * np.sqrt(243)
    valid = sigma.gt(0).all(axis=1) & np.isfinite(sigma).all(axis=1)
    inverse = 1 / sigma.loc[valid]
    budgets = inverse.div(inverse.sum(axis=1), axis=0)
    return budgets.reindex(dates, method="ffill").fillna(1 / returns.shape[1])


def metrics(r):
    nav = (1 + r).cumprod()
    return dict(annualized_return=nav.iloc[-1] ** (243 / len(r)) - 1,
                annualized_volatility=r.std() * np.sqrt(243),
                sharpe=r.mean() / r.std() * np.sqrt(243),
                max_drawdown=(1 - nav / nav.cummax().clip(lower=1)).max())


def verify(rebuilt=None, assets=None, replay=None):
    read = lambda p: json.loads(p.read_text(encoding="utf8"))
    for path, expected in read(ROOT / "manifest/files.json").items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Checksum mismatch: {path}")
    if assets:
        for name, meta in read(ROOT / "manifest/assets.json").items():
            if digest(assets / name) != meta["sha256"]:
                raise ValueError(f"Attachment mismatch: {name}")
    a = pd.read_parquet(RES / "account/daily.parquet")
    x = pd.read_parquet(RES / "weights/factor_return_proxies.parquet")
    w = pd.read_parquet(RES / "weights/daily_weights.parquet")
    pd.testing.assert_index_equal(a.index, x.index, check_names=False)
    if len(a) != 3348 or x.shape[1] != 10 or set(x) != set(read(ROOT / "config/ten.json")["members"]):
        raise ValueError("Unexpected dates or factors")
    for k in x:
        p = RES / "single_factors" / k / "account/daily.parquet"
        if p.exists():
            pd.testing.assert_series_equal(pd.read_parquet(p).net_return, x[k], check_names=False, check_exact=True)
    pd.testing.assert_frame_equal(rolling_weights(x,w.index)[w.columns], w, check_names=False, atol=1e-12, rtol=0)
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-12, rtol=0)
    for row in read(RES / "benchmark/metrics.json"):
        if row["series"] == "strategy":
            actual = metrics(a.net_return.loc[row["start"]:row["end"]])
            for key, value in actual.items():
                np.testing.assert_allclose(value, row[key], atol=1e-10, rtol=0)
    if rebuilt:
        for n in ["portfolio_signals.parquet","signal_slot_status.parquet"]:
            pd.testing.assert_frame_equal(pd.read_parquet(rebuilt/n), pd.read_parquet(RES/"signals"/n), check_exact=True)
    if replay:
        for name in ["daily","positions","trades","leverage"]:
            p = Path("account") / (name + ".parquet")
            old, new = pd.read_parquet(RES/p), pd.read_parquet(replay/p)
            cols = [c for c in old if c not in ("exec_id", "order_id")]
            pd.testing.assert_frame_equal(old[cols],new[cols],check_exact=True)
    print("Verified", len(a), metrics(a.net_return))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["rebuilt","assets","replay"]:
        parser.add_argument("--" + key, type=Path)
    verify(**vars(parser.parse_args()))
