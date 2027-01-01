from __future__ import annotations
import math
from typing import Mapping
import pandas as pd
import numpy as np

def product_close_returns(
    market: Mapping[str, pd.DataFrame],
    dominant: pd.DataFrame,
    prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Daily close-to-close returns per product.

    ``prices`` should be the ratio-adjusted continuous series used by the
    research layer; without it the raw dominant contract closes are used, which
    carry a spurious jump every time the dominant contract rolls.
    """

    if prices is not None and len(prices):
        frame = prices.loc[:, ["trading_date", "underlying_symbol", "close"]].copy()
        frame["trading_date"] = pd.to_datetime(frame["trading_date"])
        pivot = (
            frame.pivot_table(
                index="trading_date",
                columns="underlying_symbol",
                values="close",
                aggfunc="last",
            )
            .sort_index()
        )
        pivot = pivot.where(pivot.gt(0))
        returns = pivot.pct_change(fill_method=None)
        return returns.mask(~np.isfinite(returns))

    bars = market["bars"]
    close = bars.loc[:, ["trading_date", "order_book_id", "close"]].copy()
    close["trading_date"] = pd.to_datetime(close["trading_date"])
    close = (
        close.drop_duplicates(["trading_date", "order_book_id"])
        .set_index(["trading_date", "order_book_id"])["close"]
    )
    frame = dominant.loc[:, ["trading_date", "product", "dominant_order_book_id"]].copy()
    frame["trading_date"] = pd.to_datetime(frame["trading_date"])
    index = pd.MultiIndex.from_arrays(
        [frame["trading_date"], frame["dominant_order_book_id"].astype(str)]
    )
    frame["close"] = close.reindex(index).to_numpy()
    pivot = (
        frame.pivot_table(
            index="trading_date", columns="product", values="close", aggfunc="last"
        )
        .sort_index()
    )
    pivot = pivot.where(pivot.gt(0))
    returns = pivot.pct_change(fill_method=None)
    return returns.mask(~np.isfinite(returns))


def ex_ante_leverage(
    unit_exposures: pd.DataFrame,
    market: Mapping[str, pd.DataFrame],
    dominant: pd.DataFrame,
    *,
    target: float,
    window: int = 60,
    cap: float = 10.0,
    min_periods: int = 40,
    prices: pd.DataFrame | None = None,
    smoothing: int = 15,
    safety: bool = False,
    decrease_span: int | None = None,
    audit: list | None = None,
    covariance_model: str = 'constant_correlation',
    sector_groups: Mapping[str, str] | None = None,
) -> pd.Series:
    """Leverage that puts the *predicted* book volatility at ``target``.

    The prediction uses only the return history available before the session the
    orders execute in, so it is free of look-ahead.  The covariance matrix is
    shrunk towards a constant-correlation form: ``cov = D (rho + (1 - rho) I) D``
    with ``D = diag(sigma)`` and ``rho`` the mean pairwise correlation.
    """

    empty = pd.Series(dtype=float)
    if unit_exposures is None or len(unit_exposures) == 0:
        return empty
    returns = product_close_returns(market, dominant, prices)
    if returns.empty:
        return empty
    weights = (
        unit_exposures.groupby(["trading_date", "product"], observed=True)[
            "capital_units"
        ]
        .sum()
        .unstack("product")
        .sort_index()
    )
    if safety or covariance_model != 'constant_correlation':
        return guarded_leverage(weights, returns, target=target, window=window,
                                cap=cap, min_periods=min_periods, smoothing=smoothing,
                                decrease_span=decrease_span, audit=audit,
                                covariance_model=covariance_model, sector_groups=sector_groups)
    values: dict[pd.Timestamp, float] = {}
    for date, row in weights.iterrows():
        stamp = pd.Timestamp(date)
        history = returns.loc[returns.index < stamp].tail(window)
        book = row.dropna().astype(float)
        book = book[book.ne(0.0)]
        if len(history) < min_periods or book.empty:
            values[stamp] = 1.0
            continue
        assets = [str(column) for column in book.index if column in history.columns]
        if not assets:
            values[stamp] = 1.0
            continue
        sample = history.loc[:, assets].dropna(axis=1, how="any")
        if sample.shape[1] == 0 or len(sample) < min_periods:
            values[stamp] = 1.0
            continue
        sigma = sample.std(ddof=1).to_numpy(dtype=float)
        matrix = sample.corr().to_numpy(dtype=float)
        size = matrix.shape[0]
        if size > 1:
            off_diagonal = matrix[~np.eye(size, dtype=bool)]
            rho = float(np.nanmean(off_diagonal))
        else:
            rho = 0.0
        if not math.isfinite(rho):
            rho = 0.0
        rho = min(max(rho, -0.5), 0.95)
        covariance = np.outer(sigma, sigma) * (rho + (1.0 - rho) * np.eye(size))
        vector = book.reindex(list(sample.columns)).fillna(0.0).to_numpy(dtype=float)
        variance = float(vector @ covariance @ vector)
        if not math.isfinite(variance) or variance <= 0.0:
            values[stamp] = 1.0
            continue
        predicted = math.sqrt(variance) * math.sqrt(243.0)
        if not math.isfinite(predicted) or predicted <= 1e-12:
            values[stamp] = cap
            continue
        values[stamp] = float(min(max(target / predicted, 0.0), cap))
    series = pd.Series(values, dtype=float).sort_index()
    if decrease_span is not None:
        return smooth_leverage(series, smoothing, decrease_span).clip(upper=cap)
    if smoothing and smoothing > 1:
        # Inverting a small predicted variance is numerically fragile: smooth the
        # ratio so a noisy 60-session covariance window cannot swing the book.
        series = series.ewm(span=smoothing, adjust=False).mean()
        series = series.clip(upper=cap)
    return series


def smooth_leverage(raw, increase_span=15, decrease_span=None, blocked=None):
    if decrease_span is not None and decrease_span < 0:
        raise ValueError('Decrease span must be nonnegative')
    blocked = set() if blocked is None else set(blocked)
    previous = None
    values = []
    for stamp, value in raw.items():
        span = decrease_span if previous is not None and value < previous and decrease_span is not None else increase_span
        alpha = 1.0 if not span or span <= 1 else 2.0/(span+1.0)
        current = float(value) if previous is None else previous+alpha*(float(value)-previous)
        if stamp in blocked:
            current = min(current, float(value), previous if previous is not None else float(value))
        values.append(current)
        previous = current
    return pd.Series(values, index=raw.index, dtype=float)


def final_prediction_ceiling(leverage, audit, ceiling):
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError('Prediction ceiling must be finite and positive')
    if not leverage.index.is_unique or not leverage.index.is_monotonic_increasing:
        raise ValueError('Leverage calendar must be unique and ordered')
    if not np.isfinite(leverage).all() or leverage.lt(0).any():
        raise ValueError('Invalid leverage')
    frame = pd.DataFrame(audit).set_index('trading_date')
    if not frame.index.is_unique or not leverage.index.isin(frame.index).all():
        raise ValueError('Risk audit must cover the leverage calendar uniquely')
    frame = frame.reindex(leverage.index)
    sigma = frame.predicted_volatility.copy()
    sigma.loc[frame.active_products.eq(0)] = 0.
    invalid = ~np.isfinite(sigma) | sigma.lt(0)
    if (invalid & leverage.gt(0)).any():
        raise ValueError('Nonzero leverage without valid predicted risk')
    sigma = sigma.mask(invalid, 0.)
    scale = (ceiling/(sigma*leverage).replace(0, np.nan)).clip(upper=1).fillna(1.)
    result = leverage*scale
    previous = None
    values = []
    for stamp, value in result.items():
        current = min(float(value), previous) if previous is not None and frame.loc[stamp, 'no_increase'] else float(value)
        values.append(current)
        previous = current
    result = pd.Series(values, index=leverage.index, dtype=float, name=leverage.name)
    ledger = pd.DataFrame(dict(unit_risk=sigma, input_leverage=leverage, input_risk=sigma*leverage,
                               final_leverage=result, final_risk=sigma*result,
                               ceiling_scale=scale, no_increase=frame.no_increase))
    return result, ledger


def correlation_covariance(sample, model='ledoit_wolf_correlation', groups=None):
    if model not in ('sample_correlation', 'ledoit_wolf_correlation', 'sector_block_correlation'):
        raise ValueError(f'Unknown covariance model: {model}')
    values = np.asarray(sample, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError('Covariance requires a finite complete return matrix')
    centered = values-values.mean(axis=0)
    deviations = centered.std(axis=0, ddof=1)
    if np.any(deviations <= 0):
        raise ValueError('Covariance requires positive sample deviations')
    normalized = centered/centered.std(axis=0, ddof=0)
    observations, size = normalized.shape
    empirical = normalized.T @ normalized/observations
    if model == 'sector_block_correlation':
        if groups is None or len(groups) != size or any(not isinstance(group, str) or not group for group in groups):
            raise ValueError('Sector covariance requires one explicit nonempty group per product')
    shrinkage = 0.0
    if model in ('ledoit_wolf_correlation', 'sector_block_correlation') and size > 1:
        mean_variance = float(np.trace(empirical)/size)
        distance = float(np.square(empirical-mean_variance*np.eye(size)).sum()/size)
        moment_noise = float((np.square(normalized).T @ np.square(normalized)/observations-np.square(empirical)).sum()/(size*observations))
        shrinkage = min(max(moment_noise, 0.0), distance)/distance if distance > 0 else 1.0
        target_matrix = mean_variance*np.eye(size)
        if model == 'sector_block_correlation':
            labels = np.asarray(groups)
            target_matrix = empirical*np.equal.outer(labels, labels)
        empirical = (1-shrinkage)*empirical+shrinkage*target_matrix
    diagonal = np.sqrt(np.diag(empirical))
    correlation = empirical/np.outer(diagonal, diagonal)
    covariance = np.outer(deviations, deviations)*correlation
    return covariance, correlation, shrinkage


def guarded_leverage(weights, returns, *, target, window=60, cap=10.0,
                     min_periods=40, smoothing=15, decrease_span=None, audit=None,
                     covariance_model='constant_correlation', sector_groups=None):
    if covariance_model not in ('constant_correlation', 'sample_correlation', 'ledoit_wolf_correlation', 'sector_block_correlation'):
        raise ValueError(f'Unknown covariance model: {covariance_model}')
    if covariance_model == 'sector_block_correlation':
        active = weights.columns[weights.fillna(0).ne(0).any()]
        if sector_groups is None or any(not isinstance(sector_groups.get(product), str) or not sector_groups.get(product) for product in active):
            raise ValueError('Unknown sector for an exposed product')
    records = []
    raw = {}
    blocked = set()
    for stamp, row in weights.iterrows():
        history = returns.loc[returns.index < stamp].tail(window)
        book = row.dropna().astype(float)
        book = book[book.ne(0)]
        if not np.isfinite(book).all():
            raise ValueError('Nonfinite target exposure')
        reasons = []
        assets = list(book.index)
        sample = history.reindex(columns=assets)
        complete = sample.notna().all().all() and len(sample) >= min_periods
        sigma = sample.std(ddof=1)
        counts = sample.count()
        fresh = sample.iloc[-1].notna() if len(sample) else pd.Series(False, index=assets)
        usable = counts.ge(min_periods) & sigma.gt(0) & np.isfinite(sigma) & fresh
        rho = np.nan
        minimum_eigenvalue = np.nan
        predicted = np.nan
        shrinkage = np.nan
        if book.empty:
            value = 1.0
        elif not usable.all():
            reasons.append('uncovered_or_stale_risk')
            value = 0.0
        else:
            vector = book.to_numpy(dtype=float)
            deviations = sigma.to_numpy(dtype=float)
            gross_risk = float(np.abs(vector) @ deviations)
            if not complete:
                reasons.append('missing_return_gross_risk_bound')
                variance = gross_risk**2
            elif covariance_model != 'constant_correlation':
                groups = [sector_groups[asset] for asset in assets] if covariance_model == 'sector_block_correlation' else None
                covariance, correlation, shrinkage = correlation_covariance(sample, covariance_model, groups)
                minimum_eigenvalue = float(np.linalg.eigvalsh(correlation).min())
                size = len(assets)
                rho = float(correlation[~np.eye(size, dtype=bool)].mean()) if size > 1 else 0.0
                variance = float(vector @ covariance @ vector)
                if minimum_eigenvalue < -1e-9 or not math.isfinite(variance) or variance <= 1e-24:
                    reasons.append('invalid_or_degenerate_covariance')
                    variance = gross_risk**2
            else:
                matrix = sample.corr(min_periods=min_periods).to_numpy(dtype=float)
                size = len(assets)
                pairs = matrix[~np.eye(size, dtype=bool)]
                if size > 1 and not np.isfinite(pairs).all():
                    reasons.append('invalid_pair_correlation')
                    variance = gross_risk**2
                else:
                    rho = float(pairs.mean()) if size > 1 else 0.0
                    lower = max(-0.5, -1.0/(size-1)+1e-10) if size > 1 else 0.0
                    bounded = min(max(rho, lower), 0.95)
                    if bounded != rho:
                        reasons.append('correlation_psd_bound')
                    rho = bounded
                    correlation = rho+(1-rho)*np.eye(size)
                    minimum_eigenvalue = float(np.linalg.eigvalsh(correlation).min())
                    covariance = np.outer(deviations, deviations)*correlation
                    variance = float(vector @ covariance @ vector)
                    if minimum_eigenvalue < -1e-9 or not math.isfinite(variance) or variance <= 1e-24:
                        reasons.append('invalid_or_degenerate_covariance')
                        variance = gross_risk**2
            predicted = math.sqrt(variance)*math.sqrt(243)
            if not math.isfinite(predicted) or predicted <= 1e-12:
                reasons.append('invalid_predicted_risk')
                value = 0.0
            else:
                value = float(min(target/predicted, cap))
        if reasons:
            blocked.add(stamp)
        raw[stamp] = value
        records.append(dict(trading_date=stamp, active_products=len(assets),
                            covered_products=int(usable.sum()), history_rows=len(history),
                            complete_history=bool(complete), predicted_volatility=predicted,
                            average_correlation=rho, minimum_correlation_eigenvalue=minimum_eigenvalue,
                            raw_leverage=value, no_increase=bool(reasons), reason=';'.join(reasons)))
        records[-1].update(covariance_model=covariance_model, shrinkage=shrinkage)
        if covariance_model == 'sector_block_correlation':
            records[-1]['sector_count'] = len({sector_groups[asset] for asset in assets})
    result = smooth_leverage(pd.Series(raw, dtype=float).sort_index(), smoothing, decrease_span, blocked).clip(upper=cap)
    for record in records:
        record['smoothed_leverage'] = float(result.loc[record['trading_date']])
    if audit is not None:
        audit.extend(records)
    return result


def rolling_bias_diagnostic(pairs, calendar, window=250, correction_cap=2,
                            missing_policy='strict', min_valid_fraction=.95, recovery_sessions=20):
    calendar = pd.DatetimeIndex(calendar)
    if window < 2 or correction_cap < 1 or not np.isfinite(correction_cap):
        raise ValueError('Invalid research window or correction cap')
    if (missing_policy not in ('strict', 'graded') or not 0 < min_valid_fraction <= 1
            or (missing_policy == 'graded' and (not 1 <= recovery_sessions < window or np.ceil(window*min_valid_fraction) >= window))):
        raise ValueError('Invalid missing-data research policy')
    if not calendar.is_unique or not calendar.is_monotonic_increasing or calendar.hasnans:
        raise ValueError('Official observation calendar must be unique and ordered')
    if not pairs.index.is_unique or not pairs.index.is_monotonic_increasing or pairs.index.hasnans:
        raise ValueError('Observation pairs must be unique and ordered')
    frame = pairs.reindex(calendar)
    signal_dates = pd.to_datetime(frame.signal_date)
    known = signal_dates.notna()
    if not signal_dates.loc[known].lt(calendar[known]).all():
        raise ValueError('Forecast signal must precede its observation')
    prediction = frame.daily_forecast_volatility
    observed = frame.model_space_projection
    valid = (frame.valid_pair.eq(True) & frame.complete_observation.eq(True)
             & frame.risk_protection.eq(False) & known
             & prediction.gt(0) & np.isfinite(prediction) & np.isfinite(observed))
    standardized = (observed/prediction).where(valid)
    count = standardized.rolling(window, min_periods=1).count()
    minimum = window if missing_policy == 'strict' else max(2, int(np.ceil(window*min_valid_fraction)))
    estimate = standardized.rolling(window, min_periods=minimum).std(ddof=1)
    full_ready = count.eq(window) & estimate.gt(0) & np.isfinite(estimate)
    valid_run = valid.astype(int).groupby((~valid).cumsum()).cumsum()
    partial_ready = (missing_policy == 'graded') & full_ready.cummax() & count.ge(minimum) & count.lt(window) & valid_run.ge(recovery_sessions) & estimate.gt(0) & np.isfinite(estimate)
    ready = full_ready | partial_ready
    bias = estimate.where(ready)
    candidate = (1/bias).clip(upper=correction_cap).where(ready)
    correction = candidate.ffill().fillna(1.)
    if missing_policy == 'graded':
        previous = 1.
        values = []
        for stamp, value in candidate.items():
            if full_ready.loc[stamp]:
                previous = float(value)
            elif partial_ready.loc[stamp]:
                previous = min(previous, float(value))
            values.append(previous)
        correction = pd.Series(values, index=calendar, dtype=float)
    following = pd.Series(calendar, index=calendar).shift(-1)
    return pd.DataFrame(dict(signal_date=signal_dates, valid_pair=valid, standardized_projection=standardized,
                             valid_observations=count, bias=bias, ready=ready, candidate_correction=candidate,
                             held_correction=correction, no_correction_increase=~full_ready,
                             full_window_ready=full_ready, partial_window_ready=partial_ready,
                             consecutive_valid_pairs=valid_run, coverage_fraction=count/window,
                             next_execution_date=following), index=calendar)


def calibration_multiplier(warm, index, target_volatility):
    volatility = warm.net_return.rolling(250, min_periods=250).std()*np.sqrt(243)
    correction = (target_volatility/volatility.replace(0, np.nan)).clip(upper=2).fillna(1)
    return correction.reindex(index, method='ffill').fillna(1)


def calibrate(warm,base_leverage,target_volatility, *, no_increase_dates=None,
              final_smoothing=None, decrease_span=None, research_correction=None):
    adjustment = calibration_multiplier(warm, base_leverage.index, target_volatility) if research_correction is None else research_correction
    if (not adjustment.index.equals(base_leverage.index) or not np.isfinite(adjustment).all()
            or not adjustment.gt(0).all() or adjustment.gt(2).any()):
        raise ValueError('Correction must cover the signal calendar with finite values in (0, 2]')
    leverage = base_leverage*adjustment
    if final_smoothing is not None:
        if no_increase_dates is not None:
            protected = leverage.index.isin(no_increase_dates)
            leverage.loc[protected] = np.minimum(leverage.loc[protected], base_leverage.loc[protected])
        leverage = smooth_leverage(leverage, increase_span=final_smoothing,
                                   decrease_span=decrease_span, blocked=no_increase_dates)
    if no_increase_dates is not None:
        blocked = set(no_increase_dates)
        previous = None
        for stamp in leverage.index:
            if stamp in blocked:
                leverage.loc[stamp] = min(leverage.loc[stamp], base_leverage.loc[stamp],
                                         previous if previous is not None else base_leverage.loc[stamp])
            previous = float(leverage.loc[stamp])
    return leverage
