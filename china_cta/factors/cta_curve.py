"""Shared real-contract curve helpers for carry and term-structure factors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from china_cta.factors.cta_common import valid_price


def normalize_snapshots(contract_snapshots: pd.DataFrame) -> pd.DataFrame:
    """Validate real-contract snapshots and expose an ``instrument`` column."""

    required = (
        "trading_date",
        "underlying_symbol",
        "order_book_id",
        "maturity_date",
        "days_to_maturity",
        "price",
        "price_field",
    )
    missing = sorted(set(required) - set(contract_snapshots.columns))
    if missing:
        raise ValueError(f"contract_snapshots is missing fields: {missing}")
    snapshots = contract_snapshots.loc[:, required].copy().rename(
        columns={"underlying_symbol": "instrument"}
    )
    snapshots["trading_date"] = pd.to_datetime(
        snapshots["trading_date"], errors="raise"
    ).dt.normalize()
    snapshots["maturity_date"] = pd.to_datetime(
        snapshots["maturity_date"], errors="coerce"
    ).dt.normalize()
    for column in ("instrument", "order_book_id", "price_field"):
        snapshots[column] = snapshots[column].astype("string").str.strip()
    snapshots["instrument"] = snapshots["instrument"].str.upper()
    snapshots["order_book_id"] = snapshots["order_book_id"].str.upper()
    snapshots["price_field"] = snapshots["price_field"].str.lower()
    snapshots["days_to_maturity"] = pd.to_numeric(
        snapshots["days_to_maturity"], errors="coerce"
    )
    actual_days = (snapshots["maturity_date"] - snapshots["trading_date"]).dt.days
    if (
        snapshots["maturity_date"].notna()
        & snapshots["days_to_maturity"].ne(actual_days)
    ).any():
        raise ValueError("days_to_maturity must match calendar days to maturity_date")
    snapshots["price"] = pd.to_numeric(snapshots["price"], errors="coerce")
    if snapshots.duplicated(
        ["trading_date", "instrument", "order_book_id"]
    ).any():
        raise ValueError("contract_snapshots contains duplicate contract rows")
    if snapshots["price_field"].isna().any() or snapshots[
        "price_field"
    ].ne("close").any():
        raise ValueError("CTA curve factors require close prices")
    return snapshots.sort_values(
        ["instrument", "trading_date", "days_to_maturity", "order_book_id"]
    ).reset_index(drop=True)


def calculate_curve_metrics(contract_snapshots, *, min_days_to_maturity):
    """Annual carry from the first two valid maturities in contract order."""
    frame = normalize_snapshots(contract_snapshots)
    keys = ["trading_date", "instrument"]
    valid = frame.days_to_maturity.gt(min_days_to_maturity) & valid_price(frame.price).notna()
    curve = frame.loc[valid].copy()
    grouped = curve.groupby(keys, sort=False)
    gap = grouped.days_to_maturity.shift(-1) - curve.days_to_maturity
    curve["carry_ann"] = (curve.price / grouped.price.shift(-1) - 1.0) * 365.0 / gap.where(gap.gt(0))
    return curve.drop_duplicates(keys)[keys + ["carry_ann"]]
