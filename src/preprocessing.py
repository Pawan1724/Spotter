"""Data loading and leakage-safe preprocessing utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and parse its date column."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fit_cleaning_config(train: pd.DataFrame) -> dict:
    """Compute weight and market-index imputation stats from training rows only."""
    train_abs_w = train.copy()
    train_abs_w["weight"] = train_abs_w["weight"].abs()
    weight_medians = (
        train_abs_w.groupby("equipment")["weight"]
        .median()
        .to_dict()
    )
    global_weight_median = float(train_abs_w["weight"].median())
    market_median = float(train["market_index"].median())

    return {
        "weight_medians_by_equipment": {k: float(v) for k, v in weight_medians.items()},
        "global_weight_median": global_weight_median,
        "market_index_fallback_median": market_median,
    }


def apply_cleaning(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply pre-fitted cleaning transforms without mutating the input DataFrame."""
    df = df.copy()

    # Negative weights mirror the positive distribution (sign-flip data entry errors)
    df["weight"] = df["weight"].abs()

    medians = config["weight_medians_by_equipment"]
    fallback = config["global_weight_median"]
    null_mask = df["weight"].isna()
    if null_mask.any():
        df.loc[null_mask, "weight"] = df.loc[null_mask, "equipment"].map(medians)
        df["weight"] = df["weight"].fillna(fallback)

    # Sort chronologically so forward-fill reflects prior market state
    df = df.sort_values("date").reset_index(drop=True)
    df["market_index"] = df["market_index"].ffill().bfill()
    df["market_index"] = df["market_index"].fillna(config["market_index_fallback_median"])

    return df


def save_config(config: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify_cleaning(df: pd.DataFrame, label: str = "") -> None:
    tag = f"[{label}] " if label else ""
    neg_w = int((df["weight"] < 0).sum())
    null_w = int(df["weight"].isna().sum())
    null_m = int(df["market_index"].isna().sum())
    assert neg_w == 0, f"{tag}Negative weights remain: {neg_w}"
    assert null_w == 0, f"{tag}Null weights remain: {null_w}"
    assert null_m == 0, f"{tag}Null market_index remains: {null_m}"
