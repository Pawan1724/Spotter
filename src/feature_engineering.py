"""Leakage-safe feature engineering and model input preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "posted_rate"

NUMERIC_FEATURES = [
    "distance",
    "distance_sq",
    "log_distance",
    "weight",
    "market_index",
    "quote_signal",
    "month",
    "day_of_week",
    "week_of_year",
    "quarter",
    "is_weekend",
    "day_of_month",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
]

TE_COLS = ["equipment", "pickup", "delivery", "route"]
CAT_FEATURES = ["equipment", "haul_category"]


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["month"] = d.dt.month
    df["day_of_week"] = d.dt.dayofweek
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["quarter"] = d.dt.quarter
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    df["day_of_month"] = d.dt.day
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df


def add_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["distance_sq"] = df["distance"] ** 2
    df["log_distance"] = np.log1p(df["distance"])
    df["haul_category"] = pd.cut(
        df["distance"],
        bins=[0, 500, 1500, 10000],
        labels=["short", "medium", "long"],
    ).astype(str)
    return df


def add_route_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["route"] = df["pickup"] + " -> " + df["delivery"]
    return df


def fit_target_encoding(
    train: pd.DataFrame,
    cols: list[str],
    target: str = TARGET,
    smoothing: float = 10.0,
) -> dict:
    """Fit smoothed mean target encodings strictly on training rows."""
    global_mean = float(train[target].mean())
    encodings: dict[str, dict] = {}
    for col in cols:
        stats = train.groupby(col)[target].agg(["mean", "count"])
        smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (
            stats["count"] + smoothing
        )
        encodings[col] = {str(k): float(v) for k, v in smoothed.to_dict().items()}
    return {
        "global_mean": global_mean,
        "smoothing": smoothing,
        "encodings": encodings,
    }


def apply_target_encoding(df: pd.DataFrame, te_config: dict) -> pd.DataFrame:
    df = df.copy()
    global_mean = te_config["global_mean"]
    for col, mapping in te_config["encodings"].items():
        df[f"{col}_te"] = df[col].map(mapping).fillna(global_mean)
    return df


def fit_feature_config(train_clean: pd.DataFrame) -> dict:
    """Fit target encodings and signal fallback medians on cleaned training data."""
    df = add_date_features(train_clean)
    df = add_distance_features(df)
    df = add_route_feature(df)
    te_config = fit_target_encoding(df, TE_COLS)
    signal_medians = {
        "quote_signal": float(df["quote_signal"].median()),
        "market_index": float(df["market_index"].median()),
    }
    return {"te_config": te_config, "signal_medians": signal_medians}


def apply_features(df: pd.DataFrame, feat_config: dict) -> pd.DataFrame:
    """Apply deterministic and pre-fitted target-encoding features."""
    df = add_date_features(df)
    df = add_distance_features(df)
    df = add_route_feature(df)
    df = apply_target_encoding(df, feat_config["te_config"])
    return df


def get_feature_columns(feat_config: dict | None = None) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) in fixed model order."""
    te_cols_encoded = [f"{c}_te" for c in TE_COLS]
    num_feats = NUMERIC_FEATURES + te_cols_encoded
    return num_feats, list(CAT_FEATURES)


def prepare_lgbm_frame(
    df_feat: pd.DataFrame,
    all_cols: list[str],
    cat_feats: list[str],
    categories_map: list[list[str]] | None = None,
) -> pd.DataFrame:
    """Prepare feature frame with pandas category dtypes for LightGBM."""
    X = df_feat[all_cols].copy()
    for idx, col in enumerate(cat_feats):
        if categories_map is not None and idx < len(categories_map):
            X[col] = pd.Categorical(X[col], categories=categories_map[idx])
        else:
            X[col] = X[col].astype("category")
    return X


def save_feat_config(config: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_feat_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
