"""Verification checks for submission files, model consistency, and leakage safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import fit_feature_config, get_feature_columns, load_feat_config
from preprocessing import apply_cleaning, fit_cleaning_config, load_config, load_raw


def verify_validation_csv() -> None:
    val = pd.read_csv(ROOT / "outputs" / "validation_predictions.csv")
    tmpl = pd.read_csv(ROOT / "data" / "validation-predictions-template.csv")
    expected_ids = {f"TE-{i:06d}" for i in range(1, 12_001)}

    assert list(val.columns) == ["load_id", "predicted_rate"], f"Unexpected columns: {list(val.columns)}"
    assert len(val) == 12_000, f"Expected 12,000 rows, got {len(val)}"
    assert not val["load_id"].isna().any() and not val["load_id"].duplicated().any()
    assert set(val["load_id"].astype(str)) == expected_ids
    assert (val["load_id"] == tmpl["load_id"]).all(), "Row order does not match template"
    assert np.isfinite(val["predicted_rate"].values).all()
    assert (val["predicted_rate"] > 0).all()


def verify_december_csv() -> None:
    dec = pd.read_csv(ROOT / "data" / "december-chart-inputs.csv")
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    expected_dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")

    assert list(dec.columns) == expected_cols, f"Unexpected columns: {list(dec.columns)}"
    assert len(dec) == 31, f"Expected 31 rows, got {len(dec)}"
    dates = pd.to_datetime(dec["date"])
    assert (dates == expected_dates).all(), "Dates must be ascending 2025-12-01..2025-12-31"
    assert (dec["pickup"] == "Lexington").all()
    assert (dec["delivery"] == "Fort Wayne").all()
    assert np.isclose(dec["distance"], 360.0).all()
    assert (dec["equipment"] == "Dry Van").all()
    assert np.isclose(dec["weight"], 32_000.0).all()
    assert np.isfinite(dec["predicted_rate"].values).all()
    assert (dec["predicted_rate"] > 0).all()


def verify_models_and_configs() -> None:
    cb_model = CatBoostRegressor()
    cb_model.load_model(str(ROOT / "models" / "catboost_model.cbm"))
    lgb_model = lgb.Booster(model_file=str(ROOT / "models" / "lgbm_model.txt"))

    feat_cfg = load_feat_config(ROOT / "models" / "feat_config.json")
    clean_cfg = load_config(ROOT / "models" / "clean_config.json")
    with open(ROOT / "models" / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    num_feats, cat_feats = get_feature_columns(feat_cfg)
    all_cols = num_feats + cat_feats
    cat_indices = [all_cols.index(c) for c in cat_feats]

    assert list(cb_model.feature_names_) == all_cols
    assert lgb_model.feature_name() == all_cols
    assert cb_model.get_cat_feature_indices() == cat_indices
    assert lgb_model.pandas_categorical == [["Dry Van", "Flatbed", "Reefer"], ["long", "medium", "short"]]

    weights = metrics["ensemble"]["weights"]
    assert abs(weights["catboost"] - 0.85) < 1e-9
    assert abs(weights["lightgbm"] - 0.15) < 1e-9
    assert abs(weights["catboost"] + weights["lightgbm"] - 1.0) < 1e-9

    # Verify configs were fitted strictly on CV rows (before 2025-10-18)
    raw_train = load_raw(ROOT / "data" / "train-test.csv")
    cv_df = raw_train[raw_train["date"] < pd.Timestamp("2025-10-18")].copy()
    assert fit_cleaning_config(cv_df) == clean_cfg
    recomp_feat = fit_feature_config(apply_cleaning(cv_df, clean_cfg))
    assert np.isclose(recomp_feat["te_config"]["global_mean"], feat_cfg["te_config"]["global_mean"])
    assert recomp_feat["signal_medians"] == feat_cfg["signal_medians"]


def run_all() -> None:
    verify_validation_csv()
    verify_december_csv()
    verify_models_and_configs()
    print("All submission, model, and leakage checks passed.")


if __name__ == "__main__":
    run_all()
