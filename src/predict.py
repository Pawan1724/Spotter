"""Generate validation and December fixed-route predictions with the trained ensemble."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import (
    apply_features,
    get_feature_columns,
    load_feat_config,
    prepare_lgbm_frame,
)
from preprocessing import apply_cleaning, load_config, load_raw

MODELS_DIR = ROOT / "models"
DECEMBER_COLS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
FIXED_DECEMBER = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360.0,
    "equipment": "Dry Van",
    "weight": 32_000.0,
}


def load_artifacts() -> tuple[CatBoostRegressor, lgb.Booster, dict, dict, dict]:
    cb_model = CatBoostRegressor()
    cb_model.load_model(str(MODELS_DIR / "catboost_model.cbm"))
    lgb_model = lgb.Booster(model_file=str(MODELS_DIR / "lgbm_model.txt"))
    clean_cfg = load_config(MODELS_DIR / "clean_config.json")
    feat_cfg = load_feat_config(MODELS_DIR / "feat_config.json")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        weights = json.load(f)["ensemble"]["weights"]
    return cb_model, lgb_model, clean_cfg, feat_cfg, weights


def ensemble_predict(
    df_feat: pd.DataFrame,
    cb_model: CatBoostRegressor,
    lgb_model: lgb.Booster,
    all_cols: list[str],
    cat_feats: list[str],
    weights: dict[str, float],
) -> np.ndarray:
    X_cb = df_feat[all_cols]
    X_lgb = prepare_lgbm_frame(df_feat, all_cols, cat_feats, lgb_model.pandas_categorical)

    preds_cb = cb_model.predict(X_cb)
    preds_lgb = lgb_model.predict(X_lgb)
    preds = weights["catboost"] * preds_cb + weights["lightgbm"] * preds_lgb

    if not np.isfinite(preds).all():
        raise ValueError("Non-finite predictions detected.")
    if (preds <= 0).any():
        raise ValueError("Non-positive predictions detected.")
    return preds


def predict_validation() -> pd.DataFrame:
    cb_model, lgb_model, clean_cfg, feat_cfg, weights = load_artifacts()
    num_feats, cat_feats = get_feature_columns(feat_cfg)
    all_cols = num_feats + cat_feats

    raw_val = load_raw(ROOT / "data" / "validation.csv")
    template = pd.read_csv(ROOT / "data" / "validation-predictions-template.csv")

    t0 = time.time()
    df_feat = apply_features(apply_cleaning(raw_val, clean_cfg), feat_cfg)
    preds = ensemble_predict(df_feat, cb_model, lgb_model, all_cols, cat_feats, weights)
    elapsed = time.time() - t0

    pred_df = pd.DataFrame({"load_id": df_feat["load_id"].values, "predicted_rate": preds})
    # Preserve exact template ID ordering
    result = template[["load_id"]].merge(pred_df, on="load_id", how="left", validate="one_to_one")

    assert len(result) == 12_000, f"Expected 12000 rows, got {len(result)}"
    assert result["predicted_rate"].notna().all(), "Missing predictions after template merge"
    assert (result["predicted_rate"] > 0).all(), "Non-positive validation predictions"

    out_path = ROOT / "outputs" / "validation_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)

    print(
        f"Saved {len(result):,} validation predictions to {out_path} in {elapsed:.3f}s "
        f"(min=${result['predicted_rate'].min():.2f}, max=${result['predicted_rate'].max():.2f}, "
        f"mean=${result['predicted_rate'].mean():.2f})"
    )
    return result


def predict_december() -> pd.DataFrame:
    cb_model, lgb_model, clean_cfg, feat_cfg, weights = load_artifacts()
    num_feats, cat_feats = get_feature_columns(feat_cfg)
    all_cols = num_feats + cat_feats

    dec_path = ROOT / "data" / "december-chart-inputs.csv"
    dec_raw = pd.read_csv(dec_path)
    dec_raw["date"] = pd.to_datetime(dec_raw["date"])

    if "predicted_rate" in dec_raw.columns:
        dec_raw = dec_raw.drop(columns=["predicted_rate"])

    for col, expected in FIXED_DECEMBER.items():
        if isinstance(expected, float):
            assert np.isclose(dec_raw[col].values, expected).all(), f"Unexpected {col}"
        else:
            assert (dec_raw[col] == expected).all(), f"Unexpected {col}"
    assert len(dec_raw) == 31, f"Expected 31 rows, got {len(dec_raw)}"

    # Impute signals using training CV medians since fixed-route inputs omit them
    sigs = feat_cfg["signal_medians"]
    dec_in = dec_raw.copy()
    dec_in["market_index"] = sigs["market_index"]
    dec_in["quote_signal"] = sigs["quote_signal"]
    dec_in["weight"] = dec_in["weight"].astype(float)

    df_feat = apply_features(apply_cleaning(dec_in, clean_cfg), feat_cfg)
    preds = ensemble_predict(df_feat, cb_model, lgb_model, all_cols, cat_feats, weights)

    dec_out = df_feat[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["distance"] = dec_out["distance"].round().astype(int)
    dec_out["weight"] = dec_out["weight"].round().astype(int)
    dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
    dec_out["predicted_rate"] = preds
    dec_out = dec_out[DECEMBER_COLS]

    dec_out.to_csv(dec_path, index=False)
    print(
        f"Saved 31 December predictions to {dec_path} "
        f"(min=${dec_out['predicted_rate'].min():.2f}, max=${dec_out['predicted_rate'].max():.2f}, "
        f"mean=${dec_out['predicted_rate'].mean():.2f})"
    )
    return dec_out


if __name__ == "__main__":
    predict_validation()
    predict_december()
