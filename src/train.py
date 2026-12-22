"""Training pipeline for the freight rate ensemble (CatBoost + LightGBM)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import (
    TARGET,
    apply_features,
    fit_feature_config,
    get_feature_columns,
    prepare_lgbm_frame,
    save_feat_config,
)
from preprocessing import (
    apply_cleaning,
    fit_cleaning_config,
    load_raw,
    save_config,
    verify_cleaning,
)

SEED = 42
HOLDOUT_START = pd.Timestamp("2025-10-18")
MODELS_DIR = ROOT / "models"

DEFAULT_CB_PARAMS = {
    "iterations": 1200,
    "learning_rate": 0.04,
    "depth": 8,
    "l2_leaf_reg": 3.0,
    "subsample": 0.8,
    "colsample_bylevel": 0.8,
}

TUNED_CB_PARAMS = {
    "iterations": 615,
    "learning_rate": 0.016274251741025775,
    "depth": 5,
    "l2_leaf_reg": 3.927972976869379,
    "random_strength": 2.1267832615405653,
    "bagging_temperature": 0.5426980635477918,
    "subsample": 0.9314950036607718,
    "colsample_bylevel": 0.6783766633467947,
}

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "num_leaves": 127,
    "learning_rate": 0.04,
    "n_estimators": 1200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_samples": 20,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    mask = y_true != 0
    mape = float(np.mean(abs_err[mask] / np.abs(y_true[mask])) * 100.0)
    wape = float(np.sum(abs_err) / np.sum(np.abs(y_true)) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "wape": round(wape, 4),
        "r2": round(r2, 6),
    }


def distance_slope_baseline(train_df: pd.DataFrame, eval_df: np.ndarray | pd.DataFrame) -> np.ndarray:
    slope = float((train_df[TARGET] / train_df["distance"]).median())
    return eval_df["distance"].values * slope


def tune_catboost(
    cv_feat: pd.DataFrame,
    all_cols: list[str],
    cat_indices: list[int],
    n_trials: int = 20,
) -> dict:
    """Tune CatBoost hyperparameters with Optuna using 2-fold expanding CV MAE."""
    dates = cv_feat["date"].sort_values().unique()
    n = len(dates)
    fold_size = n // 3

    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 500, 1800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "depth": trial.suggest_int("depth", 5, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "random_strength": trial.suggest_float("random_strength", 0.3, 5.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        }
        fold_maes = []
        for fold in range(2):
            train_end = dates[fold_size * (fold + 1) - 1]
            val_start = dates[fold_size * (fold + 1)]
            val_end = dates[min(fold_size * (fold + 2) - 1, n - 1)]

            tr = cv_feat[cv_feat["date"] <= train_end]
            vl = cv_feat[(cv_feat["date"] >= val_start) & (cv_feat["date"] <= val_end)]

            model = CatBoostRegressor(
                **params,
                random_seed=SEED,
                verbose=0,
                eval_metric="RMSE",
                cat_features=cat_indices,
                allow_writing_files=False,
            )
            model.fit(tr[all_cols], tr[TARGET].values)
            preds = model.predict(vl[all_cols])
            fold_maes.append(float(np.mean(np.abs(vl[TARGET].values - preds))))
        return float(np.mean(fold_maes))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params)


def expanding_window_oof(
    cv_feat: pd.DataFrame,
    all_cols: list[str],
    cat_feats: list[str],
    cb_params: dict,
    n_splits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Run expanding-window CV and collect leakage-free OOF predictions."""
    dates = cv_feat["date"].sort_values().unique()
    n = len(dates)
    fold_size = n // (n_splits + 1)
    cat_indices = [all_cols.index(c) for c in cat_feats]

    oof_cb = np.zeros(len(cv_feat), dtype=float)
    oof_lgb = np.zeros(len(cv_feat), dtype=float)
    oof_mask = np.zeros(len(cv_feat), dtype=bool)
    fold_results: list[dict] = []

    for fold in range(n_splits):
        train_end = dates[fold_size * (fold + 1) - 1]
        val_start = dates[fold_size * (fold + 1)]
        val_end = dates[min(fold_size * (fold + 2) - 1, n - 1)]

        tr_mask = (cv_feat["date"] <= train_end).values
        vl_mask = ((cv_feat["date"] >= val_start) & (cv_feat["date"] <= val_end)).values

        X_tr = cv_feat.loc[tr_mask, all_cols]
        y_tr = cv_feat.loc[tr_mask, TARGET].values
        X_vl = cv_feat.loc[vl_mask, all_cols]
        y_vl = cv_feat.loc[vl_mask, TARGET].values

        cb_model = CatBoostRegressor(
            **cb_params,
            random_seed=SEED,
            verbose=0,
            eval_metric="RMSE",
            cat_features=cat_indices,
            allow_writing_files=False,
        )
        cb_model.fit(X_tr, y_tr)
        cb_preds = cb_model.predict(X_vl)

        X_tr_lgb = prepare_lgbm_frame(cv_feat.loc[tr_mask], all_cols, cat_feats)
        X_vl_lgb = prepare_lgbm_frame(cv_feat.loc[vl_mask], all_cols, cat_feats)
        lgb_model = lgb.LGBMRegressor(**LGBM_PARAMS)
        lgb_model.fit(
            X_tr_lgb,
            y_tr,
            eval_X=X_vl_lgb,
            eval_y=y_vl,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        lgb_preds = lgb_model.predict(X_vl_lgb)

        oof_cb[vl_mask] = cb_preds
        oof_lgb[vl_mask] = lgb_preds
        oof_mask[vl_mask] = True

        fold_results.append({
            "fold": fold + 1,
            "train_rows": int(tr_mask.sum()),
            "val_rows": int(vl_mask.sum()),
            "train_end": str(pd.Timestamp(train_end).date()),
            "val_start": str(pd.Timestamp(val_start).date()),
            "val_end": str(pd.Timestamp(val_end).date()),
            "catboost": compute_metrics(y_vl, cb_preds),
            "lightgbm": compute_metrics(y_vl, lgb_preds),
        })
        print(
            f"  Fold {fold + 1} ({fold_results[-1]['val_start']} to {fold_results[-1]['val_end']}): "
            f"CB MAE=${fold_results[-1]['catboost']['mae']:.2f}, "
            f"LGB MAE=${fold_results[-1]['lightgbm']['mae']:.2f}"
        )

    return oof_cb, oof_lgb, oof_mask, fold_results


def select_blend_weight(
    y_oof: np.ndarray,
    oof_cb: np.ndarray,
    oof_lgb: np.ndarray,
) -> tuple[float, list[dict]]:
    """Grid-search CatBoost weight in [0, 1] on OOF predictions to minimize OOF MAE."""
    sweep = []
    best_alpha = 1.0
    best_mae = float("inf")

    for step in range(21):
        alpha = round(step * 0.05, 2)
        blend = alpha * oof_cb + (1.0 - alpha) * oof_lgb
        m = compute_metrics(y_oof, blend)
        sweep.append({"alpha_cb": alpha, **m})
        if m["mae"] < best_mae:
            best_mae = m["mae"]
            best_alpha = alpha

    return best_alpha, sweep


def main(run_tune: bool = False) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = load_raw(ROOT / "data" / "train-test.csv")
    cv_df = raw_train[raw_train["date"] < HOLDOUT_START].copy()
    holdout_df = raw_train[raw_train["date"] >= HOLDOUT_START].copy()
    print(f"Loaded {len(raw_train):,} training rows -> CV={len(cv_df):,}, Holdout={len(holdout_df):,}")

    clean_config = fit_cleaning_config(cv_df)
    save_config(clean_config, MODELS_DIR / "clean_config.json")
    cv_clean = apply_cleaning(cv_df, clean_config)
    holdout_clean = apply_cleaning(holdout_df, clean_config)
    verify_cleaning(cv_clean, "cv")
    verify_cleaning(holdout_clean, "holdout")

    feat_config = fit_feature_config(cv_clean)
    save_feat_config(feat_config, MODELS_DIR / "feat_config.json")
    cv_feat = apply_features(cv_clean, feat_config)
    holdout_feat = apply_features(holdout_clean, feat_config)

    num_feats, cat_feats = get_feature_columns(feat_config)
    all_cols = num_feats + cat_feats
    cat_indices = [all_cols.index(c) for c in cat_feats]

    if run_tune:
        print("Running Optuna hyperparameter search (20 trials)...")
        cb_params = tune_catboost(cv_feat, all_cols, cat_indices, n_trials=20)
    else:
        cb_params = dict(TUNED_CB_PARAMS)

    print("Running 4-fold expanding-window cross-validation...")
    oof_cb, oof_lgb, oof_mask, cv_folds = expanding_window_oof(
        cv_feat, all_cols, cat_feats, cb_params, n_splits=4
    )
    y_oof = cv_feat.loc[oof_mask, TARGET].values
    best_alpha, oof_sweep = select_blend_weight(y_oof, oof_cb[oof_mask], oof_lgb[oof_mask])
    lgb_weight = round(1.0 - best_alpha, 2)
    oof_blend = best_alpha * oof_cb[oof_mask] + lgb_weight * oof_lgb[oof_mask]
    print(f"Selected OOF blend weights: CatBoost={best_alpha:.2f}, LightGBM={lgb_weight:.2f}")

    X_cv = cv_feat[all_cols]
    y_cv = cv_feat[TARGET].values
    X_ho = holdout_feat[all_cols]
    y_ho = holdout_feat[TARGET].values

    # Train final CatBoost model
    t0 = time.time()
    cb_model = CatBoostRegressor(
        **cb_params,
        random_seed=SEED,
        verbose=0,
        eval_metric="RMSE",
        cat_features=cat_indices,
        allow_writing_files=False,
    )
    cb_model.fit(X_cv, y_cv)
    cb_train_time = round(time.time() - t0, 2)
    cb_model.save_model(str(MODELS_DIR / "catboost_model.cbm"))

    # Train final LightGBM model
    X_cv_lgb = prepare_lgbm_frame(cv_feat, all_cols, cat_feats)
    X_ho_lgb = prepare_lgbm_frame(holdout_feat, all_cols, cat_feats)
    t1 = time.time()
    lgb_model = lgb.LGBMRegressor(**LGBM_PARAMS)
    lgb_model.fit(X_cv_lgb, y_cv)
    lgb_train_time = round(time.time() - t1, 2)
    lgb_model.booster_.save_model(str(MODELS_DIR / "lgbm_model.txt"))

    # Train reference unregularized CatBoost for holdout benchmarking
    cb_default = CatBoostRegressor(
        **DEFAULT_CB_PARAMS,
        random_seed=SEED,
        verbose=0,
        eval_metric="RMSE",
        cat_features=cat_indices,
        allow_writing_files=False,
    )
    cb_default.fit(X_cv, y_cv)

    ho_baseline = distance_slope_baseline(cv_feat, holdout_feat)
    ho_cb_default = cb_default.predict(X_ho)
    ho_cb_tuned = cb_model.predict(X_ho)
    ho_lgbm = lgb_model.predict(X_ho_lgb)
    ho_ensemble = best_alpha * ho_cb_tuned + lgb_weight * ho_lgbm

    # Segment breakdowns for final ensemble
    equipment_metrics = {}
    for eq in sorted(holdout_feat["equipment"].unique()):
        mask = (holdout_feat["equipment"] == eq).values
        equipment_metrics[eq] = {
            "n": int(mask.sum()),
            **compute_metrics(y_ho[mask], ho_ensemble[mask]),
        }

    haul_metrics = {}
    for hc in ["short", "medium", "long"]:
        mask = (holdout_feat["haul_category"] == hc).values
        haul_metrics[hc] = {
            "n": int(mask.sum()),
            **compute_metrics(y_ho[mask], ho_ensemble[mask]),
        }

    fi = pd.Series(cb_model.get_feature_importance(), index=all_cols).sort_values(ascending=False)

    metrics_payload = {
        "split": {
            "cv_rows": int(len(cv_feat)),
            "holdout_rows": int(len(holdout_feat)),
            "holdout_start": str(HOLDOUT_START.date()),
            "oof_rows": int(oof_mask.sum()),
        },
        "features": {
            "all_columns": all_cols,
            "numeric_columns": num_feats,
            "categorical_columns": cat_feats,
        },
        "ensemble": {
            "weights": {"catboost": best_alpha, "lightgbm": lgb_weight},
            "oof_metrics": compute_metrics(y_oof, oof_blend),
            "holdout_metrics": compute_metrics(y_ho, ho_ensemble),
            "holdout_by_equipment": equipment_metrics,
            "holdout_by_haul": haul_metrics,
        },
        "models": {
            "distance_baseline": {"holdout_metrics": compute_metrics(y_ho, ho_baseline)},
            "catboost_default": {
                "params": DEFAULT_CB_PARAMS,
                "holdout_metrics": compute_metrics(y_ho, ho_cb_default),
            },
            "catboost_tuned": {
                "params": cb_params,
                "train_time_s": cb_train_time,
                "oof_metrics": compute_metrics(y_oof, oof_cb[oof_mask]),
                "holdout_metrics": compute_metrics(y_ho, ho_cb_tuned),
                "feature_importance": {k: round(float(v), 4) for k, v in fi.items()},
            },
            "lightgbm": {
                "params": LGBM_PARAMS,
                "train_time_s": lgb_train_time,
                "oof_metrics": compute_metrics(y_oof, oof_lgb[oof_mask]),
                "holdout_metrics": compute_metrics(y_ho, ho_lgbm),
            },
        },
        "cv_folds": cv_folds,
        "oof_blend_sweep": oof_sweep,
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    ens_m = metrics_payload["ensemble"]["holdout_metrics"]
    print(
        f"\nHoldout Ensemble ({best_alpha:.0%} CB + {lgb_weight:.0%} LGBM): "
        f"MAE=${ens_m['mae']:.2f}  RMSE=${ens_m['rmse']:.2f}  "
        f"MAPE={ens_m['mape']:.2f}%  WAPE={ens_m['wape']:.2f}%  R2={ens_m['r2']:.4f}"
    )
    print(f"Saved artifacts to {MODELS_DIR}")
    return metrics_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train freight rate prediction ensemble.")
    parser.add_argument("--tune", action="store_true", help="Re-run 20-trial Optuna tuning.")
    args = parser.parse_args()
    main(run_tune=args.tune)
