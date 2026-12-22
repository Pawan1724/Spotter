"""Holdout evaluation and diagnostic figure generation for the final ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import (
    TARGET,
    apply_features,
    get_feature_columns,
    load_feat_config,
    prepare_lgbm_frame,
)
from preprocessing import apply_cleaning, load_config, load_raw

FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"
HOLDOUT_START = pd.Timestamp("2025-10-18")
PALETTE = {"Dry Van": "#064A56", "Reefer": "#1A8A9A", "Flatbed": "#F4A261"}


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    ax.scatter(y_true, y_pred, alpha=0.25, s=10, color="#064A56")
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect prediction")
    ax.set_title("Holdout Actual vs Predicted Rate (Ensemble)", fontweight="bold")
    ax.set_xlabel("Actual Posted Rate ($)")
    ax.set_ylabel("Predicted Rate ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    residuals = y_pred - y_true
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].hist(residuals, bins=60, color="#064A56", edgecolor="white", linewidth=0.3)
    axes[0].axvline(0, color="red", ls="--", lw=1.4)
    axes[0].set_title("Residual Distribution (Pred - Actual)", fontweight="bold")
    axes[0].set_xlabel("Residual ($)")
    axes[0].set_ylabel("Load Count")

    axes[1].scatter(y_pred, residuals, alpha=0.2, s=8, color="#1A8A9A")
    axes[1].axhline(0, color="red", ls="--", lw=1.4)
    axes[1].set_title("Residuals vs Predicted Rate", fontweight="bold")
    axes[1].set_xlabel("Predicted Rate ($)")
    axes[1].set_ylabel("Residual ($)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "residuals.png", dpi=150)
    plt.close(fig)


def plot_residuals_by_equipment(ho_df: pd.DataFrame, y_pred: np.ndarray) -> None:
    resid = y_pred - ho_df[TARGET].values
    labels = ["Dry Van", "Reefer", "Flatbed"]
    grouped = [resid[(ho_df["equipment"] == eq).values] for eq in labels]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bp = ax.boxplot(
        grouped,
        tick_labels=labels,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 1.8},
    )
    for patch, eq in zip(bp["boxes"], labels):
        patch.set_facecolor(PALETTE[eq])
    ax.axhline(0, color="red", ls="--", lw=1.3)
    ax.set_title("Holdout Residuals by Equipment Type", fontweight="bold")
    ax.set_ylabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residual_by_equipment.png", dpi=150)
    plt.close(fig)


def plot_residuals_by_distance(ho_df: pd.DataFrame, y_pred: np.ndarray) -> None:
    resid = y_pred - ho_df[TARGET].values
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.scatter(ho_df["distance"].values, resid, alpha=0.22, s=8, color="#E76F51")
    ax.axhline(0, color="red", ls="--", lw=1.3)
    ax.set_title("Holdout Residuals vs Distance", fontweight="bold")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residual_by_distance.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(fi_dict: dict[str, float]) -> None:
    fi = pd.Series(fi_dict).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    ax.barh(fi.index, fi.values, color="#064A56")
    ax.set_title("Top 15 Feature Importances (Tuned CatBoost)", fontweight="bold")
    ax.set_xlabel("Relative Importance (%)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(metrics_payload: dict) -> None:
    entries = [
        ("Distance\nBaseline", metrics_payload["models"]["distance_baseline"]["holdout_metrics"]),
        ("LightGBM", metrics_payload["models"]["lightgbm"]["holdout_metrics"]),
        ("Default\nCatBoost", metrics_payload["models"]["catboost_default"]["holdout_metrics"]),
        ("Tuned\nCatBoost", metrics_payload["models"]["catboost_tuned"]["holdout_metrics"]),
        ("85/15\nEnsemble", metrics_payload["ensemble"]["holdout_metrics"]),
    ]
    names = [e[0] for e in entries]
    maes = [e[1]["mae"] for e in entries]
    rmses = [e[1]["rmse"] for e in entries]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    colors = ["#9DAFB3", "#7FA6AE", "#3D7E8A", "#1A8A9A", "#064A56"]

    bars1 = axes[0].bar(names, maes, color=colors)
    axes[0].set_title("Holdout MAE Comparison", fontweight="bold")
    axes[0].set_ylabel("MAE ($)")
    for bar, val in zip(bars1, maes):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 3, f"${val:.2f}", ha="center", fontsize=9)

    bars2 = axes[1].bar(names, rmses, color=colors)
    axes[1].set_title("Holdout RMSE Comparison", fontweight="bold")
    axes[1].set_ylabel("RMSE ($)")
    for bar, val in zip(bars2, rmses):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 5, f"${val:.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    clean_cfg = load_config(MODELS_DIR / "clean_config.json")
    feat_cfg = load_feat_config(MODELS_DIR / "feat_config.json")
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics_payload = json.load(f)

    cb_model = CatBoostRegressor()
    cb_model.load_model(str(MODELS_DIR / "catboost_model.cbm"))
    lgb_model = lgb.Booster(model_file=str(MODELS_DIR / "lgbm_model.txt"))

    raw_train = load_raw(ROOT / "data" / "train-test.csv")
    ho_df = raw_train[raw_train["date"] >= HOLDOUT_START].copy()
    ho_feat = apply_features(apply_cleaning(ho_df, clean_cfg), feat_cfg)

    num_feats, cat_feats = get_feature_columns(feat_cfg)
    all_cols = num_feats + cat_feats

    weights = metrics_payload["ensemble"]["weights"]
    X_cb = ho_feat[all_cols]
    X_lgb = prepare_lgbm_frame(ho_feat, all_cols, cat_feats, lgb_model.pandas_categorical)
    y_ho = ho_feat[TARGET].values
    y_pred = weights["catboost"] * cb_model.predict(X_cb) + weights["lightgbm"] * lgb_model.predict(X_lgb)

    plot_actual_vs_predicted(y_ho, y_pred)
    plot_residuals(y_ho, y_pred)
    plot_residuals_by_equipment(ho_feat, y_pred)
    plot_residuals_by_distance(ho_feat, y_pred)
    plot_feature_importance(metrics_payload["models"]["catboost_tuned"]["feature_importance"])
    plot_model_comparison(metrics_payload)
    print(f"Saved evaluation figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
