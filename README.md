# Freight Rate Prediction

Regression pipeline for predicting truckload freight rates (`posted_rate`) at quote time using a temporal validation split and a regularized CatBoost + LightGBM ensemble.

## Project Structure

```text
Freight-Rate-Prediction/
├── data/
│   ├── train-test.csv                      # 48,000 labeled historical loads (Jan-Oct 2025)
│   ├── validation.csv                      # 12,000 unlabeled evaluation loads (Nov-Dec 2025)
│   ├── validation-predictions-template.csv # Submission ID template
│   └── december-chart-inputs.csv           # 31 fixed-route December inputs (completed)
├── models/
│   ├── catboost_model.cbm                  # Trained CatBoost regressor (615 trees, depth 5)
│   ├── lgbm_model.txt                      # Trained LightGBM booster (1,200 trees)
│   ├── clean_config.json                   # CV-fitted imputation medians
│   ├── feat_config.json                    # CV-fitted target encodings and signal medians
│   └── metrics.json                        # CV, OOF, and holdout benchmark metrics
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb  # Data quality, distributions, and leakage checks
│   └── 02_modeling_and_evaluation.ipynb    # CV, holdout evaluation, and error analysis
├── outputs/
│   ├── validation_predictions.csv          # Final 12,000 validation predictions
│   └── candidate_december.png              # December chart produced by score.py
├── reports/
│   ├── modeling_report.md                  # Technical validation and modeling write-up
│   └── figures/                            # Diagnostic charts
├── src/
│   ├── preprocessing.py                    # Data loading and CV-fitted cleaning
│   ├── feature_engineering.py              # Calendar, distance, route, and target-encoded features
│   ├── train.py                            # Temporal CV, OOF blending, and final training
│   ├── evaluate.py                         # Holdout evaluation and chart generation
│   └── predict.py                          # Generates validation and December prediction CSVs
├── tests/
│   └── test_submission.py                  # Submission schema, model parity, and leakage checks
├── requirements.txt
└── score.py                                # Official format validator and chart generator
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate  # or: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Train models, run 4-fold expanding-window CV, and save evaluation metrics (`--tune` re-runs the 20-trial Optuna search):

```bash
python src/train.py
```

Generate diagnostic plots in `reports/figures/`:

```bash
python src/evaluate.py
```

Generate final prediction files (`outputs/validation_predictions.csv` and `data/december-chart-inputs.csv`):

```bash
python src/predict.py
```

Run format validation, chart generation, and automated checks:

```bash
python score.py --predictions outputs/validation_predictions.csv --december-predictions data/december-chart-inputs.csv --output-dir outputs/
python tests/test_submission.py
```

## Summary of Approach & Results

- **Temporal validation split:** Training data (`Jan 1 - Oct 31, 2025`) is split strictly by time into a development set (`Jan 1 - Oct 17, 2025`, `45,817` rows) for 4-fold expanding-window cross-validation and an untouched two-week holdout (`Oct 18 - Oct 31, 2025`, `2,183` rows) matching the forward prediction setting of `validation.csv` (`Nov 1 - Dec 31, 2025`).
- **Data cleaning:** `292` negative weight sign-flip errors in training are fixed via `abs(weight)`. Null weights are imputed using equipment-specific CV medians, and null `market_index` entries are forward-filled chronologically.
- **Feature engineering:** `22` features (`20` numeric, `2` categorical: `equipment`, `haul_category`), combining raw/log/squared distance, calendar and cyclical encodings, market signals, and smoothed target encoding (`smoothing=10.0`) fitted strictly on the CV split.
- **Model selection:** Grid search on `36,713` expanding-window out-of-fold predictions selects an `85%` tuned CatBoost + `15%` LightGBM blend (`OOF MAE = $140.65`, `OOF RMSE = $597.89`).

### Untouched Holdout Performance (`n = 2,183`, Oct 18-31, 2025)

| Model | MAE ($) | RMSE ($) | MAPE (%) | WAPE (%) | R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distance-Slope Baseline | 255.13 | 746.09 | 12.02 | 10.79 | 0.7725 |
| LightGBM Standalone | 181.19 | 747.32 | 9.12 | 7.66 | 0.7717 |
| CatBoost (Default, depth=8) | 147.30 | 724.91 | 7.35 | 6.23 | 0.7852 |
| CatBoost (Tuned, depth=5) | 143.18 | **711.94** | 7.55 | 6.06 | **0.7928** |
| **85/15 CatBoost + LightGBM** | **142.01** | 712.98 | **7.43** | **6.01** | 0.7922 |
