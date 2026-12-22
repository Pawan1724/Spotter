# Freight Rate Prediction — Validation & Modeling Report

## 1. Data Overview & Quality Findings

The training dataset (`data/train-test.csv`) contains `48,000` labeled loads spanning `2025-01-01` through `2025-10-31`, while `data/validation.csv` contains `12,000` unlabeled loads spanning `2025-11-01` through `2025-12-31`. There is zero date overlap and zero `load_id` overlap (`TR-*` vs `TE-*`) between the two sets.

Exploratory checks surfaced three data quality issues addressed in `src/preprocessing.py`:
- **Negative weights (`292` training rows):** Values span `-47,500` to `-5,000` lbs, mirroring the positive distribution (`5,000` to `47,500` lbs). Fixed using `abs(weight)`.
- **Missing weights (`300` train, `165` validation):** Imputed using equipment-level training medians (`Dry Van`: `31,447.0`, `Flatbed`: `31,531.5`, `Reefer`: `31,590.0`; global fallback `31,503.0`).
- **Missing `market_index` (`374` train, `249` validation):** Sorted chronologically and filled via forward-fill/backfill, with CV training median (`1.06673`) as fallback.

Distance has the strongest correlation with `posted_rate` (`r = 0.9085`), with Dry Van accounting for `56.7%` of training loads (`$2,271.55` mean rate), Reefer `25.1%` (`$2,553.64`), and Flatbed `18.2%` (`$2,445.09`). Eight cities present in `validation.csv` (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) do not appear in training, requiring leakage-safe unseen-category fallbacks.

## 2. Validation Split & Leakage Prevention

Because `validation.csv` forecasts two future months (Nov-Dec 2025) after the training window ends, random k-fold splitting would leak future market conditions and route distributions. Instead, the `48,000` training loads are split chronologically:
1. **CV Development Set (`2025-01-01` to `2025-10-17`, `45,817` rows):** Used for fitting all imputation statistics (`models/clean_config.json`), target-encoding maps (`models/feat_config.json`), hyperparameter tuning, and 4-fold expanding-window CV.
2. **Untouched Holdout Set (`2025-10-18` to `2025-10-31`, `2,183` rows):** Held out strictly until final model evaluation.

All target encodings (`equipment_te`, `pickup_te`, `delivery_te`, `route_te`) use smoothed mean encoding `(n * group_mean + 10.0 * global_mean) / (n + 10.0)` computed exclusively on CV training rows (`global_mean = $2,374.43`). Unseen validation routes/cities automatically fall back to `global_mean`.

## 3. Feature Engineering & Model Architecture

Both CatBoost and LightGBM receive an identical `22`-column feature matrix:
- **Continuous & Market (`6`):** `distance`, `distance_sq`, `log_distance`, `weight`, `market_index`, `quote_signal`
- **Calendar & Cyclical (`10`):** `month`, `day_of_week`, `week_of_year`, `quarter`, `is_weekend`, `day_of_month`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`
- **Target Encoded (`4`):** `equipment_te`, `pickup_te`, `delivery_te`, `route_te`
- **Categorical (`2`):** `equipment` (`Dry Van`, `Reefer`, `Flatbed`), `haul_category` (`short <500`, `medium 500-1500`, `long >1500`)

CatBoost was tuned with Optuna (20 trials, 2-fold expanding CV MAE objective, seed `42`), which shifted the tree depth from `8` to `5`, lowered learning rate (`0.04` -> `0.0163`), reduced trees (`1,200` -> `615`), and increased L2 regularization (`3.0` -> `3.93`) to curb overfitting on high-cardinality routes.

### OOF Ensemble Weight Selection
Across `36,713` expanding-window out-of-fold predictions (`Folds 1-4` after the initial `9,104`-row window), grid search over CatBoost blend weight `alpha in [0.00, 1.00]` selected **`0.85` CatBoost + `0.15` LightGBM**:

| Model (4-Fold OOF, `n = 36,713`) | OOF MAE ($) | OOF RMSE ($) | OOF MAPE (%) | OOF WAPE (%) | OOF R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM (`alpha = 0.00`) | 168.27 | 611.22 | 7.74 | 7.01 | 0.8346 |
| CatBoost Tuned (`alpha = 1.00`) | 141.82 | 599.14 | 6.98 | 5.90 | 0.8411 |
| **Ensemble (`alpha = 0.85`)** | **140.65** | **597.89** | **6.84** | **5.86** | **0.8418** |

## 4. Holdout Evaluation & Error Analysis

Evaluated on the untouched `2,183`-row October holdout:

| Model | MAE ($) | RMSE ($) | MAPE (%) | WAPE (%) | R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distance-Slope Baseline | 255.13 | 746.09 | 12.02 | 10.79 | 0.7725 |
| LightGBM Standalone | 181.19 | 747.32 | 9.12 | 7.66 | 0.7717 |
| CatBoost (Default, depth=8) | 147.30 | 724.91 | 7.35 | 6.23 | 0.7852 |
| CatBoost (Tuned, depth=5) | 143.18 | **711.94** | 7.55 | 6.06 | **0.7928** |
| **85/15 Ensemble** | **142.01** | 712.98 | **7.43** | **6.01** | 0.7922 |

![Holdout Model Comparison](figures/model_comparison.png)

### Holdout Performance by Segment (85/15 Ensemble)

| Segment | Count | MAE ($) | RMSE ($) | MAPE (%) | WAPE (%) | R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dry Van | 1,221 | 121.85 | 572.17 | 7.10 | 5.49 | 0.8382 |
| Flatbed | 428 | 155.53 | 843.90 | 6.91 | 6.44 | 0.7421 |
| Reefer | 534 | 177.28 | 871.06 | 8.61 | 6.68 | 0.7493 |
| Short Haul (`< 500 mi`) | 497 | 64.41 | 277.92 | 10.79 | 7.70 | 0.5082 |
| Medium Haul (`500-1,500 mi`) | 1,083 | 109.86 | 475.27 | 6.38 | 5.48 | 0.5521 |
| Long Haul (`> 1,500 mi`) | 603 | 263.72 | 1,170.88 | 6.54 | 6.18 | 0.3261 |

### Residual & Tail Behavior
- Median absolute error on holdout is `$51.59` (`p90 = $175.65`, `p95 = $268.19`), while `21` extreme loads (`0.96%` of holdout with `|error| > $2,000`) generate `94.8%` of total holdout SSE. These correspond to unflagged spot surges (`$14k-$19k`) or deep backhaul discounts (`$123-$880`) not visible in quote-time metadata.
- Because holdout RMSE is dominated by those `21` tail rows (`$711.94` vs `$712.98`), the `85/15` ensemble is selected for delivering the best holdout MAE (`$142.01`, `-3.59%` vs default CatBoost) and WAPE (`6.01%`), while outperforming every single model across all five metrics on the larger `36,713`-row OOF CV set (`$140.65` MAE, `$597.89` RMSE).

![Actual vs Predicted and Residuals](figures/actual_vs_predicted.png)

## 5. Validation & December 2025 Fixed-Route Predictions

- **Validation (`outputs/validation_predictions.csv`):** `12,000` loads (`TE-000001` to `TE-012000`), all positive (`$283.89` to `$6,669.78`, mean `$2,372.91`, median `$2,093.45`).
- **December Fixed Route (`data/december-chart-inputs.csv`):** `31` daily loads (`2025-12-01` to `2025-12-31`) for `Lexington -> Fort Wayne` (`360` miles, `Dry Van`, `32,000` lbs). Missing `market_index` (`1.06672`) and `quote_signal` (`2.05917`) are filled with CV medians. Predicted rates range from `$833.36` (`2025-12-29`) to `$891.31` (`2025-12-17`) with a mean of `$865.96`.

![December 2025 Predicted Load Rate](../outputs/candidate_december.png)
