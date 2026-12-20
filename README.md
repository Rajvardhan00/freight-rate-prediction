# Spotter Freight-Rate Prediction Assessment

Forecasts freight `posted_rate` for 12,000 future loads (2025-11-01 to 2025-12-31) and the fixed 31-day December chart, achieving forward-validated mean **USD 85.86 ALL MAE** (**USD 31.73 CLEAN MAE**).

## The one thing that would have broken this model

![quote_signal regime-switching trap](reports/figures/quote_signal_trap.png)

`quote_signal` switches monthly across three regimes: in Jan, Feb, Mar, Jun, and Sep it tracks `+rate/mile` (R² 0.992–0.994); in Apr, May, Jul, and Oct it flips to `4.15 - rate/mile` (R² 0.986–0.988); and in Aug (R² 0.0004), Nov (r=+0.017), and Dec (r=+0.005) it is pure noise. A random train/test split would mix leaking months across train and validation and report an artificially strong score from a target leak that disappears in Nov–Dec. Setting `drop_quote_signal=True` removed `quote_signal` and all of its interaction columns from the feature matrix, outlier detector, and linear base. On the noise-regime August fold (`F1_Aug`), dropping it reduced LightGBM ALL MAE from USD 86.87 to USD 78.89 (CLEAN MAE from USD 36.73 to USD 28.57).

## Results at a glance

ALL includes every load in the fold (including corrupted label outliers); CLEAN excludes rows with `|OOF Huber residual| > 0.5`.

| Model / Split | ALL MAE | CLEAN MAE | ALL MAPE | CLEAN MAPE |
|---|---:|---:|---:|---:|
| `Blend_LGBM_XGB_Huber` — `F1_Aug` | USD 78.80 | USD 28.49 | 3.69% | 1.24% |
| `Blend_LGBM_XGB_Huber` — `F2_Sep` | USD 82.88 | USD 31.45 | 3.42% | 1.35% |
| `Blend_LGBM_XGB_Huber` — `F3_Oct` | USD 95.92 | USD 35.24 | 4.47% | 1.49% |
| **`Blend_LGBM_XGB_Huber` — Mean (Aug–Oct)** | USD 85.86 | USD 31.73 | 3.86% | 1.36% |
| `Baseline_PerMile_Bucket` — Mean (Aug–Oct) | USD 131.58 | USD 78.05 | 6.10% | 3.62% |
| `Baseline_LaneEq_Median` — Mean (Aug–Oct) | USD 163.75 | USD 110.53 | 7.37% | 4.92% |
| `LGBM_Hybrid_L2_Clean_Nested` — Nested `F3_Oct` (gap +USD 0.59 / +USD 0.59) | USD 96.51 | USD 35.83 | 4.49% | 1.52% |

Selected blend weights (`run.py`): LightGBM `0.561`, XGBoost `0.439`, Huber `0.000`.

![Forward-chaining MAE by fold](reports/figures/error_by_fold.png)

## How the pipeline works

```mermaid
flowchart LR
    A["data/*.csv<br/>load_raw_data (src/data.py)"] --> B["Cleaning & flags<br/>clean_frame (src/data.py)"]
    B --> C["Leave-one-month-out outlier flag<br/>detect_oof_outliers (src/validate.py)"]
    C --> D["Features & OOF city/lane TE<br/>FoldFeatureEngineer (src/features.py)"]
    D --> E["Huber linear base<br/>DetrendedGBDT._fit_base (src/models.py)"]
    E --> F["Residual GBDTs<br/>DetrendedGBDT lightgbm/xgboost (src/models.py)"]
    F --> G["Convex blend<br/>_optimize_blend_weights (run.py)"]
    G --> H["Unseen-city router<br/>va_new_mask fallback (run.py)"]
    H --> I["Outputs & check<br/>validation_predictions.csv / score.py"]
```

## December chart

![December 2025 predicted load rate](scorer_results/candidate_december.png)

For the fixed lane (`Lexington` to `Fort Wayne`, `Dry Van`, `360` mi, `32,000` lb), predictions run from USD 840.41 on Dec 1 to USD 890.22 on Dec 31 (mean USD 866.41), with the weekly wave driven by the December daily median `market_index` from `validation.csv` (range 0.829–1.045, r=0.62). The upward end-of-month slope combines the final model Huber linear base `day_idx` drift (+1.20% from Oct 31 to Dec 31, `coef=0.000195/day`; EDA diagnostic Ridge in `src/eda.py` / `report.pdf`: +1.22%, `coef=0.000199/day`) with the repeating quarter-end `qend_ramp`; switching `qend_ramp` and `is_qend_month` off on Dec 31 drops the final-blend prediction from USD 890.22 to USD 863.19 (-USD 27.03, -3.13%).

## Other data issues found

<details>
<summary>Corrupted target labels (677 train rows, 1.41%)</summary>

Leave-one-month-out out-of-fold Huber residuals (without `quote_signal`) show a clean gap between max inlier `|r| = 0.2107` and min outlier `|r| = 0.7747`. At threshold `|r| > 0.5`, 677 rows (340 positive, 337 negative) are flagged with median `|r| = 1.229` (corruption factor `3.42x`). Thresholds 0.4, 0.5, 0.6, 0.7 flag the exact same count; outliers are removed from final training only (47,323 kept).

</details>

<details>
<summary>Weight anomalies (missing: 300 train / 165 val; negative: 292 / 145; capped: 1,204 / 301)</summary>

Weights reach `-47,500` lb with exactly 1,204 train rows (2.51%) and 301 validation rows (2.51%) at `|47,500|` lb. We take `|weight|`, impute missing values with the train-only median (`31,496.0` lb), and retain `weight_was_negative`, `weight_missing`, and `weight_capped` flags.

</details>

<details>
<summary>market_index level shift (train mean 1.083 vs val mean 0.927) and imputation (374 / 249 missing)</summary>

`market_index` behaves as a daily series (within-day std `0.0250` train, `0.0248` val) with 374 missing values in train and 249 in validation (`0` / `0` empty dates). Missing values are imputed with the same-date median of other loads, and `DetrendedGBDT` fits a Huber linear base before trees to handle level shifts safely.

</details>

<details>
<summary>Unseen cities (8 new cities touching 1,447 validation rows, 12.06%)</summary>

Validation introduces 8 cities not in train (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`). In an 8-city stress test (12,562 held-out rows), routing unseen cities to a coordinate-only Hybrid Blend (no target encoding) cut ALL MAE from USD 90.03 to USD 77.40 (CLEAN MAE USD 47.45 to USD 34.68).

</details>

<details>
<summary>Noisy city coordinates (Boston lon=-69.5, max distance/haversine=9.64)</summary>

Coordinates are constant per city (within-city std `0.0`), but clamped at longitude `-69.5` (Boston, Providence) with 22 rows having `distance / haversine > 2` (median `1.182`). They still capture regional pricing (`r=-0.840` with city effect) and are used alongside road distance and geometric ratios.

</details>

## Validation design

| Fold | Train range (rows) | Validation range (rows) |
|---|---|---|
| `F1_Aug` | `2025-01-01..2025-07-31` (33,718) | `2025-08-01..2025-08-31` (4,759) |
| `F2_Sep` | `2025-01-01..2025-08-31` (38,477) | `2025-09-01..2025-09-30` (4,670) |
| `F3_Oct` | `2025-01-01..2025-09-30` (43,147) | `2025-10-01..2025-10-31` (4,853) |

Inside each fold, weight median imputation, leave-one-month-out out-of-fold outlier flags, Huber linear base, and 5-fold date-blocked city/lane residual encodings are fitted strictly on the training split with zero future data. Optuna tuning and blend weights used `[F1_Aug, F2_Sep, F3_Oct]`; the isolated nested check tuned only on Jan–Sep inner folds (`N1_Jul, N2_Aug, N3_Sep`) and evaluated once on `F3_Oct`, yielding **USD 96.51 ALL MAE** / **USD 35.83 CLEAN MAE** (gap +USD 0.59 / +USD 0.59 vs the in-CV blend).

## Limitations and what I would do next

- **Quarter-end ramp assumption:** `qend_ramp` is assumed to repeat in December as observed in Mar, Jun, and Sep; switching it off reduces Dec 31 by USD 27.03 (-3.13%).
- **Hidden final metric:** Spotter's scoring metric is undisclosed; the model minimizes ALL-row MAE because RMSE is dominated by the 1.41% corrupted labels.
- **Trend extrapolation:** The final model Huber linear base (`DetrendedGBDT._fit_base`) extrapolates `day_idx` linearly Oct 31 to Dec 31 (+1.20%; EDA diagnostic Ridge in `src/eda.py` / `report.pdf`: +1.22%); if rates flatten in Q4, a damped trend would reduce drift risk.
- **Unseen-city proxy:** The stress test holds out 8 random training cities; actual unseen validation cities may sit in different geographic regions.
- **Next steps:** Test damped/piecewise trend curves, add holiday/calendar checks if multi-year history becomes available, and revisit `quote_signal` only if upstream schema guarantees stabilize.

## Reproduce

Place the four provided files in `./data/` (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`) before running.

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
pytest -v tests/test_outputs.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

- Latest measured full `python run.py` runtime (`reports/run_info.json`): `10m42s` (Python `3.12.2`, seed `42`).
- LF-normalized SHA256 of `validation_predictions.csv`: `65d9dd7615d51bb102956d68f09f0607af193ad5be836fdd97fac378c5a85b7d`

## Repository map

- `.gitattributes` — Line-ending normalization (LF for text, binary for PDF/PNG)
- `.gitignore` — Excludes raw `data/*.csv`, assessment PDF, `.venv*`, and caches
- `README.md` — This overview, findings, reproduction steps, and deliverables map
- `reports/` — `metrics.json`, `run_info.json`, `december_predictions.csv`, `report.pdf`, `assumptions.md`, `loom_script.md`, and `figures/`
- `requirements.txt` — Exact pinned Python package versions
- `run.py` — End-to-end pipeline: EDA, ablations, CV, tuning, predictions, scorer, docs
- `score.py` — Unmodified Spotter validator and December chart generator
- `scorer_results/` — `candidate_december.png` generated by `score.py`
- `src/` — Modules: `data.py`, `eda.py`, `features.py`, `models.py`, `validate.py`, `report.py`, `readme_figures.py`
- `tests/` — `test_outputs.py` contract, cleaning, leakage, and fallback tests
- `validation_predictions.csv` — Final predictions for the validation set (`load_id,predicted_rate`)

## Deliverables

| Assessment requirement | Path |
|---|---|
| Reproducible code & dependencies | `run.py`, `src/`, `tests/`, `requirements.txt` |
| Validation predictions | `validation_predictions.csv` |
| December chart inputs & plot | `reports/december_predictions.csv`, `scorer_results/candidate_december.png` |
| Technical report (with chart) | `reports/report.pdf` |
| Assumptions log & Loom script | `reports/assumptions.md`, `reports/loom_script.md` |
