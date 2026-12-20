# Loom Video Script (2–3 minutes, ~350 words)

> Every figure below is generated from `reports/metrics.json`. Read naturally on camera while screen-sharing the repo and `reports/report.pdf`.

---

Hi everyone — I'm walking through my solution for the Spotter Freight Rate Prediction challenge.

**Key findings & data quality (0:00–0:55)**
First, validation is strictly in the future — November and December 2025, while training is January through October — so all validation had to be time-based. I also verified four major data-quality issues:
1. Negative and capped weights (292 negative in train, capped at 47,500 lb), which I converted to absolute value with missing, negative, and cap flags plus train-only median imputation (31,496 lb).
2. `market_index` shifts sharply down from a mean of 1.08 in train to 0.93 in validation with a strong weekly cycle. Missing values are filled with the same-date median of other loads.
3. About 1.41% of training rows (677 loads) are extreme symmetric label-noise outliers, clearly separated from inliers in out-of-fold Huber residuals.
4. The biggest discovery was `quote_signal`: in five training months it leaks `rate / distance` positively, in four months it flips negative, and in August plus both validation months (Nov–Dec) it becomes pure independent noise. Dropping `quote_signal` prevented injecting noise into future predictions. I also found a repeating quarter-end surge in March, June, and September, plus 8 unseen validation cities (1,447 rows).

**Split approach & why this model (0:55–1:45)**
I used expanding forward-chaining folds — train Jan–Jul to test Aug, Jan–Aug to test Sep, and Jan–Sep to test Oct — with all encodings fitted strictly inside each training fold, plus a separate 8-city cold-start stress test. I chose **Blend_LGBM_XGB_Huber** on mean forward-fold ALL-row MAE (**$85.86**, clean-row MAE **$31.73**, clean MAPE **1.36%**). Pairing a Huber linear base with residual GBDTs lets the model extrapolate cleanly across the lower validation `market_index` while trees capture nonlinearities and city/lane residuals. On the December Lexington-to-Fort-Wayne chart, rates range from **$840.41** to **$890.22**, showing a realistic weekly cycle plus the end-of-quarter ramp.

**Code walkthrough (1:45–2:35)**
Four key places in the repo:
- `src/data.py` — `clean_weight_inplace` and `clean_market_index_frame` handle leak-free cleaning and anomaly flags.
- `src/features.py` — `FoldFeatureEngineer.fit_transform` computes the Huber base residual and 5-fold date-blocked shared city/lane encodings while excluding `quote_signal`, `month`, and `day_of_year`.
- `src/validate.py` — `prepare_fold` and `detect_oof_outliers` enforce zero future leakage and out-of-fold outlier detection.
- `src/models.py` — `DetrendedGBDT` fits the linear base first, then trains LightGBM/XGBoost on the residuals.

Everything reproduces end-to-end with `python run.py` and passes `pytest` and the unmodified `score.py`. Thanks for watching!
