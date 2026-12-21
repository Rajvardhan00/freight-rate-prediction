# Assumptions Log

Every modeling and data-cleaning assumption used in this solution is listed below.
All figures are read directly from `reports/metrics.json`.

1. **Temporal split matches production deployment.**
   Training spans `2025-01-01` to `2025-10-31` and validation spans `2025-11-01` to `2025-12-31`. Random CV splits are invalid because they leak future dates and daily `market_index` regimes. We assume forward-chaining folds (`F1_Aug`, `F2_Sep`, `F3_Oct`) are the best available proxy for Nov–Dec performance.

2. **Negative weights are sign-flip data-entry errors.**
   Train has 292 negative weights and validation has 145 negative weights (minimum `-47,500`). We assume the true physical load weight is `|weight|` and preserve a `weight_was_negative` flag.

3. **Weight cap at 47,500 lb reflects a system/legal cap.**
   Exactly 2.51% of train rows and 2.51% of validation rows equal `47,500` in absolute value. We retain a `weight_capped` flag rather than attempting to un-truncate the tail.

4. **Missing weights are Missing At Random enough for median imputation.**
   Train has 300 missing weights and validation has 165. We impute with the train-only `|weight|` median (`31,496.0` lb) and add a `weight_missing` flag. Forward-fold comparison against a Ridge model-based imputer is reported in `reports/metrics.json` (`ablations.weight_imputation`).

5. **Missing `market_index` shares the same-date market level.**
   Because within-day std is small (`0.0250` train, `0.0248` val), missing `market_index` values are imputed with the same-date median of the other loads on that date (linearly interpolated across adjacent dates if a date has zero observed values). No labels are used.

6. **Extreme leave-one-month-out OOF log-linear residuals (`|r| > 0.5`) are label-entry errors.**
   Excluding `quote_signal`, there is an empty separation gap between max inlier `|r| = 0.2107` and min outlier `|r| = 0.7747`. The 677 flagged rows (1.41%, median `|r| = 1.229`, corruption factor `3.42x`) are symmetric and spread across months, equipment, and distance quartiles. We compare training with all rows vs outliers removed vs robust loss on forward folds and never drop any validation rows.

7. **`quote_signal` is pure noise in Nov–Dec 2025 (matching Aug 2025).**
   In train, `quote_signal` switches monthly between `+1.00 * (posted_rate/distance) + noise` (5 months: Jan, Feb, Mar, Jun, Sep; R² 0.992–0.994), `4.15 - (posted_rate/distance) + noise` (4 months: Apr, May, Jul, Oct; R² 0.986–0.988), and pure noise (Aug). Validation Nov and Dec match Aug's marginal distribution (skew ≈ 0, near-zero correlation with distance, identical means across equipment types). We assume `quote_signal` carries no usable target signal in Nov–Dec and exclude it from the final model.

8. **Shared city pricing premium & dual-model cold-start routing.**
   Pickup and delivery city residual effects have correlation `0.9912` and correlate `-0.8401` with latitude. Because TE-heavy GBDTs under-use latitude/longitude on seen cities, we route the 1,447 validation rows touching the 8 unseen cities to a companion coordinate-only Hybrid Blend (NO target encoding), improving unseen-city clean MAE from `$47.45` to `$34.68` in the 8-city stress test.

9. **Unseen-date temporal features: quarter-end surge & linear trend.**
   We exclude `month` and `day_of_year` because Nov–Dec are unseen. We include `qend_ramp` (observed in Mar, Jun, Sep — generalizes to Dec Q4 end) and linear `day_idx` drift (EDA diagnostic Ridge: `0.0199%/day`, `+1.22%` extrapolated Oct 31–Dec 31), validated explicitly via the temporal ablation in `reports/metrics.json`. We assume the Q4 December ramp behaves similarly to Q1–Q3 and the linear drift persists through Nov–Dec (noted as a limitation if it flattens).

10. **December 2025 chart inputs use `validation.csv` daily aggregates (inputs only, no labels).**
    `december_chart_inputs.csv` omits `market_index` and `quote_signal`. As permitted, we use same-date median `market_index` (0.829–1.045) and same-date mean `quote_signal` (2.009–2.089) from `validation.csv`. Because the final model drops `quote_signal`, only `market_index` affects the December predictions. Sensitivity against a flat `market_index` baseline is plotted in `reports/figures/december_sensitivity.png`.

11. **Evaluation metric choice & nested validation disclosure.**
    Spotter's final scoring metric is not disclosed. We optimize and select the final model on **ALL-row MAE** because RMSE is dominated by the 1.41% corrupted label-noise rows (3.42× median factor), while also reporting RMSE, MAPE, and MdAPE across both ALL and CLEAN views. Because Optuna and blend weights used `[F1_Aug, F2_Sep, F3_Oct]`, we also report the nested `F3_Oct` result (`$96.51` ALL MAE vs `$95.92` in-CV headline, gap `$0.59`).
