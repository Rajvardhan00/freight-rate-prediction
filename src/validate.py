"""Time-based forward-chaining validation, unseen-city check, and metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from .data import TARGET_COL, clean_frame, fit_weight_median


@dataclass(frozen=True)
class TimeFold:
    name: str
    train_end: str
    val_start: str
    val_end: str


# Primary forward-chaining folds as requested:
# Jan-Jul -> Aug, Jan-Aug -> Sep, Jan-Sep -> Oct (Oct is also the final holdout)
FORWARD_FOLDS: List[TimeFold] = [
    TimeFold(name="F1_Aug", train_end="2025-07-31", val_start="2025-08-01", val_end="2025-08-31"),
    TimeFold(name="F2_Sep", train_end="2025-08-31", val_start="2025-09-01", val_end="2025-09-30"),
    TimeFold(name="F3_Oct", train_end="2025-09-30", val_start="2025-10-01", val_end="2025-10-31"),
]

# Deterministic list of 8 cities held out for the unseen-city cold-start stress test
# (matching the 8 unseen cities count in validation.csv)
def select_holdout_cities(train_df: pd.DataFrame, n_cities: int = 8, seed: int = 42) -> List[str]:
    """Select n_cities deterministically from train_df for unseen-city validation."""
    cities = sorted(set(train_df["pickup"].unique()) | set(train_df["delivery"].unique()))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(cities, size=min(n_cities, len(cities)), replace=False).tolist())


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and MdAPE (%) on dollar scale."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_p - y_t
    abs_err = np.abs(err)
    ape = 100.0 * abs_err / np.clip(np.abs(y_t), 1e-9, None)
    return {
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "n": int(len(y_t)),
    }


def detect_oof_outliers(
    train_clean: pd.DataFrame,
    threshold: float = 0.5,
    n_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flag target label-noise outliers using time-blocked (month-blocked) OOF Huber residuals.

    Never uses in-sample residuals. Returns (is_outlier_bool, oof_residuals).
    """
    months = train_clean["date"].dt.to_period("M").astype(str).to_numpy()
    unique_months = sorted(set(months))

    log_dist = np.log(train_clean["distance"].clip(lower=1.0).to_numpy())
    log_mi = train_clean["log_market_index"].to_numpy()
    log_w = train_clean["log_abs_weight"].to_numpy()
    eq = pd.get_dummies(train_clean["equipment"], drop_first=False, dtype=float).to_numpy()
    # Deliberately exclude quote_signal (regime-switching leak/noise trap!)
    X_raw = np.column_stack([log_dist, log_dist ** 2, log_mi, log_w, eq])
    # Scale features for clean Huber convergence
    mu = X_raw.mean(axis=0)
    sd = np.where(X_raw.std(axis=0) > 1e-12, X_raw.std(axis=0), 1.0)
    X = (X_raw - mu) / sd
    y = np.log(train_clean[TARGET_COL].to_numpy())

    oof_pred = np.zeros(len(y), dtype=float)
    if len(unique_months) >= 2:
        for m in unique_months:
            va_m = months == m
            tr_m = ~va_m
            mod = HuberRegressor(alpha=1e-4, epsilon=1.35, max_iter=1000).fit(X[tr_m], y[tr_m])
            oof_pred[va_m] = mod.predict(X[va_m])
    else:
        idx = np.arange(len(y))
        chunks = np.array_split(idx, max(2, n_splits))
        for va_idx in chunks:
            va_m = np.zeros(len(y), dtype=bool)
            va_m[va_idx] = True
            tr_m = ~va_m
            mod = HuberRegressor(alpha=1e-4, epsilon=1.35, max_iter=1000).fit(X[tr_m], y[tr_m])
            oof_pred[va_m] = mod.predict(X[va_m])

    resid = y - oof_pred
    return np.abs(resid) > threshold, resid


def prepare_fold(
    raw_train: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    outlier_threshold: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Clean train and val splits independently with zero label/future leakage.

    Returns:
        train_clean, val_clean, tr_is_outlier, va_is_outlier_eval, va_resid
    """
    tr_raw = raw_train.loc[tr_mask].reset_index(drop=True)
    va_raw = raw_train.loc[va_mask].reset_index(drop=True)

    w_med = fit_weight_median(tr_raw)
    tr_clean = clean_frame(tr_raw, weight_impute_median=w_med)
    tr_mi_global = float(tr_clean["market_index_clean"].median())
    va_clean = clean_frame(va_raw, weight_impute_median=w_med, global_mi_fallback=tr_mi_global)

    # Outlier detection for training rows: strictly OOF inside tr_clean ONLY
    tr_is_out, _ = detect_oof_outliers(tr_clean, threshold=outlier_threshold)

    # Outlier flag for *evaluation reporting only* ("clean rows" view):
    log_dist_tr = np.log(tr_clean["distance"].clip(lower=1.0).to_numpy())
    log_dist_va = np.log(va_clean["distance"].clip(lower=1.0).to_numpy())
    eq_tr = pd.get_dummies(tr_clean["equipment"], drop_first=False, dtype=float)
    eq_va = pd.get_dummies(va_clean["equipment"], drop_first=False, dtype=float).reindex(
        columns=eq_tr.columns, fill_value=0.0
    )
    X_tr_raw = np.column_stack(
        [log_dist_tr, log_dist_tr ** 2, tr_clean["log_market_index"].to_numpy(), tr_clean["log_abs_weight"].to_numpy(), eq_tr.to_numpy()]
    )
    X_va_raw = np.column_stack(
        [log_dist_va, log_dist_va ** 2, va_clean["log_market_index"].to_numpy(), va_clean["log_abs_weight"].to_numpy(), eq_va.to_numpy()]
    )
    mu = X_tr_raw.mean(axis=0)
    sd = np.where(X_tr_raw.std(axis=0) > 1e-12, X_tr_raw.std(axis=0), 1.0)
    X_tr = (X_tr_raw - mu) / sd
    X_va = (X_va_raw - mu) / sd
    y_tr_log = np.log(tr_clean[TARGET_COL].to_numpy())
    y_va_log = np.log(va_clean[TARGET_COL].to_numpy())
    eval_huber = HuberRegressor(alpha=1e-4, epsilon=1.35, max_iter=1000).fit(X_tr, y_tr_log)
    va_resid = y_va_log - eval_huber.predict(X_va)
    va_is_out_eval = np.abs(va_resid) > outlier_threshold

    return tr_clean, va_clean, tr_is_out, va_is_out_eval, va_resid


def summarize_fold_metrics(fold_results: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """Average fold metrics across views ('all' and 'clean')."""
    out: Dict[str, Dict[str, float]] = {}
    for view in ["all", "clean"]:
        out[view] = {
            k: float(np.mean([f[view][k] for f in fold_results]))
            for k in ["mae", "rmse", "mape", "mdape"]
        }
        out[view]["n_total"] = int(sum(f[view]["n"] for f in fold_results))
    return out
