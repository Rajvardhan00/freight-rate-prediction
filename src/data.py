"""Data loading, schema checks, geometric helpers, and leak-free cleaning."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

TARGET_COL = "posted_rate"
WEIGHT_CAP = 47_500.0
EARTH_RADIUS_MILES = 3_958.7613

TRAIN_COLS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]

VAL_COLS = [c for c in TRAIN_COLS if c != TARGET_COL]

DEC_COLS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]


def haversine_miles(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute vectorized great-circle distance in statute miles."""
    lat1_r = np.radians(np.asarray(lat1, dtype=float))
    lon1_r = np.radians(np.asarray(lon1, dtype=float))
    lat2_r = np.radians(np.asarray(lat2, dtype=float))
    lon2_r = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def load_raw_data(data_dir: Path | str = "data") -> Dict[str, pd.DataFrame]:
    """Load all assessment CSV files with strict schema validation."""
    d = Path(data_dir)
    required = [
        "train_test.csv",
        "validation.csv",
        "validation_predictions_template.csv",
        "december_chart_inputs.csv",
    ]
    missing = [name for name in required if not (d / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required data file(s) in {d}: {', '.join(missing)}. "
            "Place the four provided files in ./data/ (train_test.csv, validation.csv, "
            "validation_predictions_template.csv, december_chart_inputs.csv) before running."
        )

    train = pd.read_csv(d / "train_test.csv")
    val = pd.read_csv(d / "validation.csv")
    template = pd.read_csv(d / "validation_predictions_template.csv")
    dec = pd.read_csv(d / "december_chart_inputs.csv")

    if list(train.columns) != TRAIN_COLS:
        raise ValueError(f"Unexpected train_test.csv columns: {list(train.columns)}")
    if list(val.columns) != VAL_COLS:
        raise ValueError(f"Unexpected validation.csv columns: {list(val.columns)}")
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError(f"Unexpected template columns: {list(template.columns)}")
    if list(dec.columns) != DEC_COLS:
        raise ValueError(f"Unexpected december_chart_inputs.csv columns: {list(dec.columns)}")

    train["date"] = pd.to_datetime(train["date"])
    val["date"] = pd.to_datetime(val["date"])
    dec["date"] = pd.to_datetime(dec["date"])
    return {
        "train": train,
        "validation": val,
        "template": template,
        "december": dec,
    }


def compute_daily_market_series(
    frame: pd.DataFrame,
    col: str = "market_index",
) -> pd.Series:
    """Compute a daily median market_index series, interpolating any empty dates."""
    daily = frame.groupby("date")[col].median().sort_index()
    if len(daily) == 0:
        return daily
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_idx)
    daily = daily.interpolate(method="linear").bfill().ffill()
    return daily


def clean_weight_inplace(
    df: pd.DataFrame,
    impute_median: float,
    model_imputed_values: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Clean weight column using absolute value, anomaly flags, and median imputation."""
    out = df.copy()
    w = out["weight"].astype(float)
    out["weight_missing"] = w.isna().astype(np.int8)
    out["weight_was_negative"] = (w < 0).astype(np.int8)
    w_abs = w.abs()
    out["weight_capped"] = np.isclose(w_abs.to_numpy(dtype=float, na_value=np.nan), WEIGHT_CAP, atol=1e-6, equal_nan=False).astype(np.int8)

    if model_imputed_values is not None:
        w_clean = w_abs.copy()
        miss_mask = w_clean.isna().to_numpy()
        w_clean.iloc[np.where(miss_mask)[0]] = model_imputed_values[miss_mask]
    else:
        w_clean = w_abs.fillna(impute_median)

    out["weight_clean"] = w_clean.clip(lower=1.0)
    out["log_abs_weight"] = np.log(out["weight_clean"])
    return out


def clean_market_index_frame(
    df: pd.DataFrame,
    fallback_daily: Optional[pd.Series] = None,
    global_fallback: Optional[float] = None,
) -> pd.DataFrame:
    """Impute missing market_index using same-date median of other loads.

    If a date has no observed market_index among other loads, linearly interpolate
    across adjacent dates in this frame's daily series (or use fallback_daily /
    global_fallback if provided for single-row / unseen-date prediction).
    """
    out = df.copy()
    mi = out["market_index"].astype(float)
    out["market_index_missing"] = mi.isna().astype(np.int8)

    # Same-date median of all observed values on that date (for missing rows this equals
    # the median of the other loads on that date).
    daily_series = compute_daily_market_series(out, col="market_index")
    date_med = out["date"].map(daily_series)

    # If a date had zero observed rows in `out`, daily_series was interpolated across
    # adjacent dates. For single-row frames where daily_series is all NaN, use fallback.
    if fallback_daily is not None:
        fb_map = out["date"].map(fallback_daily)
        date_med = date_med.fillna(fb_map)
    if global_fallback is not None:
        date_med = date_med.fillna(global_fallback)

    mi_clean = mi.fillna(date_med)
    if mi_clean.isna().any():
        raise ValueError("market_index still contains NaN after imputation")

    out["market_index_clean"] = mi_clean.clip(lower=1e-4)
    out["log_market_index"] = np.log(out["market_index_clean"])

    # Daily market level and load-level deviation around same-date median
    # (for non-missing rows, compute leave-one-out day median to avoid self-leakage
    # only if needed; for daily level, the day median over n~150 loads is nearly identical)
    day_med_filled = date_med.fillna(mi_clean).clip(lower=1e-4)
    out["market_index_day_med"] = day_med_filled
    out["log_market_index_day_med"] = np.log(day_med_filled)
    out["market_index_dev"] = out["market_index_clean"] - day_med_filled
    return out


def clean_frame(
    df: pd.DataFrame,
    weight_impute_median: float,
    fallback_daily_mi: Optional[pd.Series] = None,
    global_mi_fallback: Optional[float] = None,
    model_imputed_weights: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Apply weight and market_index cleaning without touching validation labels."""
    out = clean_weight_inplace(
        df,
        impute_median=weight_impute_median,
        model_imputed_values=model_imputed_weights,
    )
    out = clean_market_index_frame(
        out,
        fallback_daily=fallback_daily_mi,
        global_fallback=global_mi_fallback,
    )
    return out


def fit_weight_median(train_df: pd.DataFrame) -> float:
    """Compute train-only median of |weight|."""
    return float(train_df["weight"].abs().dropna().median())


def fit_city_coords(train_df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """Build city -> (lat, lon) mapping using median coordinates per city."""
    pickup = train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery = train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    both = pd.concat([pickup, delivery], ignore_index=True)
    grouped = both.groupby("city")[["lat", "lon"]].median()
    return {city: (float(row["lat"]), float(row["lon"])) for city, row in grouped.iterrows()}


def enrich_december_inputs(
    dec_df: pd.DataFrame,
    val_df: pd.DataFrame,
    city_coords: Dict[str, Tuple[float, float]],
    mode: str = "val_daily",
    train_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Construct full feature frame for December 2025 chart inputs.

    Allowed use of validation.csv: daily aggregates of input features
    (market_index median by date, quote_signal mean by date). Never uses labels.
    """
    out = dec_df.drop(columns=["predicted_rate"], errors="ignore").copy()
    out["pickup_lat"] = out["pickup"].map(lambda c: city_coords[c][0])
    out["pickup_lon"] = out["pickup"].map(lambda c: city_coords[c][1])
    out["delivery_lat"] = out["delivery"].map(lambda c: city_coords[c][0])
    out["delivery_lon"] = out["delivery"].map(lambda c: city_coords[c][1])

    val_dec = val_df[
        (val_df["date"] >= pd.Timestamp("2025-12-01"))
        & (val_df["date"] <= pd.Timestamp("2025-12-31"))
    ].copy()
    val_dec_mi_daily = compute_daily_market_series(val_dec, col="market_index")
    val_dec_qs_daily = val_dec.groupby("date")["quote_signal"].mean().sort_index()
    val_dec_qs_daily = (
        val_dec_qs_daily.reindex(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
        .interpolate(method="linear")
        .bfill()
        .ffill()
    )

    if mode == "val_daily":
        out["market_index"] = out["date"].map(val_dec_mi_daily).astype(float)
        out["quote_signal"] = out["date"].map(val_dec_qs_daily).astype(float)
    elif mode == "val_dec_constant":
        # Flat baseline sensitivity: Dec median market_index, Dec mean quote_signal
        out["market_index"] = float(val_dec["market_index"].median())
        out["quote_signal"] = float(val_dec["quote_signal"].mean())
    elif mode == "train_dow_profile":
        if train_df is None:
            raise ValueError("train_df required for train_dow_profile mode")
        # Use train day-of-week relative profile anchored to Dec mean level
        dow_mi = train_df.groupby(train_df["date"].dt.day_of_week)["market_index"].median()
        dow_mi_rel = dow_mi / dow_mi.mean()
        dec_mi_level = float(val_dec["market_index"].median())
        out["market_index"] = out["date"].dt.day_of_week.map(dow_mi_rel).astype(float) * dec_mi_level
        out["quote_signal"] = float(train_df["quote_signal"].mean())
    else:
        raise ValueError(f"Unknown december enrichment mode: {mode}")

    # Guarantee no missing values for the 31 days
    if out["market_index"].isna().any() or out["quote_signal"].isna().any():
        raise ValueError(f"Missing aggregated signals in December inputs (mode={mode})")
    return out
