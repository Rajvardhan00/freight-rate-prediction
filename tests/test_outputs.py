"""Automated verification tests for outputs, schema, cleaning, and leak-free features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    DEC_COLS,
    WEIGHT_CAP,
    clean_frame,
    clean_market_index_frame,
    clean_weight_inplace,
    haversine_miles,
    load_raw_data,
)
from src.features import FoldFeatureEngineer
from src.validate import detect_oof_outliers


def test_validation_predictions_contract() -> None:
    path = Path("validation_predictions.csv")
    assert path.is_file(), "validation_predictions.csv not found"
    df = pd.read_csv(path)
    assert list(df.columns) == ["load_id", "predicted_rate"]
    assert len(df) == 12_000
    assert df["load_id"].notna().all()
    assert df["load_id"].nunique() == 12_000
    expected_ids = {f"TE-{i:06d}" for i in range(1, 12_001)}
    assert set(df["load_id"].astype(str)) == expected_ids
    rates = pd.to_numeric(df["predicted_rate"], errors="coerce")
    assert rates.notna().all()
    assert np.isfinite(rates).all()
    assert (rates > 0).all()


def test_december_predictions_contract() -> None:
    path = Path("data/december_chart_inputs.csv")
    assert path.is_file(), "data/december_chart_inputs.csv not found"
    df = pd.read_csv(path)
    assert list(df.columns) == DEC_COLS
    assert len(df) == 31
    dates = pd.to_datetime(df["date"], errors="coerce")
    assert dates.notna().all()
    assert dates.nunique() == 31
    assert set(dates) == set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    assert df["pickup"].eq("Lexington").all()
    assert df["delivery"].eq("Fort Wayne").all()
    assert np.isclose(df["distance"], 360.0).all()
    assert df["equipment"].eq("Dry Van").all()
    assert np.isclose(df["weight"], 32_000.0).all()
    rates = pd.to_numeric(df["predicted_rate"], errors="coerce")
    assert rates.notna().all()
    assert np.isfinite(rates).all()
    assert (rates > 0).all()


def test_scorer_chart_and_metrics_exist() -> None:
    chart = Path("scorer_results/candidate_december.png")
    assert chart.is_file() and chart.stat().st_size > 1_000
    metrics_path = Path("reports/metrics.json")
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["checklist"]["all_pass"] is True
    assert metrics["scorer"]["returncode"] == 0


def test_clean_weight_flags_and_imputation() -> None:
    df = pd.DataFrame(
        {
            "weight": [-47_500.0, np.nan, 30_000.0, 47_500.0],
        }
    )
    out = clean_weight_inplace(df, impute_median=31_500.0)
    assert out["weight_was_negative"].tolist() == [1, 0, 0, 0]
    assert out["weight_missing"].tolist() == [0, 1, 0, 0]
    assert out["weight_capped"].tolist() == [1, 0, 0, 1]
    assert out["weight_clean"].tolist() == [WEIGHT_CAP, 31_500.0, 30_000.0, WEIGHT_CAP]
    assert out["log_abs_weight"].notna().all()


def test_clean_market_index_same_date_and_interpolation() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-03"]
            ),
            "market_index": [1.00, np.nan, np.nan, 1.20, 1.20],
        }
    )
    out = clean_market_index_frame(df)
    assert out["market_index_missing"].tolist() == [0, 1, 1, 0, 0]
    assert np.isclose(out["market_index_clean"].iloc[1], 1.00)
    # All-missing date 2025-01-02 interpolated midway between 1.00 and 1.20
    assert np.isclose(out["market_index_clean"].iloc[2], 1.10)
    assert out["market_index_clean"].notna().all()


def test_haversine_symmetry_and_zero() -> None:
    d0 = haversine_miles([38.0], [-84.5], [38.0], [-84.5])
    assert np.isclose(d0[0], 0.0, atol=1e-6)
    d1 = haversine_miles([38.0], [-84.5], [41.1], [-85.1])
    d2 = haversine_miles([41.1], [-85.1], [38.0], [-84.5])
    assert np.isclose(d1[0], d2[0], atol=1e-6)
    assert 150.0 < d1[0] < 300.0


def test_fold_feature_engineer_no_leak_and_unseen_city_fallback() -> None:
    data = load_raw_data("data")
    tr = data["train"].head(2000).copy().reset_index(drop=True)
    tr_clean = clean_frame(tr, weight_impute_median=31_500.0)
    y_log = np.log(tr_clean["posted_rate"].to_numpy())

    fe = FoldFeatureEngineer(
        drop_quote_signal=True,
        include_qend=True,
        include_trend=True,
        include_temporal_leak_test=False,
        random_state=42,
    )
    X_tr = fe.fit_transform(tr_clean, y_log)
    # Confirm excluded trap / non-generalizing features are absent
    assert "quote_signal" not in X_tr.columns
    assert "month" not in X_tr.columns
    assert "day_of_year" not in X_tr.columns
    assert not X_tr.isna().any().any()

    # Transform a synthetic unseen-city row
    unseen = tr_clean.head(2).copy()
    unseen["pickup"] = "Neverland"
    unseen["delivery"] = "Atlantis"
    X_unseen = fe.transform(unseen)
    assert list(X_unseen.columns) == list(X_tr.columns)
    assert not X_unseen.isna().any().any()
    assert (X_unseen["is_unseen_pickup"] == 1.0).all()
    assert (X_unseen["is_unseen_delivery"] == 1.0).all()
    assert (X_unseen["is_unseen_lane"] == 1.0).all()
    assert np.allclose(X_unseen["pickup_city_te"], fe.global_resid_mean_)
    assert np.allclose(X_unseen["lane_te_resid"], 0.0)


def test_oof_outlier_detector_shape() -> None:
    data = load_raw_data("data")
    tr = data["train"].iloc[::20].copy().reset_index(drop=True)
    tr_clean = clean_frame(tr, weight_impute_median=31_500.0)
    flags, resid = detect_oof_outliers(tr_clean, threshold=0.5)
    assert len(flags) == len(tr_clean)
    assert len(resid) == len(tr_clean)
    assert flags.dtype == bool
    assert np.isfinite(resid).all()
