"""Exploratory data analysis, fact verification (A-I), and EDA figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge

from .data import (
    TARGET_COL,
    WEIGHT_CAP,
    clean_frame,
    fit_weight_median,
    haversine_miles,
)

# Consistent palette matching Spotter score.py aesthetic
PRIMARY = "#064A56"
TEAL = "#137B8C"
CORAL = "#D95F43"
AMBER = "#E3A72F"
SLATE = "#455A60"
LIGHT_GRAY = "#D9E2E4"
EQUIP_COLORS = {
    "Dry Van": "#064A56",
    "Reefer": "#137B8C",
    "Flatbed": "#D95F43",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.7)


def _compute_oof_log_linear_residuals(train_clean: pd.DataFrame) -> np.ndarray:
    """Compute month-blocked out-of-fold residuals from a simple Huber log-linear model.

    Excludes quote_signal so outlier detection is immune to its monthly regime flips.
    """
    months = train_clean["date"].dt.to_period("M").astype(str)
    unique_months = sorted(months.unique())
    log_dist = np.log(train_clean["distance"].clip(lower=1.0).to_numpy())
    log_mi = train_clean["log_market_index"].to_numpy()
    log_w = train_clean["log_abs_weight"].to_numpy()
    equip = pd.get_dummies(train_clean["equipment"], drop_first=False, dtype=float)
    X_raw = np.column_stack([log_dist, log_dist ** 2, log_mi, log_w, equip.to_numpy()])
    mu = X_raw.mean(axis=0)
    sd = np.where(X_raw.std(axis=0) > 1e-12, X_raw.std(axis=0), 1.0)
    X = (X_raw - mu) / sd
    y = np.log(train_clean[TARGET_COL].to_numpy())

    oof_pred = np.zeros(len(train_clean), dtype=float)
    for m in unique_months:
        val_mask = (months == m).to_numpy()
        tr_mask = ~val_mask
        model = HuberRegressor(alpha=1e-4, epsilon=1.35, max_iter=1000)
        model.fit(X[tr_mask], y[tr_mask])
        oof_pred[val_mask] = model.predict(X[val_mask])
    return y - oof_pred


def _compute_oof_log_linear_ols_r2(train_clean: pd.DataFrame) -> Dict[str, float]:
    """Check Fact H: Ridge/OLS log-linear R^2 (both in-sample and OOF) and residual stats."""
    months = train_clean["date"].dt.to_period("M").astype(str)
    unique_months = sorted(months.unique())
    log_dist = np.log(train_clean["distance"].clip(lower=1.0).to_numpy())
    log_mi = train_clean["log_market_index"].to_numpy()
    qs = train_clean["quote_signal"].to_numpy()
    log_w = train_clean["log_abs_weight"].to_numpy()
    equip = pd.get_dummies(train_clean["equipment"], drop_first=True, dtype=float)
    X = np.column_stack([log_dist, log_dist ** 2, log_mi, qs, log_w, equip.to_numpy()])
    y = np.log(train_clean[TARGET_COL].to_numpy())

    full = Ridge(alpha=1e-6).fit(X, y)
    insample_resid = y - full.predict(X)
    r2_in = float(1.0 - np.var(insample_resid) / np.var(y))

    oof_pred = np.zeros(len(y), dtype=float)
    for m in unique_months:
        val_mask = (months == m).to_numpy()
        tr_mask = ~val_mask
        mod = Ridge(alpha=1e-6).fit(X[tr_mask], y[tr_mask])
        oof_pred[val_mask] = mod.predict(X[val_mask])
    oof_resid = y - oof_pred
    r2_oof = float(1.0 - np.var(oof_resid) / np.var(y))

    # Feature coefficients (named)
    feat_names = ["log_dist", "log_dist_sq", "log_mi", "quote_signal", "log_abs_weight"] + list(
        equip.columns
    )
    coefs = {name: float(val) for name, val in zip(feat_names, full.coef_)}
    coefs["intercept"] = float(full.intercept_)

    return {
        "r2_insample": r2_in,
        "r2_oof_lomo": r2_oof,
        "oof_resid_std": float(np.std(oof_resid)),
        "oof_resid_mad_sigma": float(1.4826 * np.median(np.abs(oof_resid - np.median(oof_resid)))),
        "ols_coefficients": coefs,
        "oof_resid_array": oof_resid,
    }


def _investigate_quote_signal(train_clean: pd.DataFrame, base_resid: np.ndarray) -> Dict[str, Any]:
    """Deeply investigate Fact E: quote_signal relationship & interactions with target."""
    df = train_clean.copy()
    log_y = np.log(df[TARGET_COL].to_numpy())
    qs = df["quote_signal"].to_numpy()

    # Model WITHOUT quote_signal (Huber) to inspect pure partial residual
    log_dist = np.log(df["distance"].clip(lower=1.0).to_numpy())
    equip_oh = pd.get_dummies(df["equipment"], drop_first=False, dtype=float)
    X_no_qs = np.column_stack(
        [
            log_dist,
            log_dist ** 2,
            df["log_market_index"].to_numpy(),
            df["log_abs_weight"].to_numpy(),
            equip_oh.to_numpy(),
        ]
    )
    mod_no_qs = HuberRegressor(alpha=1e-4, max_iter=500).fit(X_no_qs, log_y)
    part_resid = log_y - mod_no_qs.predict(X_no_qs)

    # Trim extreme target label noise only for clean correlation diagnostic (report both)
    clean_mask = np.abs(base_resid) < 0.5
    df["part_resid"] = part_resid
    df["clean_mask"] = clean_mask

    # Within-day std vs total std
    daily_qs_std = df.groupby("date")["quote_signal"].std(ddof=1).dropna()
    within_day_std = float(
        np.sqrt(np.average(daily_qs_std ** 2, weights=df.groupby("date")["quote_signal"].count().loc[daily_qs_std.index] - 1))
    )
    total_std = float(df["quote_signal"].std(ddof=1))

    # Correlations overall and clean
    corr_raw_log_y = float(np.corrcoef(qs, log_y)[0, 1])
    corr_part_resid_all = float(np.corrcoef(qs, part_resid)[0, 1])
    corr_part_resid_clean = float(np.corrcoef(qs[clean_mask], part_resid[clean_mask])[0, 1])

    # Linear slope of part_resid on quote_signal (clean)
    def _slope(x: np.ndarray, y: np.ndarray) -> float:
        x_c = x - x.mean()
        denom = float(np.dot(x_c, x_c))
        return float(np.dot(x_c, y - y.mean()) / denom) if denom > 0 else 0.0

    slope_overall = _slope(qs[clean_mask], part_resid[clean_mask])

    # Slope by equipment
    by_equip = {}
    for eq, grp in df[df["clean_mask"]].groupby("equipment"):
        by_equip[str(eq)] = {
            "n": int(len(grp)),
            "corr": float(grp["quote_signal"].corr(grp["part_resid"])),
            "slope": _slope(grp["quote_signal"].to_numpy(), grp["part_resid"].to_numpy()),
        }

    # Slope by distance quartile
    df["dist_q"] = pd.qcut(df["distance"], q=4, labels=["Q1_short", "Q2_mid_short", "Q3_mid_long", "Q4_long"])
    by_dist = {}
    for q_label, grp in df[df["clean_mask"]].groupby("dist_q", observed=False):
        by_dist[str(q_label)] = {
            "n": int(len(grp)),
            "dist_min": float(grp["distance"].min()),
            "dist_max": float(grp["distance"].max()),
            "corr": float(grp["quote_signal"].corr(grp["part_resid"])),
            "slope": _slope(grp["quote_signal"].to_numpy(), grp["part_resid"].to_numpy()),
        }

    # Slope by market_index quartile
    df["mi_q"] = pd.qcut(df["market_index_clean"], q=4, labels=["Q1_low", "Q2_mid_low", "Q3_mid_high", "Q4_high"])
    by_mi = {}
    for q_label, grp in df[df["clean_mask"]].groupby("mi_q", observed=False):
        by_mi[str(q_label)] = {
            "n": int(len(grp)),
            "mi_min": float(grp["market_index_clean"].min()),
            "mi_max": float(grp["market_index_clean"].max()),
            "corr": float(grp["quote_signal"].corr(grp["part_resid"])),
            "slope": _slope(grp["quote_signal"].to_numpy(), grp["part_resid"].to_numpy()),
        }

    # Slope by day of week
    df["dow"] = df["date"].dt.day_of_week
    by_dow = {}
    for d, grp in df[df["clean_mask"]].groupby("dow"):
        by_dow[str(int(d))] = {
            "n": int(len(grp)),
            "corr": float(grp["quote_signal"].corr(grp["part_resid"])),
            "slope": _slope(grp["quote_signal"].to_numpy(), grp["part_resid"].to_numpy()),
        }

    # Non-linearity check: mean partial residual by quote_signal decile (clean rows)
    clean_df = df[df["clean_mask"]].copy()
    clean_df["qs_decile"] = pd.qcut(clean_df["quote_signal"], q=10, labels=False)
    decile_stats = []
    for dec_i, grp in clean_df.groupby("qs_decile"):
        decile_stats.append(
            {
                "decile": int(dec_i),
                "qs_mean": float(grp["quote_signal"].mean()),
                "part_resid_mean": float(grp["part_resid"].mean()),
                "part_resid_std": float(grp["part_resid"].std()),
            }
        )

    # Check if quote_signal interacts strongly with lane (within-lane corr)
    lane_counts = clean_df.groupby(["pickup", "delivery"]).size()
    top_lanes = lane_counts[lane_counts >= 25].index
    top_lane_df = clean_df.set_index(["pickup", "delivery"]).loc[top_lanes].reset_index()
    top_lane_df["lane_resid"] = top_lane_df["part_resid"] - top_lane_df.groupby(["pickup", "delivery"])[
        "part_resid"
    ].transform("mean")
    top_lane_df["lane_qs"] = top_lane_df["quote_signal"] - top_lane_df.groupby(["pickup", "delivery"])[
        "quote_signal"
    ].transform("mean")
    within_lane_corr = float(top_lane_df["lane_qs"].corr(top_lane_df["lane_resid"]))

    # Check daily aggregate quote_signal correlation with daily mean part_resid
    daily_agg = clean_df.groupby("date").agg(
        qs_mean=("quote_signal", "mean"),
        part_resid_mean=("part_resid", "mean"),
        mi_med=("market_index_clean", "median"),
    )
    daily_qs_corr = float(daily_agg["qs_mean"].corr(daily_agg["part_resid_mean"]))

    # Check quote_signal correlation with market_index itself
    qs_mi_corr = float(df["quote_signal"].corr(df["market_index_clean"]))
    qs_day_mi_corr = float(daily_agg["qs_mean"].corr(daily_agg["mi_med"]))

    # Check per-load deviation of quote_signal from daily mean
    clean_df["qs_dev"] = clean_df["quote_signal"] - clean_df.groupby("date")["quote_signal"].transform("mean")
    qs_dev_corr = float(clean_df["qs_dev"].corr(clean_df["part_resid"]))

    # Check variance explained by quote_signal (clean rows): R^2 of polynomial fit on part_resid
    q_c = clean_df["quote_signal"].to_numpy()
    r_c = clean_df["part_resid"].to_numpy()
    poly1 = np.polyval(np.polyfit(q_c, r_c, 1), q_c)
    poly3 = np.polyval(np.polyfit(q_c, r_c, 3), q_c)
    r2_linear = float(1.0 - np.var(r_c - poly1) / np.var(r_c))
    r2_cubic = float(1.0 - np.var(r_c - poly3) / np.var(r_c))

    # Interaction test: does quote_signal slope differ by market_index, equipment, distance?
    # Compare clean_df residuals with and without quote_signal binned vs linear
    return {
        "total_std": total_std,
        "within_day_std": within_day_std,
        "corr_raw_log_y": corr_raw_log_y,
        "corr_part_resid_all": corr_part_resid_all,
        "corr_part_resid_clean": corr_part_resid_clean,
        "slope_overall_clean": slope_overall,
        "r2_linear_on_part_resid": r2_linear,
        "r2_cubic_on_part_resid": r2_cubic,
        "within_lane_corr": within_lane_corr,
        "daily_mean_corr": daily_qs_corr,
        "qs_vs_daily_mi_corr": qs_day_mi_corr,
        "qs_vs_load_mi_corr": qs_mi_corr,
        "qs_dev_corr_part_resid": qs_dev_corr,
        "by_equipment": by_equip,
        "by_distance_quartile": by_dist,
        "by_market_index_quartile": by_mi,
        "by_day_of_week": by_dow,
        "decile_profile": decile_stats,
        "_part_resid_array": part_resid,
    }


def _investigate_market_index_noise(train_clean: pd.DataFrame, base_resid: np.ndarray) -> Dict[str, Any]:
    """Check whether posted_rate responds to daily market_index or per-load market_index."""
    df = train_clean.copy()
    clean_mask = np.abs(base_resid) < 0.5
    log_y = np.log(df[TARGET_COL].to_numpy())
    log_dist = np.log(df["distance"].clip(lower=1.0).to_numpy())
    equip_oh = pd.get_dummies(df["equipment"], drop_first=False, dtype=float)

    # Residualize without market_index
    X_no_mi = np.column_stack(
        [log_dist, log_dist ** 2, df["quote_signal"].to_numpy(), df["log_abs_weight"].to_numpy(), equip_oh.to_numpy()]
    )
    mod = HuberRegressor(alpha=1e-4, max_iter=500).fit(X_no_mi[clean_mask], log_y[clean_mask])
    resid_no_mi = log_y - mod.predict(X_no_mi)

    # Leave-one-out daily median of market_index for clean analysis
    mi_day = df["log_market_index_day_med"].to_numpy()
    mi_dev = df["log_market_index"].to_numpy() - mi_day

    # Fit Huber on [mi_day, mi_dev]
    X_split = np.column_stack([mi_day[clean_mask], mi_dev[clean_mask]])
    split_reg = Ridge(alpha=1e-6).fit(X_split, resid_no_mi[clean_mask])
    return {
        "coef_log_mi_day_med": float(split_reg.coef_[0]),
        "coef_log_mi_load_dev": float(split_reg.coef_[1]),
        "corr_resid_vs_log_mi_day_med": float(np.corrcoef(mi_day[clean_mask], resid_no_mi[clean_mask])[0, 1]),
        "corr_resid_vs_log_mi_load_dev": float(np.corrcoef(mi_dev[clean_mask], resid_no_mi[clean_mask])[0, 1]),
    }


def _check_coordinates(train: pd.DataFrame, val: pd.DataFrame) -> Dict[str, Any]:
    """Verify Fact F: city coordinate constancy, suspicious values, and haversine vs distance."""
    def _city_table(df: pd.DataFrame) -> pd.DataFrame:
        p = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
            columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
        )
        d = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
            columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
        )
        return pd.concat([p, d], ignore_index=True)

    all_tr = _city_table(train)
    all_va = _city_table(val)
    tr_std = all_tr.groupby("city")[["lat", "lon"]].std().max()
    va_std = all_va.groupby("city")[["lat", "lon"]].std().max()

    tr_cities = all_tr.groupby("city")[["lat", "lon"]].median()
    va_cities = all_va.groupby("city")[["lat", "lon"]].median()
    boston_tr = tr_cities.loc["Boston"].to_dict() if "Boston" in tr_cities.index else None

    # Distance vs haversine
    hav_tr = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    ratio_tr = train["distance"].to_numpy() / np.clip(hav_tr, 1.0, None)
    diff_tr = train["distance"].to_numpy() - hav_tr

    # Check extreme clipped coordinates (min/max lat/lon)
    combined_cities = pd.concat([tr_cities, va_cities]).groupby(level=0).median()
    clipped_lon_min = combined_cities[combined_cities["lon"] <= combined_cities["lon"].min() + 1e-6].index.tolist()
    clipped_lon_max = combined_cities[combined_cities["lon"] >= combined_cities["lon"].max() - 1e-6].index.tolist()
    clipped_lat_min = combined_cities[combined_cities["lat"] <= combined_cities["lat"].min() + 1e-6].index.tolist()
    clipped_lat_max = combined_cities[combined_cities["lat"] >= combined_cities["lat"].max() - 1e-6].index.tolist()

    return {
        "train_max_within_city_lat_std": float(tr_std["lat"]),
        "train_max_within_city_lon_std": float(tr_std["lon"]),
        "val_max_within_city_lat_std": float(va_std["lat"]),
        "val_max_within_city_lon_std": float(va_std["lon"]),
        "boston_coords_train": boston_tr,
        "lat_min": float(combined_cities["lat"].min()),
        "lat_max": float(combined_cities["lat"].max()),
        "lon_min": float(combined_cities["lon"].min()),
        "lon_max": float(combined_cities["lon"].max()),
        "cities_at_min_lon": clipped_lon_min,
        "cities_at_max_lon": clipped_lon_max,
        "cities_at_min_lat": clipped_lat_min,
        "cities_at_max_lat": clipped_lat_max,
        "distance_over_haversine_median": float(np.median(ratio_tr)),
        "distance_over_haversine_p01": float(np.percentile(ratio_tr, 1)),
        "distance_over_haversine_p99": float(np.percentile(ratio_tr, 99)),
        "distance_over_haversine_max": float(np.max(ratio_tr)),
        "distance_over_haversine_min": float(np.min(ratio_tr)),
        "distance_minus_haversine_std": float(np.std(diff_tr)),
        "n_ratio_gt_2": int((ratio_tr > 2.0).sum()),
        "n_ratio_lt_0_8": int((ratio_tr < 0.8).sum()),
        "n_hav_lt_5": int((hav_tr < 5.0).sum()),
        "_hav_train": hav_tr,
    }


def _generate_figures(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_clean: pd.DataFrame,
    val_clean: pd.DataFrame,
    oof_resid: np.ndarray,
    qs_part_resid: np.ndarray,
    hav_tr: np.ndarray,
    figures_dir: Path,
) -> List[str]:
    """Save publication-grade EDA figures to reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Target distribution & rate per mile vs distance by equipment
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    axes[0].hist(train[TARGET_COL], bins=60, color=PRIMARY, alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].set_title("Posted Rate Distribution ($)", loc="left", fontweight="bold")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")
    _style_ax(axes[0])

    axes[1].hist(np.log(train[TARGET_COL]), bins=60, color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].set_title("Log Posted Rate Distribution", loc="left", fontweight="bold")
    axes[1].set_xlabel("log(posted_rate)")
    _style_ax(axes[1])

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(train), size=min(6000, len(train)), replace=False)
    samp = train.iloc[sample_idx]
    rpm = samp[TARGET_COL] / samp["distance"].clip(lower=1.0)
    for eq, col in EQUIP_COLORS.items():
        m = samp["equipment"] == eq
        axes[2].scatter(samp.loc[m, "distance"], rpm.loc[m], s=6, alpha=0.28, color=col, label=eq)
    axes[2].set_ylim(0, min(10.0, float(np.percentile(rpm, 99.5))))
    axes[2].set_title("Rate per Mile vs Distance (6k sample)", loc="left", fontweight="bold")
    axes[2].set_xlabel("Distance (miles)")
    axes[2].set_ylabel("Rate / mile ($/mi)")
    axes[2].legend(frameon=False, markerscale=2.5)
    _style_ax(axes[2])

    fig.tight_layout()
    p1 = figures_dir / "eda_target_and_rpm.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p1))

    # 2. Monthly & day-of-week patterns
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), dpi=160)
    tr_m = train_clean.assign(month=train_clean["date"].dt.to_period("M").astype(str))
    va_m = val_clean.assign(month=val_clean["date"].dt.to_period("M").astype(str))

    m_rate = tr_m.groupby("month")[TARGET_COL].median()
    axes[0, 0].plot(range(len(m_rate)), m_rate.values, marker="o", color=PRIMARY, linewidth=2.2)
    axes[0, 0].set_xticks(range(len(m_rate)))
    axes[0, 0].set_xticklabels([s[5:] for s in m_rate.index])
    axes[0, 0].set_title("Monthly Median Posted Rate (Train)", loc="left", fontweight="bold")
    axes[0, 0].set_xlabel("Month (2025)")
    axes[0, 0].set_ylabel("Median rate ($)")
    _style_ax(axes[0, 0])

    mi_tr_m = tr_m.groupby("month")["market_index_clean"].mean()
    mi_va_m = va_m.groupby("month")["market_index_clean"].mean()
    all_months = list(mi_tr_m.index) + list(mi_va_m.index)
    axes[0, 1].plot(range(len(mi_tr_m)), mi_tr_m.values, marker="o", color=PRIMARY, linewidth=2.2, label="Train")
    axes[0, 1].plot(
        range(len(mi_tr_m), len(all_months)), mi_va_m.values, marker="s", color=CORAL, linewidth=2.2, label="Validation"
    )
    axes[0, 1].axvline(len(mi_tr_m) - 0.5, color=SLATE, linestyle="--", linewidth=1.0)
    axes[0, 1].set_xticks(range(len(all_months)))
    axes[0, 1].set_xticklabels([s[5:] for s in all_months])
    axes[0, 1].set_title("Monthly Mean market_index (Train vs Val)", loc="left", fontweight="bold")
    axes[0, 1].set_xlabel("Month (2025)")
    axes[0, 1].legend(frameon=False)
    _style_ax(axes[0, 1])

    qs_tr_m = tr_m.groupby("month")["quote_signal"].mean()
    qs_va_m = va_m.groupby("month")["quote_signal"].mean()
    axes[0, 2].plot(range(len(qs_tr_m)), qs_tr_m.values, marker="o", color=TEAL, linewidth=2.2, label="Train")
    axes[0, 2].plot(
        range(len(qs_tr_m), len(all_months)), qs_va_m.values, marker="s", color=CORAL, linewidth=2.2, label="Validation"
    )
    axes[0, 2].axvline(len(qs_tr_m) - 0.5, color=SLATE, linestyle="--", linewidth=1.0)
    axes[0, 2].set_xticks(range(len(all_months)))
    axes[0, 2].set_xticklabels([s[5:] for s in all_months])
    axes[0, 2].set_title("Monthly Mean quote_signal (Train vs Val)", loc="left", fontweight="bold")
    axes[0, 2].set_xlabel("Month (2025)")
    axes[0, 2].legend(frameon=False)
    _style_ax(axes[0, 2])

    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    tr_dow = train_clean.assign(dow=train_clean["date"].dt.day_of_week)
    va_dow = val_clean.assign(dow=val_clean["date"].dt.day_of_week)

    r_dow = tr_dow.groupby("dow")[TARGET_COL].median()
    axes[1, 0].bar(range(7), r_dow.values, color=PRIMARY, alpha=0.88)
    axes[1, 0].set_xticks(range(7))
    axes[1, 0].set_xticklabels(dow_labels)
    axes[1, 0].set_title("Day-of-Week Median Posted Rate", loc="left", fontweight="bold")
    axes[1, 0].set_ylabel("Median rate ($)")
    _style_ax(axes[1, 0])

    mi_dow_tr = tr_dow.groupby("dow")["market_index_clean"].mean()
    mi_dow_va = va_dow.groupby("dow")["market_index_clean"].mean()
    w = 0.38
    axes[1, 1].bar(np.arange(7) - w / 2, mi_dow_tr.values, width=w, color=PRIMARY, label="Train")
    axes[1, 1].bar(np.arange(7) + w / 2, mi_dow_va.values, width=w, color=CORAL, label="Validation")
    axes[1, 1].set_xticks(range(7))
    axes[1, 1].set_xticklabels(dow_labels)
    axes[1, 1].set_title("Day-of-Week Mean market_index", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False)
    _style_ax(axes[1, 1])

    qs_dow_tr = tr_dow.groupby("dow")["quote_signal"].mean()
    qs_dow_va = va_dow.groupby("dow")["quote_signal"].mean()
    axes[1, 2].bar(np.arange(7) - w / 2, qs_dow_tr.values, width=w, color=TEAL, label="Train")
    axes[1, 2].bar(np.arange(7) + w / 2, qs_dow_va.values, width=w, color=CORAL, label="Validation")
    axes[1, 2].set_xticks(range(7))
    axes[1, 2].set_xticklabels(dow_labels)
    axes[1, 2].set_title("Day-of-Week Mean quote_signal", loc="left", fontweight="bold")
    axes[1, 2].legend(frameon=False)
    _style_ax(axes[1, 2])

    fig.tight_layout()
    p2 = figures_dir / "eda_monthly_dow.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p2))

    # 3. Daily market_index regime shift across full year 2025
    fig, ax = plt.subplots(figsize=(12.2, 4.3), dpi=160)
    daily_tr = train_clean.groupby("date")["market_index_clean"].median()
    daily_va = val_clean.groupby("date")["market_index_clean"].median()
    ax.plot(daily_tr.index, daily_tr.values, color=PRIMARY, linewidth=1.2, label="Train (Jan-Oct)")
    ax.plot(daily_va.index, daily_va.values, color=CORAL, linewidth=1.4, label="Validation (Nov-Dec)")
    ax.axhline(daily_tr.mean(), color=PRIMARY, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(daily_va.mean(), color=CORAL, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axvline(pd.Timestamp("2025-11-01"), color=SLATE, linestyle="--", linewidth=1.1)
    ax.set_title("Daily Median market_index: 2025 Regime Shift & Weekly Cycle", loc="left", fontweight="bold")
    ax.set_ylabel("market_index (daily median)")
    ax.legend(frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    p3 = figures_dir / "eda_market_index_shift.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p3))

    # 4. Feature drift (Train vs Validation)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), dpi=160)
    for ax, col, title in [
        (axes[0, 0], "distance", "Distance Distribution"),
        (axes[0, 1], "weight_clean", "Cleaned |Weight| Distribution"),
        (axes[1, 0], "market_index_clean", "Cleaned market_index Distribution"),
        (axes[1, 1], "quote_signal", "quote_signal Distribution"),
    ]:
        ax.hist(train_clean[col], bins=50, density=True, alpha=0.55, color=PRIMARY, label="Train")
        ax.hist(val_clean[col], bins=50, density=True, alpha=0.55, color=CORAL, label="Validation")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(frameon=False)
        _style_ax(ax)
    fig.tight_layout()
    p4 = figures_dir / "eda_drift.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p4))

    # 5. quote_signal investigation (partial residual)
    clean_m = np.abs(oof_resid) < 0.5
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    qs_c = train_clean["quote_signal"].to_numpy()[clean_m]
    pr_c = qs_part_resid[clean_m]
    sample_i = rng.choice(len(qs_c), size=min(6000, len(qs_c)), replace=False)
    axes[0].scatter(qs_c[sample_i], pr_c[sample_i], s=5, alpha=0.2, color=TEAL)
    bins = pd.qcut(qs_c, q=15, labels=False)
    bx = [qs_c[bins == b].mean() for b in range(15)]
    by = [pr_c[bins == b].mean() for b in range(15)]
    axes[0].plot(bx, by, color=CORAL, marker="o", linewidth=2.2, label="15-bin mean")
    axes[0].set_title("Partial Residual vs quote_signal (Clean)", loc="left", fontweight="bold")
    axes[0].set_xlabel("quote_signal")
    axes[0].set_ylabel("log(rate) residual (no quote_signal)")
    axes[0].legend(frameon=False)
    _style_ax(axes[0])

    # By equipment
    for eq, col in EQUIP_COLORS.items():
        em = clean_m & (train_clean["equipment"].to_numpy() == eq)
        q_e = train_clean["quote_signal"].to_numpy()[em]
        p_e = qs_part_resid[em]
        eb = pd.qcut(q_e, q=10, labels=False)
        axes[1].plot(
            [q_e[eb == b].mean() for b in range(10)],
            [p_e[eb == b].mean() for b in range(10)],
            marker="o",
            linewidth=2.0,
            color=col,
            label=eq,
        )
    axes[1].set_title("quote_signal Effect by Equipment", loc="left", fontweight="bold")
    axes[1].set_xlabel("quote_signal")
    axes[1].legend(frameon=False)
    _style_ax(axes[1])

    # By market_index quartile
    mi_q = pd.qcut(train_clean["market_index_clean"].to_numpy()[clean_m], q=4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    for q_lab, col in zip(["Q1 low", "Q2", "Q3", "Q4 high"], [PRIMARY, TEAL, AMBER, CORAL]):
        qm = (mi_q == q_lab)
        q_v = qs_c[qm]
        p_v = pr_c[qm]
        qb = pd.qcut(q_v, q=8, labels=False)
        axes[2].plot(
            [q_v[qb == b].mean() for b in range(8)],
            [p_v[qb == b].mean() for b in range(8)],
            marker="o",
            linewidth=1.9,
            color=col,
            label=q_lab,
        )
    axes[2].set_title("quote_signal Effect by market_index", loc="left", fontweight="bold")
    axes[2].set_xlabel("quote_signal")
    axes[2].legend(frameon=False)
    _style_ax(axes[2])

    fig.tight_layout()
    p5 = figures_dir / "eda_quote_signal.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p5))

    # 6. Outliers: OOF residual distribution & distance vs haversine
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=160)
    axes[0].hist(oof_resid, bins=80, color=PRIMARY, alpha=0.85, edgecolor="white", linewidth=0.25)
    axes[0].axvline(-0.5, color=CORAL, linestyle="--", linewidth=1.2, label="|r| = 0.5 threshold")
    axes[0].axvline(0.5, color=CORAL, linestyle="--", linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_title("OOF Log-Linear Residuals (log count)", loc="left", fontweight="bold")
    axes[0].set_xlabel("log(y) - log(y_hat) [LOMO OOF]")
    axes[0].set_ylabel("Count (log scale)")
    axes[0].legend(frameon=False)
    _style_ax(axes[0])

    month_num = train_clean["date"].dt.month.to_numpy()
    out_mask = np.abs(oof_resid) > 0.5
    in_sample = rng.choice(np.where(~out_mask)[0], size=min(4000, int((~out_mask).sum())), replace=False)
    axes[1].scatter(month_num[in_sample] + rng.uniform(-0.2, 0.2, len(in_sample)), oof_resid[in_sample], s=4, alpha=0.2, color=TEAL, label="Inlier")
    axes[1].scatter(month_num[out_mask] + rng.uniform(-0.2, 0.2, int(out_mask.sum())), oof_resid[out_mask], s=8, alpha=0.55, color=CORAL, label=f"|r|>0.5 (n={int(out_mask.sum())})")
    axes[1].set_xticks(range(1, 11))
    axes[1].set_title("OOF Residuals Across Months", loc="left", fontweight="bold")
    axes[1].set_xlabel("Month (2025)")
    axes[1].set_ylabel("OOF residual")
    axes[1].legend(frameon=False, markerscale=1.8)
    _style_ax(axes[1])

    s2 = rng.choice(len(train), size=min(6000, len(train)), replace=False)
    axes[2].scatter(hav_tr[s2], train["distance"].to_numpy()[s2], s=5, alpha=0.25, color=PRIMARY)
    max_d = max(float(hav_tr.max()), float(train["distance"].max()))
    axes[2].plot([0, max_d], [0, max_d], color=CORAL, linestyle="--", linewidth=1.2, label="y = x")
    axes[2].set_title("Reported Distance vs Haversine", loc="left", fontweight="bold")
    axes[2].set_xlabel("Haversine distance (mi)")
    axes[2].set_ylabel("Reported distance (mi)")
    axes[2].legend(frameon=False)
    _style_ax(axes[2])

    fig.tight_layout()
    p6 = figures_dir / "eda_outliers.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(p6))

    return saved


def run_eda(
    train: pd.DataFrame,
    val: pd.DataFrame,
    dec: pd.DataFrame,
    figures_dir: Path | str = "reports/figures",
) -> Dict[str, Any]:
    """Run full EDA, verify all facts A-I, generate plots, and return structured metrics."""
    w_med = fit_weight_median(train)
    train_clean = clean_frame(train, weight_impute_median=w_med)
    val_clean = clean_frame(val, weight_impute_median=w_med)

    # Fact A: Date ranges
    tr_min, tr_max = train["date"].min(), train["date"].max()
    va_min, va_max = val["date"].min(), val["date"].max()

    # Fact B: Missingness & duplicates
    tr_missing = {c: int(train[c].isna().sum()) for c in train.columns if train[c].isna().any()}
    va_missing = {c: int(val[c].isna().sum()) for c in val.columns if val[c].isna().any()}
    dup_info = {
        "train_dup_load_id": int(train["load_id"].duplicated().sum()),
        "val_dup_load_id": int(val["load_id"].duplicated().sum()),
        "train_dup_rows": int(train.duplicated().sum()),
        "val_dup_rows": int(val.duplicated().sum()),
        "train_dup_rows_excl_id": int(train.drop(columns=["load_id"]).duplicated().sum()),
        "val_dup_rows_excl_id": int(val.drop(columns=["load_id"]).duplicated().sum()),
        "overlap_load_ids": int(len(set(train["load_id"]) & set(val["load_id"]))),
    }

    # Fact C: Weight anomalies
    tr_w = train["weight"].astype(float)
    va_w = val["weight"].astype(float)
    weight_info = {
        "train_negative_count": int((tr_w < 0).sum()),
        "val_negative_count": int((va_w < 0).sum()),
        "train_min": float(tr_w.min()),
        "train_max": float(tr_w.max()),
        "val_min": float(va_w.min()),
        "val_max": float(va_w.max()),
        "train_abs_median": float(tr_w.abs().dropna().median()),
        "val_abs_median": float(va_w.abs().dropna().median()),
        "train_abs_eq_cap_count": int(np.isclose(tr_w.abs(), WEIGHT_CAP).sum()),
        "train_abs_eq_cap_pct": float(100.0 * np.isclose(tr_w.abs(), WEIGHT_CAP).mean()),
        "train_abs_eq_cap_pct_non_null": float(100.0 * np.isclose(tr_w.dropna().abs(), WEIGHT_CAP).mean()),
        "val_abs_eq_cap_count": int(np.isclose(va_w.abs(), WEIGHT_CAP).sum()),
        "val_abs_eq_cap_pct": float(100.0 * np.isclose(va_w.abs(), WEIGHT_CAP).mean()),
        "val_abs_eq_cap_pct_non_null": float(100.0 * np.isclose(va_w.dropna().abs(), WEIGHT_CAP).mean()),
        "train_zero_count": int((tr_w == 0).sum()),
        "val_zero_count": int((va_w == 0).sum()),
        "train_gt_cap_count": int((tr_w.abs() > WEIGHT_CAP).sum()),
        "val_gt_cap_count": int((va_w.abs() > WEIGHT_CAP).sum()),
    }

    # Fact D: market_index behavior
    def _within_day_std(df: pd.DataFrame, col: str) -> float:
        g = df.groupby("date")[col]
        stds = g.std(ddof=1).dropna()
        cnts = g.count().loc[stds.index]
        return float(np.sqrt(np.average(stds ** 2, weights=(cnts - 1).clip(lower=1))))

    tr_mi_monthly = {
        str(m): float(v)
        for m, v in train.groupby(train["date"].dt.to_period("M"))["market_index"].mean().items()
    }
    va_mi_monthly = {
        str(m): float(v)
        for m, v in val.groupby(val["date"].dt.to_period("M"))["market_index"].mean().items()
    }
    tr_mi_dow = {
        str(int(d)): float(v)
        for d, v in train.groupby(train["date"].dt.day_of_week)["market_index"].mean().items()
    }
    va_mi_dow = {
        str(int(d)): float(v)
        for d, v in val.groupby(val["date"].dt.day_of_week)["market_index"].mean().items()
    }
    mi_info = {
        "train_mean": float(train["market_index"].mean()),
        "train_std": float(train["market_index"].std()),
        "train_min": float(train["market_index"].min()),
        "train_max": float(train["market_index"].max()),
        "train_p01": float(train["market_index"].dropna().quantile(0.01)),
        "train_p99": float(train["market_index"].dropna().quantile(0.99)),
        "train_within_day_std": _within_day_std(train, "market_index"),
        "val_mean": float(val["market_index"].mean()),
        "val_std": float(val["market_index"].std()),
        "val_min": float(val["market_index"].min()),
        "val_max": float(val["market_index"].max()),
        "val_p01": float(val["market_index"].dropna().quantile(0.01)),
        "val_p99": float(val["market_index"].dropna().quantile(0.99)),
        "val_within_day_std": _within_day_std(val, "market_index"),
        "val_pct_below_train_min": float(100.0 * (val["market_index"].dropna() < train["market_index"].min()).mean()),
        "val_pct_below_train_p05": float(100.0 * (val["market_index"].dropna() < train["market_index"].dropna().quantile(0.05)).mean()),
        "train_monthly_means": tr_mi_monthly,
        "val_monthly_means": va_mi_monthly,
        "train_dow_means": tr_mi_dow,
        "val_dow_means": va_mi_dow,
        "train_dates_all_missing_mi": int(
            (train.groupby("date")["market_index"].count() == 0).sum()
        ),
        "val_dates_all_missing_mi": int(
            (val.groupby("date")["market_index"].count() == 0).sum()
        ),
    }

    # Fact F: Coordinates
    coord_info = _check_coordinates(train, val)
    hav_tr = coord_info.pop("_hav_train")

    # Fact G: Cold start cities & lanes
    tr_cities = set(train["pickup"].unique()) | set(train["delivery"].unique())
    va_cities = set(val["pickup"].unique()) | set(val["delivery"].unique())
    new_cities = sorted(va_cities - tr_cities)
    touch_pickup = val["pickup"].isin(new_cities)
    touch_delivery = val["delivery"].isin(new_cities)
    touch_any = touch_pickup | touch_delivery
    touch_both = touch_pickup & touch_delivery

    tr_lanes = set(zip(train["pickup"], train["delivery"]))
    va_lane_series = list(zip(val["pickup"], val["delivery"]))
    unseen_lane_mask = np.array([ln not in tr_lanes for ln in va_lane_series])
    cold_start_info = {
        "n_train_cities": len(tr_cities),
        "n_val_cities": len(va_cities),
        "n_new_cities": len(new_cities),
        "new_cities": new_cities,
        "val_rows_pickup_new": int(touch_pickup.sum()),
        "val_rows_delivery_new": int(touch_delivery.sum()),
        "val_rows_both_new": int(touch_both.sum()),
        "val_rows_any_new": int(touch_any.sum()),
        "val_pct_any_new": float(100.0 * touch_any.mean()),
        "n_train_lanes": len(tr_lanes),
        "n_val_lanes": len(set(va_lane_series)),
        "n_unseen_val_lanes": len(set(va_lane_series) - tr_lanes),
        "val_rows_unseen_lane": int(unseen_lane_mask.sum()),
        "val_pct_unseen_lane": float(100.0 * unseen_lane_mask.mean()),
    }

    # Fact H: Target label noise via leave-one-month-out log-linear residuals
    ols_info = _compute_oof_log_linear_ols_r2(train_clean)
    oof_ols_resid = ols_info.pop("oof_resid_array")
    oof_huber_resid = _compute_oof_log_linear_residuals(train_clean)

    # Residual summary across thresholds
    thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    outlier_counts_by_thresh = {
        str(t): {
            "count": int((np.abs(oof_huber_resid) > t).sum()),
            "pct": float(100.0 * (np.abs(oof_huber_resid) > t).mean()),
            "pos_count": int((oof_huber_resid > t).sum()),
            "neg_count": int((oof_huber_resid < -t).sum()),
            "mean_abs_resid_flagged": float(np.mean(np.abs(oof_huber_resid[np.abs(oof_huber_resid) > t])))
            if (np.abs(oof_huber_resid) > t).any()
            else 0.0,
        }
        for t in thresholds
    }

    # Distribution of |oof_huber_resid| > 0.5 outliers across month, equipment, distance, flags
    out_flag = np.abs(oof_huber_resid) > 0.5
    out_by_month = {
        str(m): {
            "total": int(len(g)),
            "outliers": int(g["out"].sum()),
            "pct": float(100.0 * g["out"].mean()),
        }
        for m, g in train_clean.assign(
            month=train_clean["date"].dt.to_period("M").astype(str), out=out_flag
        ).groupby("month")
    }
    out_by_equip = {
        str(e): {
            "total": int(len(g)),
            "outliers": int(g["out"].sum()),
            "pct": float(100.0 * g["out"].mean()),
        }
        for e, g in train_clean.assign(out=out_flag).groupby("equipment")
    }
    out_by_dist_q = {
        str(q): {
            "total": int(len(g)),
            "outliers": int(g["out"].sum()),
            "pct": float(100.0 * g["out"].mean()),
        }
        for q, g in train_clean.assign(
            dq=pd.qcut(train_clean["distance"], 4, labels=["Q1", "Q2", "Q3", "Q4"]),
            out=out_flag,
        ).groupby("dq", observed=False)
    }
    out_vs_flags = {
        col: {
            "flag_1_outlier_pct": float(100.0 * out_flag[train_clean[col].to_numpy() == 1].mean())
            if (train_clean[col].to_numpy() == 1).any()
            else 0.0,
            "flag_0_outlier_pct": float(100.0 * out_flag[train_clean[col].to_numpy() == 0].mean()),
        }
        for col in ["weight_was_negative", "weight_missing", "weight_capped", "market_index_missing"]
    }

    # Detailed outlier residual stats for |r| > 0.5
    out_resids = oof_huber_resid[out_flag]
    in_resids = oof_huber_resid[~out_flag]
    label_noise_info = {
        "ols_log_linear": ols_info,
        "huber_oof_inlier_std": float(np.std(in_resids)),
        "huber_oof_outlier_pos_median": float(np.median(out_resids[out_resids > 0]))
        if (out_resids > 0).any()
        else 0.0,
        "huber_oof_outlier_neg_median": float(np.median(out_resids[out_resids < 0]))
        if (out_resids < 0).any()
        else 0.0,
        "huber_oof_outlier_abs_mean": float(np.mean(np.abs(out_resids))),
        "huber_oof_outlier_abs_median": float(np.median(np.abs(out_resids))),
        "by_threshold": outlier_counts_by_thresh,
        "at_0_5_by_month": out_by_month,
        "at_0_5_by_equipment": out_by_equip,
        "at_0_5_by_distance_quartile": out_by_dist_q,
        "at_0_5_vs_data_flags": out_vs_flags,
        "check_ratio_of_outlier_rate_to_truth": {
            "p01_exp_resid": float(np.exp(np.percentile(oof_huber_resid, 1))),
            "p99_exp_resid": float(np.exp(np.percentile(oof_huber_resid, 99))),
            "min_exp_resid": float(np.exp(oof_huber_resid.min())),
            "max_exp_resid": float(np.exp(oof_huber_resid.max())),
        },
    }

    # Fact E: quote_signal deep dive
    qs_info = _investigate_quote_signal(train_clean, oof_huber_resid)
    qs_part_resid = qs_info.pop("_part_resid_array")

    # Market index noise test
    mi_noise_test = _investigate_market_index_noise(train_clean, oof_huber_resid)

    # Monthly quote_signal regime-flip analysis (train Jan-Oct + val Nov-Dec)
    from scipy.stats import skew as scipy_skew

    clean_m = np.abs(oof_huber_resid) < 0.5
    tr_qs_reg = train_clean.assign(
        m=train_clean["date"].dt.to_period("M").astype(str),
        rpm=train_clean[TARGET_COL] / train_clean["distance"].clip(lower=1.0),
        log_dist=np.log(train_clean["distance"].clip(lower=1.0)),
        clean=clean_m,
    )
    qs_monthly_regimes: List[Dict[str, Any]] = []
    for m, grp in tr_qs_reg.groupby("m"):
        g_c = grp[grp["clean"]]
        rpm_c = g_c["rpm"].to_numpy()
        qs_c = g_c["quote_signal"].to_numpy()
        reg_m = Ridge(alpha=1e-6).fit(rpm_c.reshape(-1, 1), qs_c)
        pred_q = reg_m.predict(rpm_c.reshape(-1, 1))
        r2_rpm = float(1.0 - np.var(qs_c - pred_q) / np.var(qs_c))
        coef_rpm = float(reg_m.coef_[0])
        if r2_rpm < 0.05:
            regime_label = "pure_noise"
        elif coef_rpm > 0:
            regime_label = "positive_rpm_leak"
        else:
            regime_label = "inverted_rpm_leak"
        qs_monthly_regimes.append(
            {
                "split": "train",
                "month": str(m),
                "n_clean": int(len(g_c)),
                "qs_mean": float(grp["quote_signal"].mean()),
                "qs_std": float(grp["quote_signal"].std()),
                "qs_skew": float(scipy_skew(grp["quote_signal"])),
                "corr_qs_log_dist": float(g_c["quote_signal"].corr(g_c["log_dist"])),
                "r2_qs_from_rpm": r2_rpm,
                "coef_rpm": coef_rpm,
                "intercept": float(reg_m.intercept_),
                "resid_std": float(np.std(qs_c - pred_q)),
                "regime": regime_label,
            }
        )
    va_qs_reg = val_clean.assign(
        m=val_clean["date"].dt.to_period("M").astype(str),
        log_dist=np.log(val_clean["distance"].clip(lower=1.0)),
    )
    for m, grp in va_qs_reg.groupby("m"):
        qs_monthly_regimes.append(
            {
                "split": "validation",
                "month": str(m),
                "n_clean": int(len(grp)),
                "qs_mean": float(grp["quote_signal"].mean()),
                "qs_std": float(grp["quote_signal"].std()),
                "qs_skew": float(scipy_skew(grp["quote_signal"])),
                "corr_qs_log_dist": float(grp["quote_signal"].corr(grp["log_dist"])),
                "r2_qs_from_rpm": None,
                "coef_rpm": None,
                "intercept": None,
                "resid_std": None,
                "regime": "noise_like_aug",
            }
        )
    qs_info["monthly_regimes"] = qs_monthly_regimes

    # Quarter-end surge & secular drift diagnostics (clean inliers, no quote_signal)
    tr_t = train_clean.loc[clean_m].copy()
    tr_t["resid_no_qs"] = oof_huber_resid[clean_m]
    tr_t["m"] = tr_t["date"].dt.month
    tr_t["dom"] = tr_t["date"].dt.day.astype(float)
    tr_t["days_in_m"] = tr_t["date"].dt.days_in_month.astype(float)
    tr_t["is_qend_m"] = tr_t["m"].isin([3, 6, 9]).astype(float)
    tr_t["qend_ramp"] = tr_t["is_qend_m"] * ((tr_t["dom"] - 1.0) / (tr_t["days_in_m"] - 1.0))
    tr_t["day_idx"] = (tr_t["date"] - train_clean["date"].min()).dt.days.astype(float)

    eq_t = pd.get_dummies(tr_t["equipment"], drop_first=False, dtype=float)
    X_t = np.column_stack(
        [
            np.log(tr_t["distance"].clip(lower=1.0)),
            np.log(tr_t["distance"].clip(lower=1.0)) ** 2,
            tr_t["log_market_index"],
            tr_t["log_abs_weight"],
            eq_t.to_numpy(),
            tr_t["day_idx"],
            tr_t["is_qend_m"],
            tr_t["qend_ramp"],
        ]
    )
    reg_t = Ridge(alpha=1e-4).fit(X_t, np.log(tr_t[TARGET_COL]))
    tr_t["resid_after_trend_qend"] = np.log(tr_t[TARGET_COL]).to_numpy() - reg_t.predict(X_t)
    daily_r = tr_t.groupby("date")["resid_no_qs"].mean().sort_index()
    qend_drops = {
        "2025-04-01": float(daily_r.loc[pd.Timestamp("2025-04-01")] - daily_r.loc[pd.Timestamp("2025-03-31")]),
        "2025-07-01": float(daily_r.loc[pd.Timestamp("2025-07-01")] - daily_r.loc[pd.Timestamp("2025-06-30")]),
        "2025-10-01": float(daily_r.loc[pd.Timestamp("2025-10-01")] - daily_r.loc[pd.Timestamp("2025-09-30")]),
    }
    p_eff = tr_t.groupby("pickup").agg(eff=("resid_after_trend_qend", "mean"), lat=("pickup_lat", "first"), lon=("pickup_lon", "first"))
    d_eff = tr_t.groupby("delivery").agg(eff=("resid_after_trend_qend", "mean"), lat=("delivery_lat", "first"), lon=("delivery_lon", "first"))
    temporal_geo_info = {
        "day_idx_coef_per_day": float(reg_t.coef_[-3]),
        "day_idx_total_304d": float(reg_t.coef_[-3] * 304.0),
        "qend_ramp_coef": float(reg_t.coef_[-1]),
        "is_qend_month_coef": float(reg_t.coef_[-2]),
        "quarter_start_day_drops": qend_drops,
        "inlier_max_abs_resid_no_qs": float(np.abs(oof_huber_resid[clean_m]).max()),
        "outlier_min_abs_resid_no_qs": float(np.abs(oof_huber_resid[~clean_m]).min()),
        "pickup_vs_delivery_city_eff_corr": float(p_eff["eff"].corr(d_eff["eff"])),
        "city_eff_vs_lat_corr": float(p_eff["eff"].corr(p_eff["lat"])),
        "city_eff_vs_lon_corr": float(p_eff["eff"].corr(p_eff["lon"])),
        "pickup_city_eff_std": float(p_eff["eff"].std()),
        "delivery_city_eff_std": float(d_eff["eff"].std()),
    }

    # Plot quote_signal monthly regime flip + quarter-end surge chart
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4), dpi=160)
    m_labels = [row["month"][5:] for row in qs_monthly_regimes]
    skews = [row["qs_skew"] for row in qs_monthly_regimes]
    bar_cols = [
        TEAL if row["regime"] == "positive_rpm_leak" else (CORAL if row["regime"] == "inverted_rpm_leak" else SLATE)
        for row in qs_monthly_regimes
    ]
    axes[0].bar(range(len(m_labels)), skews, color=bar_cols, alpha=0.88)
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].axvline(9.5, color=SLATE, linestyle="--", linewidth=1.1)
    axes[0].set_xticks(range(len(m_labels)))
    axes[0].set_xticklabels(m_labels)
    axes[0].set_title("quote_signal Skewness by Month (Regime Flip!)", loc="left", fontweight="bold")
    axes[0].set_xlabel("Month (2025)  |  Teal: +rpm leak  Coral: -rpm leak  Slate: noise")
    axes[0].set_ylabel("Skewness")
    _style_ax(axes[0])

    axes[1].plot(daily_r.index, daily_r.values, color=PRIMARY, linewidth=1.2, label="Daily mean residual")
    for q_dt in ["2025-04-01", "2025-07-01", "2025-10-01"]:
        axes[1].axvline(pd.Timestamp(q_dt), color=CORAL, linestyle="--", linewidth=1.0, alpha=0.75)
    axes[1].set_title("Daily Residual (no quote_signal): Trend & Quarter-End Surge", loc="left", fontweight="bold")
    axes[1].set_ylabel("Mean log(rate) residual")
    axes[1].tick_params(axis="x", rotation=25)
    _style_ax(axes[1])
    fig.tight_layout()
    p_reg = Path(figures_dir) / "eda_regimes_and_qend.png"
    fig.savefig(p_reg, bbox_inches="tight")
    plt.close(fig)

    # Fact I: Lexington -> Fort Wayne lane
    lex_fw_tr = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lex_fw_va = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    lex_fw_info = {
        "train_rows": int(len(lex_fw_tr)),
        "val_rows": int(len(lex_fw_va)),
        "train_distance_values": sorted([float(x) for x in lex_fw_tr["distance"].unique()]),
        "train_equipment_counts": {str(k): int(v) for k, v in lex_fw_tr["equipment"].value_counts().items()},
        "train_rate_min": float(lex_fw_tr[TARGET_COL].min()) if len(lex_fw_tr) else None,
        "train_rate_median": float(lex_fw_tr[TARGET_COL].median()) if len(lex_fw_tr) else None,
        "train_rate_max": float(lex_fw_tr[TARGET_COL].max()) if len(lex_fw_tr) else None,
        "train_dry_van_rows": int((lex_fw_tr["equipment"] == "Dry Van").sum()),
        "train_dry_van_median_rate": float(
            lex_fw_tr.loc[lex_fw_tr["equipment"] == "Dry Van", TARGET_COL].median()
        )
        if (lex_fw_tr["equipment"] == "Dry Van").any()
        else None,
        "dec_rows": int(len(dec)),
        "dec_distance_unique": sorted([float(x) for x in dec["distance"].unique()]),
        "dec_equipment_unique": sorted([str(x) for x in dec["equipment"].unique()]),
        "dec_weight_unique": sorted([float(x) for x in dec["weight"].unique()]),
    }

    # Target & feature summary stats
    target_stats = {
        "min": float(train[TARGET_COL].min()),
        "p01": float(train[TARGET_COL].quantile(0.01)),
        "p25": float(train[TARGET_COL].quantile(0.25)),
        "median": float(train[TARGET_COL].median()),
        "mean": float(train[TARGET_COL].mean()),
        "p75": float(train[TARGET_COL].quantile(0.75)),
        "p99": float(train[TARGET_COL].quantile(0.99)),
        "max": float(train[TARGET_COL].max()),
        "std": float(train[TARGET_COL].std()),
        "non_positive_count": int((train[TARGET_COL] <= 0).sum()),
    }

    equip_stats = {
        "train_counts": {str(k): int(v) for k, v in train["equipment"].value_counts().items()},
        "train_pcts": {str(k): float(100.0 * v) for k, v in train["equipment"].value_counts(normalize=True).items()},
        "val_counts": {str(k): int(v) for k, v in val["equipment"].value_counts().items()},
        "val_pcts": {str(k): float(100.0 * v) for k, v in val["equipment"].value_counts(normalize=True).items()},
        "train_median_rate": {
            str(k): float(v) for k, v in train.groupby("equipment")[TARGET_COL].median().items()
        },
        "train_median_rpm": {
            str(k): float(v)
            for k, v in train.assign(rpm=train[TARGET_COL] / train["distance"].clip(lower=1.0))
            .groupby("equipment")["rpm"]
            .median()
            .items()
        },
    }

    drift_stats = {
        "distance": {
            "train_mean": float(train["distance"].mean()),
            "train_std": float(train["distance"].std()),
            "train_min": float(train["distance"].min()),
            "train_max": float(train["distance"].max()),
            "val_mean": float(val["distance"].mean()),
            "val_std": float(val["distance"].std()),
            "val_min": float(val["distance"].min()),
            "val_max": float(val["distance"].max()),
        },
        "quote_signal": {
            "train_mean": float(train["quote_signal"].mean()),
            "train_std": float(train["quote_signal"].std()),
            "train_min": float(train["quote_signal"].min()),
            "train_max": float(train["quote_signal"].max()),
            "val_mean": float(val["quote_signal"].mean()),
            "val_std": float(val["quote_signal"].std()),
            "val_min": float(val["quote_signal"].min()),
            "val_max": float(val["quote_signal"].max()),
        },
        "weight_abs": {
            "train_mean": float(train["weight"].abs().mean()),
            "train_median": float(train["weight"].abs().median()),
            "val_mean": float(val["weight"].abs().mean()),
            "val_median": float(val["weight"].abs().median()),
        },
    }

    # Generate figures
    fig_paths = _generate_figures(
        train=train,
        val=val,
        train_clean=train_clean,
        val_clean=val_clean,
        oof_resid=oof_huber_resid,
        qs_part_resid=qs_part_resid,
        hav_tr=hav_tr,
        figures_dir=Path(figures_dir),
    )

    # Monthly posted_rate summary
    monthly_target = {
        str(m): {
            "count": int(len(g)),
            "median_rate": float(g[TARGET_COL].median()),
            "mean_rate": float(g[TARGET_COL].mean()),
            "mean_mi": float(g["market_index_clean"].mean()),
            "mean_qs": float(g["quote_signal"].mean()),
        }
        for m, g in train_clean.groupby(train_clean["date"].dt.to_period("M"))
    }

    return {
        "schema": {
            "train_rows": int(len(train)),
            "train_cols": int(len(train.columns)),
            "val_rows": int(len(val)),
            "val_cols": int(len(val.columns)),
            "dec_rows": int(len(dec)),
            "dec_cols": int(len(dec.columns)),
            "train_unique_dates": int(train["date"].nunique()),
            "val_unique_dates": int(val["date"].nunique()),
        },
        "fact_a_dates": {
            "train_min": str(tr_min.date()),
            "train_max": str(tr_max.date()),
            "val_min": str(va_min.date()),
            "val_max": str(va_max.date()),
            "val_strictly_after_train": bool(va_min > tr_max),
        },
        "fact_b_missing_dups": {
            "train_missing": tr_missing,
            "val_missing": va_missing,
            **dup_info,
        },
        "fact_c_weight": weight_info,
        "fact_d_market_index": mi_info,
        "market_index_noise_test": mi_noise_test,
        "fact_e_quote_signal": qs_info,
        "fact_f_coordinates": coord_info,
        "fact_g_cold_start": cold_start_info,
        "fact_h_label_noise": label_noise_info,
        "fact_i_lexington_fort_wayne": lex_fw_info,
        "temporal_and_geo_structure": temporal_geo_info,
        "target_stats": target_stats,
        "equipment_stats": equip_stats,
        "feature_drift": drift_stats,
        "monthly_train_summary": monthly_target,
        "eda_figures": fig_paths + [str(p_reg)],
    }
