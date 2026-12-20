"""Leak-free feature engineering and in-fold smoothed residual target encoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold

from .data import haversine_miles

EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]
TRAIN_ORIGIN_DATE = pd.Timestamp("2025-01-01")


def add_deterministic_features(
    df: pd.DataFrame,
    include_coords: bool = True,
    include_qend: bool = True,
    include_trend: bool = True,
    include_temporal_leak_test: bool = False,
) -> pd.DataFrame:
    """Create deterministic, single-row-safe features from a cleaned frame.

    Does NOT include month or day-of-year by default, because Nov-Dec are unseen
    in training. Set include_temporal_leak_test=True only for explicit ablation.
    """
    out = pd.DataFrame(index=df.index)

    # Distance (log + polynomial + inverse for linehaul + fixed-stop economics)
    dist = df["distance"].astype(float).clip(lower=1.0)
    out["distance"] = dist
    out["log_distance"] = np.log(dist)
    out["log_distance_sq"] = out["log_distance"] ** 2
    out["log_distance_cu"] = out["log_distance"] ** 3
    out["inv_distance"] = 1.0 / dist

    # Weight (cleaned; both log and scaled polynomial capture saturating curve)
    w_clean = df["weight_clean"].astype(float)
    w_k = w_clean / 10_000.0
    out["weight_clean"] = w_clean
    out["weight_k"] = w_k
    out["weight_k_sq"] = w_k ** 2
    out["weight_k_cu"] = w_k ** 3
    out["log_abs_weight"] = df["log_abs_weight"].astype(float)
    out["weight_was_negative"] = df["weight_was_negative"].astype(np.float32)
    out["weight_missing"] = df["weight_missing"].astype(np.float32)
    out["weight_capped"] = df["weight_capped"].astype(np.float32)

    # Market index (cleaned)
    mi = df["market_index_clean"].astype(float)
    out["market_index_clean"] = mi
    out["market_index_sq"] = mi ** 2
    out["log_market_index"] = df["log_market_index"].astype(float)
    out["market_index_day_med"] = df["market_index_day_med"].astype(float)
    out["log_market_index_day_med"] = df["log_market_index_day_med"].astype(float)
    out["market_index_dev"] = df["market_index_dev"].astype(float)
    out["market_index_missing"] = df["market_index_missing"].astype(np.float32)

    # Quote signal (excluded by default in final model after regime-flip discovery)
    out["quote_signal"] = df["quote_signal"].astype(float)

    # Equipment one-hot + interactions
    eq_str = df["equipment"].astype(str)
    for eq in EQUIPMENT_CATEGORIES:
        col = f"eq_{eq.replace(' ', '_')}"
        out[col] = (eq_str == eq).astype(np.float32)
        out[f"{col}_x_log_dist"] = out[col] * out["log_distance"]
        out[f"{col}_x_qs"] = out[col] * out["quote_signal"]

    # Day of week (cyclic + one-hot; generalizes across all months)
    dow = df["date"].dt.day_of_week.astype(float)
    out["dow"] = dow
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(np.float32)
    for d in range(7):
        out[f"dow_{d}"] = (dow == d).astype(np.float32)

    # Quarter-end surge cycle (observed identically in Mar, Jun, Sep; generalizes to Dec!)
    if include_qend:
        month_num = df["date"].dt.month
        dom = df["date"].dt.day.astype(float)
        days_in_month = df["date"].dt.days_in_month.astype(float)
        is_qend_m = month_num.isin([3, 6, 9, 12]).astype(float)
        out["is_qend_month"] = is_qend_m
        out["qend_ramp"] = is_qend_m * ((dom - 1.0) / (days_in_month - 1.0))

    # Linear secular trend (tested explicitly on all forward folds)
    if include_trend:
        out["day_idx"] = (df["date"] - TRAIN_ORIGIN_DATE).dt.days.astype(float)

    # Domain interactions
    out["qs_x_log_dist"] = out["quote_signal"] * out["log_distance"]
    out["qs_x_log_mi"] = out["quote_signal"] * out["log_market_index"]
    out["log_dist_x_log_w"] = out["log_distance"] * out["log_abs_weight"]
    out["log_dist_x_log_mi"] = out["log_distance"] * out["log_market_index"]

    # Geometric features from city coordinates
    plat = df["pickup_lat"].astype(float)
    plon = df["pickup_lon"].astype(float)
    dlat_c = df["delivery_lat"].astype(float)
    dlon_c = df["delivery_lon"].astype(float)
    hav = haversine_miles(plat, plon, dlat_c, dlon_c)
    out["haversine_mi"] = hav
    out["log_haversine_mi"] = np.log(np.clip(hav, 1.0, None))
    out["dlat"] = dlat_c - plat
    out["dlon"] = dlon_c - plon
    out["abs_dlat"] = np.abs(out["dlat"])
    out["abs_dlon"] = np.abs(out["dlon"])
    out["mean_lat"] = 0.5 * (plat + dlat_c)
    out["mean_lon"] = 0.5 * (plon + dlon_c)
    out["dist_over_hav"] = dist / np.clip(hav, 10.0, None)
    out["dist_minus_hav"] = dist - hav

    if include_coords:
        out["pickup_lat"] = plat
        out["pickup_lon"] = plon
        out["delivery_lat"] = dlat_c
        out["delivery_lon"] = dlon_c

    if include_temporal_leak_test:
        out["month"] = df["date"].dt.month.astype(float)
        out["day_of_year"] = df["date"].dt.day_of_year.astype(float)

    return out


def _make_lane_series(df: pd.DataFrame) -> pd.Series:
    return df["pickup"].astype(str) + "->" + df["delivery"].astype(str)


def _base_design_matrix(det_df: pd.DataFrame) -> np.ndarray:
    cols = [
        "log_distance",
        "log_distance_sq",
        "log_market_index",
        "market_index_clean",
        "weight_k",
        "weight_k_sq",
        "eq_Flatbed",
        "eq_Reefer",
    ]
    for opt in ["is_qend_month", "qend_ramp", "day_idx"]:
        if opt in det_df.columns:
            cols.append(opt)
    return det_df[cols].to_numpy(dtype=float)


def _build_shared_city_map(
    pickup: np.ndarray,
    delivery: np.ndarray,
    resid: np.ndarray,
    global_mean: float,
    smoothing: float,
) -> Dict[str, Tuple[float, int]]:
    """Estimate a single symmetric city residual effect combining pickup & delivery."""
    cities = np.concatenate([pickup, delivery])
    vals = np.concatenate([resid, resid])
    tmp = pd.DataFrame({"c": cities, "r": vals})
    grp = tmp.groupby("c")["r"].agg(["sum", "count"])
    return {
        str(k): (
            float((row["sum"] + smoothing * global_mean) / (row["count"] + smoothing)),
            int(row["count"]),
        )
        for k, row in grp.iterrows()
    }


@dataclass
class FoldFeatureEngineer:
    """Fit all target-dependent encodings strictly inside the training fold.

    Target encodings are computed on residuals from a fold-fitted Huber log-linear
    model (without quote_signal) so city/lane effects capture pure regional/lane
    premiums without confounding distance, weight, equipment, market_index, or trend.
    Training-fold rows receive 5-fold date-blocked out-of-fold encodings.
    """

    use_target_encoding: bool = True
    use_coords: bool = True
    include_qend: bool = True
    include_trend: bool = True
    include_temporal_leak_test: bool = False
    drop_quote_signal: bool = True
    use_daily_mi_only: bool = False
    smooth_city: float = 20.0
    smooth_lane: float = 15.0
    random_state: int = 42

    # Fitted state
    base_model_: Optional[HuberRegressor] = field(default=None, init=False)
    base_mean_: Optional[np.ndarray] = field(default=None, init=False)
    base_std_: Optional[np.ndarray] = field(default=None, init=False)
    global_resid_mean_: float = field(default=0.0, init=False)
    city_shared_map_: Dict[str, Tuple[float, int]] = field(default_factory=dict, init=False)
    lane_map_: Dict[str, Tuple[float, int]] = field(default_factory=dict, init=False)
    city_freq_: Dict[str, int] = field(default_factory=dict, init=False)
    feature_names_: List[str] = field(default_factory=list, init=False)

    def _scale_base(self, X_base: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.base_mean_ = np.mean(X_base, axis=0)
            self.base_std_ = np.where(np.std(X_base, axis=0) > 1e-12, np.std(X_base, axis=0), 1.0)
        return (X_base - self.base_mean_) / self.base_std_

    def _post_filter_cols(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X
        if self.drop_quote_signal:
            drop_c = [c for c in out.columns if c == "quote_signal" or "qs" in c.split("_")]
            out = out.drop(columns=drop_c, errors="ignore")
        if self.use_daily_mi_only:
            out = out.drop(
                columns=[
                    "market_index_clean",
                    "market_index_sq",
                    "log_market_index",
                    "market_index_dev",
                    "qs_x_log_mi",
                    "log_dist_x_log_mi",
                ],
                errors="ignore",
            )
        return out

    def fit_transform(self, train_clean: pd.DataFrame, y_log: np.ndarray) -> pd.DataFrame:
        det = add_deterministic_features(
            train_clean,
            include_coords=self.use_coords,
            include_qend=self.include_qend,
            include_trend=self.include_trend,
            include_temporal_leak_test=self.include_temporal_leak_test,
        )

        # Fit scaled base Huber log-linear model inside training fold
        X_base_s = self._scale_base(_base_design_matrix(det), fit=True)
        self.base_model_ = HuberRegressor(alpha=1e-3, epsilon=1.35, max_iter=1000)
        self.base_model_.fit(X_base_s, y_log)
        resid = y_log - self.base_model_.predict(X_base_s)
        resid_clipped = np.clip(resid, -0.5, 0.5)
        self.global_resid_mean_ = float(np.mean(resid_clipped))

        if self.use_target_encoding:
            p_arr = train_clean["pickup"].astype(str).to_numpy()
            d_arr = train_clean["delivery"].astype(str).to_numpy()
            l_arr = _make_lane_series(train_clean).to_numpy()

            # Full train-fold maps for transforming validation / test data
            self.city_shared_map_ = _build_shared_city_map(
                p_arr, d_arr, resid_clipped, self.global_resid_mean_, self.smooth_city
            )

            # Lane residual AFTER removing shared city effects (avoids double-counting!)
            p_city_full = np.array([self.city_shared_map_[c][0] for c in p_arr])
            d_city_full = np.array([self.city_shared_map_[c][0] for c in d_arr])
            lane_resid_full = resid_clipped - (p_city_full + d_city_full)
            tmp_l = pd.DataFrame({"k": l_arr, "r": lane_resid_full})
            grp_l = tmp_l.groupby("k")["r"].agg(["sum", "count"])
            self.lane_map_ = {
                str(k): (
                    float((row["sum"]) / (row["count"] + self.smooth_lane)),
                    int(row["count"]),
                )
                for k, row in grp_l.iterrows()
            }

            p_cnt = pd.Series(p_arr).value_counts()
            d_cnt = pd.Series(d_arr).value_counts()
            self.city_freq_ = p_cnt.add(d_cnt, fill_value=0).astype(int).to_dict()

            # 5-fold date-blocked OOF encoding for training rows
            unique_dates = np.array(sorted(train_clean["date"].unique()))
            kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
            date_arr = train_clean["date"].to_numpy()

            oof_p_city = np.full(len(train_clean), self.global_resid_mean_)
            oof_d_city = np.full(len(train_clean), self.global_resid_mean_)
            oof_p_cnt = np.zeros(len(train_clean))
            oof_d_cnt = np.zeros(len(train_clean))
            oof_lane = np.zeros(len(train_clean))
            oof_lane_cnt = np.zeros(len(train_clean))

            for tr_d_idx, va_d_idx in kf.split(unique_dates):
                va_dates = set(unique_dates[va_d_idx])
                va_mask = np.array([d in va_dates for d in date_arr])
                tr_mask = ~va_mask

                c_map = _build_shared_city_map(
                    p_arr[tr_mask], d_arr[tr_mask], resid_clipped[tr_mask], self.global_resid_mean_, self.smooth_city
                )
                # Transform val fold cities
                for idx in np.where(va_mask)[0]:
                    pv, pc = c_map.get(p_arr[idx], (self.global_resid_mean_, 0))
                    dv, dc = c_map.get(d_arr[idx], (self.global_resid_mean_, 0))
                    oof_p_city[idx] = pv
                    oof_d_city[idx] = dv
                    oof_p_cnt[idx] = pc
                    oof_d_cnt[idx] = dc

                # Lane residual inside tr_mask ONLY
                tr_p_eff = np.array([c_map[c][0] for c in p_arr[tr_mask]])
                tr_d_eff = np.array([c_map[c][0] for c in d_arr[tr_mask]])
                tr_lr = resid_clipped[tr_mask] - (tr_p_eff + tr_d_eff)
                tl = pd.DataFrame({"k": l_arr[tr_mask], "r": tr_lr})
                gl = tl.groupby("k")["r"].agg(["sum", "count"])
                l_val_mp = (gl["sum"] / (gl["count"] + self.smooth_lane)).to_dict()
                l_cnt_mp = gl["count"].to_dict()
                for idx in np.where(va_mask)[0]:
                    oof_lane[idx] = l_val_mp.get(l_arr[idx], 0.0)
                    oof_lane_cnt[idx] = l_cnt_mp.get(l_arr[idx], 0.0)

            det["pickup_city_te"] = oof_p_city
            det["delivery_city_te"] = oof_d_city
            det["city_te_sum"] = oof_p_city + oof_d_city
            det["pickup_log_cnt"] = np.log1p(oof_p_cnt)
            det["delivery_log_cnt"] = np.log1p(oof_d_cnt)
            det["lane_te_resid"] = oof_lane
            det["lane_log_cnt"] = np.log1p(oof_lane_cnt)
            det["geo_te_total"] = oof_p_city + oof_d_city + oof_lane
            det["is_unseen_pickup"] = 0.0
            det["is_unseen_delivery"] = 0.0
            det["is_unseen_lane"] = 0.0

        det = self._post_filter_cols(det)
        self.feature_names_ = list(det.columns)
        return det

    def transform(self, df_clean: pd.DataFrame) -> pd.DataFrame:
        det = add_deterministic_features(
            df_clean,
            include_coords=self.use_coords,
            include_qend=self.include_qend,
            include_trend=self.include_trend,
            include_temporal_leak_test=self.include_temporal_leak_test,
        )
        if self.use_target_encoding:
            p_arr = df_clean["pickup"].astype(str).to_numpy()
            d_arr = df_clean["delivery"].astype(str).to_numpy()
            l_arr = _make_lane_series(df_clean).to_numpy()

            pv = np.array([self.city_shared_map_.get(c, (self.global_resid_mean_, 0))[0] for c in p_arr])
            pc = np.array([self.city_shared_map_.get(c, (self.global_resid_mean_, 0))[1] for c in p_arr])
            dv = np.array([self.city_shared_map_.get(c, (self.global_resid_mean_, 0))[0] for c in d_arr])
            dc = np.array([self.city_shared_map_.get(c, (self.global_resid_mean_, 0))[1] for c in d_arr])
            lv = np.array([self.lane_map_.get(k, (0.0, 0))[0] for k in l_arr])
            lc = np.array([self.lane_map_.get(k, (0.0, 0))[1] for k in l_arr])

            det["pickup_city_te"] = pv
            det["delivery_city_te"] = dv
            det["city_te_sum"] = pv + dv
            det["pickup_log_cnt"] = np.log1p(pc)
            det["delivery_log_cnt"] = np.log1p(dc)
            det["lane_te_resid"] = lv
            det["lane_log_cnt"] = np.log1p(lc)
            det["geo_te_total"] = pv + dv + lv
            det["is_unseen_pickup"] = np.array([0.0 if c in self.city_freq_ else 1.0 for c in p_arr])
            det["is_unseen_delivery"] = np.array([0.0 if c in self.city_freq_ else 1.0 for c in d_arr])
            det["is_unseen_lane"] = (lc == 0).astype(float)

        det = self._post_filter_cols(det)
        return det[self.feature_names_]

