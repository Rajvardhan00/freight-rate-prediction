"""Models: baselines, log-linear/Ridge/Huber, LightGBM, XGBoost, and hybrid detrending."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from .data import TARGET_COL

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise ImportError("lightgbm is required") from exc

try:
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    raise ImportError("xgboost is required") from exc


# Core parametric columns used for linear/detrending base models (compact & well-conditioned)
CORE_LINEAR_COLS = [
    "log_distance",
    "log_distance_sq",
    "log_market_index",
    "market_index_clean",
    "weight_k",
    "weight_k_sq",
    "eq_Flatbed",
    "eq_Reefer",
    "is_qend_month",
    "qend_ramp",
    "day_idx",
]

FULL_LINEAR_EXTRA_COLS = [
    "log_distance_cu",
    "inv_distance",
    "market_index_sq",
    "weight_k_cu",
    "log_abs_weight",
    "eq_Flatbed_x_log_dist",
    "eq_Reefer_x_log_dist",
    "weight_was_negative",
    "weight_missing",
    "weight_capped",
    "market_index_missing",
    "dow_0",
    "dow_1",
    "dow_2",
    "dow_3",
    "dow_4",
    "dow_5",
    "dow_6",
    "quote_signal",
    "mean_lat",
    "mean_lon",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "haversine_mi",
    "dist_over_hav",
    "pickup_city_te",
    "delivery_city_te",
    "city_te_sum",
    "lane_te_resid",
    "geo_te_total",
]


def _available_cols(X: pd.DataFrame, desired: List[str]) -> List[str]:
    return [c for c in desired if c in X.columns]


class MedianLaneEquipmentBaseline:
    """Baseline 1: Median posted_rate by (lane, equipment) with hierarchical fallback."""

    def __init__(self) -> None:
        self.lane_eq_: Dict[Tuple[str, str, str], float] = {}
        self.lane_: Dict[Tuple[str, str], float] = {}
        self.eq_: Dict[str, float] = {}
        self.global_med_: float = 0.0

    def fit(self, df: pd.DataFrame, y_dollar: np.ndarray) -> "MedianLaneEquipmentBaseline":
        tmp = pd.DataFrame(
            {
                "pickup": df["pickup"].astype(str).to_numpy(),
                "delivery": df["delivery"].astype(str).to_numpy(),
                "equipment": df["equipment"].astype(str).to_numpy(),
                "y": y_dollar,
            }
        )
        self.lane_eq_ = tmp.groupby(["pickup", "delivery", "equipment"])["y"].median().to_dict()
        self.lane_ = tmp.groupby(["pickup", "delivery"])["y"].median().to_dict()
        self.eq_ = tmp.groupby("equipment")["y"].median().to_dict()
        self.global_med_ = float(np.median(y_dollar))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        preds = np.empty(len(df), dtype=float)
        p_arr = df["pickup"].astype(str).to_numpy()
        d_arr = df["delivery"].astype(str).to_numpy()
        e_arr = df["equipment"].astype(str).to_numpy()
        for i in range(len(df)):
            val = self.lane_eq_.get((p_arr[i], d_arr[i], e_arr[i]))
            if val is None:
                val = self.lane_.get((p_arr[i], d_arr[i]))
            if val is None:
                val = self.eq_.get(e_arr[i], self.global_med_)
            preds[i] = val
        return preds


class PerMileBucketBaseline:
    """Baseline 2: Median rate-per-mile by distance bucket and equipment."""

    def __init__(self, n_bins: int = 12) -> None:
        self.n_bins = n_bins
        self.edges_: Optional[np.ndarray] = None
        self.bucket_eq_rpm_: Dict[Tuple[int, str], float] = {}
        self.eq_rpm_: Dict[str, float] = {}
        self.global_rpm_: float = 0.0

    def fit(self, df: pd.DataFrame, y_dollar: np.ndarray) -> "PerMileBucketBaseline":
        dist = df["distance"].astype(float).clip(lower=1.0).to_numpy()
        rpm = y_dollar / dist
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        edges = np.unique(np.quantile(dist, qs))
        edges[0] = -np.inf
        edges[-1] = np.inf
        self.edges_ = edges
        buckets = np.digitize(dist, edges[1:-1], right=False)
        tmp = pd.DataFrame(
            {"b": buckets, "eq": df["equipment"].astype(str).to_numpy(), "rpm": rpm}
        )
        self.bucket_eq_rpm_ = tmp.groupby(["b", "eq"])["rpm"].median().to_dict()
        self.eq_rpm_ = tmp.groupby("eq")["rpm"].median().to_dict()
        self.global_rpm_ = float(np.median(rpm))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        dist = df["distance"].astype(float).clip(lower=1.0).to_numpy()
        buckets = np.digitize(dist, self.edges_[1:-1], right=False)
        eq_arr = df["equipment"].astype(str).to_numpy()
        rpms = np.empty(len(df), dtype=float)
        for i in range(len(df)):
            val = self.bucket_eq_rpm_.get((int(buckets[i]), eq_arr[i]))
            if val is None:
                val = self.eq_rpm_.get(eq_arr[i], self.global_rpm_)
            rpms[i] = val
        return rpms * dist


@dataclass
class LogLinearModel:
    """Scaled Ridge or Huber log-linear model on log(posted_rate)."""

    loss: str = "ridge"  # "ridge" or "huber"
    alpha: float = 1.0
    epsilon: float = 1.35
    use_extended_features: bool = True

    cols_: List[str] = field(default_factory=list, init=False)
    scaler_: Optional[StandardScaler] = field(default=None, init=False)
    model_: Any = field(default=None, init=False)

    def fit(self, X: pd.DataFrame, y_log: np.ndarray) -> "LogLinearModel":
        desired = list(CORE_LINEAR_COLS)
        if self.use_extended_features:
            desired += FULL_LINEAR_EXTRA_COLS
            # Add TE residual columns if present
            desired += [c for c in X.columns if c.endswith("_te_resid") or c == "pickup_plus_delivery_te"]
        self.cols_ = _available_cols(X, list(dict.fromkeys(desired)))
        Xm = X[self.cols_].to_numpy(dtype=float)
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(Xm)
        if self.loss == "ridge":
            self.model_ = Ridge(alpha=self.alpha, random_state=42)
        elif self.loss == "huber":
            self.model_ = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=1000)
        else:
            raise ValueError(f"Unknown loss: {self.loss}")
        self.model_.fit(Xs, y_log)
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        Xm = X[self.cols_].to_numpy(dtype=float)
        Xs = self.scaler_.transform(Xm)
        return self.model_.predict(Xs)


@dataclass
class DetrendedGBDT:
    """GBDT (LightGBM or XGBoost) with optional linear base detrending for extrapolation.

    When detrend_mode == 'linear_base', a Huber log-linear model on core parametric
    features (including log_market_index and log_distance) is fitted first, and the
    GBDT learns residual nonlinearities + city/lane/dow interactions.
    When detrend_mode == 'mi_only', only a scalar elasticity beta * log_market_index
    is removed before tree training.
    When detrend_mode == 'none', a pure GBDT predicts log(posted_rate) directly.
    """

    family: str = "lightgbm"  # "lightgbm" or "xgboost"
    objective: str = "huber"  # "l2", "l1", "huber"
    detrend_mode: str = "linear_base"  # "none", "mi_only", "linear_base"
    params: Dict[str, Any] = field(default_factory=dict)
    random_state: int = 42

    base_scaler_: Optional[StandardScaler] = field(default=None, init=False)
    base_model_: Optional[HuberRegressor] = field(default=None, init=False)
    base_cols_: List[str] = field(default_factory=list, init=False)
    mi_beta_: float = field(default=0.0, init=False)
    mi_intercept_: float = field(default=0.0, init=False)
    mi_col_: str = field(default="log_market_index", init=False)
    model_: Any = field(default=None, init=False)
    feature_names_: List[str] = field(default_factory=list, init=False)

    def _fit_base(self, X: pd.DataFrame, y_log: np.ndarray) -> np.ndarray:
        if self.detrend_mode == "none":
            return np.zeros(len(y_log), dtype=float)
        if self.detrend_mode == "mi_only":
            self.mi_col_ = "log_market_index" if "log_market_index" in X.columns else "log_market_index_day_med"
            base_cols = _available_cols(X, CORE_LINEAR_COLS)
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X[base_cols].to_numpy(dtype=float))
            hub = HuberRegressor(alpha=1e-2, epsilon=1.35, max_iter=300, tol=1e-4).fit(Xs, y_log)
            mi_idx = base_cols.index(self.mi_col_)
            self.mi_beta_ = float(hub.coef_[mi_idx] / max(scaler.scale_[mi_idx], 1e-12))
            self.mi_intercept_ = 0.0
            return self.mi_beta_ * X[self.mi_col_].to_numpy(dtype=float)
        if self.detrend_mode == "linear_base":
            self.base_cols_ = _available_cols(X, CORE_LINEAR_COLS)
            Xm = X[self.base_cols_].to_numpy(dtype=float)
            self.base_scaler_ = StandardScaler()
            Xs = self.base_scaler_.fit_transform(Xm)
            self.base_model_ = HuberRegressor(alpha=1e-2, epsilon=1.35, max_iter=300, tol=1e-4)
            self.base_model_.fit(Xs, y_log)
            return self.base_model_.predict(Xs)
        raise ValueError(f"Unknown detrend_mode: {self.detrend_mode}")

    def _predict_base(self, X: pd.DataFrame) -> np.ndarray:
        if self.detrend_mode == "none":
            return np.zeros(len(X), dtype=float)
        if self.detrend_mode == "mi_only":
            return self.mi_beta_ * X[self.mi_col_].to_numpy(dtype=float)
        Xm = X[self.base_cols_].to_numpy(dtype=float)
        Xs = self.base_scaler_.transform(Xm)
        return self.base_model_.predict(Xs)

    def _build_estimator(self, base_score: Optional[float] = None) -> Any:
        p = dict(self.params)
        if self.family == "lightgbm":
            obj_map = {
                "l2": "regression",
                "l1": "regression_l1",
                "huber": "huber",
            }
            defaults = {
                "objective": obj_map[self.objective],
                "n_estimators": 450,
                "learning_rate": 0.045,
                "num_leaves": 31,
                "min_child_samples": 40,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbose": -1,
            }
            if self.objective == "huber":
                defaults["alpha"] = 0.25
            defaults.update(p)
            return lgb.LGBMRegressor(**defaults)

        if self.family == "xgboost":
            obj_map = {
                "l2": "reg:squarederror",
                "l1": "reg:absoluteerror",
                "huber": "reg:pseudohubererror",
            }
            defaults = {
                "objective": obj_map[self.objective],
                "n_estimators": 450,
                "learning_rate": 0.045,
                "max_depth": 5,
                "min_child_weight": 20.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
                "random_state": self.random_state,
                "n_jobs": -1,
                "tree_method": "hist",
                "verbosity": 0,
            }
            if base_score is not None:
                defaults["base_score"] = float(base_score)
            if self.objective == "huber":
                defaults["huber_slope"] = 0.25
            defaults.update(p)
            return xgb.XGBRegressor(**defaults)

        raise ValueError(f"Unknown family: {self.family}")

    def fit(self, X: pd.DataFrame, y_log: np.ndarray) -> "DetrendedGBDT":
        self.feature_names_ = list(X.columns)
        base_pred = self._fit_base(X, y_log)
        target = y_log - base_pred
        bs = float(np.median(target)) if self.objective in ("l1", "huber") else float(np.mean(target))
        self.model_ = self._build_estimator(base_score=bs)
        self.model_.fit(X, target)
        return self

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        Xm = X[self.feature_names_]
        return self._predict_base(Xm) + self.model_.predict(Xm)

    def get_feature_importance(self) -> Dict[str, float]:
        if self.family == "lightgbm":
            # Gain-based importance
            imp = self.model_.booster_.feature_importance(importance_type="gain")
        else:
            scores = self.model_.get_booster().get_score(importance_type="gain")
            imp = np.array([scores.get(f, 0.0) for f in self.feature_names_], dtype=float)
        total = float(np.sum(imp))
        norm = imp / total if total > 0 else imp
        return {name: float(val) for name, val in zip(self.feature_names_, norm)}


def compute_smearing_factor(y_log_true: np.ndarray, y_log_pred: np.ndarray, mode: str = "none") -> float:
    """Compute bias-correction multiplier when transforming exp(log_pred) -> dollar scale."""
    resid = y_log_true - y_log_pred
    if mode == "none":
        return 1.0
    if mode == "duan":
        # Clip extreme label noise residuals so smearing doesn't explode on +/-1.2 noise
        return float(np.mean(np.exp(np.clip(resid, -0.5, 0.5))))
    if mode == "duan_all":
        return float(np.mean(np.exp(resid)))
    if mode == "normal":
        # Robust sigma via trimmed resid
        r_clean = resid[np.abs(resid) < 0.5]
        return float(np.exp(0.5 * np.var(r_clean)))
    raise ValueError(f"Unknown smearing mode: {mode}")


def fit_weight_model_imputer(train_df: pd.DataFrame) -> Tuple[Ridge, List[str], float]:
    """Fit a simple Ridge imputer for |weight| using distance and equipment (train-only)."""
    obs = train_df[train_df["weight"].notna()].copy()
    eq = pd.get_dummies(obs["equipment"], dtype=float)
    X = pd.concat([np.log(obs["distance"].clip(lower=1.0)).rename("log_dist"), eq], axis=1)
    cols = list(X.columns)
    y = obs["weight"].abs().to_numpy(dtype=float)
    model = Ridge(alpha=10.0).fit(X.to_numpy(dtype=float), y)
    med = float(np.median(y))
    return model, cols, med


def predict_weight_model_imputer(
    df: pd.DataFrame, model: Ridge, cols: List[str], fallback_med: float
) -> np.ndarray:
    """Predict imputed |weight| values for all rows in df (clipped to valid range)."""
    eq = pd.get_dummies(df["equipment"], dtype=float)
    X = pd.concat([np.log(df["distance"].clip(lower=1.0)).rename("log_dist"), eq], axis=1)
    X = X.reindex(columns=cols, fill_value=0.0)
    pred = model.predict(X.to_numpy(dtype=float))
    return np.clip(np.where(np.isfinite(pred), pred, fallback_med), 100.0, 47_500.0)
