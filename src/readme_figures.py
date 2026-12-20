"""Generate deterministic, GitHub light/dark-mode safe figures for README.md.

Outputs (white background, dark text, zero transparent text):
    - reports/figures/quote_signal_trap.png
    - reports/figures/error_by_fold.png

Also prints exact diagnostic numbers used in README.md (monthly quote_signal R^2,
Nov/Dec correlations, forward-fold row counts, and the Dec 31 qend_ramp effect).

Does NOT modify any model code, validation_predictions.csv, or december_chart_inputs.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src import RANDOM_SEED
from src.data import (
    TARGET_COL,
    clean_frame,
    enrich_december_inputs,
    fit_city_coords,
    fit_weight_median,
    load_raw_data,
)
from src.features import FoldFeatureEngineer
from src.models import DetrendedGBDT, LogLinearModel
from src.validate import FORWARD_FOLDS, detect_oof_outliers

# High-contrast palette readable on white canvas in both GitHub light & dark modes
DARK_TEXT = "#182226"
SUB_TEXT = "#3A4B50"
PRIMARY = "#064A56"   # Final Blend / positive regime
CORAL = "#C84B31"     # Baseline PerMile / inverted regime
SLATE = "#7A8B90"     # Baseline LaneEq / noise regime
AMBER = "#B87A00"     # Nested October bar
TEAL = "#137B8C"      # Validation strip
GRID_COLOR = "#DFE6E8"
SPINE_COLOR = "#8C9FA4"

MONTH_ABBR = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May",
    6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct",
    11: "Nov", 12: "Dec",
}


def _ols_r2_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (r2, slope, intercept) for simple OLS y ~ x."""
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    denom = float(np.sum(dx * dx))
    if denom <= 1e-12:
        return 0.0, 0.0, y_mean
    slope = float(np.sum(dx * dy) / denom)
    intercept = y_mean - slope * x_mean
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return r2, slope, intercept


def _classify_regime(r2: float, slope: float) -> tuple[str, str]:
    if r2 > 0.8 and slope > 0:
        return "= rate/mile", PRIMARY
    if r2 > 0.8 and slope < 0:
        return "= 4.15 - rate/mile", CORAL
    return "noise", "#526368"


def make_quote_signal_trap(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
    out_path: Path,
    outlier_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Create 2x5 train grid (Jan-Oct) + Nov/Dec validation strip."""
    w_med = fit_weight_median(raw_train)
    tr_clean = clean_frame(raw_train, weight_impute_median=w_med)
    is_out, _ = detect_oof_outliers(tr_clean, threshold=outlier_threshold)
    tr_in = tr_clean.loc[~is_out].copy()
    tr_in["rpm"] = tr_in[TARGET_COL] / tr_in["distance"].clip(lower=1.0)
    tr_in["month_num"] = tr_in["date"].dt.month

    # Shared axis limits across all 10 training panels
    x_min = float(np.floor(np.percentile(tr_in["rpm"], 0.2) * 2) / 2)
    x_max = float(np.ceil(np.percentile(tr_in["rpm"], 99.8) * 2) / 2)
    y_all = np.concatenate([tr_in["quote_signal"].to_numpy(), raw_val["quote_signal"].to_numpy()])
    y_min = float(np.floor(np.percentile(y_all, 0.1) * 5) / 5)
    y_max = float(np.ceil(np.percentile(y_all, 99.9) * 5) / 5)

    fig = plt.figure(figsize=(14.5, 9.6), dpi=180, facecolor="white")
    gs = gridspec.GridSpec(
        3, 5,
        figure=fig,
        height_ratios=[1.0, 1.0, 0.84],
        hspace=0.68,
        wspace=0.22,
        left=0.06,
        right=0.98,
        top=0.835,
        bottom=0.085,
    )

    train_stats: List[Dict[str, Any]] = []
    for idx, m_num in enumerate(range(1, 11)):
        row = idx // 5
        col = idx % 5
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor("white")

        sub = tr_in.loc[tr_in["month_num"] == m_num]
        x = sub["rpm"].to_numpy(dtype=float)
        y = sub["quote_signal"].to_numpy(dtype=float)
        r2, slope, intercept = _ols_r2_slope(x, y)
        label, color = _classify_regime(r2, slope)

        ax.scatter(x, y, s=3.2, alpha=0.22, color=color, edgecolors="none", rasterized=True)
        if r2 > 0.8:
            xs = np.linspace(max(x_min, x.min()), min(x_max, x.max()), 50)
            ax.plot(xs, slope * xs + intercept, linestyle="--", linewidth=1.1, color="#111111", alpha=0.85)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(color=GRID_COLOR, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(SPINE_COLOR)
        ax.tick_params(axis="both", colors=DARK_TEXT, labelsize=7.5)

        # Clean two-line title using text so regime label is color-coded with crisp contrast
        ax.text(
            0.5, 1.15,
            f"{MONTH_ABBR[m_num]} 2025  |  R\u00b2 = {r2:.3f}",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.6, fontweight="bold", color=DARK_TEXT,
        )
        ax.text(
            0.5, 1.03,
            label,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=color,
        )

        if col == 0:
            ax.set_ylabel("quote_signal", fontsize=8.5, color=DARK_TEXT)
        else:
            ax.set_yticklabels([])
        if row == 1:
            ax.set_xlabel("posted_rate / distance ($/mi)", fontsize=7.9, color=DARK_TEXT)
        else:
            ax.set_xticklabels([])

        train_stats.append({
            "month": f"2025-{m_num:02d}",
            "n_clean": int(len(sub)),
            "r2": float(r2),
            "slope": float(slope),
            "intercept": float(intercept),
            "regime": label,
        })

    # Subtle separator line between training 2x5 grid and validation strip
    sep_y = 0.312
    fig.add_artist(plt.Line2D([0.055, 0.98], [sep_y, sep_y], color="#C4D0D4", linewidth=1.0, transform=fig.transFigure))
    fig.text(
        0.517, sep_y - 0.015,
        "Validation Set (no target labels available): quote_signal vs. distance",
        ha="center", va="top", fontsize=10.2, fontweight="bold", color=DARK_TEXT,
    )

    # Bottom strip: Nov and Dec of validation.csv
    gs_val = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :], wspace=0.14)
    val_stats: List[Dict[str, Any]] = []
    d_min = float(np.floor(raw_val["distance"].min() / 100) * 100)
    d_max = float(np.ceil(raw_val["distance"].max() / 100) * 100)

    for v_idx, m_num in enumerate([11, 12]):
        ax = fig.add_subplot(gs_val[0, v_idx])
        ax.set_facecolor("white")
        sub = raw_val.loc[raw_val["date"].dt.month == m_num]
        xd = sub["distance"].to_numpy(dtype=float)
        yq = sub["quote_signal"].to_numpy(dtype=float)
        corr_d = float(np.corrcoef(xd, yq)[0, 1])
        corr_ld = float(np.corrcoef(np.log(np.clip(xd, 1.0, None)), yq)[0, 1])
        qs_std = float(np.std(yq))

        ax.scatter(xd, yq, s=3.8, alpha=0.20, color=TEAL, edgecolors="none", rasterized=True)
        # Flat mean reference line
        ax.axhline(float(np.mean(yq)), color="#111111", linestyle="--", linewidth=1.0, alpha=0.75)

        ax.set_xlim(d_min, d_max)
        ax.set_ylim(y_min, y_max)
        ax.grid(color=GRID_COLOR, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(SPINE_COLOR)
        ax.tick_params(axis="both", colors=DARK_TEXT, labelsize=8.0)

        ax.set_title(
            f"{MONTH_ABBR[m_num]} 2025 (validation, n={len(sub):,})  |  r(qs, dist) = {corr_d:+.3f}  |  std = {qs_std:.3f}",
            fontsize=8.8, fontweight="bold", color=DARK_TEXT, pad=6,
        )
        ax.set_xlabel("distance (miles)", fontsize=8.5, color=DARK_TEXT)
        if v_idx == 0:
            ax.set_ylabel("quote_signal", fontsize=8.5, color=DARK_TEXT)
        else:
            ax.set_yticklabels([])

        val_stats.append({
            "month": f"2025-{m_num:02d}",
            "n": int(len(sub)),
            "corr_qs_distance": corr_d,
            "corr_qs_log_distance": corr_ld,
            "qs_mean": float(np.mean(yq)),
            "qs_std": qs_std,
        })

    # Overall title & required caption
    fig.suptitle(
        "The quote_signal Regime-Switching Trap Across All 12 Months of 2025",
        x=0.517, y=0.968, fontsize=14.2, fontweight="bold", color=DARK_TEXT,
    )
    fig.text(
        0.517, 0.928,
        "Training panels (Jan\u2013Oct) show clean loads only (|OOF Huber residual| \u2264 0.5). Same y-axis scale across every panel.",
        ha="center", va="center", fontsize=9.4, color=SUB_TEXT,
    )
    fig.text(
        0.517, 0.024,
        "Where the feature is informative in training, it is leaking the target; in validation it is noise.",
        ha="center", va="center", fontsize=10.0, style="italic", color=DARK_TEXT,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", transparent=False, dpi=180)
    plt.close(fig)
    return {"train_months": train_stats, "val_months": val_stats}


def make_error_by_fold(metrics: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    """Create side-by-side grouped bar chart of per-fold ALL and CLEAN MAE ($)."""
    by_name = {r["model"]: r for r in metrics["model_comparison"]}
    b_lane = by_name["Baseline_LaneEq_Median"]
    b_rpm = by_name["Baseline_PerMile_Bucket"]
    blend = by_name["Blend_LGBM_XGB_Huber"]
    nested = metrics["nested_october_check"]

    fold_names = ["F1_Aug", "F2_Sep", "F3_Oct"]
    x_labels = ["F1_Aug\n(Aug 2025)", "F2_Sep\n(Sep 2025)", "F3_Oct\n(Oct 2025)", "Mean\n(Aug\u2013Oct)"]

    def _vals(entry: Dict[str, Any], view: str) -> List[float]:
        fm = {f["name"]: f[view]["mae"] for f in entry["folds"]}
        return [fm[fn] for fn in fold_names] + [entry["summary"][view]["mae"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=180, facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.20, wspace=0.17)

    bar_w = 0.195
    xs = np.array([0.0, 1.0, 2.08, 3.16], dtype=float)
    offsets_3 = [-bar_w * 1.05, 0.0, bar_w * 1.05]
    offsets_4 = [-bar_w * 1.68, -bar_w * 0.56, bar_w * 0.56, bar_w * 1.68]

    views = [
        ("all", "ALL Rows MAE ($) \u2014 incl. corrupted labels"),
        ("clean", "CLEAN Rows MAE ($) \u2014 |OOF residual| \u2264 0.5"),
    ]

    for ax, (view, panel_title) in zip(axes, views):
        ax.set_facecolor("white")
        v_lane = _vals(b_lane, view)
        v_rpm = _vals(b_rpm, view)
        v_blend = _vals(blend, view)
        v_nested = float(nested[view]["mae"])

        for i in range(4):
            offs = offsets_4 if i == 2 else offsets_3
            x0 = xs[i]
            b1 = ax.bar(x0 + offs[0], v_lane[i], width=bar_w, color=SLATE, edgecolor="white", linewidth=0.6)
            b2 = ax.bar(x0 + offs[1], v_rpm[i], width=bar_w, color=CORAL, edgecolor="white", linewidth=0.6)
            b3 = ax.bar(x0 + offs[2], v_blend[i], width=bar_w, color=PRIMARY, edgecolor="white", linewidth=0.6)

            for bar, val, txt_col in [(b1, v_lane[i], DARK_TEXT), (b2, v_rpm[i], DARK_TEXT), (b3, v_blend[i], PRIMARY)]:
                ax.text(
                    bar[0].get_x() + bar[0].get_width() / 2.0,
                    val + max(v_lane) * 0.015,
                    f"${val:.1f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=txt_col,
                    parse_math=False,
                )

            if i == 2:
                b4 = ax.bar(
                    x0 + offs[3], v_nested, width=bar_w,
                    color=AMBER, edgecolor="#7A5000", linewidth=0.8, hatch="///",
                )
                ax.text(
                    b4[0].get_x() + b4[0].get_width() / 2.0 + 0.015,
                    v_nested + max(v_lane) * 0.015,
                    f"${v_nested:.1f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#7A5000",
                    parse_math=False,
                )

        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=8.8, color=DARK_TEXT)
        ax.set_ylabel("Mean Absolute Error ($)", fontsize=9.2, color=DARK_TEXT)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
        y_top = max(v_lane) * 1.17
        ax.set_ylim(0, y_top)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(SPINE_COLOR)
        ax.tick_params(axis="y", colors=DARK_TEXT, labelsize=8.4)

    legend_handles = [
        Patch(facecolor=SLATE, edgecolor="white", label="Baseline: Lane+Equip Median"),
        Patch(facecolor=CORAL, edgecolor="white", label="Baseline: Per-Mile Bucket Median"),
        Patch(facecolor=PRIMARY, edgecolor="white", label="Final Blend (LGBM + XGB + Huber)"),
        Patch(facecolor=AMBER, edgecolor="#7A5000", hatch="///", label="Nested Oct Check (Jan\u2013Sep tuned only)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.055),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#C4D0D4",
        fontsize=8.2,
        labelcolor=DARK_TEXT,
    )

    fig.suptitle(
        "Forward-Chaining MAE by Fold: Final Blend vs. Baselines & Nested October Check",
        x=0.52, y=0.94, fontsize=13.5, fontweight="bold", color=DARK_TEXT,
    )
    fig.text(
        0.52, 0.885,
        f"Nested Oct gap vs. in-CV Blend on F3_Oct: +${nested['gap_all_mae']:.2f} ALL MAE, +${nested['gap_clean_mae']:.2f} CLEAN MAE.",
        ha="center", va="center", fontsize=9.2, color=SUB_TEXT,
        parse_math=False,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", transparent=False, dpi=180)
    plt.close(fig)
    return {
        "nested_gap_all_mae": float(nested["gap_all_mae"]),
        "nested_gap_clean_mae": float(nested["gap_clean_mae"]),
    }


def compute_dec31_qend_ramp_effect(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
    raw_dec: pd.DataFrame,
    metrics: Dict[str, Any],
) -> Dict[str, float]:
    """Read-only measurement of switching qend_ramp=0 on Dec 31 for the final blend."""
    w_med = fit_weight_median(raw_train)
    tr_clean = clean_frame(raw_train, weight_impute_median=w_med)
    mi_global = float(tr_clean["market_index_clean"].median())
    is_out, _ = detect_oof_outliers(tr_clean, threshold=0.5)
    keep = ~is_out
    y_log = np.log(tr_clean[TARGET_COL].to_numpy(dtype=float))

    fe = FoldFeatureEngineer(
        drop_quote_signal=True, include_qend=True, include_trend=True, random_state=RANDOM_SEED
    )
    X_tr = fe.fit_transform(tr_clean, y_log)

    lgb_params = metrics["tuning"]["lightgbm_hybrid"]["best_params"]
    xgb_params = metrics["tuning"]["xgboost_hybrid"]["best_params"]
    bw = metrics["selected_model"]["blend_weights"]

    lgb_m = DetrendedGBDT("lightgbm", "l2", "linear_base", params=lgb_params, random_state=RANDOM_SEED).fit(
        X_tr.iloc[keep], y_log[keep]
    )
    xgb_m = DetrendedGBDT("xgboost", "l2", "linear_base", params=xgb_params, random_state=RANDOM_SEED).fit(
        X_tr.iloc[keep], y_log[keep]
    )
    hub_m = LogLinearModel("huber", alpha=0.1, use_extended_features=True).fit(
        X_tr.iloc[keep], y_log[keep]
    )

    coords = fit_city_coords(raw_train)
    dec_enr = enrich_december_inputs(raw_dec, raw_val, coords, mode="val_daily")
    dec_clean = clean_frame(dec_enr, weight_impute_median=w_med, global_mi_fallback=mi_global)
    X_dec_on = fe.transform(dec_clean)
    X_dec_off = X_dec_on.copy()
    X_dec_off["qend_ramp"] = 0.0
    X_dec_off["is_qend_month"] = 0.0

    def _pred(X_mat: pd.DataFrame) -> np.ndarray:
        lp = (
            bw["LGBM_Hybrid_L2_Clean_Tuned"] * lgb_m.predict_log(X_mat)
            + bw["XGB_Hybrid_L2_Clean_Tuned"] * xgb_m.predict_log(X_mat)
            + bw["Huber_OutliersRemoved"] * hub_m.predict_log(X_mat)
        )
        return np.clip(np.exp(lp), 1.0, None)

    di_idx = lgb_m.base_cols_.index("day_idx")
    base_day_coef = float(lgb_m.base_model_.coef_[di_idx] / lgb_m.base_scaler_.scale_[di_idx])
    base_trend_61d_pct = float(100.0 * (np.exp(61.0 * base_day_coef) - 1.0))

    p_on = _pred(X_dec_on)
    p_off = _pred(X_dec_off)
    delta_31 = float(p_on[-1] - p_off[-1])
    pct_31 = float(100.0 * (p_on[-1] / p_off[-1] - 1.0))
    return {
        "dec31_ramp_on": float(p_on[-1]),
        "dec31_ramp_off": float(p_off[-1]),
        "dec31_delta_dollar": delta_31,
        "dec31_delta_pct": pct_31,
        "dec1_ramp_on": float(p_on[0]),
        "dec1_ramp_off": float(p_off[0]),
        "huber_base_day_idx_coef": base_day_coef,
        "huber_base_trend_oct31_dec31_pct": base_trend_61d_pct,
    }


def generate_readme_figures(
    data_dir: Path | str = "data",
    metrics_path: Path | str = "reports/metrics.json",
    figures_dir: Path | str = "reports/figures",
    print_summary: bool = True,
) -> Dict[str, Any]:
    """Regenerate both README figures deterministically from data/ and metrics.json."""
    raw = load_raw_data(data_dir)
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    qs_path = fig_dir / "quote_signal_trap.png"
    err_path = fig_dir / "error_by_fold.png"

    qs_stats = make_quote_signal_trap(raw["train"], raw["validation"], qs_path)
    err_stats = make_error_by_fold(metrics, err_path)
    ramp_stats = compute_dec31_qend_ramp_effect(raw["train"], raw["validation"], raw["december"], metrics)

    # Fold date ranges & exact row counts for README table
    fold_info = []
    tr = raw["train"]
    for f in FORWARD_FOLDS:
        tr_mask = tr["date"] <= pd.Timestamp(f.train_end)
        va_mask = (tr["date"] >= pd.Timestamp(f.val_start)) & (tr["date"] <= pd.Timestamp(f.val_end))
        fold_info.append({
            "name": f.name,
            "train_range": f"{tr.loc[tr_mask, 'date'].min().strftime('%Y-%m-%d')}..{f.train_end}",
            "train_n": int(tr_mask.sum()),
            "val_range": f"{f.val_start}..{f.val_end}",
            "val_n": int(va_mask.sum()),
        })

    # Dec 31 linear trend (day_idx) relative to Oct 31 (61 days) from BOTH components:
    # 1) EDA diagnostic Ridge (src/eda.py, stored in metrics.json)
    eda_day_coef = float(metrics["eda"]["temporal_and_geo_structure"]["day_idx_coef_per_day"])
    eda_trend_oct31_dec31_pct = float(100.0 * (np.exp(61.0 * eda_day_coef) - 1.0))
    # 2) Final model Huber linear base (DetrendedGBDT._fit_base, src/models.py)
    huber_day_coef = float(ramp_stats["huber_base_day_idx_coef"])
    huber_trend_oct31_dec31_pct = float(ramp_stats["huber_base_trend_oct31_dec31_pct"])

    summary = {
        "quote_signal_trap_path": str(qs_path),
        "error_by_fold_path": str(err_path),
        "quote_signal_trap": qs_stats,
        "error_by_fold": err_stats,
        "dec31_qend_ramp_effect": ramp_stats,
        "eda_ridge_day_idx_coef": eda_day_coef,
        "eda_ridge_trend_oct31_to_dec31_pct": eda_trend_oct31_dec31_pct,
        "huber_base_day_idx_coef": huber_day_coef,
        "huber_base_trend_oct31_to_dec31_pct": huber_trend_oct31_dec31_pct,
        "folds": fold_info,
    }

    if print_summary:
        print("=== README FIGURES GENERATED ===")
        print(f"Saved: {qs_path}")
        print(f"Saved: {err_path}")
        print("\n--- quote_signal_trap (train clean rows) ---")
        for row in qs_stats["train_months"]:
            print(f"  {row['month']}: n={row['n_clean']}, R2={row['r2']:.4f}, slope={row['slope']:.4f}, intercept={row['intercept']:.4f}, regime='{row['regime']}'")
        print("--- quote_signal_trap (validation rows, no label) ---")
        for row in qs_stats["val_months"]:
            print(f"  {row['month']}: n={row['n']}, r(qs,dist)={row['corr_qs_distance']:+.4f}, r(qs,log_dist)={row['corr_qs_log_distance']:+.4f}, std={row['qs_std']:.4f}")
        print("\n--- Forward fold date ranges & row counts ---")
        for fi in fold_info:
            print(f"  {fi['name']}: train {fi['train_range']} (n={fi['train_n']:,}) -> val {fi['val_range']} (n={fi['val_n']:,})")
        print("\n--- Dec 31 qend_ramp effect (read-only final-blend eval) ---")
        print(
            f"  Dec 31 ramp ON=${ramp_stats['dec31_ramp_on']:.2f}, "
            f"OFF=${ramp_stats['dec31_ramp_off']:.2f}, "
            f"delta=${ramp_stats['dec31_delta_dollar']:.2f} ({ramp_stats['dec31_delta_pct']:+.2f}%)"
        )
        print(f"  Dec 1 ramp ON=${ramp_stats['dec1_ramp_on']:.2f}, OFF=${ramp_stats['dec1_ramp_off']:.2f}")
        print(
            f"  Final model Huber linear base day_idx trend (DetrendedGBDT._fit_base, Oct 31 -> Dec 31, 61d): "
            f"+{huber_trend_oct31_dec31_pct:.2f}% (coef={huber_day_coef:.8f}/day)"
        )
        print(
            f"  EDA diagnostic Ridge day_idx trend (src/eda.py, Oct 31 -> Dec 31, 61d): "
            f"+{eda_trend_oct31_dec31_pct:.2f}% (coef={eda_day_coef:.8f}/day)"
        )
    return summary


if __name__ == "__main__":
    generate_readme_figures()
