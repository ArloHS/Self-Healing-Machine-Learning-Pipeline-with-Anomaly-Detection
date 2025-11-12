#!/usr/bin/env python3
"""
concept_drift.py — lenient version with fixed severity logic
Detects and logs concept drift with more sensitive thresholds.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from scipy.stats import ks_2samp, ttest_ind
from sklearn.metrics import mean_absolute_error
from datetime import datetime


# ---------------------------------------------------------------------
# Core Tests
# ---------------------------------------------------------------------
def _adf_test(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test for stationarity."""
    series = series.dropna().astype(float)
    if len(series) < 10 or series.nunique() < 3:  # ⚙️ lenient guard
        return {"adf_stat": np.nan, "p_value": np.nan, "is_stationary": False}
    try:
        stat, pval, _, _, crit, _ = adfuller(series, autolag="AIC")
        return {
            "adf_stat": stat,
            "p_value": pval,
            "is_stationary": pval < 0.05,
            "critical_values": crit,
        }
    except Exception as e:
        print(f"⚠️ ADF failed: {e}")
        return {"adf_stat": np.nan, "p_value": np.nan, "is_stationary": False}


def _compute_mae_stats(baseline, recent):
    """Compute MAE, residual stats, and detect significant change in either direction."""
    b_mae = mean_absolute_error(baseline["demand"], baseline["predicted_demand"])
    r_mae = mean_absolute_error(recent["demand"], recent["predicted_demand"])
    resid_b = baseline["demand"] - baseline["predicted_demand"]
    resid_r = recent["demand"] - recent["predicted_demand"]

    stats_b = resid_b.describe()
    stats_r = resid_r.describe()

    b_std = resid_b.std()
    r_std = resid_r.std()

    # ⚙️ lenient threshold: 1.5σ instead of 2σ
    threshold_up = b_mae + 1.5 * b_std
    threshold_down = max(0, b_mae - 1.5 * b_std)
    drift_flag = (r_mae > threshold_up) or (r_mae < threshold_down)

    pct_change = ((r_mae - b_mae) / b_mae * 100) if b_mae > 0 else 0

    # ⚙️ lenient t-test: p < 0.1 counts as significant
    t_stat, p_val = ttest_ind(np.abs(resid_b), np.abs(resid_r), equal_var=False)
    signif = p_val < 0.1

    # ✅ FIXED: Severity based on actual magnitude, not just threshold breach
    severity = (
        "low" if abs(pct_change) < 10 else
        "medium" if abs(pct_change) < 20 else
        "high"
    )

    direction = "worse" if pct_change > 0 else "better" if pct_change < 0 else "stable"

    return {
        "baseline_mae": b_mae,
        "recent_mae": r_mae,
        "mae_change_pct": pct_change,
        "baseline_std": b_std,
        "recent_std": r_std,
        "mae_thresholds": (threshold_down, threshold_up),
        "mae_drift_flag": drift_flag,
        "t_stat": t_stat,
        "t_p_value": p_val,
        "statistically_significant": signif,
        "severity": severity,
        "direction": direction,
        "resid_baseline_stats": stats_b.to_dict(),
        "resid_recent_stats": stats_r.to_dict(),
    }


# ---------------------------------------------------------------------
# Main Function
# ---------------------------------------------------------------------
def run_drift_from_csv(path: str = "DemandDifference.csv"):
    print("\n🔍 Running enhanced concept drift check (lenient mode)…")
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise KeyError("CSV must have a 'date' column.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    df = df.sort_values("date")

    if len(df) < 10:
        print("❌ Not enough samples for drift detection.")
        return None

    recent = df.tail(14).head(10)  # ⚙️ use slightly larger baseline
    baseline = df.tail(4)              # ⚙️ larger recent window

    # --- MAE Stats ---
    mae_info = _compute_mae_stats(baseline, recent)
    print(f"\n📊 MAE:")
    print(f"   • Baseline = {mae_info['baseline_mae']:.3f} ± {mae_info['baseline_std']:.3f}")
    print(f"   • Recent   = {mae_info['recent_mae']:.3f} ± {mae_info['recent_std']:.3f}")
    print(f"   • Δ = {mae_info['mae_change_pct']:.2f}% ({mae_info['direction']})")
    print(f"   • Thresholds = {mae_info['mae_thresholds']}")
    print(f"   • T-test p={mae_info['t_p_value']:.4f} (significant={mae_info['statistically_significant']})")

    resid_b = baseline["demand"] - baseline["predicted_demand"]
    resid_r = recent["demand"] - recent["predicted_demand"]

    adf_b = _adf_test(resid_b)
    adf_r = _adf_test(resid_r)

    # ⚙️ lenient ADF logic: treat missing + valid as potential drift
    if np.isnan(adf_b["p_value"]) or np.isnan(adf_r["p_value"]):
        adf_drift = True
    else:
        adf_drift = adf_b["is_stationary"] != adf_r["is_stationary"]

    # ⚙️ lenient KS test: use 0.1 cutoff
    ks_stat, ks_p = ks_2samp(resid_b, resid_r)
    ks_drift = ks_p < 0.1

    print("\n🧪 Stationarity (ADF):")
    print(f"   • Baseline: stat={adf_b['adf_stat']:.3f}, p={adf_b['p_value']:.4f}, stationary={adf_b['is_stationary']}")
    print(f"   • Recent:   stat={adf_r['adf_stat']:.3f}, p={adf_r['p_value']:.4f}, stationary={adf_r['is_stationary']}")

    print("\n📈 Distribution (KS):")
    print(f"   • KS statistic={ks_stat:.3f}, p={ks_p:.4f}, drift={ks_drift}")

    overall = (
        mae_info["mae_drift_flag"]
        or mae_info["statistically_significant"]
        or adf_drift
        or ks_drift
    )

    print("\n🎯 Overall Drift Decision:")
    print(f"   • Drift Detected: {overall}")
    print(f"   • Severity: {mae_info['severity']}")
    print("-------------------------------------------------------")

    meta = {
        "timestamp": datetime.utcnow().isoformat(),
        "n_baseline": len(baseline),
        "n_recent": len(recent),
        "overall_concept_drift": overall,
        "severity": mae_info["severity"],
        "direction": mae_info["direction"],

        **{k: v for k, v in mae_info.items() if k not in ["resid_baseline_stats", "resid_recent_stats"]},
        "resid_baseline_summary": mae_info["resid_baseline_stats"],
        "resid_recent_summary": mae_info["resid_recent_stats"],
        "adf_baseline": adf_b,
        "adf_recent": adf_r,
        "ks_statistic": ks_stat,
        "ks_p_value": ks_p,
        "ks_drift": ks_drift,
        "adf_drift": adf_drift,
    }
    return meta


if __name__ == "__main__":
    result = run_drift_from_csv()
    print("\n=== Full Drift Summary ===")
    for k, v in result.items():
        print(f"{k}: {v}")