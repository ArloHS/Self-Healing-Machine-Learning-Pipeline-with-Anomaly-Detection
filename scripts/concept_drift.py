#!/usr/bin/env python3
"""
concept_drift.py — temporal concept drift detector (ADF-based, Airflow-compatible)

Purpose:
Detects concept drift by testing whether key target or feature series
(e.g., demand, revenue, etc.) remain stationary over time.
"""

import argparse
import os
import json
from datetime import datetime
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from scipy.stats import ks_2samp, ttest_ind
from sklearn.metrics import mean_absolute_error #type: ignore
from sqlalchemy import create_engine #type: ignore

# Import compatible helpers from data_drift.py
from data_drift import (
    normalize_columns,
    build_features,
    robust_clip_numeric,
    make_windows_sliding,
    WindowSpec,
)

# Concept drift core

def adf_test(series):
    """
    Run Augmented Dickey-Fuller test on a numeric time series.
    Returns dict with test statistic, p-value, and drift flag.
    
    Null hypothesis: Series has a unit root (non-stationary).
    - Low p-value (< 0.05): Reject H0, which means the series is stationary
    - High p-value (>= 0.05): Fail to reject, which means the series is non-stationary (has drift)
    """
    series = series.dropna().astype(float)
    if len(series) < 20:
        return {"adf_stat": np.nan, "p_value": np.nan, "is_stationary": False}
    try:
        result = adfuller(series, autolag="AIC")
        stat, pval = result[0], result[1]
        is_stationary = pval < 0.05  # Low p-value means stationary
        return {"adf_stat": stat, "p_value": pval, "is_stationary": is_stationary}
    except Exception as e:
        print(f"Warning: ADF test failed: {e}")
        return {"adf_stat": np.nan, "p_value": np.nan, "is_stationary": False}


def compute_mae(baseline, recent):
    """
    Compute MAE for baseline and recent windows, and compare with dynamic threshold.
    Includes statistical significance test.
    
    Returns:
        baseline_mae: Mean absolute error on baseline window
        recent_mae: Mean absolute error on recent window
        drift_info: Dict with drift flag, threshold, severity, and statistical significance
    """
    baseline_mae = mean_absolute_error(baseline['demand'], baseline['predicted_demand'])
    recent_mae = mean_absolute_error(recent['demand'], recent['predicted_demand'])
    
    # Dynamic threshold: baseline mean + 1.5 std deviations
    baseline_residuals = baseline['demand'] - baseline['predicted_demand']
    recent_residuals = recent['demand'] - recent['predicted_demand']
    std_baseline = baseline_residuals.std()
    threshold = baseline_mae + 1.5 * std_baseline
    
    # Calculate drift severity
    mae_increase_pct = ((recent_mae - baseline_mae) / baseline_mae * 100) if baseline_mae > 0 else 0
    
    drift_flag = recent_mae > threshold
    
    # Statistical significance test: t-test on absolute residuals
    t_stat, p_val = ttest_ind(np.abs(baseline_residuals), np.abs(recent_residuals))
    statistically_significant = p_val < 0.05
    
    # Determine severity
    if not drift_flag:
        severity = "none"
    elif mae_increase_pct < 10:
        severity = "low"
    elif mae_increase_pct < 25:
        severity = "medium"
    else:
        severity = "high"
    
    return baseline_mae, recent_mae, {
        "mae_drift_flag": drift_flag,
        "threshold": threshold,
        "mae_increase_pct": mae_increase_pct,
        "severity": severity,
        "t_statistic": t_stat,
        "p_value": p_val,
        "statistically_significant": statistically_significant
    }


def calculate_adaptive_windows(df, requested_baseline_days, requested_recent_days, requested_min_samples):
    """
    Calculate adaptive window sizes based on available data.
    
    Strategy:
    - If < 7 days: Skip detection (not meaningful)
    - If < 42 days: Scale windows proportionally
    - If >= 42 days: Use requested settings
    
    Returns:
        WindowSpec with adjusted parameters
        Message explaining the adjustment
    """
    date_min = df['date'].min()
    date_max = df['date'].max()
    total_days = (date_max - date_min).days + 1
    
    if total_days < 7:
        return None, f"Insufficient data: only {total_days} days available (need at least 7 days for meaningful drift detection)"
    
    if total_days >= 42:
        # Enough data - use requested settings
        return WindowSpec(
            recent_days=requested_recent_days,
            baseline_days=requested_baseline_days,
            lambda_decay=3.0,
            yoy_weight=0.5,
            min_samples=requested_min_samples
        ), f"Using requested window settings (sufficient data: {total_days} days)"
    
    # Scale windows proportionally for limited data
    scale_factor = total_days / 42.0
    adjusted_baseline = max(int(requested_baseline_days * scale_factor), 3)
    adjusted_recent = max(int(requested_recent_days * scale_factor), 2)
    adjusted_min_samples = max(int(requested_min_samples * scale_factor), 20)
    
    return WindowSpec(
        recent_days=adjusted_recent,
        baseline_days=adjusted_baseline,
        lambda_decay=3.0,
        yoy_weight=0.5,
        min_samples=adjusted_min_samples
    ), f"Scaled windows for {total_days} days: baseline={adjusted_baseline}d, recent={adjusted_recent}d, min_samples={adjusted_min_samples}"


def run_concept_drift(df, spec, target):
    """
    Run concept drift detection between baseline and recent windows.
    
    Detection methods:
    1. MAE comparison (PRIMARY SIGNAL) - performance degradation with statistical test
    2. ADF test on residuals - stationarity change detection
    3. KS test on residuals - distribution shift in errors
    """
    print("\nConcept Drift Detection\n")
    
    if df.empty:
        print("No data in table. Assuming no drift.")
        report = pd.DataFrame([{
            "window": "baseline", 
            "adf_stat": np.nan, 
            "p_value": np.nan, 
            "is_stationary": False
        }, {
            "window": "recent", 
            "adf_stat": np.nan, 
            "p_value": np.nan, 
            "is_stationary": False
        }])
        meta = dict(
            target=target,
            n_baseline=0,
            n_recent=0,
            baseline_mae=np.nan,
            recent_mae=np.nan,
            mae_threshold=np.nan,
            mae_drift_flag=False,
            mae_increase_pct=np.nan,
            mae_statistically_significant=False,
            severity="none",
            ks_stat=np.nan,
            ks_p_value=np.nan,
            ks_drift_flag=False,
            adf_drift_flag=False,
            primary_drift=False,
            secondary_drift=False,
            overall_concept_drift=False,
            message="No data in table"
        )
        return report, meta

    print(f"Loading data from DemandDifference table...")
    df = normalize_columns(df)
    
    if "date" not in df.columns:
        raise KeyError("No 'date' column found. Expected one of: date/Date/timestamp/etc.")
    
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = build_features(df)
    
    print(f"   Total records: {len(df)}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Calculate data span
    total_days = (df['date'].max() - df['date'].min()).days + 1
    print(f"   Data span: {total_days} days")

    required_cols = [target, 'predicted_demand']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in columns: {list(df.columns)}")

    df = robust_clip_numeric(df, required_cols)

    # Adaptive window calculation
    print(f"\nCalculating adaptive windows...")
    print(f"   Requested: baseline={spec.baseline_days}d, recent={spec.recent_days}d, min_samples={spec.min_samples}")
    
    adaptive_spec, adjustment_msg = calculate_adaptive_windows(
        df, 
        spec.baseline_days, 
        spec.recent_days, 
        spec.min_samples
    )
    
    if adaptive_spec is None:
        # Not enough data - skip detection
        print(f"{adjustment_msg}")
        report = pd.DataFrame([{
            "window": "baseline", 
            "adf_stat": np.nan, 
            "p_value": np.nan, 
            "is_stationary": False
        }, {
            "window": "recent", 
            "adf_stat": np.nan, 
            "p_value": np.nan, 
            "is_stationary": False
        }])
        meta = dict(
            target=target,
            n_baseline=0,
            n_recent=0,
            baseline_mae=np.nan,
            recent_mae=np.nan,
            mae_threshold=np.nan,
            mae_drift_flag=False,
            mae_increase_pct=np.nan,
            mae_statistically_significant=False,
            severity="none",
            ks_stat=np.nan,
            ks_p_value=np.nan,
            ks_drift_flag=False,
            adf_drift_flag=False,
            primary_drift=False,
            secondary_drift=False,
            overall_concept_drift=False,
            message=adjustment_msg,
            total_days_available=total_days
        )
        return report, meta
    
    print(f"{adjustment_msg}")
    # Use adaptive spec instead
    spec = adaptive_spec

    print(f"\nCreating time windows...")
    print(f"   Baseline window: {spec.baseline_days} days")
    print(f"   Recent window: {spec.recent_days} days")
    print(f"   Minimum samples required: {spec.min_samples}")
    
    baseline, _, recent, _, meta = make_windows_sliding(df, spec)

    # Handle insufficient samples
    if len(baseline) < spec.min_samples or len(recent) < spec.min_samples:
        print(f"\nWARNING: Not enough samples!")
        print(f"   Baseline: {len(baseline)} samples (need {spec.min_samples})")
        print(f"   Recent: {len(recent)} samples (need {spec.min_samples})")
        print(f"   Skipping drift detection, assuming no drift")
        
        report = pd.DataFrame([{
            "window": "baseline", 
            "adf_stat": np.nan, 
            "p_value": np.nan, 
            "is_stationary": False
        }, {
            "window": "recent", 
            "adf_stat": np.nan, 
            "p_value": np.nan, 
            "is_stationary": False
        }])
        total_days = (df['date'].max() - df['date'].min()).days + 1
        meta.update(dict(
            target=target,
            n_baseline=int(len(baseline)),
            n_recent=int(len(recent)),
            baseline_mae=np.nan,
            recent_mae=np.nan,
            mae_threshold=np.nan,
            mae_drift_flag=False,
            mae_increase_pct=np.nan,
            mae_statistically_significant=False,
            severity="none",
            ks_stat=np.nan,
            ks_p_value=np.nan,
            ks_drift_flag=False,
            adf_drift_flag=False,
            primary_drift=False,
            secondary_drift=False,
            overall_concept_drift=False,
            message="Not enough samples",
            total_days_available=total_days,
            window_adjustment="insufficient_samples"
        ))
        return report, meta

    print(f"\nWindow creation successful!")
    print(f"   Baseline: {len(baseline)} samples from {baseline['date'].min()} to {baseline['date'].max()}")
    print(f"   Recent: {len(recent)} samples from {recent['date'].min()} to {recent['date'].max()}")

    # Sort by date for time-series continuity
    baseline = baseline.sort_values("date")
    recent = recent.sort_values("date")

    # Calculate residuals
    baseline_residuals = baseline[target] - baseline['predicted_demand']
    recent_residuals = recent[target] - recent['predicted_demand']
    
    print(f"\nComputing residuals...")
    print(f"   Baseline residuals: mean={baseline_residuals.mean():.2f}, std={baseline_residuals.std():.2f}")
    print(f"   Recent residuals: mean={recent_residuals.mean():.2f}, std={recent_residuals.std():.2f}")
    
    # Test 1: MAE Performance Check
    print(f"\nTest 1: Mean Absolute Error (MAE) - PRIMARY SIGNAL")
    print(f"   Comparing prediction accuracy between windows...")
    
    baseline_mae, recent_mae, mae_info = compute_mae(baseline, recent)
    
    print(f"   Baseline MAE: {baseline_mae:.2f}")
    print(f"   Recent MAE: {recent_mae:.2f}")
    print(f"   Threshold (baseline + 2 * standard deviation of residuals): {mae_info['threshold']:.2f}")
    print(f"   MAE increase: {mae_info['mae_increase_pct']:.1f}%")
    print(f"   Statistical significance: p={mae_info['p_value']:.4f} means {'Significant' if mae_info['statistically_significant'] else 'Not significant'}")
    
    primary_drift = mae_info['mae_drift_flag'] and mae_info['statistically_significant']
    
    if primary_drift:
        print(f"   PRIMARY DRIFT DETECTED! Performance degraded significantly (Severity: {mae_info['severity'].upper()})")
    elif mae_info['mae_drift_flag']:
        print(f"   MAE threshold exceeded but NOT statistically significant (likely noise)")
    else:
        print(f"   MAE Result: Performance stable, which mean no drift was detected")
    
    # Test 2: ADF Test on Residuals
    print(f"\nTest 2: Augmented Dickey-Fuller (ADF) - SECONDARY SIGNAL")
    print(f"   Testing if stationarity changed between windows...")
    
    results = []
    for subset_name, residuals in [("baseline", baseline_residuals), ("recent", recent_residuals)]:
        test_res = adf_test(residuals)
        results.append({
            "window": subset_name,
            "adf_stat": test_res["adf_stat"],
            "p_value": test_res["p_value"],
            "is_stationary": test_res["is_stationary"]
        })
        
        status = "Stationary" if test_res["is_stationary"] else "Non-stationary"
        print(f"   {subset_name.capitalize()}: ADF={test_res['adf_stat']:.4f}, p={test_res['p_value']:.4f}, which means it is {status}")

    baseline_stationary = results[0]["is_stationary"]
    recent_stationary = results[1]["is_stationary"]
    
    # FIXED: Only flag if stationarity CHANGED between windows
    adf_drift_flag = baseline_stationary != recent_stationary
    
    if adf_drift_flag:
        if baseline_stationary and not recent_stationary:
            print(f"   ADF Result: Recent became non-stationary, which means there is a drift signal")
        elif not baseline_stationary and recent_stationary:
            print(f"   ADF Result: Recent became stationary (improvement), which means there is a drift signal")
    else:
        print(f"   ADF Result: No change in stationarity, which means there is no drift")

    # Test 3: KS Test on Residuals
    print(f"\nTest 3: Kolmogorov-Smirnov (KS) - SECONDARY SIGNAL")
    print(f"   Testing if residual distributions have shifted...")
    
    # FIXED: Run KS on residuals instead of predictions
    ks_stat, ks_pval = ks_2samp(baseline_residuals, recent_residuals)
    ks_drift_flag = ks_pval < 0.05
    
    print(f"   KS statistic: {ks_stat:.4f}")
    print(f"   p-value: {ks_pval:.4f}")
    
    if ks_drift_flag:
        print(f"   KS Result: Residual distributions differ significantly, which means there is a drift signal")
    else:
        print(f"   KS Result: Residual distributions similar, which means there is no drift")

    # Overall Assessment with Hierarchy
    secondary_drift = adf_drift_flag or ks_drift_flag
    
    # Overall drift if: PRIMARY signal OR (SECONDARY signals + some performance change)
    overall_concept_drift = primary_drift or (secondary_drift and mae_info['severity'] != 'none')
    
    print(f"OVERALL CONCEPT DRIFT ASSESSMENT")
    print(f"   PRIMARY Signal (MAE): {'DRIFT' if primary_drift else 'OK'} (Severity: {mae_info['severity']})")
    print(f"   SECONDARY Signals:")
    print(f"     - ADF Test: {'DRIFT' if adf_drift_flag else 'OK'}")
    print(f"     - KS Test: {'DRIFT' if ks_drift_flag else 'OK'}")
    print(f"   ")
    
    if overall_concept_drift:
        print(f"   CONCEPT DRIFT DETECTED!")
        if primary_drift:
            print(f"   PRIMARY: Model performance degraded significantly")
        if secondary_drift:
            print(f"   SECONDARY: Statistical patterns changed")
        print(f"   ACTION: Consider retraining your model")
        if mae_info['severity'] in ['medium', 'high']:
            print(f"   URGENCY: {mae_info['severity'].upper()}")
    else:
        print(f"   No significant concept drift detected")
        print(f"   Model performance is stable")

    report = pd.DataFrame(results)
    
    # Add window adjustment metadata
    total_days = (df['date'].max() - df['date'].min()).days + 1
    window_adjustment = "scaled" if total_days < 42 else "standard"
    
    meta.update(dict(
        target=target,
        n_baseline=int(len(baseline)),
        n_recent=int(len(recent)),
        baseline_mae=baseline_mae,
        recent_mae=recent_mae,
        mae_threshold=mae_info["threshold"],
        mae_drift_flag=mae_info["mae_drift_flag"],
        mae_increase_pct=mae_info["mae_increase_pct"],
        mae_statistically_significant=mae_info["statistically_significant"],
        mae_t_statistic=mae_info["t_statistic"],
        mae_p_value=mae_info["p_value"],
        severity=mae_info["severity"],
        ks_stat=ks_stat,
        ks_p_value=ks_pval,
        ks_drift_flag=ks_drift_flag,
        adf_drift_flag=adf_drift_flag,
        primary_drift=bool(primary_drift),
        secondary_drift=bool(secondary_drift),
        overall_concept_drift=bool(overall_concept_drift),
        total_days_available=total_days,
        window_adjustment=window_adjustment,
        actual_baseline_days=spec.baseline_days,
        actual_recent_days=spec.recent_days
    ))

    return report, meta


# IO and CLI

def load_source():
    """
    Always load from the database, with table name from env var (default: DemandDifference).
    """
    url = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
    table = os.getenv("TABLE_NAME", "DemandDifference")
    return pd.read_sql(f'SELECT * FROM "{table}"', create_engine(url))


def save_report(df, path):
    """
    Always save report directly in /opt/airflow/airflow-data/, no subfolders.
    """
    base_dir = "/opt/airflow/airflow-data"
    os.makedirs(base_dir, exist_ok=True)

    # If user provided a path, strip directories and just use the filename.
    if path:
        filename = os.path.basename(path)
    else:
        filename = f"concept_drift_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"

    out = os.path.join(base_dir, filename)
    df.to_csv(out, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, required=True, help="Target column for concept drift detection (e.g., 'demand')")

    # Adjusted defaults for smaller data windows
    ap.add_argument("--recent_days", type=int, default=14)
    ap.add_argument("--baseline_days", type=int, default=28)
    ap.add_argument("--lambda_decay", type=float, default=3.0)
    ap.add_argument("--yoy_weight", type=float, default=0.5)
    ap.add_argument("--min_samples", type=int, default=50)

    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    df_raw = load_source()
    spec = WindowSpec(
        recent_days=args.recent_days,
        baseline_days=args.baseline_days,
        lambda_decay=args.lambda_decay,
        yoy_weight=args.yoy_weight,
        min_samples=args.min_samples
    )

    report, meta = run_concept_drift(df_raw, spec, target=args.target)
    out_csv = save_report(report, args.out)

    print("Concept Drift Metadata (JSON)")
    print(json.dumps(meta, indent=2, default=str))
    print("\nADF Test Results (CSV)")
    print(report.to_string(index=False))
    print(f"\nSaved concept drift report to {out_csv}")


if __name__ == "__main__":
    main()