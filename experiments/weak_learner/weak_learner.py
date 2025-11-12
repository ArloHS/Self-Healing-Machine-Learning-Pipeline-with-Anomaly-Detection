#!/usr/bin/env python3
"""
weak_rf_baseline.py
-------------------
Train a weak Random Forest model on sales data (2022-01-01 → 2023-06-01),
predict next 7 days (2023-06-02 → 2023-06-08),
store baseline residuals for concept drift detection,
then append a few new days and automatically run drift detection.

Requires: concept_drift.py (with run_drift_from_csv)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import os

# Import drift detector
from concept_drift import run_drift_from_csv


# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "../sales_data.csv"
DIFF_PATH = "DemandDifference.csv"
MODEL_NAME = "weak_rf_v1"


# -----------------------------
# UTILITIES
# -----------------------------
def make_id(row):
    """Generate deterministic hash ID from store, product, date."""
    key = f"{row['Store ID']}_{row['Product ID']}_{row['Date']}"
    return abs(hash(key)) % (10 ** 12)


def preprocess(df: pd.DataFrame):
    """Encode categoricals and handle missing values."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    for col in df.select_dtypes(include=["object"]).columns:
        if col != "Date":
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    df = df.fillna(0)
    return df


def train_weak_rf(train_df):
    """Train a weak Random Forest model."""
    X = train_df.drop(columns=["Demand", "Date"])
    y = train_df["Demand"]
    model = RandomForestRegressor(
        n_estimators=8,
        max_depth=4,
        random_state=42
    )
    model.fit(X, y)
    return model


def predict_next_week(model, df_full, start_date="2023-10-01", days=7):
    """Generate next N days of predictions for all stores/products that existed on the last training date."""
    last_date = pd.to_datetime(start_date)
    next_dates = [last_date + timedelta(days=i) for i in range(1, days + 1)]

    # Use all entries from the last known date as template
    base = df_full[df_full["Date"] == last_date].copy()
    if base.empty:
        # fallback: most recent date before start_date
        base = df_full[df_full["Date"] <= last_date].sort_values("Date").groupby(["Store ID", "Product ID"]).tail(1)
        print(f"⚠️ No exact match for {last_date.date()}, using most recent available rows.")

    all_preds = []
    for d in next_dates:
        tmp = base.copy()
        tmp["Date"] = d
        all_preds.append(tmp)

    next_df = pd.concat(all_preds, ignore_index=True)
    return next_df



# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    print("📂 Loading sales data...")
    df = pd.read_csv(DATA_PATH)
    df = preprocess(df)

    # Train window
    train_mask = (df["Date"] >= "2023-09-01") & (df["Date"] <= "2023-10-01")
    train_df = df.loc[train_mask]

    print(f"🧠 Training weak Random Forest on {len(train_df)} samples...")
    model = train_weak_rf(train_df)

    # --- Baseline: 7-day prediction ---
    print("🔮 Generating baseline predictions (2023-08-02 → 2023-08-08)...")
    baseline_df = predict_next_week(model, df, start_date="2023-08-01", days=7)
    baseline_df["predicted_demand"] = model.predict(baseline_df.drop(columns=["Demand", "Date"]))
    baseline_df["model_used"] = MODEL_NAME
    baseline_df["id"] = baseline_df.apply(make_id, axis=1)

    out_df = baseline_df[["id", "Date", "Demand", "predicted_demand", "model_used"]]
    out_df.rename(columns={"Date": "date", "Demand": "demand"}, inplace=True)

    print(f"💾 Saving baseline → {DIFF_PATH}")
    out_df.to_csv(DIFF_PATH, index=False)
    print("✅ Baseline saved.\n")

    # --- Simulate new data (3 extra days) ---
    print("➕ Adding 3 new days (2023-10-09 → 2023-10-11)...")
    new_df = predict_next_week(model, df, start_date="2023-10-08", days=3)
    new_df["predicted_demand"] = model.predict(new_df.drop(columns=["Demand", "Date"]))
    new_df["model_used"] = MODEL_NAME
    new_df["id"] = new_df.apply(make_id, axis=1)

    new_df = new_df[["id", "Date", "Demand", "predicted_demand", "model_used"]]
    new_df.rename(columns={"Date": "date", "Demand": "demand"}, inplace=True)

    base = pd.read_csv(DIFF_PATH)
    combined = pd.concat([base, new_df], ignore_index=True).drop_duplicates(subset=["id"])
    combined.to_csv(DIFF_PATH, index=False)
    print(f"📈 Appended {len(new_df)} new rows. Total: {len(combined)} records.\n")

    # --- Run Concept Drift Detection ---
    print("🚀 Running concept drift detection...")
    meta = run_drift_from_csv(DIFF_PATH)

    if meta:
        print("\n=== Concept Drift Summary ===")
        print(f"Drift detected: {meta['overall_concept_drift']}")
        print(f"Severity: {meta['severity']}")
        print(f"Baseline MAE: {meta['baseline_mae']:.3f}")
        print(f"Recent MAE: {meta['recent_mae']:.3f}")
        print("==============================")
    else:
        print("⚠️ Drift detection skipped (insufficient data).")

    print("\n✅ Done.")


if __name__ == "__main__":
    main()
