#!/usr/bin/env python3
"""
Evaluate inference predictions against actual values from Prisma DB.

Works with RF, XGB, and LSTM output files that contain 'retail_id' + 'predicted_demand'.
"""

import os
import psycopg2 #type: ignore
import pandas as pd
import numpy as np
from datetime import datetime

# Configuration
DB_URL = os.getenv("DATABASE_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")

MODEL_OUTPUTS = {
    "rf": "/opt/airflow/data/rf_predictions.csv",
    "xgb": "/opt/airflow/data/xgb_predictions.csv",
    "lstm": "/opt/airflow/data/lstm_predictions.csv",
}

SHARED_OUT_PATH = "/opt/airflow/data/inference_eval_report.csv"
LOCAL_OUT_PATH = "./inference_eval_summary.csv"


# Metric functions
def smape(y_true, y_pred):
    denom = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / denom)


def locate_predictions_file():
    """Find which model's prediction CSV exists (latest modified wins if multiple)."""
    existing = [p for p in MODEL_OUTPUTS.values() if os.path.exists(p)]
    if not existing:
        raise FileNotFoundError(f"No prediction files found in {list(MODEL_OUTPUTS.values())}")
    if len(existing) > 1:
        existing.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        print(f"Multiple prediction files found - using the latest: {existing[0]}")
    else:
        print(f"Using prediction file: {existing[0]}")
    return existing[0]


# Main logic
def main():
    pred_path = locate_predictions_file()
    preds = pd.read_csv(pred_path)
    preds.columns = [c.lower() for c in preds.columns]

    if "retail_id" not in preds.columns or "predicted_demand" not in preds.columns:
        raise ValueError("Prediction file must contain 'retail_id' and 'predicted_demand' columns.")

    print(f"Loaded {len(preds)} predictions from {pred_path}")

    # Connect to Prisma and fetch actuals
    conn = psycopg2.connect(DB_URL)
    query = """
        SELECT id AS retail_id, "date", "Store ID" AS store_id, "Product ID" AS product_id, demand
        FROM "RetailData"
        WHERE id = ANY(%s)
    """
    retail_ids = preds["retail_id"].astype(int).unique().tolist()

    with conn.cursor() as cur:
        cur.execute(query, (retail_ids,))
        rows = cur.fetchall()
    conn.close()

    actuals = pd.DataFrame(rows, columns=["retail_id", "date", "store_id", "product_id", "demand"])
    merged = pd.merge(preds, actuals, on="retail_id", how="inner")

    if merged.empty:
        raise ValueError("No overlapping rows between predictions and actuals — check ID alignment.")

    y_true = merged["demand"].astype(float)
    y_pred = merged["predicted_demand"].astype(float)

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    smape_val = smape(y_true, y_pred)

    metrics = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "model_file": os.path.basename(pred_path),
        "test_mae": round(mae, 4),
        "test_rmse": round(rmse, 4),
        "test_smape": round(smape_val, 4),
        "n_predictions": len(merged)
    }

    os.makedirs(os.path.dirname(SHARED_OUT_PATH), exist_ok=True)
    pd.DataFrame([metrics]).to_csv(SHARED_OUT_PATH, index=False)
    pd.DataFrame([metrics]).to_csv(LOCAL_OUT_PATH, index=False)

    print("\nINFERENCE EVALUATION SUMMARY\n")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"Reports saved to:\n  - {SHARED_OUT_PATH}\n  - {LOCAL_OUT_PATH}")


if __name__ == "__main__":
    main()
