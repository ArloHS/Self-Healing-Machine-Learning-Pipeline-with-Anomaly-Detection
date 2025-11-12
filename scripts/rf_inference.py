#!/usr/bin/env python3
"""
Random Forest Inference Script
- Loads registered model from MLflow
- Feeds raw DB rows
- Writes predictions CSV, updates DemandDifference, marks rows processed
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from populate_dd_table import insert_demand_difference

# Config
DB_URL = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")

CHAMPION_MODEL_NAME = os.getenv("CHAMPION_MODEL_NAME", "Demand_Forecasting_RF_Model_1")
CHAMPION_MODEL_VERSION = os.getenv("CHAMPION_MODEL_VERSION")

OUTPUT_PATH = os.getenv("RF_PREDICTION_PATH", "/opt/airflow/data/rf_predictions.csv")

DROP_COLS = ["id", "processed", "Product ID"]
CATEGORICAL_COLS = ["Store ID", "category", "region", "Weather Condition", "seasonality"]

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


# Model loader (sklearn pipeline)
def get_registered_pipeline():
    """
    Priority:
      1) If CHAMPION_MODEL_VERSION provided, load that version of CHAMPION_MODEL_NAME
      2) Else pick the version tagged champion='true'
      3) Else pick the latest version of CHAMPION_MODEL_NAME
    Returns: (model, model_uri, model_name, model_version, run_id)
    """
    client = MlflowClient()

    def load_uri(name: str, version: str):
        uri = f"models:/{name}/{version}"
        model = mlflow.sklearn.load_model(uri)
        mv = client.get_model_version(name, str(version))
        return model, uri, name, version, mv.run_id

    if CHAMPION_MODEL_VERSION:
        print(f"Loading model from env: {CHAMPION_MODEL_NAME} v{CHAMPION_MODEL_VERSION}")
        return load_uri(CHAMPION_MODEL_NAME, CHAMPION_MODEL_VERSION)

    print(f"Searching for champion-tagged version…")
    versions = MlflowClient().search_model_versions("tags.champion='true'")
    chosen = None
    for v in versions:
        if v.name == CHAMPION_MODEL_NAME:
            chosen = v
            break
    if chosen is None:
        print(f"No champion tag found; selecting latest version of {CHAMPION_MODEL_NAME}")
        versions = MlflowClient().search_model_versions(f"name='{CHAMPION_MODEL_NAME}'")
        if not versions:
            raise LookupError(f"Registered model '{CHAMPION_MODEL_NAME}' not found.")
        chosen = max(versions, key=lambda x: int(x.version))

    model_uri = f"models:/{chosen.name}/{chosen.version}"
    print(f"Using model: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)
    return model, model_uri, chosen.name, chosen.version, chosen.run_id


# Inference
def infer_rf_on_new_rows():
    print(f"Starting RF inference")

    engine = create_engine(DB_URL)
    sql_unprocessed = f'SELECT * FROM "{TABLE_NAME}" WHERE processed = false ORDER BY date ASC'
    try:
        df_unprocessed = pd.read_sql(sql_unprocessed, engine)
    except Exception as e:
        print(f"DB read failed: {e}")
        raise

    if df_unprocessed.empty:
        print(f"No unprocessed rows found. Exiting.")
        return

    n = len(df_unprocessed)
    print(f"Found {n} unprocessed rows.")

    model, model_uri, model_name, model_version, run_id = get_registered_pipeline()

    df_model = df_unprocessed.drop(columns=DROP_COLS, errors="ignore").copy()
    for col in CATEGORICAL_COLS:
        if col in df_model.columns:
            df_model[col] = df_model[col].astype("string")

    try:
        y_pred = model.predict(df_model).astype(float)
    except Exception as e:
        print(f"Prediction failed: {e}")
        raise

    ids = df_unprocessed["id"].tolist()
    now_iso = datetime.utcnow().isoformat()
    out_rows = []
    inserted = 0
    for i, pred in enumerate(y_pred):
        retail_id = int(ids[i])
        predicted_demand = float(pred)
        out_rows.append({
            "retail_id": retail_id,
            "predicted_demand": predicted_demand,
            "predicted_at": now_iso,
            "model_name": model_name,
            "model_version": str(model_version),
            "model_uri": model_uri,
        })

        try:
            if insert_demand_difference(id=retail_id, predicted_demand=predicted_demand, model_used=model_name):
                inserted += 1
        except Exception as e:
            print(f"DemandDifference insert failed for id={retail_id}: {e}")

        if i < 5:
            print(f"id={retail_id} --> {predicted_demand:.4f}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    pd.DataFrame(out_rows).to_csv(OUTPUT_PATH, mode="a", header=not os.path.exists(OUTPUT_PATH), index=False)
    print(f"Saved {len(out_rows)} predictions to {OUTPUT_PATH}")
    print(f"DemandDifference updated for {inserted}/{len(out_rows)} rows.")

    ids_str = ",".join(map(str, ids))
    update_sql = f'UPDATE "{TABLE_NAME}" SET processed = true WHERE id IN ({ids_str})'
    try:
        with engine.begin() as conn:
            conn.execute(update_sql)
        print(f"Marked {len(ids)} rows as processed.")
    except Exception as e:
        print(f"Failed to mark rows as processed: {e}")

    # Summary
    print(f"RF inference complete!")
    print(f"Model: {model_name} v{model_version}")
    print(f"Rows processed: {n}")
    print(f"Predictions saved: {OUTPUT_PATH}")
    print(f"Mean={np.mean(y_pred):.4f} | Std={np.std(y_pred):.4f} | Min={np.min(y_pred):.4f} | Max={np.max(y_pred):.4f}")


if __name__ == "__main__":
    try:
        infer_rf_on_new_rows()
        print(f"Script completed successfully.")
        sys.exit(0)
    except Exception as e:
        print(f"RF inference failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
