#!/usr/bin/env python3
"""
LSTM Inference Script.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sqlalchemy import create_engine
from scipy.stats import mstats
import mlflow
from mlflow.tensorflow import load_model as load_tf_model
from mlflow.tracking import MlflowClient
from populate_dd_table import insert_demand_difference

# Configuration
DB_URL = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", "10"))

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def make_sequences(X, seq_len):
    X_values = X.values
    X_seq = []
    for i in range(seq_len, len(X_values)):
        X_seq.append(X_values[i - seq_len:i, :])
    return np.stack(X_seq)

def get_champion_lstm_model():
    client = MlflowClient()
    champion_name = os.getenv("CHAMPION_MODEL_NAME")
    champion_version = os.getenv("CHAMPION_MODEL_VERSION")

    if champion_name and champion_version:
        model_uri = f"models:/{champion_name}/{champion_version}"
        print(f"Loading champion from env: {model_uri}")
    else:
        versions = client.search_model_versions("tags.champion='true'")
        if not versions:
            versions = client.search_model_versions("name='Demand_Forcasting_LSTM_Model'")
            if not versions:
                raise LookupError("No champion LSTM model found.")
        champion = versions[0]
        model_uri = f"models:/{champion.name}/{champion.version}"
        champion_name, champion_version = champion.name, champion.version
        print(f"Found champion: {model_uri}")

    if "LSTM" not in champion_name:
        raise ValueError(f"Expected LSTM model, but got: {champion_name}")

    model = load_tf_model(model_uri)
    print(f"LSTM model loaded successfully.")
    return model, model_uri, champion_name, champion_version, client, champion.run_id

def infer_lstm_on_new_rows():
    print(f"Starting LSTM inference.")

    engine = create_engine(DB_URL)
    sql_unprocessed = f'SELECT * FROM "{TABLE_NAME}" WHERE processed = false ORDER BY date ASC'
    df_unprocessed = pd.read_sql(sql_unprocessed, engine)
    if df_unprocessed.empty:
        print(f"No unprocessed rows found. Exiting.")
        return

    n = len(df_unprocessed)
    print(f"Found {n} unprocessed rows.")

    model, model_uri, champion_name, champion_version, client, run_id = get_champion_lstm_model()

    local_dir = "/tmp"
    scaler_path = client.download_artifacts(run_id, "scaler.save", local_dir)
    scaler = joblib.load(scaler_path)

    features_path = client.download_artifacts(run_id, "features_used.json", local_dir)
    with open(features_path, "r") as f:
        feature_list = json.load(f)["features_used"]

    print(f"Loaded {len(feature_list)} features from MLflow.")

    history_query = f'SELECT * FROM "{TABLE_NAME}" WHERE processed = true ORDER BY date DESC LIMIT {SEQUENCE_LENGTH - 1}'
    df_history = pd.read_sql(history_query, engine)
    df_combined = pd.concat([df_history, df_unprocessed]).sort_values("date").reset_index(drop=True)

    df_combined = df_combined.drop(["id", "processed", "Product ID"], axis=1, errors="ignore")
    df_combined["date"] = pd.to_datetime(df_combined["date"]).map(pd.Timestamp.toordinal).astype("int64")
    categorical = ["Store ID", "category", "region", "Weather Condition", "seasonality"]
    for col in categorical:
        if col in df_combined.columns:
            df_combined[col] = df_combined[col].astype("category")
    df_combined = pd.get_dummies(df_combined, dtype=int)

    df_combined["Sold Percentage"] = np.round(
        np.where(df_combined["Units Ordered"] != 0,
                 (df_combined["Units Sold"] / (df_combined["Units Ordered"] + 1e-8)) * 100, 0), 4)
    df_combined["Revenue"] = df_combined["Units Sold"] * df_combined["price"]
    df_combined["Is Discounted"] = np.where(df_combined["discount"] > 0, 1, 0)
    df_combined["Stock Change"] = df_combined["Inventory Level"] - df_combined["Units Sold"]

    if df_combined["date"].max() > df_combined["date"].min():
        df_combined["Recency Weight"] = (df_combined["date"] - df_combined["date"].min()) / \
                                        (df_combined["date"].max() - df_combined["date"].min())
    else:
        df_combined["Recency Weight"] = 0.0

    numeric = ["Inventory Level", "Units Sold", "Units Ordered", "price", "Competitor Pricing",
               "Sold Percentage", "Revenue", "Stock Change"]
    for f in numeric:
        if f in df_combined.columns:
            df_combined[f] = mstats.winsorize(df_combined[f], limits=[0.01, 0.01])

    features_to_scale = [f for f in scaler.feature_names_in_ if f in df_combined.columns]
    df_combined[features_to_scale] = scaler.transform(df_combined[features_to_scale])

    for f in feature_list:
        if f not in df_combined.columns:
            df_combined[f] = 0
    df_combined = df_combined[feature_list]

    X_seq = make_sequences(df_combined, SEQUENCE_LENGTH)
    y_pred = model.predict(X_seq).reshape(-1)
    print(f"Generated {len(y_pred)} predictions.")

    ids = df_unprocessed["id"].tolist()
    now_iso = datetime.utcnow().isoformat()
    results = []
    for i, pred in enumerate(y_pred[-n:]):
        results.append({
            "retail_id": int(ids[i]),
            "predicted_demand": float(pred),
            "predicted_at": now_iso,
            "model_name": champion_name,
            "model_version": str(champion_version),
            "model_uri": model_uri,
        })
        if i < 5:
            print(f"id={ids[i]} --> {pred:.4f}")

    output_path = "/opt/airflow/data/lstm_predictions.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, mode="a", header=not os.path.exists(output_path), index=False)
    print(f"Saved predictions to {output_path}")

    print(f"Updating DemandDifference table")
    success_count = 0
    for r in results:
        try:
            if insert_demand_difference(r["retail_id"], r["predicted_demand"], r["model_name"]):
                success_count += 1
        except Exception as e:
            print(f"Insert failed for id={r['retail_id']}: {e}")
    print(f"DemandDifference updated for {success_count}/{len(results)} rows.")

    ids_str = ",".join(map(str, ids))
    update_sql = f'UPDATE "{TABLE_NAME}" SET processed = true WHERE id IN ({ids_str})'
    with engine.begin() as conn:
        conn.execute(update_sql)
    print(f"Marked {len(ids)} rows as processed.")
    print(f"LSTM inference complete!")

# Entry Point
if __name__ == "__main__":
    try:
        infer_lstm_on_new_rows()
        sys.exit(0)
    except Exception as e:
        print(f"LSTM inference failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
