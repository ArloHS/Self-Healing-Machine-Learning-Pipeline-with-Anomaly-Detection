#!/usr/bin/env python3
"""
XGBoost Inference Script
- Loads registered model from MLflow
- Feeds raw DB rows
- Writes predictions CSV, updates DemandDifference, marks rows processed
"""

import os
import sys
import json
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

CHAMPION_MODEL_NAME = os.getenv("CHAMPION_MODEL_NAME", "Demand_Forecasting_XGB_Model_1")
CHAMPION_MODEL_VERSION = os.getenv("CHAMPION_MODEL_VERSION")

OUTPUT_PATH = os.getenv("XGB_PREDICTION_PATH", "/opt/airflow/data/xgb_predictions.csv")

DROP_COLS = ["id", "processed", "Product ID"]
CATEGORICAL_COLS = ["Store ID", "category", "region", "Weather Condition", "seasonality"]

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def get_registered_pipeline():
    """
    Priority:
      1) If CHAMPION_MODEL_VERSION provided, load that version of CHAMPION_MODEL_NAME
      2) Else pick the version tagged champion='true'
      3) Else pick the latest version of CHAMPION_MODEL_NAME
    Returns: (model, model_uri, model_name, model_version, run_id)
    """

    client = MlflowClient()

    def load_uri(name, version):
        uri = f"models:/{name}/{version}"
        model = mlflow.pyfunc.load_model(uri)
        mv = client.get_model_version(name, str(version))
        return model, uri, name, version, mv.run_id

    if CHAMPION_MODEL_VERSION:
        print(f"Loading model from env: {CHAMPION_MODEL_NAME} v{CHAMPION_MODEL_VERSION}")
        return load_uri(CHAMPION_MODEL_NAME, CHAMPION_MODEL_VERSION)

    print(f"Searching for champion-tagged version…")
    versions = client.search_model_versions("tags.champion='true'")
    chosen = None
    for v in versions:
        if v.name == CHAMPION_MODEL_NAME:
            chosen = v
            break
    if chosen is None:
        print(f"No champion tag found; selecting latest version of {CHAMPION_MODEL_NAME}")
        versions = client.search_model_versions(f"name='{CHAMPION_MODEL_NAME}'")
        if not versions:
            raise LookupError(f"Registered model '{CHAMPION_MODEL_NAME}' not found.")
        chosen = max(versions, key=lambda x: int(x.version))

    model_uri = f"models:/{chosen.name}/{chosen.version}"
    print(f"Using model: {model_uri}")
    model = mlflow.pyfunc.load_model(model_uri)
    return model, model_uri, chosen.name, chosen.version, chosen.run_id

def coerce_to_signature(df, model):
    """
    Coerce columns in df to match the MLflow model input schema:
    """
    get_schema = getattr(getattr(model, "metadata", None), "get_input_schema", None)
    if not get_schema:
        return df.copy()

    schema = model.metadata.get_input_schema()
    df_out = df.copy()

    cast = {
        "string":    lambda s: s.astype(str),
        "boolean":   lambda s: s.astype(bool),
        "integer":   lambda s: pd.to_numeric(s, errors="coerce").fillna(0).astype("int32"),
        "long":      lambda s: pd.to_numeric(s, errors="coerce").fillna(0).astype("int64"),
        "float":     lambda s: pd.to_numeric(s, errors="coerce").fillna(0).astype("float32"),
        "double":    lambda s: pd.to_numeric(s, errors="coerce").fillna(0).astype("float64"),
    }

    # Ensure all required columns exist with safe defaults, then cast
    for colspec in schema.inputs:
        name = colspec.name
        typ  = str(colspec.type)  # e.g. "string", "long", "integer", "double", ...
        if name not in df_out.columns:
            # add sensible defaults by logical type
            if typ == "string":
                df_out[name] = ""
            elif typ == "boolean":
                df_out[name] = False
            elif typ in ("integer", "long"):
                df_out[name] = 0
            else:
                df_out[name] = 0.0
        # cast column
        df_out[name] = cast.get(typ, lambda s: s)(df_out[name])

    # Restrict and order to signature
    ordered_cols = [c.name for c in schema.inputs]
    df_out = df_out[ordered_cols]

    return df_out



# ---------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------
def infer_xgb_on_new_rows():

    import warnings
    warnings.filterwarnings("ignore")

    import xgboost as xgb #type: ignore
    import mlflow.xgboost as mlflow_xgb
    from sqlalchemy import text
    from mlflow.tracking import MlflowClient

    print(f"Starting XGB inference")

    try:
        engine = create_engine(
            DB_URL,
            connect_args={"options": "-c client_min_messages=ERROR"},
        )
        sql_unprocessed = f'SELECT * FROM "{TABLE_NAME}" WHERE processed = false ORDER BY date ASC'
        df_raw = pd.read_sql(sql_unprocessed, engine)
    except Exception as e:
        print(f"DB read failed: {e}")
        raise

    if df_raw.empty:
        print(f"No unprocessed rows found. Exiting.")
        return

    n = len(df_raw)
    print(f"Found {n} unprocessed rows.")

    # Load champion
    client = MlflowClient()

    def _pick_model_version():
        if CHAMPION_MODEL_VERSION:
            return str(CHAMPION_MODEL_VERSION)
        for mv in client.search_model_versions("tags.champion='true'"):
            if mv.name == CHAMPION_MODEL_NAME:
                return mv.version
        mvs = client.search_model_versions(f"name='{CHAMPION_MODEL_NAME}'")
        if not mvs:
            raise LookupError(f"Registered model '{CHAMPION_MODEL_NAME}' not found.")
        return str(max(mvs, key=lambda x: int(x.version)).version)

    version = _pick_model_version()
    print(f"Loading model from env: {CHAMPION_MODEL_NAME} v{version}")
    model_uri = f"models:/{CHAMPION_MODEL_NAME}/{version}"
    booster = mlflow_xgb.load_model(model_uri)
    mv = client.get_model_version(CHAMPION_MODEL_NAME, version)
    model_name, model_version, run_id = CHAMPION_MODEL_NAME, version, mv.run_id

    df = df_raw.drop(columns=["id", "processed", "Product ID"], errors="ignore").copy()

    dt = pd.to_datetime(df["date"], errors="coerce")
    df["date_ordinal"] = dt.map(lambda d: d.toordinal() if pd.notna(d) else np.nan)
    df["dayofweek"] = dt.dt.dayofweek.astype("Int64")
    df["month"] = dt.dt.month.astype("Int64")
    df["_iso_week"] = dt.dt.isocalendar().week
    df["week"] = df["_iso_week"].astype("Int64")
    df.drop(columns=["_iso_week"], inplace=True)

    df["recency_weight"] = 1.0
    df["sold_pct"] = np.where(
        df["Units Ordered"].replace(0, np.nan).isna(),
        0.0,
        df["Units Sold"] / df["Units Ordered"] * 100.0,
    )
    df["revenue"] = df["Units Sold"] * df["price"]
    df["is_discounted"] = (df["discount"] > 0).astype(np.int64)
    df["stock_change"] = df["Inventory Level"] - df["Units Sold"]

    expected = booster.feature_names or []
    data_cols = {}

    def _ensure_float32(s):
        return pd.to_numeric(s, errors="coerce").astype(np.float32)

    def _ohe_from(source_col, prefix, expected_name):
        tag = expected_name[len(prefix) + 1 :]
        return (df[source_col].astype("string") == tag).astype(np.float32)

    if expected:
        missing = []
        for f in expected:
            if f in df.columns:
                if pd.api.types.is_numeric_dtype(df[f]):
                    data_cols[f] = _ensure_float32(df[f])
                else:
                    data_cols[f] = df[f].astype("category").cat.codes.astype(np.float32)
            elif f.startswith("category_"):
                data_cols[f] = _ohe_from("category", "category", f)
            elif f.startswith("region_"):
                data_cols[f] = _ohe_from("region", "region", f)
            elif f.startswith("Weather Condition_"):
                data_cols[f] = _ohe_from("Weather Condition", "Weather Condition", f)
            elif f in {"date_ordinal", "dayofweek", "month", "week", "recency_weight", "sold_pct", "revenue", "is_discounted", "stock_change"}:
                data_cols[f] = _ensure_float32(df.get(f))
            else:
                missing.append(f)

        if missing:
            raise RuntimeError(f"Missing expected features not present in data: {missing}")

        X = pd.DataFrame(data_cols, columns=expected).astype(np.float32)
    else:
        candidate = [
            "Inventory Level", "Units Sold", "Units Ordered", "price",
            "discount", "promotion", "Competitor Pricing", "epidemic",
            "date_ordinal", "dayofweek", "month", "week",
            "recency_weight", "sold_pct", "revenue", "is_discounted", "stock_change",
        ]
        num_target = getattr(booster, "num_features", None)
        if callable(num_target):
            num_target = num_target()
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected = [c for c in candidate if c in num_cols]
        for c in num_cols:
            if len(selected) == (num_target or len(selected)):
                break
            if c not in selected:
                selected.append(c)
        X = df[selected].astype(np.float32)

    print(f"Predicting")
    dmat = xgb.DMatrix(X, feature_names=X.columns.tolist())
    y_pred = booster.predict(dmat).astype(float)

    ids = df_raw["id"].tolist() if "id" in df_raw.columns else list(range(len(df_raw)))
    now_iso = datetime.utcnow().isoformat()
    out_rows = []
    for i, pred in enumerate(y_pred):
        out_rows.append(
            {
                "retail_id": int(ids[i]),
                "predicted_demand": float(pred),
                "predicted_at": now_iso,
                "model_name": model_name,
                "model_version": str(model_version),
                "model_uri": model_uri,
            }
        )
        if i < 5:
            print(f"id={ids[i]} --> {pred:.4f}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    pd.DataFrame(out_rows).to_csv(
        OUTPUT_PATH, mode="a", header=not os.path.exists(OUTPUT_PATH), index=False
    )
    print(f"Saved {len(out_rows)} predictions to {OUTPUT_PATH}")

    inserted = 0
    for r in out_rows:
        try:
            if insert_demand_difference(
                id=r["retail_id"],
                predicted_demand=r["predicted_demand"],
                model_used=r["model_name"],
            ):
                inserted += 1
        except Exception as e:
            print(f"DemandDifference insert failed for id={r['retail_id']}: {e}")
    print(f"DemandDifference updated for {inserted}/{len(out_rows)} rows.")

    try:
        ids_str = ",".join(map(str, ids))
        update_sql = f'UPDATE "{TABLE_NAME}" SET processed = true WHERE id IN ({ids_str})'
        with engine.begin() as conn:
            conn.exec_driver_sql(update_sql)
        print(f"Marked {len(ids)} rows as processed.")
    except Exception as e:
        print(f"Failed to mark rows as processed: {e}")

    print(f"XGB inference complete!")
    print(f"Model: {model_name} v{model_version}")
    print(f"Rows processed: {n}")
    print(f"Predictions saved: {OUTPUT_PATH}")
    print(
        "Mean={:.4f} | Std={:.4f} | Min={:.4f} | Max={:.4f}".format(
            np.mean(y_pred), np.std(y_pred), np.min(y_pred), np.max(y_pred)
        )
    )

# Main
if __name__ == "__main__":
    try:
        infer_xgb_on_new_rows()
        print(f"Script completed successfully.")
        sys.exit(0)
    except Exception as e:
        print(f"XGB inference failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
