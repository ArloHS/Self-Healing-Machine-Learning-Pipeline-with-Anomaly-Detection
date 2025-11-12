#!/usr/bin/env python3

"""
RF inference reading from Postgres
"""

import os, sys, json
from datetime import datetime, date
from typing import List, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text as sql_text #type: ignore

import mlflow #type: ignore
import mlflow.sklearn #type: ignore
from mlflow.tracking import MlflowClient #type: ignore

DB_URL = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
MODEL_NAME = os.getenv("MODEL_NAME", "Demand_Forecasting_RF_Model_1")
# optional exact version
MODEL_VERSION = os.getenv("MODEL_VERSION")
DATA_MAX_TAG_KEY = os.getenv("DATA_MAX_TAG_KEY", "data_max_date")

# YYYY-MM-DD
OVERRIDE_START_DATE = os.getenv("OVERRIDE_START_DATE")
FALLBACK_DATA_MAX_DATE = os.getenv("FALLBACK_DATA_MAX_DATE")

OUTPUT_ROOT = os.getenv("OUTPUT_ROOT", "/opt/airflow/data/experiments")
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Columns never fed to model
DROP_COLS = ["id", "processed", "Product ID"]

# Columns treated as categoricals (string) for pipeline OHE
CATEGORICALS: List[str] = ["Store ID", "category", "region", "Weather Condition", "seasonality"]

# Canonical header mapping
CANON = {
    "date": "date",
    "store id": "Store ID",
    "product id": "Product ID",
    "category": "category",
    "region": "region",
    "inventory level": "Inventory Level",
    "units sold": "Units Sold",
    "units ordered": "Units Ordered",
    "price": "price",
    "discount": "discount",
    "weather condition": "Weather Condition",
    "promotion": "promotion",
    "competitor pricing": "Competitor Pricing",
    "seasonality": "seasonality",
    "epidemic": "epidemic",
    "demand": "demand",
}

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Small helpers
def smape(y_true, y_pred, eps = 1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + eps)))

def _clean_date_env(val):
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s == "" or s.lower() in {"none", "null", "nil"} else s
def resolve_model_and_cutoff():
    """
    Decide model URI and cutoff date.
    Priority: OVERRIDE_START_DATE > tag 'data_max_date' > FALLBACK_DATA_MAX_DATE.
    """
    c = MlflowClient()

    def pick_version():
        if MODEL_VERSION:
            return str(MODEL_VERSION)
        # try champion tag first
        for mv in c.search_model_versions("tags.champion = 'true'"):
            if mv.name == MODEL_NAME:
                return str(mv.version)
        # else latest
        mvs = c.search_model_versions(f"name = '{MODEL_NAME}'")
        if not mvs:
            raise LookupError(f"No versions found for model '{MODEL_NAME}'")
        return str(max(mvs, key=lambda m: int(m.version)).version)

    ver = pick_version()
    mv = c.get_model_version(MODEL_NAME, ver)
    uri, run_id = f"models:/{mv.name}/{mv.version}", mv.run_id

    # ONLY use override if non-empty and not "none"
    override = _clean_date_env(os.getenv("OVERRIDE_START_DATE"))
    if override:
        cutoff = pd.to_datetime(override, format="%Y-%m-%d", errors="raise").date()
        print(f"[{datetime.utcnow()}] Using OVERRIDE_START_DATE = {cutoff} (ignoring MLflow tag)")
        return uri, mv.name, str(mv.version), run_id, cutoff

    # else try model/run tag to fallback
    tag_val = (mv.tags or {}).get(DATA_MAX_TAG_KEY) or c.get_run(run_id).data.tags.get(DATA_MAX_TAG_KEY)
    fb = _clean_date_env(os.getenv("FALLBACK_DATA_MAX_DATE"))
    if tag_val:
        cutoff = pd.to_datetime(tag_val, format="%Y-%m-%d", errors="raise").date()
    elif fb:
        cutoff = pd.to_datetime(fb, format="%Y-%m-%d", errors="raise").date()
    else:
        raise ValueError(
            f"Cutoff unknown. Set MLflow tag '{DATA_MAX_TAG_KEY}' or OVERRIDE_START_DATE or FALLBACK_DATA_MAX_DATE."
        )
    return uri, mv.name, str(mv.version), run_id, cutoff


def read_db_after(engine, table: str, cutoff: date) -> pd.DataFrame:
    """
    Read rows AFTER cutoff. We prefer casting in SQL, but if the DB column is text
    and casting fails, we fallback to pandas filter.
    """
    # Try SQL with safe casting
    sql_safe = f'''
    SELECT *
    FROM "{TABLE_NAME}"
    WHERE to_date(
            CASE
                WHEN "date"::text ~ '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}$' THEN "date"::text
                ELSE NULL
            END,
            'YYYY-MM-DD'
            ) > :cutoff
    ORDER BY "date" ASC
    '''
    with engine.begin() as conn:
        df = pd.read_sql(sql_text(sql_safe), conn, params={"cutoff": cutoff})
        if not df.empty:
            return df


    # Fallback: read everything and filter in pandas (no DB writes anyway)
    try:
        with engine.begin() as conn:
            df_all = pd.read_sql(f'SELECT * FROM "{table}" ORDER BY "date" ASC', conn)
    except Exception as e:
        print(f"[{datetime.utcnow()}] DB read failed: {e}")
        raise

    if "date" not in df_all.columns:
        raise KeyError(f'Table "{table}" missing "date" column')
    dt = pd.to_datetime(df_all["date"], errors="coerce")
    df = df_all.loc[dt.dt.date > cutoff].copy()
    return df


def coerce_per_signature(X, model):
    """
    Align to MLflow signature types and order.
    - Keep 'date' and any signature 'string' columns as string dtype
    - Numeric columns cast precisely
    """
    get_sig = getattr(getattr(model, "metadata", None), "get_input_schema", None)
    if not get_sig:
        # No signature — just ensure categoricals and date are strings
        X2 = X.copy()
        for c in CATEGORICALS:
            if c in X2.columns:
                X2[c] = X2[c].astype(str)
        if "date" in X2.columns:
            X2["date"] = pd.to_datetime(X2["date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("").astype(str)
        return X2

    schema = model.metadata.get_input_schema()
    required = [cs.name for cs in schema.inputs]

    def want_dtype(t):
        return {
            "string": "object",
            "boolean": "bool",
            "integer": "int32",
            "long": "int64",
            "float": "float64",
            "double": "float64",
        }.get(t, "float64")

    X2 = X.copy()

    # Ensure presence with sane defaults
    for cs in schema.inputs:
        name, t = cs.name, str(cs.type)
        if name not in X2.columns:
            if name == "date" or t == "string":
                X2[name] = ""
            elif t == "boolean":
                X2[name] = False
            elif t == "integer":
                X2[name] = 0
            elif t == "long":
                X2[name] = 0
            else:
                X2[name] = 0.0

    # Cast carefully
    for cs in schema.inputs:
        name, t = cs.name, str(cs.type)
        if name == "date" or t == "string":
            X2[name] = X2[name].astype(str, copy=False)
        elif t == "boolean":
            X2[name] = X2[name].astype(bool, copy=False)
        elif t == "integer":
            X2[name] = pd.to_numeric(X2[name], errors="coerce").fillna(0).astype("int32", copy=False)
        elif t == "long":
            X2[name] = pd.to_numeric(X2[name], errors="coerce").fillna(0).astype("int64", copy=False)
        elif t in {"float", "double"}:
            X2[name] = pd.to_numeric(X2[name], errors="coerce").fillna(0.0).astype("float64", copy=False)
        else:
            X2[name] = pd.to_numeric(X2[name], errors="coerce").fillna(0.0).astype("float64", copy=False)

    # Final order
    X2 = X2[required]

    # Belt and braces: force any string-typed cols (and date) to str again
    string_expected = [cs.name for cs in schema.inputs if str(cs.type) == "string"]
    for col in set(string_expected + ["date"]):
        if col in X2.columns:
            X2[col] = X2[col].astype(str)

    return X2


def save_outputs(name, ver, uri, run_id, cutoff, out, out_root,):
    exp_dir = os.path.join(out_root, name, f"v{ver}")
    os.makedirs(exp_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    pred_csv = os.path.join(exp_dir, f"{name}_v{ver}_predictions_{ts}.csv")
    daily_csv = os.path.join(exp_dir, f"{name}_v{ver}_daily_metrics_{ts}.csv")
    meta_json = os.path.join(exp_dir, f"{name}_v{ver}_metadata_{ts}.json")

    out.to_csv(pred_csv, index=False)
    print(f"[{datetime.utcnow()}] Row predictions saved to {pred_csv}")

    if "demand" in out.columns:
        daily = (
            out.groupby("date", dropna=False)
            .apply(lambda g: pd.Series({
                "n": int(len(g)),
                "mae": float(np.mean(np.abs(pd.to_numeric(g["demand"], errors="coerce") - g["predicted_demand"]))),
                "smape": smape(pd.to_numeric(g["demand"], errors="coerce").values, g["predicted_demand"].values),
            }))
            .reset_index()
            .sort_values("date")
        )
        daily.to_csv(daily_csv, index=False)
        print(f"[{datetime.utcnow()}] Daily MAE/SMAPE saved to {daily_csv}")
    else:
        daily_csv = None
        print(f"[{datetime.utcnow()}] 'demand' not present saved to metrics skipped")

    meta = {
        "model_name": name,
        "model_version": ver,
        "model_uri": uri,
        "run_id": run_id,
        "cutoff_tag_key": DATA_MAX_TAG_KEY,
        "cutoff_date": cutoff.isoformat(),
        "generated_at": datetime.utcnow().isoformat(timespec="seconds"),
        "rows_scored": int(len(out)),
        "predictions_csv": pred_csv,
        "daily_metrics_csv": daily_csv,
    }
    with open(meta_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{datetime.utcnow()}] Metadata saved to {meta_json}")


# -----------------------
# Main
# -----------------------
def main():
    print(f"[{datetime.utcnow()}] RF inference (DB to local files)")
    print(f"[{datetime.utcnow()}] DB: {DB_URL} | table: {TABLE_NAME}")

    # Resolve model + cutoff
    uri, name, ver, run_id, cutoff = resolve_model_and_cutoff()
    print(f"[{datetime.utcnow()}] Model: {uri} (run_id={run_id})")
    print(f"[{datetime.utcnow()}] Cutoff `{DATA_MAX_TAG_KEY}` = {cutoff}")

    # Read rows after cutoff (no 'processed' logic; strictly by date range)
    engine = create_engine(DB_URL)
    df = read_db_after(engine, TABLE_NAME, cutoff)
    if df.empty:
        print(f"[{datetime.utcnow()}] No rows after {cutoff}. Nothing to score.")
        return

    # Normalize column names to canonical (in case of case differences)
    df = df.rename(columns={c: CANON.get(str(c).strip().lower(), c) for c in df.columns})

    # Output context columns
    keep_cols = [c for c in ["id", "date", "Store ID", "Product ID", "demand"] if c in df.columns]
    out_base = df[keep_cols].copy()
    if "date" in out_base.columns:
        out_base["date"] = pd.to_datetime(out_base["date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("").astype(str)

    # Load model and prepare inputs like the old script
    model = mlflow.sklearn.load_model(uri)

    X_raw = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore").copy()

    # Pre-cast categoricals and date
    for col in CATEGORICALS:
        if col in X_raw.columns:
            X_raw[col] = X_raw[col].astype(str)
    if "date" in X_raw.columns:
        X_raw["date"] = pd.to_datetime(X_raw["date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("").astype(str)

    # Coerce exactly per model signature
    X = coerce_per_signature(X_raw, model)

    # Final belt and braces before predict
    for col in set(CATEGORICALS + ["date"]):
        if col in X.columns:
            X[col] = X[col].astype(str)

    print(f"[{datetime.utcnow()}] Predicting on {len(X)} rows…")
    yhat = model.predict(X)
    if isinstance(yhat, (pd.Series, pd.DataFrame)):
        yhat = np.asarray(yhat).reshape(-1)
    yhat = yhat.astype(float)

    # Build outputs
    out = out_base.copy()
    out["predicted_demand"] = yhat
    if "demand" in out.columns:
        y_true = pd.to_numeric(out["demand"], errors="coerce").values.astype(float)
        out["abs_error"] = np.abs(y_true - out["predicted_demand"])
        out["smape_row"] = 2.0 * np.abs(out["predicted_demand"] - y_true) / (
            np.abs(out["predicted_demand"]) + np.abs(y_true) + 1e-8
        )

    out["model_name"] = name
    out["model_version"] = ver
    out["model_uri"] = uri
    out["predicted_at"] = datetime.utcnow().isoformat(timespec="seconds")

    # Save locally
    save_outputs(name, ver, uri, run_id, cutoff, out, OUTPUT_ROOT)
    print(f"[{datetime.utcnow()}] Done.")


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except Exception as e:
        import traceback
        print(f"[{datetime.utcnow()}] RF inference failed: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
