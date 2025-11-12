#!/usr/bin/env python3

import os
import sys
import json
import tempfile
from datetime import datetime, date, timezone
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text as sql_text

import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))

# Config
DB_URL = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData") 
MODEL_NAME = os.getenv("MODEL_NAME", "Demand_Forecasting_XGB_Model_1")
MODEL_VERSION = os.getenv("MODEL_VERSION") 
DATA_MAX_TAG_KEY = os.getenv("DATA_MAX_TAG_KEY", "data_max_date")
OVERRIDE_START_DATE = os.getenv("OVERRIDE_START_DATE") 
FALLBACK_DATA_MAX_DATE = os.getenv("FALLBACK_DATA_MAX_DATE")

OUTPUT_ROOT = os.getenv("OUTPUT_ROOT", "/opt/airflow/data/experiments")
os.makedirs(OUTPUT_ROOT, exist_ok=True)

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

RAW_CATEGORICALS = ["Store ID", "category", "region", "Weather Condition", "seasonality"]

def _generic_xgb_names(fnames):
    if not fnames or not isinstance(fnames, list):
        return True
    return all(isinstance(v, str) and v.startswith("f") and v[1:].isdigit() for v in fnames)

def _now_utc():
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _now_z():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _clean_date_env(val):
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s == "" or s.lower() in {"none", "null", "nil"} else s


def smape(y_true, y_pred, eps: float = 1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + eps)))


def resolve_model_and_cutoff():
    c = MlflowClient()

    def pick_version():
        if MODEL_VERSION:
            return str(MODEL_VERSION)
        for mv in c.search_model_versions("tags.champion = 'true'"):
            if mv.name == MODEL_NAME:
                return str(mv.version)
        mvs = c.search_model_versions(f"name = '{MODEL_NAME}'")
        if not mvs:
            raise LookupError(f"No versions found for model '{MODEL_NAME}'")
        return str(max(mvs, key=lambda m: int(m.version)).version)

    ver = pick_version()
    mv = c.get_model_version(MODEL_NAME, ver)
    uri, run_id = f"models:/{mv.name}/{mv.version}", mv.run_id

    override = _clean_date_env(os.getenv("OVERRIDE_START_DATE"))
    if override:
        cutoff = pd.to_datetime(override, format="%Y-%m-%d", errors="raise").date()
        print(f"Using OVERRIDE_START_DATE = {cutoff}")
        return uri, mv.name, str(mv.version), run_id, cutoff

    tag_val = (mv.tags or {}).get(DATA_MAX_TAG_KEY) or c.get_run(run_id).data.tags.get(DATA_MAX_TAG_KEY)
    fb = _clean_date_env(os.getenv("FALLBACK_DATA_MAX_DATE"))
    if tag_val:
        cutoff = pd.to_datetime(tag_val, format="%Y-%m-%d", errors="raise").date()
    elif fb:
        cutoff = pd.to_datetime(fb, format="%Y-%m-%d", errors="raise").date()
    else:
        raise ValueError(
            f"Cutoff unknown"
        )
    return uri, mv.name, str(mv.version), run_id, cutoff


def _find_file(root, filename):
    for d, _, files in os.walk(root):
        if filename in files:
            return os.path.join(d, filename)
    return None


def fetch_expected_feature_spec(
    client, model_name, model_version
):
    mv = client.get_model_version(model_name, str(model_version))
    run_id = mv.run_id
    expected_names, cat_map = None, None

    with tempfile.TemporaryDirectory() as tmp:
        client.download_artifacts(run_id, "", tmp)
        p_feat = (
            _find_file(tmp, "feature_names_xgb.txt")
            or _find_file(tmp, "feature_names_rf.txt")
            or _find_file(tmp, "feature_names.txt")
        )
        p_cat = _find_file(tmp, "ohe_categories.json")

        if p_feat and os.path.exists(p_feat):
            with open(p_feat, "r") as f:
                expected_names = [ln.strip() for ln in f if ln.strip()]

        if p_cat and os.path.exists(p_cat):
            with open(p_cat, "r") as f:
                cat_map = json.load(f)

    return expected_names, cat_map


def read_db_after(engine, table_env_value, cutoff):
    table_quoted = (
        table_env_value if (table_env_value.startswith('"') and table_env_value.endswith('"'))
        else f'"{table_env_value}"'
    )

    sql_safe = f'''
    SELECT *
    FROM {table_quoted}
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

    with engine.begin() as conn:
        df_all = pd.read_sql(f'SELECT * FROM {table_quoted} ORDER BY "date" ASC', conn)

    if "date" not in df_all.columns:
        raise KeyError(f'Table {table_env_value!r} missing "date" column')
    dt = pd.to_datetime(df_all["date"], errors="coerce")
    return df_all.loc[dt.dt.date > cutoff].copy()

def build_engineered_columns(df):
    X = df.rename(columns={c: CANON.get(str(c).strip().lower(), c) for c in df.columns}).copy()

    for c in RAW_CATEGORICALS:
        if c in X.columns:
            X[c] = X[c].astype(str)

    if "date" in X.columns:
        d = pd.to_datetime(X["date"], errors="coerce")
        X["date"] = d.dt.strftime("%Y-%m-%d").fillna("")
        X["date_ordinal"] = d.map(pd.Timestamp.toordinal)
        X["dayofweek"] = d.dt.dayofweek
        X["month"] = d.dt.month
        try:
            iso = d.dt.isocalendar()
            X["week"] = iso.week.astype("Int64").astype(float)
        except Exception:
            X["week"] = d.dt.week.astype(float)
        if d.notna().any():
            dmin, dmax = d.min(), d.max()
            X["recency_weight"] = 0.0 if dmax <= dmin else (d - dmin).dt.total_seconds() / (dmax - dmin).total_seconds()
        else:
            X["recency_weight"] = 0.0

    if {"Units Sold", "Units Ordered"} <= set(X.columns):
        denom = X["Units Ordered"].replace(0, np.nan)
        X["sold_pct"] = (X["Units Sold"] / denom).fillna(0.0) * 100.0
    price_col = "price" if "price" in X.columns else ("Price" if "Price" in X.columns else None)
    if price_col and "Units Sold" in X.columns:
        X["revenue"] = X["Units Sold"] * X[price_col]
    disc_col = "discount" if "discount" in X.columns else ("Discount" if "Discount" in X.columns else None)
    if disc_col:
        X["is_discounted"] = (X[disc_col] > 0).astype(int)
    if {"Inventory Level", "Units Sold"} <= set(X.columns):
        X["stock_change"] = X["Inventory Level"] - X["Units Sold"]

    if "recency_weight" in X:  X["Recency Weight"]  = X["recency_weight"]
    if "sold_pct" in X:        X["Sold Percentage"] = X["sold_pct"]
    if "revenue" in X:         X["Revenue"]         = X["revenue"]
    if "is_discounted" in X:   X["Is Discounted"]   = X["is_discounted"]
    if "stock_change" in X:    X["Stock Change"]    = X["stock_change"]

    return X


def ohe_to_numeric(X, cat_map):
    cat_cols = [c for c in RAW_CATEGORICALS if c in X.columns]
    if not cat_cols:
        return X.copy()

    if cat_map:
        base_cols = [c for c in X.columns if c not in cat_cols]
        frames = [X[base_cols].copy()]
        for col in cat_cols:
            cats = [str(v) for v in cat_map.get(col, [])]
            if not cats:
                cats = [v for v in pd.Series(X[col].astype(str)).dropna().unique().tolist()]
            s = X[col].astype("string").fillna("nan")
            mat = pd.DataFrame(0, index=X.index, columns=[f"{col}_{v}" for v in cats], dtype=int)
            present = s.isin(cats)
            if present.any():
                for v in np.unique(s[present]):
                    mat.loc[s == v, f"{col}_{v}"] = 1
            frames.append(mat)
        out = pd.concat(frames, axis=1)
    else:
        out = pd.get_dummies(X, columns=cat_cols, drop_first=False, dtype=int)

    for c in out.columns:
        if out[c].dtype == "bool":
            continue
        if out[c].dtype == "object":
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    return out


def ensure_out_dir(model_name, version):
    out_dir = os.path.join(OUTPUT_ROOT, model_name, f"v{version}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def save_outputs(name, ver, uri, run_id, cutoff,
                 out_rows, out_root):
    exp_dir = ensure_out_dir(name, ver)
    ts = _now_z()

    pred_csv = os.path.join(exp_dir, f"{name}_v{ver}_predictions_{ts}.csv")
    daily_csv = os.path.join(exp_dir, f"{name}_v{ver}_daily_metrics_{ts}.csv")
    meta_json = os.path.join(exp_dir, f"{name}_v{ver}_metadata_{ts}.json")

    out_rows.to_csv(pred_csv, index=False)
    print(f"Row predictions --> {pred_csv}")

    if "demand" in out_rows.columns:
        daily = (
            out_rows.groupby("date", dropna=False)
            .apply(lambda g: pd.Series({
                "n": int(len(g)),
                "mae": float(np.mean(np.abs(pd.to_numeric(g["demand"], errors="coerce") - g["predicted_demand"]))),
                "smape": smape(pd.to_numeric(g["demand"], errors="coerce").values, g["predicted_demand"].values),
            }))
            .reset_index()
            .sort_values("date")
        )
        daily.to_csv(daily_csv, index=False)
        print(f"Daily MAE/SMAPE --> {daily_csv}")
    else:
        daily_csv = None
        print(f"'demand' not present --> metrics skipped")

    meta = {
        "model_name": name,
        "model_version": ver,
        "model_uri": uri,
        "run_id": run_id,
        "cutoff_tag_key": DATA_MAX_TAG_KEY,
        "cutoff_date": cutoff.isoformat(),
        "generated_at": datetime.utcnow().isoformat(timespec="seconds"),
        "rows_scored": int(len(out_rows)),
        "predictions_csv": pred_csv,
        "daily_metrics_csv": daily_csv,
    }
    with open(meta_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata --> {meta_json}")


def main():
    print(f"XGB inference")
    print(f"DB: {DB_URL} | table: {TABLE_NAME}")

    uri, name, ver, run_id, cutoff = resolve_model_and_cutoff()
    print(f"Model: {uri} (run_id={run_id})")
    print(f"Cutoff `{DATA_MAX_TAG_KEY}` = {cutoff}")

    client = MlflowClient()
    expected_names, cat_map = fetch_expected_feature_spec(client, name, ver)

    engine = create_engine(DB_URL)
    df = read_db_after(engine, TABLE_NAME, cutoff)
    if df.empty:
        print(f"No rows after {cutoff}.")
        return

    keep_cols = [c for c in ["id", "date", "Store ID", "Product ID", "demand"] if c in df.columns]
    out_base = df.rename(columns={c: CANON.get(str(c).strip().lower(), c) for c in df.columns})[keep_cols].copy()
    if "date" in out_base.columns:
        out_base["date"] = pd.to_datetime(out_base["date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("").astype(str)

    feats = build_engineered_columns(df)

    use_xgb_native = False
    booster = None
    try:
        import mlflow.xgboost as mfxgb
        booster = mfxgb.load_model(uri)
        use_xgb_native = True
        print(f"Using native XGBoost booster path")
    except Exception as e:
        print(f"Native XGBoost path unavailable ({e})")

    if use_xgb_native:
        import xgboost as xgb

        Xn = ohe_to_numeric(feats, cat_map)

        trained_feats: Optional[List[str]] = None
        try:
            fnames = getattr(booster, "feature_names", None)
            if fnames and isinstance(fnames, list) and fnames:
                if not all(isinstance(v, str) and v.startswith("f") and v[1:].isdigit() for v in fnames):
                    trained_feats = list(fnames)
        except Exception:
            trained_feats = None

        if not trained_feats and expected_names:
            trained_feats = list(expected_names)

        try:
            n_model = int(json.loads(booster.save_config())["learner"]["learner_model_param"]["num_feature"])
        except Exception:
            n_model = None

        if trained_feats:
            for c in trained_feats:
                if c not in Xn.columns:
                    Xn[c] = 0.0
            Xn = Xn[[c for c in trained_feats if c in Xn.columns]]
            extra = [c for c in Xn.columns if c not in trained_feats]
            if extra:
                Xn = Xn.drop(columns=extra)
        else:
            if expected_names:
                inter = [c for c in expected_names if c in Xn.columns]
                if inter:
                    Xn = Xn[inter]

        for c in Xn.columns:
            if Xn[c].dtype == "bool":
                continue
            Xn[c] = pd.to_numeric(Xn[c], errors="coerce").fillna(0.0).astype(float)

        n_cols = Xn.shape[1]
        if n_model is not None and n_cols != n_model:
            fnames2 = getattr(booster, "feature_names", None)
            if fnames2 and isinstance(fnames2, list) and fnames2 and not all(
                str(v).startswith("f") and str(v)[1:].isdigit() for v in fnames2
            ):
                base = [c for c in fnames2 if c in Xn.columns]
                for c in fnames2:
                    if c not in Xn.columns:
                        Xn[c] = 0.0
                Xn = Xn[fnames2]
                n_cols = Xn.shape[1]

        if n_model is not None and n_cols != n_model:
            print(f"Feature count mismatch: model={n_model}, input={n_cols}.")
        booster_names = getattr(booster, "feature_names", None)
        try:
            n_model = int(json.loads(booster.save_config())["learner"]["learner_model_param"]["num_feature"])
        except Exception:
            n_model = None

        if booster_names and not _generic_xgb_names(booster_names):
            for c in booster_names:
                if c not in Xn.columns:
                    Xn[c] = 0.0
            keep = [c for c in booster_names]
            Xn = Xn[keep]
        else:
            trained_list = expected_names if (expected_names and len(expected_names) > 0) else None

            if trained_list and (n_model is None or len(trained_list) == n_model):
                for c in trained_list:
                    if c not in Xn.columns:
                        Xn[c] = 0.0
                Xn = Xn[[c for c in trained_list if c in Xn.columns]]
            elif n_model is not None:
                Xn = Xn.reindex(sorted(Xn.columns), axis=1)
                if Xn.shape[1] > n_model:
                    Xn = Xn.iloc[:, :n_model]
                elif Xn.shape[1] < n_model:
                    pad = [f"__pad_{i}" for i in range(n_model - Xn.shape[1])]
                    for p in pad:
                        Xn[p] = 0.0
                    Xn = Xn.reindex(columns=list(Xn.columns) + pad)

        for c in Xn.columns:
            if Xn[c].dtype == "bool":
                continue
            Xn[c] = pd.to_numeric(Xn[c], errors="coerce").fillna(0.0).astype(float)

        dm = xgb.DMatrix(Xn)
        yhat = booster.predict(dm)

    else:
        model = mlflow.pyfunc.load_model(uri)
        get_sig = getattr(getattr(model, "metadata", None), "get_input_schema", None)
        if get_sig:
            schema = model.metadata.get_input_schema()
            req = [cs.name for cs in schema.inputs]

            X = feats.copy()

            def _tag(dt) -> str:
                s = str(dt).lower()
                if "string" in s: return "string"
                if "boolean" in s: return "boolean"
                if "long" in s: return "long"
                if "integer" in s or "int" in s: return "integer"
                if "double" in s or "float" in s: return "float"
                return "float"

            for cs in schema.inputs:
                name, tag = cs.name, _tag(cs.type)
                if name not in X.columns:
                    if tag == "string": X[name] = ""
                    elif tag == "boolean": X[name] = False
                    elif tag in ("integer", "long"): X[name] = 0
                    else: X[name] = 0.0

            for cs in schema.inputs:
                name, tag = cs.name, _tag(cs.type)
                if tag == "string":
                    X[name] = X[name].astype(str, copy=False)
                elif tag == "boolean":
                    X[name] = X[name].astype(bool, copy=False)
                elif tag == "integer":
                    X[name] = pd.to_numeric(X[name], errors="coerce").fillna(0).astype("int32", copy=False)
                elif tag == "long":
                    X[name] = pd.to_numeric(X[name], errors="coerce").fillna(0).astype("int64", copy=False)
                else:
                    X[name] = pd.to_numeric(X[name], errors="coerce").fillna(0.0).astype("float64", copy=False)

            X = X[req]
            print(f"Predicting on {len(X)} rows with {X.shape[1]}")
            yhat = model.predict(X)
        else:
            model = mlflow.pyfunc.load_model(uri)
            Xn = ohe_to_numeric(feats, cat_map)
            if expected_names:
                for c in expected_names:
                    if c not in Xn.columns:
                        Xn[c] = 0
                Xn = Xn[expected_names]
            for c in Xn.columns:
                if Xn[c].dtype == "bool":
                    continue
                Xn[c] = pd.to_numeric(Xn[c], errors="coerce").fillna(0.0).astype(float)
            print(f"Predicting on {len(Xn)} rows with {Xn.shape[1]} numeric columns…")
            yhat = model.predict(Xn)

    if isinstance(yhat, (pd.Series, pd.DataFrame)):
        yhat = np.asarray(yhat).reshape(-1)
    yhat = yhat.astype(float)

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

    exp_dir = ensure_out_dir(name, ver)
    save_outputs(name, ver, uri, run_id, cutoff, out, OUTPUT_ROOT)


if __name__ == "__main__":
    try:
        main()
        sys.exit(0)
    except Exception as e:
        import traceback
        print(f"XGB inference failed: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
