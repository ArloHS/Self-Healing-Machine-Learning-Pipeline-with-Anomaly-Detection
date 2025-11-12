#!/usr/bin/env python3
"""
ae_anomaly.py — Autoencoder anomaly detection with one hot encoding, exponential time decay weights to prioritise recent data,
and LIME, and the Prisma source supported.

Outputs:
- /opt/airflow/data/ae_anomaly_scores.csv
- /opt/airflow/data/ae_thresholds.json
- /opt/airflow/data/ae_meta.json
- /opt/airflow/data/ae_lime_topK.json
"""

import argparse, json, os, asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Set
import numpy as np
import pandas as pd
from scipy.stats import mstats

from sklearn.preprocessing import StandardScaler #type: ignore
from tensorflow.keras.models import Model #type: ignore
from tensorflow.keras.layers import Input, Dense #type: ignore
from tensorflow.keras import regularizers #type: ignore
import tensorflow as tf #type: ignore

from lime import lime_tabular #type: ignore

# Prisma client
from prisma import Prisma #type: ignore

# Suppress TensorFlow info messages
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("DATABASE_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")

# Maps various column name formats to standardised feature names
FEATURE_MAPPING = {
    "date": ["date", "Date", "DATE", "timestamp", "Timestamp"],
    "store_id": ["Store ID", "store_id", "storeid", "store"],
    "product_id": ["Product ID", "product_id"],
    "category": ["Category", "category"],
    "region": ["Region", "region"],
    "weather": ["Weather Condition", "weather", "weather_condition"],
    "promotion": ["Promotion", "promotion"],
    "seasonality": ["Seasonality", "seasonality"],
    "epidemic": ["Epidemic", "epidemic"],
    "inventory": ["Inventory Level", "inventory", "inventory_level"],
    "units_sold": ["Units Sold", "units_sold"],
    "units_ordered": ["Units Ordered", "units_ordered"],
    "price": ["Price", "price"],
    "discount": ["Discount", "discount"],
    "comp_price": ["Competitor Pricing", "competitor_pricing", "CompetitorPricing"],
    "demand": ["Demand", "demand"],
}
NUMERICAL_FEATURES = ["inventory","units_sold","units_ordered","price","discount","comp_price","demand"]
CATEGORICAL_FEATURES = ["store_id","category","region","weather","seasonality","promotion","epidemic"]

def normalize_columns(df):
    cmap = {}
    lower = {c.lower(): c for c in df.columns}
    for k, aliases in FEATURE_MAPPING.items():
        for a in aliases:
            if a in df.columns: cmap[a] = k; break
            if a.lower() in lower: cmap[lower[a.lower()]] = k; break
    return df.rename(columns=cmap).copy()

def build_features(df):
    processed_df = df.copy()

    # Temporal feature engineering
    if "date" in processed_df.columns:
        d = pd.to_datetime(processed_df["date"], errors="coerce")
        processed_df["date_ordinal"] = d.map(pd.Timestamp.toordinal)
        processed_df["dayofweek"] = d.dt.dayofweek
        processed_df["month"] = d.dt.month
        try:
            iso = d.dt.isocalendar()
            processed_df["week"] = iso.week.astype(float)
        except Exception:
            pass
    
    # Business metric feature engineering
    if {"units_sold","units_ordered"} <= set(processed_df.columns):
        denomimator = processed_df["units_ordered"].replace(0, np.nan)
        processed_df["sold_pct"] = (processed_df["units_sold"] / denomimator).fillna(0.0) * 100.0
    if {"units_sold","price"} <= set(df.columns):
        processed_df["revenue"] = processed_df["units_sold"] * processed_df["price"]
    if "discount" in processed_df.columns:
        processed_df["is_discounted"] = (processed_df["discount"] > 0).astype(int)
    if {"inventory","units_sold"} <= set(processed_df.columns):
        processed_df["stock_change"] = processed_df["inventory"] - processed_df["units_sold"]
    return processed_df

def winsorize_numeric(df, columns, lower=0.005, upper=0.995):
    processed_df = df.copy()
    for column in columns:
        if column in processed_df.columns:
            try:
                processed_df[column] = pd.to_numeric(processed_df[column], errors="coerce")
                processed_df[column] = mstats.winsorize(processed_df[column], limits=[lower, 1 - upper])
            except Exception:
                pass
    return processed_df

def _consolidate_rare_global(df, column, min_share, other="__OTHER__"):
    string_series = df[column].astype(str)
    value_counts = string_series.value_counts(dropna=False)
    total_count = float(value_counts.sum()) if value_counts.sum() else 1.0
    share_ratio = value_counts / total_count
    keep_categories = set(share_ratio[share_ratio >= float(min_share)].index.tolist())
    return string_series.where(string_series.isin(keep_categories), other)

def ohe_all(df, cat_columns, min_share=0.01, exclude=set()):
    processed_df = df.copy()
    encoded_columns = []
    for column in cat_columns:
        if column in exclude:
            continue

        # Consolidate rare categories before one-hot encoding
        consolidated_series = _consolidate_rare_global(df, column, min_share, other="__OTHER__")
        dummy_variables = pd.get_dummies(consolidated_series, prefix=column, dtype=float)

        for new_column in dummy_variables.columns:
            if any(new_column.startswith(f"{ex}__") for ex in exclude): continue
            processed_df[new_column] = dummy_variables[new_column].astype(float)

        encoded_columns.extend([new_column for new_column in dummy_variables.columns if not any(new_column.startswith(f"{ex}__") for ex in exclude)])
    return processed_df, encoded_columns

@dataclass
class WindowSpec:
    recent_days: int = 30
    baseline_days: int = 120
    # Controls exponential decay rate for weighting
    lambda_decay: float = 2.0
    # Weight given to year-over-year comparison data
    yoy_weight: float = 0.5
    # Minimum samples required for training
    min_samples: int = 200

def _calculate_recency_weights(dates, lambda_param):
    d = pd.to_datetime(dates, errors="coerce")
    if d.notna().any():
        dmin, dmax = d.min(), d.max()
        if dmax > dmin:
            recency_ratio = (d - dmin) / (dmax - dmin)
            return np.exp(lambda_param * (recency_ratio.astype(float).values - 1.0))
    return np.ones(len(dates), dtype=float)

def _filter_by_date_range(df, start, end):
    mask = (df["date"] >= start) & (df["date"] <= end)
    return df.loc[mask].copy()

def make_windows(df, spec, b_start, b_end, r_start, r_end):
    baseline = _filter_by_date_range(df, b_start, b_end)
    recent   = _filter_by_date_range(df, r_start, r_end)

    # Calculate year-over-year comparison period
    yoy_start = r_start - pd.DateOffset(years=1)
    yoy_end   = r_end   - pd.DateOffset(years=1)
    yoy = _filter_by_date_range(df, yoy_start, yoy_end)

    # Calculate weights with exponential decay
    w_b = _calculate_recency_weights(baseline["date"], spec.lambda_decay)
    w_r = _calculate_recency_weights(recent["date"], spec.lambda_decay)
    if len(yoy) and spec.yoy_weight > 0:
        w_y = _calculate_recency_weights(yoy["date"], spec.lambda_decay) * float(spec.yoy_weight)
        baseline = pd.concat([baseline, yoy], ignore_index=True)
        w_b = np.concatenate([w_b, w_y], axis=0)

    meta = dict(
        baseline_start=str(b_start.date()), baseline_end=str(b_end.date()),
        recent_start=str(r_start.date()), recent_end=str(r_end.date()),
        yoy_start=str(yoy_start.date()), yoy_end=str(yoy_end.date()),
        n_baseline=int(len(baseline)), n_recent=int(len(recent))
    )
    return baseline, w_b, recent, w_r, meta

def build_autoencoder(input_dim, latent = 16):
    input_layer = Input(shape=(input_dim,))
    encoded   = Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(input_layer)
    bottleneck   = Dense(latent, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(encoded)
    decoded   = Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(bottleneck)
    outpu_layer = Dense(input_dim, activation="linear")(decoded)
    autoencoder_model = Model(inputs=input_layer, outputs=outpu_layer)
    autoencoder_model.compile(optimizer="adam", loss="mse")
    return autoencoder_model

def calculate_reconstruction_mse(model, X):
    pred = model.predict(X, verbose=0)
    err = np.mean((pred - X) ** 2, axis=1)
    return err

# Prisma fetch the data
async def _fetch_prisma(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    """
    Fetches retail data from Prisma database for specified date range.
    Uses a superset window to ensure consistent preprocessing across categories.
    """
    db = Prisma()
    await db.connect()
    # Note: placeholder style may vary with prisma-python version. '$1/$2' works on Postgres.
    sql = '''
    SELECT
      date,
      "Store ID"           AS "Store ID",
      "Product ID"         AS "Product ID",
      category             AS category,
      region               AS region,
      "Inventory Level"    AS "Inventory Level",
      "Units Sold"         AS "Units Sold",
      "Units Ordered"      AS "Units Ordered",
      price                AS price,
      discount             AS discount,
      "Weather Condition"  AS "Weather Condition",
      promotion            AS promotion,
      "Competitor Pricing" AS "Competitor Pricing",
      seasonality          AS seasonality,
      epidemic             AS epidemic,
      demand               AS demand
    FROM "RetailData"
    WHERE date BETWEEN $1 AND $2
    '''
    rows = await db.query_raw(sql, start_date.date().isoformat(), end_date.date().isoformat())
    await db.disconnect()
    df = pd.DataFrame.from_records(rows)
    return df

def fetch_prisma_df(b_start, b_end, r_start, r_end):
    # Pull from YoY-anchored start through recent end for consistent preprocessing
    yoy_start = r_start - pd.DateOffset(years=1)
    fetch_start = min(b_start, yoy_start)
    fetch_end   = r_end
    df = asyncio.run(_fetch_prisma(fetch_start, fetch_end))
    return df

# Main function
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["prisma","csv"], default="prisma")
    ap.add_argument("--data", help="CSV path (only if --source=csv)")
    ap.add_argument("--baseline", required=True, help="YYYY-MM-DD:YYYY-MM-DD")
    ap.add_argument("--recent",   required=True, help="YYYY-MM-DD:YYYY-MM-DD")
    ap.add_argument("--lambda_decay", type=float, default=2.0)
    ap.add_argument("--yoy_weight",   type=float, default=0.5)
    ap.add_argument("--min_samples",  type=int,   default=200)
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--mu_k",       type=float, default=3.0)
    ap.add_argument("--top_k",      type=int,   default=3)
    ap.add_argument("--out_scores",     type=str, required=True)
    ap.add_argument("--out_thresholds", type=str, required=True)
    ap.add_argument("--out_meta",       type=str, required=True)
    args = ap.parse_args()

    b_start_s, b_end_s = args.baseline.split(":")
    r_start_s, r_end_s = args.recent.split(":")
    b_start, b_end = pd.to_datetime(b_start_s), pd.to_datetime(b_end_s)
    r_start, r_end = pd.to_datetime(r_start_s), pd.to_datetime(r_end_s)

    # Load data from Prisma
    if args.source == "prisma":
        df = fetch_prisma_df(b_start, b_end, r_start, r_end)
        if df.empty:
            raise ValueError("Prisma returned no rows in the requested range.")
        # Apply canonical column name mapping
        df = normalize_columns(df)
    else:
        if not args.data:
            raise ValueError("--data is required when --source=csv")
        df = pd.read_csv(args.data)
        df = normalize_columns(df)

    if "date" not in df.columns:
        raise KeyError("No 'date' column after normalization.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if df.empty:
        raise ValueError("No valid dated rows in input.")

    # Feature engineering and OHE
    df = build_features(df)
    exclude = {"demand"}
    num_columns = [column for column in NUMERICAL_FEATURES + ["date_ordinal","dayofweek","month","week","sold_pct","revenue","is_discounted","stock_change"]
                if column in df.columns and column not in exclude]
    cat_cols = [column for column in CATEGORICAL_FEATURES if column in df.columns and column not in exclude]
    df_ohe, ohe_columns = ohe_all(df, cat_cols, min_share=0.01, exclude=exclude)
    feat_cols = list(dict.fromkeys(num_columns + ohe_columns))
    df_ohe = winsorize_numeric(df_ohe, num_columns, lower=0.005, upper=0.995)

    # Build windows from the combined DF (contains baseline + recent + YoY)
    spec = WindowSpec(
        recent_days=(r_end - r_start).days + 1,
        baseline_days=(b_end - b_start).days + 1,
        lambda_decay=args.lambda_decay,
        yoy_weight=args.yoy_weight,
        min_samples=args.min_samples
    )
    baseline, w_b, recent, w_r, meta = make_windows(df_ohe, spec, b_start, b_end, r_start, r_end)
    if len(baseline) < spec.min_samples or len(recent) < spec.min_samples:
        raise ValueError(f"Not enough samples: baseline={len(baseline)}, recent={len(recent)}, min={spec.min_samples}")

    # Matrices
    Xb = baseline[feat_cols].astype(float).fillna(0.0).values
    Xr = recent[feat_cols].astype(float).fillna(0.0).values

    # Scale on baseline only
    scaler = StandardScaler()
    Xb_s = scaler.fit_transform(Xb)
    Xr_s = scaler.transform(Xr)

    # Train auto encoder with lambda-decay
    tf.config.threading.set_intra_op_parallelism_threads(os.cpu_count() or 4)
    tf.config.threading.set_inter_op_parallelism_threads(os.cpu_count() or 4)

    model = build_autoencoder(Xb_s.shape[1], latent=min(16, max(8, Xb_s.shape[1] // 4)))
    model.fit(
        Xb_s, Xb_s,
        epochs=50, batch_size=64, verbose=0, shuffle=True,
        sample_weight=w_b / (w_b.mean() if w_b.mean() else 1.0),
        validation_split=0.1
    )

    # Thresholds from baseline recon
    mse_b = calculate_reconstruction_mse(model, Xb_s)
    mu, sd = float(np.mean(mse_b)), float(np.std(mse_b))
    thr_pct = float(np.percentile(mse_b, args.percentile))
    thr_muK = float(mu + args.mu_k * sd)

    # Recent scoring & flags
    mse_r = calculate_reconstruction_mse(model, Xr_s)
    thr = thr_pct
    flags = (mse_r > thr).astype(int)

    # Save scores for RECENT only
    scores = pd.DataFrame({
        "date": recent["date"].dt.strftime("%Y-%m-%d").values,
        "row_id": recent.index.values,
        "mse": mse_r,
        "threshold": thr,
        "is_anomaly": flags,
    })
    out_scores = Path(args.out_scores)
    out_scores.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_scores, index=False)

    # Save thresholds & meta
    thresholds = {
        "baseline_mu": mu, "baseline_sigma": sd,
        "percentile": args.percentile, "threshold_percentile": thr_pct,
        "mu_k": args.mu_k, "threshold_mu_k": thr_muK,
        "used_threshold": "percentile",
        "feature_count": len(feat_cols)
    }
    Path(args.out_thresholds).write_text(json.dumps(thresholds, indent=2))
    meta.update({
        "features": feat_cols,
        "n_ohe_features": len([c for c in feat_cols if c not in num_columns]),
        "settings": {
            "lambda_decay": args.lambda_decay,
            "yoy_weight": args.yoy_weight,
            "epochs": 50,
            "batch_size": 64
        }
    })
    Path(args.out_meta).write_text(json.dumps(meta, indent=2))

    # LIME explanations for top-K anomalies
    top_k = int(args.top_k)
    if top_k > 0 and flags.sum() > 0:
        order = np.argsort(-mse_r)
        sel = [i for i in order[:top_k] if flags[i] == 1] or [int(order[0])]
        expl_lime = lime_tabular.LimeTabularExplainer(
            training_data=Xb_s,
            feature_names=feat_cols,
            mode="regression"
        )
        f = lambda x: np.mean((model.predict(x, verbose=0) - x) ** 2, axis=1)
        out_lime = []
        for idx in sel:
            x_row = Xr_s[idx:idx+1]
            exp = expl_lime.explain_instance(
                data_row=x_row[0],
                predict_fn=f,
                num_features=min(10, len(feat_cols))
            )
            lime_list = exp.as_list()
            out_lime.append({
                "recent_row_id": int(recent.index.values[idx]),
                "date": str(recent["date"].iloc[idx].date()),
                "mse": float(mse_r[idx]),
                "lime_top": [(k, float(v)) for k, v in lime_list],
            })
        Path("/opt/airflow/data/ae_lime_topK.json").write_text(json.dumps(out_lime, indent=2))

    print("Autoencoder anomaly analysis complete.")
    print(f"Saved: {out_scores}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
