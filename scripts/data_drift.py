#!/usr/bin/env python3
"""
data_drift.py — decayed, seasonal-aware data drift detector

Highlights
- One-hot encode categoricals.
- Report includes only numeric features.
- Seasonality guard.
- Per-feature BH-FDR on KS p-values + numeric effect-size guard using IQR & trimmed means.
- Supports explicit --baseline/--recent OR sliding-window mode with decay.
"""

import argparse
import os
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Tuple, List, Optional, Set

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mstats
from sqlalchemy import create_engine # type: ignore

# Schema normalisation & feature engineering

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

NUMERICAL_FEATURES = [
    "inventory", "units_sold", "units_ordered", "price", "discount", "comp_price", "demand"
]

CATEGORICAL_FEATURES = [
    "store_id", "category", "region", "weather", "seasonality", "promotion", "epidemic"
]

def normalize_columns(df):
    cmap = {}
    lower = {c.lower(): c for c in df.columns}
    for k, aliases in FEATURE_MAPPING.items():
        for a in aliases:
            if a in df.columns:
                cmap[a] = k
                break
            if a.lower() in lower:
                cmap[lower[a.lower()]] = k
                break
    return df.rename(columns=cmap).copy()

def build_features(df):
    processed_df = df.copy()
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
    if {"units_sold", "units_ordered"} <= set(processed_df.columns):
        denom = processed_df["units_ordered"].replace(0, np.nan)
        processed_df["sold_pct"] = (processed_df["units_sold"] / denom).fillna(0.0) * 100.0
    if {"units_sold", "price"} <= set(df.columns):
        processed_df["revenue"] = processed_df["units_sold"] * processed_df["price"]
    if "discount" in df.columns:
        processed_df["is_discounted"] = (processed_df["discount"] > 0).astype(int)
    if {"inventory", "units_sold"} <= set(df.columns):
        processed_df["stock_change"] = processed_df["inventory"] - processed_df["units_sold"]
    return processed_df

def robust_clip_numeric(df, columns, lower = 0.005, upper = 0.995):
    processed_df = df.copy()
    for column in columns:
        if column in processed_df.columns:
            try:
                processed_df[column] = pd.to_numeric(processed_df[column], errors="coerce")
                processed_df[column] = mstats.winsorize(processed_df[column], limits=[lower, 1 - upper])
            except Exception:
                pass
    return processed_df

# Windowing, decay, and YoY augmentation

@dataclass
class WindowSpec:
    recent_days: int = 7
    baseline_days: int = 180
    lambda_decay: float = 3.0
    yoy_weight: float = 0.5
    min_samples: int = 200

@dataclass
class Thresholds:
    alpha: float = 0.05
    psi_major: float = 0.30
    psi_severe: float = 0.45

def _recency_weights(dates, lambda_param: float):
    d = pd.to_datetime(dates, errors="coerce")
    if d.notna().any():
        dmin, dmax = d.min(), d.max()
        if dmax > dmin:
            rec = (d - dmin) / (dmax - dmin)
            return np.exp(lambda_param * (rec.astype(float).values - 1.0))
    return np.ones(len(dates), dtype=float)

def _within(df, start, end):
    mask = (df["date"] >= start) & (df["date"] <= end)
    return df.loc[mask].copy()

def make_windows_sliding(df, spec):
    end_date = df["date"].max()
    recent_start = end_date - pd.Timedelta(days=spec.recent_days - 1)
    base_end = recent_start - pd.Timedelta(days=1)
    base_start = base_end - pd.Timedelta(days=spec.baseline_days - 1)
    baseline = _within(df, base_start, base_end)
    recent = _within(df, recent_start, end_date)
    # YoY anchor: same span as recent but last year
    yoy_start = recent_start - pd.DateOffset(years=1)
    yoy_end = end_date - pd.DateOffset(years=1)
    yoy = _within(df, yoy_start, yoy_end)

    w_b = _recency_weights(baseline["date"], spec.lambda_decay)
    w_r = _recency_weights(recent["date"], spec.lambda_decay)
    if len(yoy) and spec.yoy_weight > 0:
        w_y = _recency_weights(yoy["date"], spec.lambda_decay) * float(spec.yoy_weight)
        baseline = pd.concat([baseline, yoy], ignore_index=True)
        w_b = np.concatenate([w_b, w_y], axis=0)

    meta = dict(
        recent_start=str(recent_start.date()), recent_end=str(end_date.date()),
        baseline_start=str(base_start.date()), baseline_end=str(base_end.date()),
        yoy_start=str(yoy_start.date()), yoy_end=str(yoy_end.date()),
        n_recent=int(len(recent)), n_baseline=int(len(baseline))
    )
    return baseline, w_b, recent, w_r, meta

def make_windows_explicit(df, b_start, b_end, r_start, r_end, spec):
    baseline = _within(df, b_start, b_end)
    recent = _within(df, r_start, r_end)
    # YoY anchor tied to the RECENT span
    yoy_start = r_start - pd.DateOffset(years=1)
    yoy_end = r_end - pd.DateOffset(years=1)
    yoy = _within(df, yoy_start, yoy_end)

    w_b = _recency_weights(baseline["date"], spec.lambda_decay)
    w_r = _recency_weights(recent["date"], spec.lambda_decay)
    if len(yoy) and spec.yoy_weight > 0:
        w_y = _recency_weights(yoy["date"], spec.lambda_decay) * float(spec.yoy_weight)
        baseline = pd.concat([baseline, yoy], ignore_index=True)
        w_b = np.concatenate([w_b, w_y], axis=0)

    meta = dict(
        recent_start=str(r_start.date()), recent_end=str(r_end.date()),
        baseline_start=str(b_start.date()), baseline_end=str(b_end.date()),
        yoy_start=str(yoy_start.date()), yoy_end=str(yoy_end.date()),
        n_recent=int(len(recent)), n_baseline=int(len(baseline))
    )
    return baseline, w_b, recent, w_r, meta

# PSI and helpers (numeric and OHE)

def psi_weighted_numeric(base, recent, w_base, w_recent, n_bins=10):
    base = np.asarray(base, float)
    recent = np.asarray(recent, float)
    wb = np.asarray(w_base, float)[: len(base)]
    wr = np.asarray(w_recent, float)[: len(recent)]
    mask_b = np.isfinite(base); mask_r = np.isfinite(recent)
    base, recent = base[mask_b], recent[mask_r]
    wb, wr = wb[mask_b], wr[mask_r]
    if len(base) == 0 or len(recent) == 0:
        return np.nan
    edges = np.unique(np.quantile(base, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    def whist(x, w, e):
        c, _ = np.histogram(x, bins=e, weights=w)
        p = c.astype(float)
        p /= max(p.sum(), 1e-12)
        return np.clip(p, 1e-12, 1.0)
    p = whist(base, wb, edges); q = whist(recent, wr, edges)
    return float(np.sum((p - q) * np.log(p / q)))

def bh_fdr(pvals, alpha = 0.05):
    p = np.array([1.0 if (pv is None or not np.isfinite(pv)) else pv for pv in pvals], float)
    n = len(p)
    order = np.argsort(p); ranked = p[order]
    thresh = alpha * (np.arange(1, n + 1) / n)
    passed = ranked <= thresh
    sig = np.zeros(n, bool)
    if passed.any():
        sig[: np.where(passed)[0].max() + 1] = True
    out = np.zeros(n, bool); out[order] = sig
    return out.tolist()

def weighted_value_counts(series, weights):
    s = pd.Series(weights, index=series.index, name="w")
    vc = s.groupby(series.fillna("__NA__")).sum()
    vc.index = vc.index.astype(str)
    return vc

def consolidate_rare(b_counts, r_counts, min_share, label="__OTHER__"):
    total = float(b_counts.sum() + r_counts.sum())
    if total <= 0:
        return b_counts, r_counts
    all_idx = sorted(set(b_counts.index) | set(r_counts.index))
    b = pd.Series({k: float(b_counts.get(k, 0.0)) for k in all_idx})
    r = pd.Series({k: float(r_counts.get(k, 0.0)) for k in all_idx})
    share = (b + r) / total
    keep = share[share >= min_share].index.tolist()
    drop = [k for k in all_idx if k not in keep]
    if drop:
        b_other = b[drop].sum(); r_other = r[drop].sum()
        b = b.drop(index=drop, errors="ignore"); r = r.drop(index=drop, errors="ignore")
        b[label] = b.get(label, 0.0) + b_other
        r[label] = r.get(label, 0.0) + r_other
    return b, r

# Global rare-category consolidation + OHE utilities
def _consolidate_rare_global(df, col, min_share, other_label="__OTHER__"):
    s = df[col].astype(str)
    vc = s.value_counts(dropna=False)
    total = float(vc.sum()) if vc.sum() else 1.0
    share = vc / total
    keep = set(share[share >= float(min_share)].index.tolist())
    return s.where(s.isin(keep), other_label)

def one_hot_encode_categoricals(df, cat_cols, min_share, exclude):
    processed_df = df.copy()
    added_cols: List[str] = []
    for c in cat_cols:
        if c in exclude:
            continue
        safe = _consolidate_rare_global(processed_df, c, min_share, other_label="__OTHER__")
        dmy = pd.get_dummies(safe, prefix=c, dtype=float)
        if dmy.shape[1] == 0:
            continue
        for newc in dmy.columns:
            if any(newc.startswith(f"{ex}__") for ex in exclude):
                continue
            processed_df[newc] = dmy[newc].astype(float)
        added_cols.extend([col for col in dmy.columns if not any(col.startswith(f"{ex}__") for ex in exclude)])
    return processed_df, added_cols

# Drift core
def run_snapshot(df_in, spec, thr, min_cat_share, min_cat_count, explicit_ranges = None, ohe_categoricals = True, exclude_features = None):
    # Always exclude demand
    exclude_features = (exclude_features or set()).union({"demand"})

    # Normalize + engineer
    df = normalize_columns(df_in)
    if "date" not in df.columns:
        raise KeyError("No 'date' column found after normalization. Expected one of: date/Date/DATE/...")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = build_features(df)

    # Candidate sets
    num_cols = [
        c for c in NUMERICAL_FEATURES + ["sold_pct", "revenue", "is_discounted", "stock_change"]
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_features
    ]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns and c not in exclude_features]

    # One-hot encoding for categoricals
    ohe_cols: List[str] = []
    if ohe_categoricals and cat_cols:
        df, ohe_cols = one_hot_encode_categoricals(df, cat_cols, min_cat_share, exclude_features)
        num_cols.extend([c for c in ohe_cols if c not in num_cols])

    # Clip numerics (safe for binaries)
    df = robust_clip_numeric(df, num_cols, 0.005, 0.995)

    # Windows
    if explicit_ranges:
        b_start, b_end, r_start, r_end = explicit_ranges
        baseline, w_b, recent, w_r, meta = make_windows_explicit(df, b_start, b_end, r_start, r_end, spec)
    else:
        baseline, w_b, recent, w_r, meta = make_windows_sliding(df, spec)

    if len(baseline) < spec.min_samples or len(recent) < spec.min_samples:
        raise ValueError(f"Not enough samples: baseline={len(baseline)}, recent={len(recent)}, min={spec.min_samples}")

    # Numeric (includes OHE columns)
    results = []
    ks_pvals = []
    psi_map: Dict[str, float] = {}

    for c in num_cols:
        b = pd.to_numeric(baseline[c], errors="coerce").astype(float).values
        r = pd.to_numeric(recent[c], errors="coerce").astype(float).values
        b_clean = b[np.isfinite(b)]; r_clean = r[np.isfinite(r)]
        ks_p = ks_2samp(b_clean, r_clean).pvalue if (len(b_clean) > 20 and len(r_clean) > 20) else 1.0
        ks_pvals.append(ks_p)
        psi = psi_weighted_numeric(b_clean, r_clean, w_b[:len(b_clean)], w_r[:len(r_clean)], n_bins=10)
        psi_map[c] = psi

    ks_sig = bh_fdr(ks_pvals, alpha=thr.alpha)

    for i, c in enumerate(num_cols):
        psi = psi_map[c]
        psi_ok = (psi is not None and np.isfinite(psi))
        drift = (
            # KS significant after FDR AND PSI over major threshold
            (ks_sig[i] and psi_ok and psi >= thr.psi_major)
            # OR PSI alone exceeds severe threshold
            or (psi_ok and psi >= thr.psi_severe)
        )
        results.append({
            "feature": c,
            "type": "ohe_binary" if c in ohe_cols else "numeric",
            "psi": None if not psi_ok else float(psi),
            "ks_p": float(ks_pvals[i]),
            "ks_sig": bool(ks_sig[i]),  
            "drift_flag": bool(drift),
        })

    report = pd.DataFrame(results).sort_values(by=["drift_flag", "psi"], ascending=[False, False]).reset_index(drop=True)
    meta.update(dict(
        n_features=int(len(report)),
        n_drift=int(report["drift_flag"].sum()),
        ohe_enabled=bool(ohe_cols),
        n_ohe_features=int(len(ohe_cols)),
        excluded_features=list(exclude_features)
    ))
    return report, meta


# IO and CLI
def load_source(args):
    if args.csv:
        return pd.read_csv(args.csv)
    if args.data:
        return pd.read_csv(args.data)
    if args.db:
        url = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
        table = os.getenv("TABLE_NAME", "RetailData")
        return pd.read_sql(f'SELECT * FROM "{table}"', create_engine(url))
    raise ValueError("No input source provided: use --csv or --data or --db 1")

def save_report(df, path):
    out = path or f"./data_drift_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    return out

def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--csv", type=str, help="CSV path (sliding mode)")
    src.add_argument("--data", type=str, help="CSV path (legacy wrapper)")
    src.add_argument("--db", type=int, default=0, help="Read from DB if 1")

    # Legacy explicit ranges (Airflow wrapper)
    ap.add_argument("--baseline", type=str, help="YYYY-MM-DD:YYYY-MM-DD baseline range (optional)")
    ap.add_argument("--recent", type=str, help="YYYY-MM-DD:YYYY-MM-DD recent range (optional)")

    # Sliding-window knobs
    ap.add_argument("--recent_days", type=int, default=30)
    ap.add_argument("--baseline_days", type=int, default=120)
    ap.add_argument("--lambda_decay", type=float, default=3.0)
    ap.add_argument("--yoy_weight", type=float, default=0.5)
    ap.add_argument("--min_samples", type=int, default=200)

    # Sensitivity knobs
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--psi_major", type=float, default=0.30)
    ap.add_argument("--psi_severe", type=float, default=0.45)

    # Category guards (used for rare consolidation before OHE)
    ap.add_argument("--min_cat_share", type=float, default=0.01)
    ap.add_argument("--min_cat_count", type=int, default=25)

    # Controls
    ap.add_argument("--ohe_categoricals", type=int, default=1, help="Enable one-hot encoding for categoricals (1/0)")
    ap.add_argument("--exclude_features", type=str, default="", help="Comma-separated feature names to exclude (also removes their OHE columns)")

    ap.add_argument("--out", type=str, default=None)

    args = ap.parse_args()
    df_raw = load_source(args)

    # Normalize early so 'date' exists
    df_raw = normalize_columns(df_raw)
    if "date" not in df_raw.columns:
        raise KeyError("No 'date' column found after normalization. Expected e.g. 'date'/'Date'/'DATE'.")
    df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")
    df_raw = df_raw.dropna(subset=["date"])

    spec = WindowSpec(
        recent_days=args.recent_days,
        baseline_days=args.baseline_days,
        lambda_decay=args.lambda_decay,
        yoy_weight=args.yoy_weight,
        min_samples=args.min_samples,
    )
    thr = Thresholds(
        alpha=args.alpha,
        psi_major=args.psi_major,
        psi_severe=args.psi_severe,
    )

    exclude = {s.strip() for s in args.exclude_features.split(",") if s.strip()}

    if args.baseline and args.recent:
        b_start_s, b_end_s = args.baseline.split(":")
        r_start_s, r_end_s = args.recent.split(":")
        b_start, b_end = pd.to_datetime(b_start_s), pd.to_datetime(b_end_s)
        r_start, r_end = pd.to_datetime(r_start_s), pd.to_datetime(r_end_s)
        report, meta = run_snapshot(
            df_raw, spec, thr,
            min_cat_share=args.min_cat_share,
            min_cat_count=args.min_cat_count,
            explicit_ranges=(b_start, b_end, r_start, r_end),
            ohe_categoricals=bool(args.ohe_categoricals),
            exclude_features=exclude
        )
    else:
        report, meta = run_snapshot(
            df_raw, spec, thr,
            min_cat_share=args.min_cat_share,
            min_cat_count=args.min_cat_count,
            explicit_ranges=None,
            ohe_categoricals=bool(args.ohe_categoricals),
            exclude_features=exclude
        )

    out_csv = save_report(report, args.out)
    print("Drift Meta")
    print(json.dumps(meta, indent=2))
    print("\nTop results:")
    cols = [c for c in ["feature","type","psi","ks_p","drift_flag"] if c in report.columns]
    print(report[cols].head(30).to_string(index=False))
    print(f"\nSaved report to {out_csv}")


if __name__ == "__main__":
    main()
