#!/usr/bin/env python3
"""
ae_detect_wrapper.py — Table/CSV-driven windowing + decision wrapper for autoencoder anomaly detection.

This script serves as a wrapper that:
1. Loads data from either a database table or CSV file
2. Determines temporal windows for analysis based on the latest date in the data
3. Executes the core autoencoder anomaly detection script (ae_anomaly.py)
4. Makes decisions based on anomaly rates and thresholds
5. Archives results and maintains historical records
6. Generates a final anomaly flag for downstream pipeline processes

The wrapper handles data source abstraction, window calculation, and decision logic
while delegating the actual anomaly detection to the specialized autoencoder script.
"""

import argparse, json, subprocess, sys, os
from pathlib import Path
from datetime import timedelta
import pandas as pd
from typing import Optional
from sqlalchemy import create_engine, text #type: ignore
import csv

# Directory containing analysis scripts
SCRIPTS_DIR   = Path("/opt/airflow/scripts")

# Directory for data inputs/outputs
DATA_DIR      = Path("/opt/airflow/data")

# Canonical outputs (latest) - these files are overwritten with each run
# Recent period anomaly scores
OUT_SCORES    = DATA_DIR / "ae_anomaly_scores.csv"

# Autoencoder threshold configuration
OUT_THRESH    = DATA_DIR / "ae_thresholds.json"

# Metadata about the analysis run
OUT_META      = DATA_DIR / "ae_meta.json"

# Final anomaly decision flag
AE_FLAG_FILE  = DATA_DIR / "ae_flag.json"

# History + archives (append forever)
# Directory for historical records
HIST_DIR      = DATA_DIR / "history"
HIST_DIR.mkdir(parents=True, exist_ok=True)

# NDJSON format history
HIST_NDJSON   = HIST_DIR / "ae_anomaly_history.ndjson"

# CSV format history
HIST_CSV      = HIST_DIR / "ae_anomaly_history.csv"

# Directory for archived reports
ARCH_DIR      = HIST_DIR / "ae_reports"
ARCH_DIR.mkdir(parents=True, exist_ok=True)

# Default Prisma DB URL if not provided externally
os.environ.setdefault("DATABASE_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")

# Postgres identifier helper: quote mixed-case names safely
def pg_ident(table):
    table = table.strip()
    if "." in table:
        schema, name = table.split(".", 1)
        if not (name.startswith('"') and name.endswith('"')):
            name = f'"{name}"'
        return f"{schema}.{name}"
    return table if (table.startswith('"') and table.endswith('"')) else f'"{table}"'


def save_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))

def load_json(p, default):
    try:
        if p.exists():
            return json.loads(p.read_text())
    except Exception:
        pass
    return default

def env_float(name, default):
    try: return float(os.getenv(name, str(default)))
    except: return default

def env_int(name, default):
    try: return int(os.getenv(name, str(default)))
    except: return default

def choose_date_col(df, user_col):
    if user_col and user_col in df.columns:
        return user_col
    for c in ["date","Date","DATE","timestamp","Timestamp"]:
        if c in df.columns:
            return c
    raise ValueError("No date column found (use --date_col).")

def load_dataframe(args):
    if args.dburl and args.table:
        eng = create_engine(args.dburl)
        tbl = pg_ident(args.table)
        return pd.read_sql(text(f"SELECT * FROM {tbl}"), eng)
    elif args.data:
        return pd.read_csv(args.data)
    raise ValueError("Provide either --data CSV or both --dburl and --table")
def latest_dataset_date(df, date_col):
    ds = pd.to_datetime(df[date_col], errors="coerce").dropna()
    if ds.empty:
        raise ValueError("No valid dates found in dataset.")
    return ds.max().normalize()

def append_history_row(row):
    # NDJSON (append indefinitely)
    with HIST_NDJSON.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # CSV (append; create header if new)
    write_header = not HIST_CSV.exists()
    with HIST_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)

def main():
    ap = argparse.ArgumentParser()
    # Source used ONLY to derive the latest date (no change to ae_anomaly.py logic itself)
    ap.add_argument("--data", help="Path to CSV (optional if using --dburl/--table)")
    ap.add_argument("--dburl", help="SQLAlchemy DB URL, e.g., postgresql://user:pass@host:5432/db")
    ap.add_argument("--table", help="Table name (optionally schema.table) when using --dburl")
    ap.add_argument("--date_col", default=None, help="Explicit date column name (optional)")

    # Window knobs (aligned with your current defaults)
    ap.add_argument("--baseline_days", type=int, default=env_int("AE_BASELINE_DAYS", 120))
    ap.add_argument("--recent_days",   type=int, default=env_int("AE_RECENT_DAYS", 30))
    ap.add_argument("--lambda_decay",  type=float, default=env_float("AE_LAMBDA_DECAY", 2.0))
    ap.add_argument("--yoy_weight",    type=float, default=env_float("AE_YOY_WEIGHT", 0.5))
    ap.add_argument("--min_samples",   type=int, default=env_int("AE_MIN_SAMPLES", 200))

    # Threshold & decision
    ap.add_argument("--percentile", type=float, default=env_float("AE_THRESHOLD_PCT", 99.0))
    ap.add_argument("--mu_k",       type=float, default=env_float("AE_THRESHOLD_MU_K", 3.0))
    ap.add_argument("--decision_anomaly_rate", type=float, default=env_float("AE_DECISION_RATE", 0.05))  # 5%
    ap.add_argument("--top_k_explain", type=int, default=env_int("AE_TOPK_EXPLAIN", 3))

    # Source passthrough for ae_anomaly.py (kept as 'prisma' by default to avoid changing your pipeline)
    ap.add_argument("--source", default=os.getenv("AE_SOURCE", "prisma"),
                    help="Source for ae_anomaly.py (default: prisma)")

    args = ap.parse_args()

    # Load dataset and compute 'today' from max(date) in the data/table
    df = load_dataframe(args)
    dcol = choose_date_col(df, args.date_col)
    df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    df = df.dropna(subset=[dcol])
    if df.empty:
        print("No rows with valid dates in dataset; treating as no anomalies.")
        save_json(AE_FLAG_FILE, {"anomaly_detected": False, "reason": "no_dated_rows"})
        return 0

    today = latest_dataset_date(df, dcol)

    # Build windows relative to latest date (no overlap)
    base_start   = today - timedelta(days=args.baseline_days + args.recent_days)
    base_end     = today - timedelta(days=args.recent_days + 1)
    recent_start = today - timedelta(days=args.recent_days)
    recent_end   = today

    print(f"AE windows | Baseline {base_start.date()}:{base_end.date()}  "
          f"Recent {recent_start.date()}:{recent_end.date()}")

    # Call your existing ae_anomaly.py (no business logic changes)
    cmd = [
        "python3", "ae_anomaly.py",
        "--source", args.source,
        "--baseline", f"{base_start.date()}:{base_end.date()}",
        "--recent",   f"{recent_start.date()}:{recent_end.date()}",
        "--out_scores", str(OUT_SCORES),
        "--out_thresholds", str(OUT_THRESH),
        "--out_meta", str(OUT_META),
        "--percentile", str(args.percentile),
        "--mu_k", str(args.mu_k),
        "--lambda_decay", str(args.lambda_decay),
        "--yoy_weight", str(args.yoy_weight),
        "--min_samples", str(args.min_samples),
        "--top_k", str(args.top_k_explain),
    ]
    proc = subprocess.run(cmd, cwd=SCRIPTS_DIR, capture_output=True, text=True)
    sys.stdout.write(proc.stdout); sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print("ae_anomaly.py failed")
        return proc.returncode

    # Decision: recent anomaly rate vs threshold
    if not OUT_SCORES.exists():
        print("No anomaly scores file. Assuming no anomalies.")
        save_json(AE_FLAG_FILE, {"anomaly_detected": False, "reason": "no_scores"})
        return 0

    scores = pd.read_csv(OUT_SCORES)
    if "is_anomaly" not in scores.columns:
        save_json(AE_FLAG_FILE, {"anomaly_detected": False, "reason": "no_flag_col"})
        return 0

    recent_total = len(scores)
    recent_anoms = int(scores["is_anomaly"].astype(bool).sum())
    rate = (recent_anoms / max(1, recent_total))
    anomaly_detected = bool(rate >= args.decision_anomaly_rate)

    meta = load_json(OUT_META, {})
    flag = {
        "anomaly_detected": anomaly_detected,
        "recent_total": recent_total,
        "recent_anomalies": recent_anoms,
        "recent_anomaly_rate": round(rate, 4),
        "decision_threshold_rate": args.decision_anomaly_rate,
        "windows": {
            "baseline": [str(base_start.date()), str(base_end.date())],
            "recent":   [str(recent_start.date()), str(recent_end.date())],
        },
        "settings": {
            "lambda_decay": args.lambda_decay,
            "yoy_weight": args.yoy_weight,
            "percentile": args.percentile,
            "mu_k": args.mu_k,
            "min_samples": args.min_samples,
            "top_k_explain": args.top_k_explain,
            "source": args.source,
        },
        "latest_date_in_table": str(today.date()),
        "meta": meta,
    }
    save_json(AE_FLAG_FILE, flag)

    # 5) Append immutable history (no truncation) + archive outputs by date
    run_id = str(recent_end.date())

    # ---- LIME handling (new) ----
    OUT_LIME = DATA_DIR / "ae_lime_topK.json"
    lime_items = 0
    lime_file = ""
    if OUT_LIME.exists():
        try:
            _lime = json.loads(OUT_LIME.read_text())
            lime_items = len(_lime) if isinstance(_lime, list) else 1
            lime_file = str(OUT_LIME)
        except Exception:
            pass

    hist_row = {
        "run_id": run_id,
        "latest_date": str(today.date()),
        "baseline_start": str(base_start.date()),
        "baseline_end":   str(base_end.date()),
        "recent_start":   str(recent_start.date()),
        "recent_end":     str(recent_end.date()),
        "recent_anomaly_rate": round(rate, 4),
        "recent_total": recent_total,
        "recent_anomalies": recent_anoms,
        "decision_threshold_rate": args.decision_anomaly_rate,
        "anomaly_detected": bool(anomaly_detected),
        "report_scores": str(OUT_SCORES),
        "report_thresholds": str(OUT_THRESH),
        "report_meta": str(OUT_META),
        "source": ("db:" + args.table) if args.dburl else ("csv:" + (args.data or "")),
        "date_col": dcol,
    }
    append_history_row(hist_row)

    try:
        # Archive copies with date-stamped filenames (overwrite on same date to stay idempotent)
        (ARCH_DIR / f"ae_scores_{run_id}.csv").write_bytes(OUT_SCORES.read_bytes())
        if OUT_THRESH.exists():
            (ARCH_DIR / f"ae_thresholds_{run_id}.json").write_bytes(OUT_THRESH.read_bytes())
        if OUT_META.exists():
            (ARCH_DIR / f"ae_meta_{run_id}.json").write_bytes(OUT_META.read_bytes())
        # archive LIME (new)
        if OUT_LIME.exists():
            (ARCH_DIR / f"ae_lime_topK_{run_id}.json").write_bytes(OUT_LIME.read_bytes())
        print(f"Archived AE outputs for {run_id} in {ARCH_DIR}")
    except Exception as e:
        print(f"⚠️ Failed to archive AE outputs: {e}")

    print("\nAutoencoder Anomaly Summary\n")
    print(f"Recent anomalies: {recent_anoms}/{recent_total}  (rate={rate:.3%})")
    print("Threshold exceeded, which will trigger next stage." if anomaly_detected else "Below threshold, which leads to no action.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
