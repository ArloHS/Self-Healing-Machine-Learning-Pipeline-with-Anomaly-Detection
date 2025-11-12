#!/usr/bin/env python3
"""
detect_drift_wrapper.py — thin wrapper:
- Calls your data_drift.py with ONLY the args it supports (no DB/table flags).
- Writes /opt/airflow/data/drift_flag.json -> {"drift_detected": bool, ...}
- Appends immutable history (NDJSON + CSV) and archives the latest report.
- RUN ID aligns with AE wrapper: the recent_end date, derived from MAX(date) in table.
"""

import argparse, json, os, sys, subprocess, csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict
import pandas as pd
import psycopg2 #type: ignore

SCRIPTS_DIR = Path("/opt/airflow/scripts")

# Canonical outputs
OUT_REPORT_LATEST = Path("/opt/airflow/data/data_drift_report.csv")
FLAG_FILE         = Path("/opt/airflow/data/drift_flag.json")

# History / archives
HIST_DIR    = Path("/opt/airflow/data/history")
HIST_DIR.mkdir(parents=True, exist_ok=True)
HIST_NDJSON = HIST_DIR / "data_drift_history.ndjson"
HIST_CSV    = HIST_DIR / "data_drift_history.csv"
REPORTS_DIR = HIST_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def save_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))

def append_history_row(row):
    with HIST_NDJSON.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_header = not HIST_CSV.exists()
    with HIST_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)

def env_float(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default

def _latest_date_in_table(db_url, table):
    q = f'SELECT MAX(date) FROM "{table}"'
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(q)
            row = cur.fetchone()
    finally:
        conn.close()
    if row and row[0]:
        return pd.to_datetime(row[0]).normalize()
    return None

def main():
    ap = argparse.ArgumentParser()
    # keep the knobs your script understands
    ap.add_argument("--recent_days",   type=int, default=int(os.getenv("DRIFT_RECENT_DAYS", 30)))
    ap.add_argument("--baseline_days", type=int, default=int(os.getenv("DRIFT_BASELINE_DAYS", 120)))
    ap.add_argument("--alpha",         type=float, default=float(os.getenv("DRIFT_ALPHA", 0.05)))
    ap.add_argument("--psi_major",     type=float, default=float(os.getenv("DRIFT_PSI_MAJOR", 0.30)))
    ap.add_argument("--psi_severe",    type=float, default=float(os.getenv("DRIFT_PSI_SEVERE", 0.45)))
    ap.add_argument("--archive_reports", action="store_true", default=True)
    args = ap.parse_args()

    # Resolve latest date in data
    DB_URL     = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
    TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")
    today = _latest_date_in_table(DB_URL, TABLE_NAME) or pd.Timestamp(datetime.utcnow().date())

    # Compute non-overlapping windows for record/history
    base_start   = today - timedelta(days=args.baseline_days + args.recent_days)
    base_end     = today - timedelta(days=args.recent_days + 1)
    recent_start = today - timedelta(days=args.recent_days)
    recent_end   = today
    run_id = str(recent_end.date())

    # Run your detector AGAINST THE DB
    cmd = [
        "python3", "data_drift.py",
        "--db", "1",
        "--out", str(OUT_REPORT_LATEST),
        "--alpha", str(args.alpha),
        "--psi_major", str(args.psi_major),
        "--psi_severe", str(args.psi_severe),
        "--recent_days", str(args.recent_days),
        "--baseline_days", str(args.baseline_days),
        "--ohe_categoricals", "0",
    ]

    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=SCRIPTS_DIR, capture_output=True, text=True)
    sys.stdout.write(proc.stdout); sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print("data_drift.py failed")
        return proc.returncode

    # 2) Parse report with a boolean flag + relative PSI scores
    drift_detected = False
    rel_scores: Dict = {}
    try:
        rep = pd.read_csv(OUT_REPORT_LATEST)

        # Flag if any feature drifts; fallback to PSI-only if drift_flag absent
        if "drift_flag" in rep.columns:
            drift_detected = bool(rep["drift_flag"].astype(bool).any())
        elif "psi" in rep.columns:
            drift_detected = bool(pd.to_numeric(rep["psi"], errors="coerce").ge(args.psi_major).any())

        # Aggregate relative scores for history
        if "psi" in rep.columns:
            psi_series = pd.to_numeric(rep["psi"], errors="coerce")
            rel_scores["psi_mean"] = float(psi_series.mean(skipna=True))
            rel_scores["psi_max"]  = float(psi_series.max(skipna=True))

        if "drift_flag" in rep.columns:
            n_feat = int(len(rep))
            n_drift = int(rep["drift_flag"].astype(bool).sum())
            rel_scores["n_features"] = n_feat
            rel_scores["n_drift"] = n_drift
            rel_scores["drift_rate"] = float(n_drift / max(1, n_feat))

        # top-3 features by PSI
        if {"feature", "psi"} <= set(rep.columns):
            top = rep.sort_values(by="psi", ascending=False).head(3)[["feature", "psi"]]
            rel_scores["top3_features"] = [
                (str(r["feature"]), float(r["psi"])) for _, r in top.iterrows()
                if pd.notna(r["psi"])
            ]
    except Exception as e:
        print(f"Could not read drift report for flagging: {e}")

    # Emit minimal flag JSON
    save_json(FLAG_FILE, {
        "drift_detected": drift_detected,
        "report": str(OUT_REPORT_LATEST),
        "alpha": args.alpha,
        "psi_major": args.psi_major,
        "psi_severe": args.psi_severe,
        "baseline_days": args.baseline_days,
        "recent_days": args.recent_days,
        "run_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "run_id": run_id,
        "windows": {
            "baseline": [str(base_start.date()), str(base_end.date())],
            "recent":   [str(recent_start.date()), str(recent_end.date())],
        },
        "relative_scores": rel_scores,
    })
    print(f"Wrote drift flag with {FLAG_FILE} (drift_detected={drift_detected})")

    # Append infinite history + archive
    hist_row = {
        "run_id": run_id,
        "run_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "drift_detected": bool(drift_detected),
        "report_path": str(OUT_REPORT_LATEST),
        "alpha": args.alpha,
        "psi_major": args.psi_major,
        "psi_severe": args.psi_severe,
        "baseline_days": args.baseline_days,
        "recent_days": args.recent_days,
        "baseline_start": str(base_start.date()),
        "baseline_end":   str(base_end.date()),
        "recent_start":   str(recent_start.date()),
        "recent_end":     str(recent_end.date()),
        "relative_scores": json.dumps(rel_scores, ensure_ascii=False),
    }
    append_history_row(hist_row)

    if args.archive_reports and OUT_REPORT_LATEST.exists():
        archive_path = REPORTS_DIR / f"data_drift_{run_id}.csv"
        try:
            archive_path.write_bytes(OUT_REPORT_LATEST.read_bytes())
            print(f"Archived report to {archive_path}")
        except Exception as e:
            print(f"Failed to archive report: {e}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
