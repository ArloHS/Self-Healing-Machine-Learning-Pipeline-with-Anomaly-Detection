#!/usr/bin/env python3
"""
concept_drift_wrapper.py — thin wrapper:
- Calls the concept_drift.py with ONLY the args it supports.
- Writes /opt/airflow/data/concept_flag.json
- Appends immutable history (NDJSON + CSV) and archives the latest report.
"""

import argparse, json, os, sys, subprocess, csv, re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple, Dict
import pandas as pd
import psycopg2 #type: ignore

SCRIPTS_DIR = Path("/opt/airflow/scripts")

# Canonical outputs
OUT_REPORT_LATEST = Path("/opt/airflow/airflow-data/concept_drift_report.csv")
FLAG_FILE         = Path("/opt/airflow/data/concept_flag.json")

# History / archives
HIST_DIR    = Path("/opt/airflow/data/history")
HIST_DIR.mkdir(parents=True, exist_ok=True)
HIST_NDJSON = HIST_DIR / "concept_drift_history.ndjson"
HIST_CSV    = HIST_DIR / "concept_drift_history.csv"
REPORTS_DIR = HIST_DIR / "concept_reports"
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

def _parse_concept_meta_from_stdout(stdout_text):
    try:
        start = stdout_text.find("Concept Drift Metadata (JSON)")
        if start == -1:
            return {}
        # Take the part after the marker
        chunk = stdout_text[start:].split("\n", 1)[1]
        # Until the next big section header or end
        end_markers = ["\nADF Test Results (CSV)", "\nSaved concept drift report"]
        end_idx = min([chunk.find(m) for m in end_markers if chunk.find(m) != -1] or [len(chunk)])
        json_block = chunk[:end_idx].strip()
        # The block might contain extra prints; find the first '{' ... last '}'
        m = re.search(r"\{.*\}", json_block, flags=re.S)
        if not m:
            return {}
        return json.loads(m.group(0))
    except Exception:
        return {}

def main():
    ap = argparse.ArgumentParser()
    # Only what concept_drift.py supports:
    ap.add_argument("--target", required=True)
    ap.add_argument("--recent_days",   type=int, default=int(os.getenv("CD_RECENT_DAYS", 30)))
    ap.add_argument("--baseline_days", type=int, default=int(os.getenv("CD_BASELINE_DAYS", 120)))
    ap.add_argument("--lambda_decay",  type=float, default=env_float("CD_LAMBDA_DECAY", 3.0))
    ap.add_argument("--yoy_weight",    type=float, default=env_float("CD_YOY_WEIGHT", 0.5))
    ap.add_argument("--min_samples",   type=int,   default=int(os.getenv("CD_MIN_SAMPLES", 50)))
    ap.add_argument("--archive_reports", action="store_true", default=True)
    args = ap.parse_args()

    # Resolve latest date in data (align with AE wrapper approach)
    DB_URL     = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
    TABLE_NAME = os.getenv("TABLE_NAME", "DemandDifference")  # concept_drift.py default
    today = _latest_date_in_table(DB_URL, TABLE_NAME) or pd.Timestamp(datetime.utcnow().date())
    # Build windows purely to compute run_id (no overlap, same as AE)
    base_start   = today - timedelta(days=args.baseline_days + args.recent_days)
    base_end     = today - timedelta(days=args.recent_days + 1)
    recent_start = today - timedelta(days=args.recent_days)
    recent_end   = today
    run_id = str(recent_end.date())

    # Run your script with ONLY the accepted flags
    cmd = [
        "python3", "concept_drift.py",
        "--target", args.target,
        "--recent_days", str(args.recent_days),
        "--baseline_days", str(args.baseline_days),
        "--lambda_decay", str(args.lambda_decay),
        "--yoy_weight", str(args.yoy_weight),
        "--min_samples", str(args.min_samples),
        "--out", str(OUT_REPORT_LATEST),
    ]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=SCRIPTS_DIR, capture_output=True, text=True)
    sys.stdout.write(proc.stdout); sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print("concept_drift.py failed")
        return proc.returncode

    # Parse report to boolean flag and relative scores
    concept_drift_detected = False
    rel_scores = {}
    try:
        rep = pd.read_csv(OUT_REPORT_LATEST)
        # drift_flag via any stationarity change (handled inside script’s meta, but we keep a simple signal)
        if "is_stationary" in rep.columns and "window" in rep.columns:
            if set(rep["window"]) >= {"baseline", "recent"}:
                b = rep.loc[rep["window"] == "baseline"].iloc[0]
                r = rep.loc[rep["window"] == "recent"].iloc[0]
                concept_drift_detected = bool(bool(b.get("is_stationary", False)) != bool(r.get("is_stationary", False)))
                # Relative ADF “scores”
                rel_scores.update({
                    "adf_p_baseline": float(b.get("p_value", float("nan"))),
                    "adf_p_recent": float(r.get("p_value", float("nan"))),
                    "adf_stat_baseline": float(b.get("adf_stat", float("nan"))),
                    "adf_stat_recent": float(r.get("adf_stat", float("nan"))),
                })
    except Exception as e:
        print(f"Could not read concept report for flagging: {e}")

    # Try to extract richer meta (MAE %, KS, etc.) from stdout
    meta_rich = _parse_concept_meta_from_stdout(proc.stdout)
    if meta_rich:
        concept_drift_detected = bool(meta_rich.get("overall_concept_drift", concept_drift_detected))
        # Add a compact set of relative metrics to history
        for k in [
            "mae_increase_pct", "mae_drift_flag", "mae_statistically_significant",
            "ks_stat", "ks_p_value", "ks_drift_flag", "adf_drift_flag", "severity"
        ]:
            if k in meta_rich:
                rel_scores[k] = meta_rich[k]

    # Emit minimal flag JSON
    save_json(FLAG_FILE, {
        "concept_drift_detected": bool(concept_drift_detected),
        "report": str(OUT_REPORT_LATEST),
        "target": args.target,
        "baseline_days": args.baseline_days,
        "recent_days": args.recent_days,
        "lambda_decay": args.lambda_decay,
        "yoy_weight": args.yoy_weight,
        "min_samples": args.min_samples,
        "run_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "run_id": run_id,
        "windows": {
            "baseline": [str(base_start.date()), str(base_end.date())],
            "recent":   [str(recent_start.date()), str(recent_end.date())],
        },
        "relative_scores": rel_scores,
    })
    print(f"Wrote concept drift flag to {FLAG_FILE} (concept_drift_detected={concept_drift_detected})")

    # Append infinite history + archive (now with run_id from data)
    hist_row = {
        "run_id": run_id,
        "run_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "target": args.target,
        "concept_drift_detected": bool(concept_drift_detected),
        "report_path": str(OUT_REPORT_LATEST),
        "baseline_days": args.baseline_days,
        "recent_days": args.recent_days,
        "lambda_decay": args.lambda_decay,
        "yoy_weight": args.yoy_weight,
        "min_samples": args.min_samples,
        "baseline_start": str(base_start.date()),
        "baseline_end":   str(base_end.date()),
        "recent_start":   str(recent_start.date()),
        "recent_end":     str(recent_end.date()),
        # relative scores snapshot
        "relative_scores": json.dumps(rel_scores, ensure_ascii=False),
    }
    append_history_row(hist_row)

    if args.archive_reports and OUT_REPORT_LATEST.exists():
        archive_path = REPORTS_DIR / f"concept_drift_{run_id}.csv"
        try:
            archive_path.write_bytes(OUT_REPORT_LATEST.read_bytes())
            print(f"🗄️  Archived report to {archive_path}")
        except Exception as e:
            print(f"Failed to archive report: {e}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
