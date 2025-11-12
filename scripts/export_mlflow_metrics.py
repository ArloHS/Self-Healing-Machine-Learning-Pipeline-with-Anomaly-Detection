#!/usr/bin/env python3
import os
from pathlib import Path
import time
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType

HIST_DIR = Path(os.getenv("HIST_DIR", "/opt/airflow/data/mlflow"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
MODEL_NAME_SUFFIX = os.getenv("MODEL_NAME_SUFFIX", "").strip()

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()
HIST_DIR.mkdir(parents=True, exist_ok=True)

ts = time.strftime("%Y%m%d_%H%M%S")

def flatten_run(run):
    base = {
        "experiment_id": run.info.experiment_id,
        "run_id": run.info.run_id,
        "status": run.info.status,
        "start_time": run.info.start_time,
        "end_time": run.info.end_time,
        "artifact_uri": run.info.artifact_uri,
    }
    params = {f"param.{k}": v for k, v in run.data.params.items()}
    metrics = {f"metric.{k}": v for k, v in run.data.metrics.items()}
    tags = {f"tag.{k}": v for k, v in run.data.tags.items()}
    return {**base, **params, **metrics, **tags}

def export_registry_versions_latest():
    rows = []
    for rm in client.search_registered_models():
        name = rm.name
        if MODEL_NAME_SUFFIX and not name.endswith(MODEL_NAME_SUFFIX):
            continue
        for mv in client.search_model_versions(f"name='{name}'"):
            run = client.get_run(mv.run_id)
            rec = flatten_run(run)
            rows.append({
                "model_name": name,
                "version": int(mv.version),
                "stage": mv.current_stage or "",
                **rec
            })
    df = pd.DataFrame(rows).sort_values(["model_name", "version"])
    out = HIST_DIR / f"registry_versions_latest_{ts}.csv"
    df.to_csv(out, index=False)
    df.to_csv(HIST_DIR / "registry_versions_latest.csv", index=False)
    print(f"Saved registry versions (latest metrics): {out}")
    return df

def export_all_runs_latest():
    rows = []
    for exp in client.search_experiments():
        page_token = None
        while True:
            page = client.search_runs(
                experiment_ids=[exp.experiment_id],
                filter_string="",
                run_view_type=ViewType.ACTIVE_ONLY,
                max_results=5000,
                page_token=page_token
            )
            for run in page:
                rec = flatten_run(run)
                rec["experiment_name"] = exp.name
                rows.append(rec)
            page_token = page.token
            if not page_token:
                break
    df = pd.DataFrame(rows).sort_values(["experiment_name", "start_time"])
    out = HIST_DIR / f"runs_latest_{ts}.csv"
    df.to_csv(out, index=False)
    df.to_csv(HIST_DIR / "runs_latest.csv", index=False)
    print(f"Saved all runs (latest metrics): {out}")
    return df

if __name__ == "__main__":
    print(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"Output dir   : {HIST_DIR}")
    if MODEL_NAME_SUFFIX:
        print(f"Filtering registered models by suffix: '{MODEL_NAME_SUFFIX}'")
    export_registry_versions_latest()
    export_all_runs_latest()
    print("[DONE]")
