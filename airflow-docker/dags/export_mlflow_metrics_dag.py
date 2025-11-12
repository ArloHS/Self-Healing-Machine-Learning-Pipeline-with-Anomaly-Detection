# /opt/airflow/dags/export_mlflow_metrics_dag.py
from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime, timedelta # type: ignore
import os

default_args = {
    "owner": "Arlo",
    "depends_on_past": False,
    "retries": 0,
    "start_date": datetime(2025, 6, 26),
}

with DAG(
    dag_id="export_mlflow_metrics",
    default_args=default_args,
    description="Pull MLflow metrics for all models & runs into /opt/airflow/data/mlflow",
    schedule_interval=None,
    catchup=False,
    tags=["mlflow", "export", "metrics"],
) as dag:

    export = BashOperator(
        task_id="export_mlflow_metrics_to_csv",
        bash_command="python /opt/airflow/scripts/export_mlflow_metrics.py",
        env={
            # Required/Useful envs
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"),
            "HIST_DIR": os.getenv("HIST_DIR", "/opt/airflow/data/mlflow"),
        },
    )
