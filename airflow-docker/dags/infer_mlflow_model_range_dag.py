from __future__ import annotations # type: ignore
from datetime import datetime # type: ignore
from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore

with DAG(
    dag_id="infer_mlflow_model_range_db",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
    default_args={"owner": "Andre"},
    params={
        # Choose which script to run
        "flavor": "rf", 

        # MLflow / model selection
        "model_name": "Demand_Forecasting_RF_Model_1",
        "model_version": "91",
        "mlflow_tracking_uri": "http://mlflow:5001",
        "data_max_tag_key": "data_max_date",

        "override_start_date": "",

        # DB read settings 
        "db_url": "postgresql://prisma:prisma@prisma-postgres:5432/prisma",
        "table_name": "RetailData",

        # Where to save outputs locally
        "output_root": "/opt/airflow/data/experiments",
    },
    description="Infer a registered MLflow model on new DB rows (after cutoff) and save results locally",
) as dag:

    infer_from_mlflow_model = BashOperator(
        task_id="infer_from_mlflow_model",
        bash_command="""
        set -euo pipefail
        echo "[[$(date -u +%FT%TZ)]] flavor={{ params.flavor }} model={{ params.model_name }} v={{ params.model_version }}"
        if [ "{{ params.flavor }}" = "xgb" ]; then
          python /opt/airflow/scripts/infer_xgb_after_tag_db.py
        else
          python /opt/airflow/scripts/infer_rf_after_tag_db.py
        fi
        """,
        env={
            # DB 
            "DB_URL": "{{ params.db_url }}",
            "TABLE_NAME": "{{ params.table_name }}",

            # MLflow
            "MLFLOW_TRACKING_URI": "{{ params.mlflow_tracking_uri }}",
            "MODEL_NAME": "{{ params.model_name }}",
            "MODEL_VERSION": "{{ params.model_version }}",
            "DATA_MAX_TAG_KEY": "{{ params.data_max_tag_key }}",

            "OVERRIDE_START_DATE": "{{ params.override_start_date }}",

            # local outputs
            "OUTPUT_ROOT": "{{ params.output_root }}",
        },
    )

    infer_from_mlflow_model
