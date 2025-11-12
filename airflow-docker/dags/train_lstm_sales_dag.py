from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from airflow.operators.python import PythonOperator # type: ignore
from datetime import datetime, timedelta
import mlflow.tracking
import docker
import os

default_args = {
    "owner": "Andre",
    "depends_on_past": False,
    "start_date": datetime(2025, 6, 26),
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

dag = DAG(
    dag_id='train_lstm_sales_model',
    default_args=default_args,
    description="Train or Retrain the LSTM model",
    schedule_interval=None,
    catchup=False,
)

run_script_task = BashOperator(
    task_id='run_lstm_update_script',
    bash_command='python /opt/airflow/scripts/train_lstm_sales.py',
    env={
        # MLflow / DB / table
        "LSTM_MLFLOW_TRACKING_URI": "http://mlflow:5001",
        "LSTM_MLFLOW_EXPERIMENT":   "Demand_Forcasting_LSTM_Regression",
        "LSTM_MLFLOW_MODEL_NAME":   "Demand_Forcasting_LSTM_Model",
        "LSTM_DATABASE_URL":        "postgresql://prisma:prisma@prisma-postgres:5432/prisma",
        "LSTM_TABLE_NAME":          "RetailData",

        # windowing & sequences
        "LSTM_SLIDING_WINDOW_DAYS": str(int(1.5 * 365)),  # ≈ 548
        "LSTM_SEQUENCE_LENGTH":     "10",
        "LSTM_SCALER_DIR":          "/opt/airflow/data",

        # regularisation defaults (used on fresh training)
        "LSTM_L2":                  "1e-4",
        "LSTM_DROPOUT":             "0.2",

        # Bayesian optimisation (report: 5 explore + 5 exploit)
        "LSTM_BO_EXPLORE_EVALS":    "1",
        "LSTM_BO_EXPLOIT_EVALS":    "1",
        "LSTM_SEED":                "42",
    },
    dag=dag,
)
