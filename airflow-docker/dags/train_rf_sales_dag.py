from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime, timedelta

default_args = {
    "owner": "Stephan",
    "depends_on_past": False,
    "start_date": datetime(2025, 6, 26),
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

dag = DAG(
    dag_id="train_rf_sales_model",
    default_args=default_args,
    description="Train or Retrain the Random Forest sales model",
    schedule=None,
    catchup=False,
)

train_rf_full = BashOperator(
    task_id="train_rf_full",
    bash_command="python /opt/airflow/scripts/train_rf_sales.py",
    env={
        # core split/CV/tuning
        "TEST_FRACTION": "0.2",
        "CV_GAP": "1",

        # speed-ups for tuning
        "FAST_MODE": "0",
        "TUNE_SUBSET_FRAC": "1",
        "TUNE_N_SPLITS": "5",
        "MAX_EVALS": "10",

        # narrowed spaces around best
        "N_EST_RANGE": "150,350",
        "MAX_SAMPLES_RANGE": "0.90,1.0",

        # cheap wins
        "USE_EXTRATREES_FOR_TUNING": "1",
        "OHE_MIN_FREQ": "0.02",

        # infra / names
        "MLFLOW_TRACKING_URI": "http://mlflow:5001",
        "EXPERIMENT_NAME": "Demand_Forecasting_RF_Regression_1",
        "REGISTERED_MODEL_NAME": "Demand_Forecasting_RF_Model_1",
        "DB_URL": "postgresql://prisma:prisma@prisma-postgres:5432/prisma",
        "TABLE_NAME": "RetailData",

        # logging toggles
        "DISABLE_SKLEARN_AUTOLOG": "1",
        "LOG_TRIALS_TO_MLFLOW": "1",
    },
    dag=dag,
)
