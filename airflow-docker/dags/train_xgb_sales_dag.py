from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime, timedelta

default_args = {
    "owner": "Arlo",
    "depends_on_past": False,
    "start_date": datetime(2025, 6, 26),
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

dag = DAG(
    dag_id="train_xgb_sales_model",
    default_args=default_args,
    description="Train or retrain the XGBoost sales model (Gradient Boosting + L2, Loss=MAE, Eval=MAE)",
    schedule_interval=None,
    catchup=False,
)

train_xgb_full = BashOperator(
    task_id="train_xgb_full",
    bash_command="python /opt/airflow/scripts/train_xgb_sales.py",
   env={
        # Experiment / registry names
        "EXPERIMENT_NAME": "Demand_Forecasting_XGB_Regression_1",
        "REGISTERED_MODEL_NAME": "Demand_Forecasting_XGB_Model_1",

        # Core split / CV setup
        "TEST_FRACTION": "0.2",
        "CV_GAP": "1",

        # Speed-ups for tuning
        "FAST_MODE": "0",
        "TUNE_SUBSET_FRAC": "1",
        "TUNE_N_SPLITS": "5",
        "TUNE_MAX_EVALS": "10",

        # XGBoost ranges
        "N_EST_RANGE": "150,350",
        "SUBSAMPLE_RANGE": "0.90,1.0",
        "LEARNING_RATE_RANGE": "0.01,0.5",

        # Regularisation (L2)
        "REG_LAMBDA": "1.0",

        # Cheap wins
        "USE_EXTRATREES_FOR_TUNING": "1",
        "OHE_MIN_FREQ": "0.02",

        # MLflow / logging
        "MLFLOW_TRACKING_URI": "http://mlflow:5001",
        "DISABLE_SKLEARN_AUTOLOG": "1",
        "LOG_TRIALS_TO_MLFLOW": "1",
    },
    dag=dag,
)
