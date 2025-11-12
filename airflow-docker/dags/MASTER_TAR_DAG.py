from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from airflow.operators.python import PythonOperator, BranchPythonOperator # type: ignore
from airflow.operators.empty import EmptyOperator # type: ignore
from datetime import datetime, timedelta
import os, json

SCRIPTS_DIR = "/opt/airflow/scripts"

# Source controls (env)
DB_URL     = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")
DATE_COL   = os.getenv("DATE_COL", "Date")
TARGET     = os.getenv("TARGET_NAME", "demand")

# Flag files
DRIFT_FLAG   = "/opt/airflow/data/drift_flag.json"
CONCEPT_FLAG = "/opt/airflow/data/concept_flag.json"
AE_FLAG      = "/opt/airflow/data/ae_flag.json"

default_args = {
    "owner": "Stephan",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "start_date": datetime(2025, 6, 26),
}

dag = DAG(
    dag_id="MASTER_TAR_DAG",
    default_args=default_args,
    description="Run drift & anomaly checks; if any flagged → retrain RF → XGB → LSTM (sequential).",
    schedule_interval=None,
    catchup=False,
    tags=["mlops","drift","anomaly","retrain"],
)

# DETECTORS

# Data drift
detect_data_drift = BashOperator(
    task_id="detect_data_drift",
    bash_command=(
        f'cd {SCRIPTS_DIR} && '
        f'python3 detect_drift_wrapper.py'
    ),
    env={
        **os.environ,
        "DB_URL": DB_URL,
        "TABLE_NAME": TABLE_NAME,
    },
    dag=dag,
)


# Concept drift
detect_concept_drift = BashOperator(
    task_id="detect_concept_drift",
    bash_command=(
        f'cd {SCRIPTS_DIR} && '
        f'python3 concept_drift_wrapper.py --target "{TARGET}"'
    ),
    env={**os.environ},
    dag=dag,
)

# AE anomalies
detect_anomalies = BashOperator(
    task_id="detect_anomalies",
    bash_command=(
        f'cd {SCRIPTS_DIR} && '
        f'python3 ae_detect_wrapper.py '
        f'--dburl "$DB_URL" --table "{TABLE_NAME}" --date_col "{DATE_COL}"'
    ),
    env={**os.environ, "DB_URL": DB_URL, "TABLE_NAME": TABLE_NAME},
    dag=dag,
)

# DECISION 
def any_flags_set():
    def read_flag(path, key):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return bool(json.load(f).get(key, False))
        except Exception:
            return False

    f_data    = read_flag(DRIFT_FLAG,   "drift_detected")
    f_concept = read_flag(CONCEPT_FLAG, "concept_drift_detected")
    f_ae      = read_flag(AE_FLAG,      "anomaly_detected")

    print(f"[MASTER] data_drift={f_data}, concept_drift={f_concept}, anomalies={f_ae}")
    return "train_rf" if (f_data or f_concept or f_ae) else "no_action"

decide = BranchPythonOperator(
    task_id="decide",
    python_callable=any_flags_set,
    dag=dag,
)
no_action = EmptyOperator(task_id="no_action", dag=dag)

# SEQUENTIAL RETRAIN
train_rf = BashOperator(
    task_id="train_rf",
    bash_command="python3 /opt/airflow/scripts/train_rf_sales.py",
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

train_xgb = BashOperator(
    task_id="train_xgb",
    bash_command="python3 /opt/airflow/scripts/train_xgb_sales.py",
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


train_lstm = BashOperator(
    task_id="train_lstm",
    bash_command="python3 /opt/airflow/scripts/train_lstm_sales.py",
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

        # regularisation defaults
        "LSTM_L2":                  "1e-4",
        "LSTM_DROPOUT":             "0.2",

        # Bayesian optimisation
        "LSTM_BO_EXPLORE_EVALS":    "1",
        "LSTM_BO_EXPLOIT_EVALS":    "1",
        "LSTM_SEED":                "42",
    },
    dag=dag,
)

# --------- WIRING ---------
[detect_data_drift, detect_concept_drift, detect_anomalies] >> decide
decide >> no_action
decide >> train_rf >> train_xgb >> train_lstm
