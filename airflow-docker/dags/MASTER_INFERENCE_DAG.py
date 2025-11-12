from airflow import DAG # type: ignore
from airflow.operators.python import PythonOperator # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime, timedelta
import subprocess
import os
import mlflow
from mlflow.tracking import MlflowClient

default_args = {
    "owner": "Arlo",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "start_date": datetime(2025, 7, 1),
}

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")

# Run champion selection script
def run_champion_selection():
    script_path = "/opt/airflow/scripts/champion_model_system.py"
    result = subprocess.run(["python3", script_path], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"Champion selection failed: {result.stderr}")
    print("✓ Champion selection completed successfully")

# Detect champion model type
def detect_champion_model_type(**context):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    
    print("\n===== DETECTING CHAMPION MODEL TYPE =====")
    
    # Search for the champion model
    champion_versions = client.search_model_versions("tags.champion='true'")
    
    if not champion_versions:
        raise RuntimeError("No champion model found after selection!")
    
    champion = champion_versions[0]
    model_name = champion.name
    model_version = champion.version
    
    print(f"Champion: {model_name} v{model_version}")
    
    # Determine model type based on name
    if "RF" in model_name or "RandomForest" in model_name:
        model_type = "rf"
        inference_script = "/opt/airflow/scripts/rf_inference.py"
    elif "XGB" in model_name or "XGBoost" in model_name:
        model_type = "xgb"
        inference_script = "/opt/airflow/scripts/inference_xgb.py"
    elif "LSTM" in model_name:
        model_type = "lstm"
        inference_script = "/opt/airflow/scripts/inference_lstm.py"
    else:
        raise ValueError(f"Unknown model type for: {model_name}")
    
    print(f"Model Type: {model_type.upper()}")
    print(f"Inference Script: {inference_script}")
    
    # Push to XCom for downstream tasks
    champion_info = {
        "model_name": model_name,
        "model_version": model_version,
        "model_type": model_type,
        "inference_script": inference_script,
    }
    
    return champion_info

# Run model specific inference
def run_model_specific_inference(**context):
    ti = context['ti']
    champion_info = ti.xcom_pull(task_ids='detect_champion_type')
    
    model_type = champion_info['model_type']
    inference_script = champion_info['inference_script']
    model_name = champion_info['model_name']
    model_version = champion_info['model_version']
    
    print(f"\n===== RUNNING {model_type.upper()} INFERENCE =====")
    print(f"Champion: {model_name} v{model_version}")
    print(f"Script: {inference_script}")
    
    # Run the inference script
    result = subprocess.run(
        ["python3", inference_script],
        capture_output=True,
        text=True,
        env={**os.environ, "CHAMPION_MODEL_NAME": model_name, "CHAMPION_MODEL_VERSION": str(model_version)}
    )
    
    print(result.stdout)
    
    if result.returncode != 0:
        raise RuntimeError(f"{model_type.upper()} inference failed: {result.stderr}")
    
    print(f"✓ {model_type.upper()} inference completed successfully")

# Print inference summary
def print_inference_summary(**context):
    ti = context['ti']
    champion_info = ti.xcom_pull(task_ids='detect_champion_type')
    
    print("\n" + "="*60)
    print("INFERENCE SUMMARY")
    print("="*60)
    print(f"Champion Model:    {champion_info['model_name']}")
    print(f"Model Version:     {champion_info['model_version']}")
    print(f"Model Type:        {champion_info['model_type'].upper()}")
    print(f"Inference Script:  {champion_info['inference_script']}")
    print("="*60)
    print("✅ Inference pipeline completed successfully!")

with DAG(
    "master_inference_pipeline",
    default_args=default_args,
    description="Master inference pipeline that selects champion and runs appropriate inference",
    schedule_interval=None,
    catchup=False,
    tags=["inference", "champion", "master"],
) as dag:
    
    # Task 1: Select the champion model
    select_champion_task = PythonOperator(
        task_id="select_champion",
        python_callable=run_champion_selection,
    )
    
    # Task 2: Detect champion model type
    detect_type_task = PythonOperator(
        task_id="detect_champion_type",
        python_callable=detect_champion_model_type,
        provide_context=True,
    )
    
    # Task 3: Run model-specific inference
    run_inference_task = PythonOperator(
        task_id="run_champion_inference",
        python_callable=run_model_specific_inference,
        provide_context=True,
    )
    
    # Task 4: Print summary
    summary_task = PythonOperator(
        task_id="print_summary",
        python_callable=print_inference_summary,
        provide_context=True,
    )
    
    # Task 5: Evaluate inference results
    def evaluate_inference_results():
        script_path = "/opt/airflow/scripts/evaluate_inference_results.py"
        result = subprocess.run(["python3", script_path], capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            raise RuntimeError(f"Evaluation failed: {result.stderr}")
        print("✓ Evaluation completed successfully")

    evaluate_task = PythonOperator(
        task_id="evaluate_inference_results",
        python_callable=evaluate_inference_results,
    )

    # Define task flow
    select_champion_task >> detect_type_task >> run_inference_task >> summary_task >> evaluate_task