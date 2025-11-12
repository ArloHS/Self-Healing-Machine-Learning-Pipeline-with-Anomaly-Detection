from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from airflow.operators.python import BranchPythonOperator # type: ignore
from airflow.operators.empty import EmptyOperator # type: ignore
from airflow.operators.trigger_dagrun import TriggerDagRunOperator # type: ignore
from datetime import datetime, date

STATE_PATH = "/opt/airflow/data/last_uploaded_date.txt"
START_DATE = date(2023, 6, 2)
CUTOFF     = date(2024, 1, 30)

def _read_state_or_start():
    try:
        with open(STATE_PATH, "r") as f:
            return date.fromisoformat(f.read().strip())
    except Exception:
        return START_DATE

# PRE: if current target > cutoff, stop immediately
def _should_run():
    target = _read_state_or_start()
    return "upload_one_day" if target <= CUTOFF else "stop"

# POST: after upload_one_day
# decide whether to loop again or stop.
def _continue_or_stop():
    next_target = _read_state_or_start()
    return "loop_back_to_upload" if next_target <= CUTOFF else "stop"

with DAG(
    dag_id="upload_sales_data_incremental",
    start_date=datetime(2023, 1, 1),
    schedule_interval=None,
    catchup=False,
    tags=["incremental", "upload", "pipeline"],
) as dag:

    precheck = BranchPythonOperator(
        task_id="precheck_cutoff",
        python_callable=_should_run,
    )
    stop = EmptyOperator(task_id="stop")

    upload_one_day = BashOperator(
        task_id="upload_one_day",
        bash_command="python /opt/airflow/scripts/upload_sales_data_incremental.py",
    )

    trigger_master_inference = TriggerDagRunOperator(
        task_id="trigger_master_inference_pipeline",
        trigger_dag_id="master_inference_pipeline",
        wait_for_completion=True,
        reset_dag_run=True,
        conf={"trigger_source": "upload_sales_data_incremental", "ingest_date": "{{ ds }}"},
    )

    trigger_master_tar = TriggerDagRunOperator(
        task_id="trigger_master_tar",
        trigger_dag_id="MASTER_TAR_DAG",
        wait_for_completion=True,
        reset_dag_run=True,
        conf={"trigger_source": "upload_sales_data_incremental", "ingest_date": "{{ ds }}"},
    )

    postcheck = BranchPythonOperator(
        task_id="postcheck_continue_or_stop",
        python_callable=_continue_or_stop,
    )

    loop_back = TriggerDagRunOperator(
        task_id="loop_back_to_upload",
        trigger_dag_id="upload_sales_data_incremental",
        wait_for_completion=False,
        reset_dag_run=False,
        conf={"trigger_source": "MASTER_TAR_DAG", "loop_trigger": "true"},
    )

    # wiring
    precheck >> stop
    precheck >> upload_one_day
    upload_one_day >> trigger_master_inference >> trigger_master_tar >> postcheck
    postcheck >> loop_back
    postcheck >> stop
