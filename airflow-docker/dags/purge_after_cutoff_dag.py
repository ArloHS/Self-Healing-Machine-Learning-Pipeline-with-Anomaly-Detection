from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime

with DAG(
    dag_id="purge_after_cutoff",
    start_date=datetime(2023, 1, 1),
    schedule_interval=None,
    catchup=False,
) as dag:

    purge = BashOperator(
        task_id="purge_rows_after_2023_06_01",
        bash_command="python /opt/airflow/scripts/purge_after_cutoff.py",
    )
