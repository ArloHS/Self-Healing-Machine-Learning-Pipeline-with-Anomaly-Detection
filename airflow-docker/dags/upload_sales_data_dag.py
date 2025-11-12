from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime
import sys

with DAG(
    dag_id='upload_sales_data',
    start_date=datetime(2023, 1, 1),
    schedule_interval=None,
    catchup=False,
    params={}, 
) as dag:

    upload_task = BashOperator(
        task_id='upload_data',
        bash_command='python /opt/airflow/scripts/upload_sales_data.py',
    )
