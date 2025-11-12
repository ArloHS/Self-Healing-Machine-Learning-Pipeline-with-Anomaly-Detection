from airflow import DAG # type: ignore
from airflow.operators.bash import BashOperator # type: ignore
from datetime import datetime, timedelta # type: ignore
import os

default_args = {
    "owner": "Stephan",
    "depends_on_past": False,
    "start_date": datetime(2025, 6, 26),
    "retries": 0,
}

dag = DAG(
    dag_id="delete_table_records_dag",
    default_args=default_args,
    description="Deletes all rows from the specified Postgres table",
    schedule_interval=None,
    catchup=False,
)

delete_task = BashOperator(
    task_id="delete_all_rows",
    bash_command="python /opt/airflow/scripts/delete_all_from_table.py",
    env={
        "DB_URL": os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma"),
        "TABLE_NAME": os.getenv("TABLE_NAME", "DemandDifference"),
    },
    dag=dag,
)

delete_task
