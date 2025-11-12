# /opt/airflow/scripts/purge_after_cutoff.py
#!/usr/bin/env python3
import psycopg2 #type: ignore
from datetime import date

DB_URL = "postgresql://prisma:prisma@prisma-postgres:5432/prisma"
CUTOFF = date.fromisoformat("2023-06-01")

SQL = 'DELETE FROM "RetailData" WHERE ("date")::date > %s'

def main():
    conn = psycopg2.connect(DB_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(SQL, (CUTOFF,))
            print(f"Deleted {cur.rowcount} rows where date > {CUTOFF}")
        conn.commit()
    finally:
        conn.close()

if __name__ == "__main__":
    main()
