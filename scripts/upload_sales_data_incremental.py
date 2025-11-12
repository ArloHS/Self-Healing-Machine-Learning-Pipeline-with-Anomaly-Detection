#!/usr/bin/env python3
"""
Upload one day of data from /opt/airflow/data/sales_data.csv each run.
- Tracks progress in /opt/airflow/data/last_uploaded_date.txt
"""

import csv
import os
from datetime import date, timedelta, datetime #type: ignore
import psycopg2 #type: ignore
from psycopg2.extras import execute_values #type: ignore

DB_URL = "postgresql://prisma:prisma@prisma-postgres:5432/prisma"
CSV_PATH = "/opt/airflow/data/sales_data.csv"
STATE_PATH = "/opt/airflow/data/last_uploaded_date.txt"
START_DATE = date.fromisoformat("2023-06-02")

INSERT_SQL = """
INSERT INTO "RetailData" 
  (date, "Store ID", "Product ID", category, region,
   "Inventory Level", "Units Sold", "Units Ordered",
   price, discount, "Weather Condition", promotion,
   "Competitor Pricing", seasonality, epidemic, demand, processed)
VALUES %s
"""

def get_target_date() -> date:
    if not os.path.exists(STATE_PATH):
        return START_DATE
    with open(STATE_PATH, "r") as f:
        raw = f.read().strip()
        return date.fromisoformat(raw)

def set_next_date(d: date):
    next_d = d + timedelta(days=1)
    with open(STATE_PATH, "w") as f:
        f.write(next_d.isoformat())

def parse_row(r):
    return (
        r["Date"],                        
        r["Store ID"],
        r["Product ID"],
        r["Category"],
        r["Region"],
        int(r["Inventory Level"]),
        int(r["Units Sold"]),
        int(r["Units Ordered"]),
        float(r["Price"]),
        int(r["Discount"]),
        r["Weather Condition"],
        int(r["Promotion"]),
        float(r["Competitor Pricing"]),
        r["Seasonality"],
        int(r["Epidemic"]),
        int(r["Demand"]),
        False,                    
    )

def main():
    target = get_target_date()

    batch = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["Date"] == target.isoformat():
                batch.append(parse_row(r))

    if not batch:
        print(f"No rows for {target}")
        set_next_date(target)
        return

    conn = psycopg2.connect(DB_URL)
    try:
        with conn.cursor() as cur:
            execute_values(cur, INSERT_SQL, batch, page_size=1000)
        conn.commit()
        print(f"Inserted {len(batch)} rows for {target}")
    finally:
        conn.close()

    set_next_date(target)

if __name__ == "__main__":
    main()
