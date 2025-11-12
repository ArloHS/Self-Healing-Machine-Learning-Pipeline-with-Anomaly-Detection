#!/usr/bin/env python3
"""
Reads airflow-data/sales_data.csv and uploads every row
"""

import csv
import psycopg2 #type: ignore
from psycopg2.extras import execute_values #type: ignore

DB_URL = "postgresql://prisma:prisma@prisma-postgres:5432/prisma"
CSV_PATH = "/opt/airflow/data/sales_data.csv"

INSERT_SQL = """
INSERT INTO "RetailData" 
  (date, "Store ID", "Product ID", category, region,
   "Inventory Level", "Units Sold", "Units Ordered",
   price, discount, "Weather Condition", promotion,
   "Competitor Pricing", seasonality, epidemic, demand, processed)
VALUES %s
ON CONFLICT (id) DO UPDATE
  SET date = EXCLUDED.date,
      category = EXCLUDED.category,
      region = EXCLUDED.region,
      "Inventory Level" = EXCLUDED."Inventory Level",
      "Units Sold" = EXCLUDED."Units Sold",
      "Units Ordered" = EXCLUDED."Units Ordered",
      price = EXCLUDED.price,
      discount = EXCLUDED.discount,
      "Weather Condition" = EXCLUDED."Weather Condition",
      promotion = EXCLUDED.promotion,
      "Competitor Pricing" = EXCLUDED."Competitor Pricing",
      seasonality = EXCLUDED.seasonality,
      epidemic = EXCLUDED.epidemic,
      demand = EXCLUDED.demand,
      processed = EXCLUDED.processed;
"""

def parse_row(row):
    return (
        row["Date"],
        row["Store ID"],
        row["Product ID"],
        row["Category"],
        row["Region"],
        int(row["Inventory Level"]),
        int(row["Units Sold"]),
        int(row["Units Ordered"]),
        float(row["Price"]),
        int(row["Discount"]),
        row["Weather Condition"],
        int(row["Promotion"]),
        float(row["Competitor Pricing"]),
        row["Seasonality"],
        int(row["Epidemic"]),
        int(row["Demand"]),
        True,
    )


def main():
    # Read CSV
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        batch = [parse_row(r) for r in reader]

    # Connect to Postgres
    conn = psycopg2.connect(DB_URL)
    try:
        with conn.cursor() as cur:
            execute_values(cur, INSERT_SQL, batch, page_size=1000)
        conn.commit()
        print("All rows uploaded")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
