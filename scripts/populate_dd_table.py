#!/usr/bin/env python3
"""
Insert a record into the DemandDifference table.
"""

import psycopg2 #type: ignore
from datetime import datetime

DB_URL = "postgresql://prisma:prisma@prisma-postgres:5432/prisma"

SELECT_SQL = """
SELECT date, demand
FROM "RetailData"
WHERE id = %s
"""

INSERT_SQL = """
INSERT INTO "DemandDifference" (id, date, demand, predicted_demand, model_used)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE 
SET 
    date = EXCLUDED.date,
    demand = EXCLUDED.demand,
    predicted_demand = EXCLUDED.predicted_demand,
    model_used = EXCLUDED.model_used
"""

def insert_demand_difference(id, predicted_demand, model_used):
    # Insert or update a DemandDifference record using data from RetailData.

    conn = psycopg2.connect(DB_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(SELECT_SQL, (id,))
            row = cur.fetchone()
            if not row:
                print(f"No RetailData record found for id={id}")
                return False

            date, demand = row
            print(f"Found RetailData entry: date={date}, demand={demand}")

            cur.execute(INSERT_SQL, (id, date, demand, predicted_demand, model_used))
            conn.commit()

            print(f"Inserted/Updated DemandDifference for id={id} | model_used={model_used}")
            return True
    except Exception as e:
        print(f"Error inserting DemandDifference for id={id}: {e}")
        return False
    finally:
        conn.close()
