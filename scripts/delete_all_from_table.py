#!/usr/bin/env python3
"""
Deletes all records from a given Postgres table.

Reads:
    DB_URL       - e.g. "postgresql://prisma:prisma@prisma-postgres:5432/prisma"
    TABLE_NAME   - e.g. "DemandDifference"

Use with caution: This operation is irreversible!
"""

import os
import psycopg2 #type: ignore
from urllib.parse import urlparse

# Get environment variables
db_url = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
table = os.getenv("TABLE_NAME", "DemandDifference")

# Parse the DB URL for psycopg2
parsed = urlparse(db_url)
conn = None

try:
    print(f"Connecting to {parsed.hostname}:{parsed.port}/{parsed.path[1:]} as {parsed.username}")
    conn = psycopg2.connect(
        dbname=parsed.path[1:],
        user=parsed.username,
        password=parsed.password,
        host=parsed.hostname,
        port=parsed.port,
    )

    with conn.cursor() as cur:
        cur.execute(f'DELETE FROM "{table}";')
        conn.commit()
        print(f"All records deleted from table: {table}")


except Exception as e:
    print(f"Error: {e}")
    if conn:
        conn.rollback()
finally:
    if conn:
        conn.close()
