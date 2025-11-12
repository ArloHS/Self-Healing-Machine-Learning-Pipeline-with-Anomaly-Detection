# /prisma/populate_retail_data.py

import pandas as pd
from prisma import Prisma
import asyncio

CSV_PATH = "/app/retail_data.csv"

async def main():
    db = Prisma()
    await db.connect()

    df = pd.read_csv(CSV_PATH)

    # Rename columns to match Prisma model
    df.columns = [col.strip() for col in df.columns]

    # Insert in batches
    BATCH_SIZE = 1000
    total_rows = len(df)
    print(f"Loading {total_rows} rows from {CSV_PATH}")

    for start in range(0, total_rows, BATCH_SIZE):
        batch = df.iloc[start:start + BATCH_SIZE]
        data_to_insert = []

        for _, row in batch.iterrows():
            data_to_insert.append({
                "date": str(row["Date"]),
                "storeId": str(row["Store ID"]),
                "productId": str(row["Product ID"]),
                "category": str(row["Category"]),
                "region": str(row["Region"]),
                "inventoryLevel": int(row["Inventory Level"]),
                "unitsSold": int(row["Units Sold"]),
                "unitsOrdered": int(row["Units Ordered"]),
                "price": float(row["Price"]),
                "discount": int(row["Discount"]),
                "weatherCondition": str(row["Weather Condition"]),
                "promotion": int(row["Promotion"]),
                "competitorPricing": float(row["Competitor Pricing"]),
                "seasonality": str(row["Seasonality"]),
                "epidemic": int(row["Epidemic"]),
                "demand": int(row["Demand"]),
                "processed": True
            })

        await db.retaildata.create_many(data=data_to_insert)
        print(f"Inserted {min(start + BATCH_SIZE, total_rows)} / {total_rows}")

    await db.disconnect()
    print("Finished populating RetailData table")

if __name__ == "__main__":
    asyncio.run(main())
