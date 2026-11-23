# Loads the cleaned customers/orders/labels CSVs in cleaned/ into the RDS MySQL database.
# (If a key is duplicated, it will just update the rows.)
# Place the DB login details in the .env file in the repository root.
#
# pip install pymysql python-dotenv
# python Pipeline/load_db.py

import os
from pathlib import Path

import pandas as pd
import pymysql
from dotenv import load_dotenv

from ingestion import EXPECTED_COLUMNS

PRIMARY_KEYS = {
    "customers": ["country_code", "customer_id"],
    "orders": ["country_code", "order_id"],
    "labels": ["country_code", "order_id"],
}

# Connect to DB
def connect():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    return pymysql.connect(
        host = os.environ["DB_HOST"],
        port = int(os.environ.get("DB_PORT", 3306)),
        user = os.environ["DB_USER"],
        password = os.environ["DB_PASSWORD"],
        database = os.environ["DB_NAME"],
    )

# Writes the DataFrame into MySQL table. (Update/Insert)
# If new PK, inserted. If existing, overwrite columns.
def upsert(conn, table, df):
    cols = EXPECTED_COLUMNS[table]
    placeholders = ", ".join(["%s"] * len(cols))
    updates = ", ".join(f"{c} = VALUES({c})" for c in cols if c not in PRIMARY_KEYS[table])
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) ON DUPLICATE KEY UPDATE {updates}"

    df = df[cols].astype(object)
    rows = df.where(df.notna(), None).values.tolist() # NaN must be converted to None so it goes in as NULL

    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        conn.commit()
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"{table} now has {cur.fetchone()[0]} rows")


def load_to_rds(conn, customers, orders, labels):
    upsert(conn, "customers", customers)
    upsert(conn, "orders", orders)
    upsert(conn, "labels", labels) # Last because FKs to customers and orders

def main():
    folder = Path(__file__).resolve().parents[1] / "cleaned"
    id_cols = {"country_code": str, "customer_id": str, "order_id": str}
    customers = pd.read_csv(folder / "customers_clean.csv", dtype=id_cols)
    orders = pd.read_csv(folder / "orders_clean.csv", dtype=id_cols)
    labels = pd.read_csv(folder / "labels_clean.csv", dtype=id_cols)

    with connect() as connection:
        load_to_rds(connection, customers, orders, labels)
    print("Loaded!")

if __name__ == "__main__":
    main()