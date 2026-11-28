# Loads the cleaned customers/orders/labels CSVs in cleaned/ into the RDS MySQL database.
# (If a key is duplicated, it will just update the rows.)
# Place the DB login details in the .env file in the repository root.
#
# pip install pymysql python-dotenv
# python -m Pipeline.load_db

import os
from pathlib import Path

import pandas as pd
import pymysql
from dotenv import load_dotenv

from .ingestion import EXPECTED_COLUMNS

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
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"{table} now has {cur.fetchone()[0]} rows")


def skip_unknown_customer_labels(conn, labels):
    """Skip labels referencing customers or orders absent from RDS."""
    if labels.empty:
        return labels

    def get_existing_keys(table, key_column):
        columns = ["country_code", key_column]
        keys = list(
            labels[columns].drop_duplicates().itertuples(
                index=False, name=None
            )
        )

        existing = set()

        with conn.cursor() as cur:
            for i in range(0, len(keys), 200):
                chunk = keys[i:i + 200]
                placeholders = ", ".join(["(%s, %s)"] * len(chunk))
                parameters = [value for key in chunk for value in key]

                cur.execute(
                    f"SELECT country_code, {key_column} FROM {table} "
                    f"WHERE (country_code, {key_column}) "
                    f"IN ({placeholders})",
                    parameters,
                )
                existing.update(cur.fetchall())

        return existing

    existing_customers = get_existing_keys("customers", "customer_id")
    existing_orders = get_existing_keys("orders", "order_id")

    customer_valid = [
        key in existing_customers
        for key in labels[
            ["country_code", "customer_id"]
        ].itertuples(index=False, name=None)
    ]

    order_valid = [
        key in existing_orders
        for key in labels[
            ["country_code", "order_id"]
        ].itertuples(index=False, name=None)
    ]

    keep = [
        customer_ok and order_ok
        for customer_ok, order_ok in zip(customer_valid, order_valid)
    ]

    skipped = len(labels) - sum(keep)

    if skipped:
        print(
            f"Skipped {skipped} labels: "
            f"{customer_valid.count(False)} missing-customer references, "
            f"{order_valid.count(False)} missing-order references "
            "(some may overlap)."
        )

    return labels.loc[keep].copy()


def load_to_rds(conn, customers, orders, labels):
    try:
        upsert(conn, "customers", customers)
        upsert(conn, "orders", orders)

        labels = skip_unknown_customer_labels(conn, labels)
        upsert(conn, "labels", labels)

        conn.commit()
        print("All tables loaded successfully.")

    except Exception:
        conn.rollback()
        print("Database loading failed. Changes rolled back.")
        raise


def load_cleaned_batch(customers, orders, labels):
    # Load cleaned DataFrames into RDS using one transaction.
    with connect() as conn:
        load_to_rds(conn, customers, orders, labels)


def main():
    folder = Path(__file__).resolve().parents[1] / "cleaned"
    id_cols = {"country_code": str, "customer_id": str, "order_id": str}
    customers = pd.read_csv(folder / "customers_clean.csv", dtype=id_cols)
    orders = pd.read_csv(folder / "orders_clean.csv", dtype=id_cols)
    labels = pd.read_csv(folder / "labels_clean.csv", dtype=id_cols)

    load_cleaned_batch(customers, orders, labels)
    print("Loaded!")

if __name__ == "__main__":
    main()