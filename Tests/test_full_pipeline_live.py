import time
import csv
import secrets
import sys
import tempfile
import threading
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from Pipeline import pipeline
from Pipeline.ingestion import EXPECTED_COLUMNS
from Pipeline.load_db import connect

if __name__ == "__main__":
    # Unique IDs, both within the database's CHAR(10) limit.
    customer_id = "tc" + secrets.token_hex(4)
    order_id = "to" + secrets.token_hex(4)
    country_code = "SG"

    datasets = {
        "customers": [{
            "country_code": "sg",
            "customer_id": customer_id,
            "mobile_verified": "yes",
            "num_orders_last_50days": 2,
            "num_cancelled_orders_last_50days": 0,
            "num_refund_orders_last_50days": 0,
            "total_payment_last_50days": 200,
            "num_associated_customers": 1,
            "first_order_datetime": "2026-11-20 10:00:00",
        }],
        "orders": [{
            "country_code": "sg",
            "order_id": order_id,
            "collect_type": "delivery",
            "payment_method": "credit card",
            "order_value": 120,
            "num_items_ordered": 2,
            "refund_value": 0,
            "order_date": "2026-11-26",
        }],
        "labels": [{
            "country_code": "sg",
            "order_id": order_id,
            "customer_id": customer_id,
            "is_fraud": 1,
        }],
    }

    print("Test customer:", customer_id)
    print("Test order:", order_id)

    # Confirm that none of our test keys already exists.
    with connect() as conn:
        with conn.cursor() as cur:
            for table, key, value in [
                ("customers", "customer_id", customer_id),
                ("orders", "order_id", order_id),
                ("labels", "order_id", order_id),
            ]:
                cur.execute(
                    f"SELECT COUNT(*) FROM {table} "
                    f"WHERE country_code=%s AND {key}=%s",
                    (country_code, value),
                )
                assert cur.fetchone()[0] == 0, (
                    f"Test key already exists in {table}. Aborting."
                )

    print("Preflight passed: no existing records will be overwritten.")


    def cleanup():
        """Remove only this test's records, in FK-safe order."""
        with connect() as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM labels WHERE country_code=%s AND order_id=%s",
                        (country_code, order_id),
                    )
                    cur.execute(
                        "DELETE FROM orders WHERE country_code=%s AND order_id=%s",
                        (country_code, order_id),
                    )
                    cur.execute(
                        "DELETE FROM customers WHERE country_code=%s AND customer_id=%s",
                        (country_code, customer_id),
                    )
                conn.commit()
                print("Test records cleaned up successfully.")
            except Exception:
                conn.rollback()
                raise


    try:
        with tempfile.TemporaryDirectory() as directory:
            for name, rows in datasets.items():
                path = Path(directory) / f"{name}.csv"
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(
                        file, fieldnames=EXPECTED_COLUMNS[name]
                    )
                    writer.writeheader()
                    writer.writerows(rows)

            class Handler(SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(
                        *args, directory=directory, **kwargs
                    )

                def log_message(self, format, *args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(
                target=server.serve_forever, daemon=True
            )
            thread.start()

            try:
                base_url = f"http://127.0.0.1:{server.server_port}"

                with patch.object(sys, "argv", [
                    "pipeline",
                    "--customers", f"{base_url}/customers.csv",
                    "--orders", f"{base_url}/orders.csv",
                    "--labels", f"{base_url}/labels.csv",
                    "--batch", "live-test",
                ]):
                    start = time.perf_counter()
                    result = pipeline.main()
                    elapsed = time.perf_counter() - start

                    print(f"\nFull pipeline runtime: {elapsed:.2f} seconds")

                    assert result == 0, "Full pipeline failed."
                    assert elapsed < 180, (
                        f"3-minute requirement not met: {elapsed:.2f} seconds"
                    )

                # Confirm the new records were committed and joined.
                with connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT COUNT(*)
                            FROM labels l
                            JOIN orders o
                              ON l.country_code=o.country_code
                             AND l.order_id=o.order_id
                            JOIN customers c
                              ON l.country_code=c.country_code
                             AND l.customer_id=c.customer_id
                            WHERE l.country_code=%s
                              AND l.order_id=%s
                              AND l.customer_id=%s
                        """, (country_code, order_id, customer_id))

                        assert cur.fetchone()[0] == 1, (
                            "Inserted test record was not found in the join."
                        )

                print("\nFINAL END-TO-END TEST PASSED")

            finally:
                server.shutdown()
                server.server_close()

    finally:
        cleanup()