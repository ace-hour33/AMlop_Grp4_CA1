# Controls when each stage of the ETL pipeline runs

import argparse
import sys

from .ingestion import ingest_batch
from DataProcessing.cleaning import (
    clean_customers,
    clean_orders,
    clean_labels,
    cleaning_summary
)


def main():
    parser = argparse.ArgumentParser(
        description="SP-buy Fraud Detection ETL Pipeline"
    )

    parser.add_argument("--customers", required=True)
    parser.add_argument("--orders", required=True)
    parser.add_argument("--labels", required=True)

    args = parser.parse_args()

    try:
        customers, orders, labels = ingest_batch(
            args.customers,
            args.orders,
            args.labels
        )

        cleaning_summary.clear()

        customers = clean_customers(customers)
        orders = clean_orders(orders)
        labels = clean_labels(labels)

        print("\nCleaning completed.")
        print(f"Customers: {len(customers):,}")
        print(f"Orders: {len(orders):,}")
        print(f"Labels: {len(labels):,}")
        print("Cleaning summary:", cleaning_summary)

    except ValueError as e:
        print(f"\nETL failed: {e}", file=sys.stderr)
        print("Batch processing stopped.", file=sys.stderr)
        return 1

    print("\nBatch ingestion and cleaning completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
