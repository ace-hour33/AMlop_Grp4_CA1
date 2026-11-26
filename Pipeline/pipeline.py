
# Controls when each stage of the ETL pipeline runs

import argparse
import sys

from .ingestion import ingest_batch
from .load_db import connect, load_cleaned_batch
from .training_data import fetch_training_data

from DataProcessing.cleaning import (
    clean_customers,
    clean_orders,
    clean_labels,
    cleaning_summary,
)

from DataProcessing.features import engineer_features, FEATURES


def prepare_combined_training_data(limit=None):
    """Retrieve historical + new records and generate model features."""
    with connect() as conn:
        data = fetch_training_data(conn, limit=limit)

    if data.empty:
        raise ValueError("No training records were retrieved from RDS.")

    data = engineer_features(data)

    required = FEATURES + ["customer_id", "is_fraud"]
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing training columns: {missing}")

    return data


def main():
    parser = argparse.ArgumentParser(
        description="SP-buy Fraud Detection ETL Pipeline"
    )

    parser.add_argument("--customers", required=True)
    parser.add_argument("--orders", required=True)
    parser.add_argument("--labels", required=True)

    args = parser.parse_args()

    # Stage 1: Ingest, clean and commit the incoming batch.
    try:
        customers, orders, labels = ingest_batch(
            args.customers,
            args.orders,
            args.labels,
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

        load_cleaned_batch(customers, orders, labels)
        print("\nRDS loading completed.")

    except Exception as e:
        print(f"\nETL loading failed: {e}", file=sys.stderr)
        print("Batch processing stopped.", file=sys.stderr)
        return 1

    # Stage 2: Retrieve combined data and engineer model features.
    # The RDS write transaction has already committed at this point.
    try:
        training_data = prepare_combined_training_data()

        print("\nTraining data preparation completed.")
        print(f"Combined records: {len(training_data):,}")
        print(f"Available model features: {len(FEATURES)}")
        print(f"Fraud rate: {training_data['is_fraud'].mean():.2%}")

    except Exception as e:
        print(
            f"\nPost-load training preparation failed: {e}",
            file=sys.stderr,
        )
        print(
            "The incoming batch was already committed to RDS.",
            file=sys.stderr,
        )
        return 1

    print("\nETL and feature preparation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())