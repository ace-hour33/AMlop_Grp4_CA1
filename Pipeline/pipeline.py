
# Controls when each stage of the ETL pipeline runs

import argparse
import sys
import time

from .ingestion import ingest_batch
from .load_db import connect, load_cleaned_batch
from .training_data import fetch_training_data
from .retraining import retrain_latest_models
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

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
        description="SP-buy Fraud Detection ETL Pipeline",
        allow_abbrev=False
    )

    parser.add_argument("--customers", required=True)
    parser.add_argument("--orders", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument(
        "--skip-retrain",
        action="store_true",
        help="Skip model retraining for ETL-only testing"
    )
    parser.add_argument(
        "--batch",
        help="Optional batch name for identifying MLflow experiments"
    )

    args = parser.parse_args()

    # Use the orders filename as the default batch label.
    filename = Path(urlparse(args.orders).path).stem
    default_batch = filename.removeprefix("orders_") or "batch"

    # Add a UTC timestamp to distinguish repeated ETL executions.
    batch_label = args.batch or default_batch
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch_id = f"{batch_label}-{timestamp}"

    print(f"ETL batch ID: {batch_id}")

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

    # Stage 2: Retrieve historical + new data and engineer features.
    # RDS loading has already committed.
    try:
        training_data = prepare_combined_training_data()

        print("\nTraining data preparation completed.")
        print(f"Combined records: {len(training_data):,}")
        print(f"Available model features: {len(FEATURES)}")
        print(f"Fraud rate: {training_data['is_fraud'].mean():.2%}")

        if args.skip_retrain:
            print("\nModel retraining skipped.")
            return 0

        # Stage 3: Retrain all latest models using prepared data.
        print("\nStarting automated model retraining...")

        retrain_latest_models(
            training_data=training_data,
            batch=batch_id
        )

        print("\nAutomated model retraining completed.")

    except Exception as e:
        print(f"\nPost-load processing failed: {e}", file=sys.stderr)
        print(
            "The incoming batch was already committed to RDS.",
            file=sys.stderr
        )
        return 1

    print("\nETL and automated retraining completed successfully.")
    return 0


if __name__ == "__main__":
    start_time = time.perf_counter()

    try:
        exit_code = main()
    except Exception as e:
        print(f"\nUnexpected pipeline failure: {e}", file=sys.stderr)
        exit_code = 1

    elapsed = time.perf_counter() - start_time
    print(f"\nTotal pipeline runtime: {elapsed:.2f} seconds")

    if exit_code != 0:
        print("3-minute target: NOT VERIFIED (pipeline failed)")
    elif "--skip-retrain" in sys.argv[1:]:
        print("3-minute target: NOT VERIFIED (retraining skipped)")
    elif elapsed < 180:
        print("3-minute target: PASSED")
    else:
        print("3-minute target: NOT MET")

    sys.exit(exit_code)