# Controls when each stage of the ETL pipeline runs

import argparse

from ingestion import ingest_batch


def main():
    parser = argparse.ArgumentParser(
        description="SP-buy Fraud Detection ETL Pipeline"
    )

    parser.add_argument("--customers", required=True)
    parser.add_argument("--orders", required=True)
    parser.add_argument("--labels", required=True)

    args = parser.parse_args()

    customers, orders, labels = ingest_batch(
        args.customers,
        args.orders,
        args.labels
    )

    print("\nBatch ingestion completed successfully.")


if __name__ == "__main__":
    main()