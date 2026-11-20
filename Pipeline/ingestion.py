# Reusable functions for retrieving CSV data goes in here

import pandas as pd

from urllib.request import urlopen
from urllib.parse import urlparse
from urllib.error import HTTPError, URLError


# Expected columns for each dataset
EXPECTED_COLUMNS = {
    "customers": [
        "country_code",
        "customer_id",
        "mobile_verified",
        "num_orders_last_50days",
        "num_cancelled_orders_last_50days",
        "num_refund_orders_last_50days",
        "total_payment_last_50days",
        "num_associated_customers",
        "first_order_datetime"
    ],
    "orders": [
        "country_code",
        "order_id",
        "collect_type",
        "payment_method",
        "order_value",
        "num_items_ordered",
        "refund_value",
        "order_date"
    ],
    "labels": [
        "country_code",
        "order_id",
        "customer_id",
        "is_fraud"
    ]
}


def load_csv(url, dataset_name):
    """Download a CSV and validate its expected columns."""

    parsed_url = urlparse(url)

    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise ValueError(
            f"{dataset_name}: A valid HTTP or HTTPS URL is required."
        )

    try:
        with urlopen(url, timeout=30) as response:
            df = pd.read_csv(
                response,
                dtype={
                    "country_code": "string",
                    "customer_id": "string",
                    "order_id": "string"
                },
                encoding="utf-8-sig",
                keep_default_na=False,
                na_values=[""]
            )

    except HTTPError as e:
        raise ValueError(
            f"{dataset_name}: HTTP {e.code} - {e.reason}."
        ) from e

    except URLError as e:
        raise ValueError(
            f"{dataset_name}: Unable to access URL - {e.reason}."
        ) from e

    except TimeoutError as e:
        raise ValueError(
            f"{dataset_name}: Download timed out."
        ) from e

    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError
    ) as e:
        raise ValueError(
            f"{dataset_name}: Unable to read CSV - {e}."
        ) from e

    except OSError as e:
        raise ValueError(
            f"{dataset_name}: Download failed - {e}."
        ) from e

    # Validate expected columns
    expected = set(EXPECTED_COLUMNS[dataset_name])
    actual = set(df.columns)

    missing = expected - actual
    unexpected = actual - expected

    if missing or unexpected:
        raise ValueError(
            f"{dataset_name}: Invalid schema. "
            f"Missing columns: {sorted(missing)}. "
            f"Unexpected columns: {sorted(unexpected)}."
        )

    print(f"{dataset_name}: Loaded {len(df):,} rows")

    return df


def ingest_batch(customers_url, orders_url, labels_url):
    """Retrieve all three datasets in an incoming batch."""

    customers = load_csv(customers_url, "customers")
    orders = load_csv(orders_url, "orders")
    labels = load_csv(labels_url, "labels")

    return customers, orders, labels