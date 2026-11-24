"""
Input must be a joined DataFrame containing order and customer columns,
with order_date and first_order_datetime parsed as datetimes.
Preprocessing/encoding models are fitted separately during training.
"""

import numpy as np


def engineer_features(df):
    df = df.copy()
    n_orders = df["num_orders_last_50days"]
    # customers with 0 orders divide by 1; their cancels/refunds are 0 too, so the rates come out 0
    per_order = n_orders.clip(lower=1)

    # order level
    df["unit_price"] = df["order_value"] / df["num_items_ordered"].clip(lower=1)
    df["log_order_value"] = np.log1p(df["order_value"])
    df["log_num_items"] = np.log1p(df["num_items_ordered"])
    df["log_unit_price"] = np.log1p(df["unit_price"])
    df["is_pickup"] = (df["collect_type"] == "pickup").astype("int8")

    # account age and new accounts
    age = (df["order_date"].dt.normalize() - df["first_order_datetime"].dt.normalize()).dt.days
    df["first_order_missing"] = df["first_order_datetime"].isna().astype("int8")
    df["account_age_inconsistent"] = (age < 0).astype("int8")  # first order is dated after this order
    age = age.clip(lower=0)
    df["log_account_age_days"] = np.log1p(age)
    df["is_first_order_day"] = (age == 0).astype("int8")

    # customer behaviour in the last 50 days
    no_orders = (n_orders == 0)
    df["has_no_recent_orders"] = no_orders.astype("int8")
    df["payment_without_orders"] = (no_orders & (df["total_payment_last_50days"] > 0)).astype("int8")
    df["cancel_rate"] = (df["num_cancelled_orders_last_50days"] / per_order).clip(upper=1)
    df["refund_rate"] = (df["num_refund_orders_last_50days"] / per_order).clip(upper=1)
    df["avg_payment_per_order"] = df["total_payment_last_50days"] / per_order

    df["log_num_orders_last_50days"] = np.log1p(n_orders)
    df["log_num_cancelled_orders_last_50days"] = np.log1p(df["num_cancelled_orders_last_50days"])
    df["log_num_refund_orders_last_50days"] = np.log1p(df["num_refund_orders_last_50days"])
    df["log_total_payment_last_50days"] = np.log1p(df["total_payment_last_50days"])
    df["log_num_associated_customers"] = np.log1p(df["num_associated_customers"])
    df["log_avg_payment_per_order"] = np.log1p(df["avg_payment_per_order"])

    # account verification
    df["mobile_verified_int"] = df["mobile_verified"].astype("int8")

    return df


NUMERIC_FEATURES = [
    "log_order_value",
    "log_num_items",
    "log_unit_price",
    "log_account_age_days",
    "log_num_orders_last_50days",
    "log_num_cancelled_orders_last_50days",
    "log_num_refund_orders_last_50days",
    "log_total_payment_last_50days",
    "log_num_associated_customers",
    "log_avg_payment_per_order",
    "cancel_rate",
    "refund_rate"
]

BINARY_FEATURES = [
    "is_pickup",
    "is_first_order_day",
    "first_order_missing",
    "account_age_inconsistent",
    "has_no_recent_orders",
    "payment_without_orders",
    "mobile_verified_int",
]

CATEGORICAL_FEATURES = [
    "country_code",
    "payment_method"
]

FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def prepare_training_data(customers, orders, labels):
    """Join cleaned datasets and generate model features."""

    data = labels.merge(
        orders,
        on=["country_code", "order_id"],
        how="left",
        validate="one_to_one",
        indicator="order_match"
    )

    if (data["order_match"] != "both").any():
        raise ValueError("Some labels have no matching orders.")

    data = data.drop(columns="order_match")

    data = data.merge(
        customers,
        on=["country_code", "customer_id"],
        how="left",
        validate="many_to_one",
        indicator="customer_match"
    )

    if (data["customer_match"] != "both").any():
        raise ValueError("Some labels have no matching customers.")

    return engineer_features(
        data.drop(columns="customer_match")
    )