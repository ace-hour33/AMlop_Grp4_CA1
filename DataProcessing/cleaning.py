"""Reusable data cleaning functions extracted from Afzal's EDA notebook.

Original source: 01_eda_and_cleaning.ipynb, cells 19-20.
Algorithmic cleaning rules are unchanged.
"""

import numpy as np
import pandas as pd

ORDER_KEY = ["country_code", "order_id"]
CUSTOMER_KEY = ["country_code", "customer_id"]
TARGET = "is_fraud"

PAYMENT_ALIASES = {"on delivery": "payment on delivery"}      # 'on Delivery' -> 'payment on delivery'
TRUE_TOKENS, FALSE_TOKENS = {"true", "yes", "y", "t", "1"}, {"false", "no", "n", "f", "0"}
ORDER_DATE_FORMATS = ("%Y/%m/%d", "%Y/%b/%d", "%Y-%m-%d")      # the three formats found in §2.3

def norm_country(s): return s.astype("string").str.strip().str.upper()
def norm_id(s):      return s.astype("string").str.strip().str.lower()

def to_bool(s):
    "True/False/'yes'/... -> bool; anything unrecognised -> NA"
    low = s.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[low.isin(TRUE_TOKENS)] = True
    out[low.isin(FALSE_TOKENS)] = False
    return out

def parse_order_date(s):
    "Try each known format explicitly, then pandas' 'mixed' parser as a last resort."
    s = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in ORDER_DATE_FORMATS:
        todo = out.isna() & s.notna()
        if todo.any():
            out.loc[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce").astype("datetime64[ns]")
    todo = out.isna() & s.notna()
    if todo.any():
        out.loc[todo] = pd.to_datetime(s[todo], format="mixed", errors="coerce").astype("datetime64[ns]")
    return out

def clean_customers(df, audit):
    df = df.copy(); n0 = len(df)
    raw_cc = df["country_code"].astype("string")
    df["country_code"] = norm_country(df["country_code"])
    audit["customers_country_case_fixed"] = int((raw_cc.str.strip() != df["country_code"]).sum())
    df["customer_id"] = norm_id(df["customer_id"])

    audit["customers_mobile_verified_yes_fixed"] = int(df["mobile_verified"].astype("string").str.strip().str.lower().eq("yes").sum())
    df["mobile_verified"] = to_bool(df["mobile_verified"]).fillna(False).astype(bool)   # unrecognised -> unverified
    df["first_order_datetime"] = pd.to_datetime(df["first_order_datetime"], errors="coerce").astype("datetime64[ns]")

    num_cols = ["num_orders_last_50days", "num_cancelled_orders_last_50days", "num_refund_orders_last_50days",
                "total_payment_last_50days", "num_associated_customers"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        neg = df[c] < 0
        if neg.any():
            audit[f"customers_negative_{c}"] = int(neg.sum()); df.loc[neg, c] = np.nan
    audit["customers_cancelled_gt_orders"] = int((df.num_cancelled_orders_last_50days > df.num_orders_last_50days).sum())
    audit["customers_refund_gt_orders"]    = int((df.num_refund_orders_last_50days > df.num_orders_last_50days).sum())

    df = df.drop_duplicates(CUSTOMER_KEY)
    audit.update(customers_in=n0, customers_duplicates_dropped=n0 - len(df), customers_out=len(df),
                 customers_missing_first_order_datetime=int(df.first_order_datetime.isna().sum()))
    return df.reset_index(drop=True)


def clean_orders(df, audit):
    df = df.copy(); n0 = len(df)
    df["country_code"] = norm_country(df["country_code"])
    df["order_id"] = norm_id(df["order_id"])
    df["collect_type"] = df["collect_type"].astype("string").str.strip().str.lower().fillna("unknown")

    pm = df["payment_method"].astype("string").str.strip().str.lower()
    audit["orders_payment_method_missing"] = int(pm.isna().sum())
    df["payment_method"] = pm.replace(PAYMENT_ALIASES).fillna("unknown")

    df["order_date"] = parse_order_date(df["order_date"])
    audit["orders_unparseable_order_date"] = int(df["order_date"].isna().sum())

    for c in ("order_value", "refund_value"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bad = df[c] < 0
        if bad.any():
            audit[f"orders_negative_{c}"] = int(bad.sum()); df.loc[bad, c] = np.nan
    items = pd.to_numeric(df["num_items_ordered"], errors="coerce")
    items = items.where(items >= 1)                      # an order has at least one item
    audit["orders_num_items_missing_or_invalid"] = int(items.isna().sum())
    df["num_items_ordered"] = items.astype("Int64")

    # refund_value > order_value on ~21% of orders: unexplained, so kept and only reported (see §4.4 / §4.7)
    audit["orders_refund_gt_order_value"] = int((df.refund_value > df.order_value).sum())
    df = df.drop_duplicates(ORDER_KEY)
    audit.update(orders_in=n0, orders_duplicates_dropped=n0 - len(df), orders_out=len(df))
    return df.reset_index(drop=True)


def clean_labels(df, audit):
    df = df.copy(); n0 = len(df)
    raw_cc = df["country_code"].astype("string")
    df["country_code"] = norm_country(df["country_code"])
    audit["labels_country_case_fixed"] = int((raw_cc.str.strip() != df["country_code"]).sum())
    df["order_id"], df["customer_id"] = norm_id(df["order_id"]), norm_id(df["customer_id"])

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    bad = ~df[TARGET].isin([0, 1])
    audit["labels_invalid_target_dropped"] = int(bad.sum())
    df = df[~bad].copy(); df[TARGET] = df[TARGET].astype("int8")

    after_valid = len(df)
    df = df.drop_duplicates(ORDER_KEY)
    audit.update(labels_in=n0, labels_duplicates_dropped=after_valid - len(df), labels_out=len(df))
    return df.reset_index(drop=True)


def reconcile(customers, orders, labels, audit):
    "Referential integrity: keep only labels whose order AND customer exist (needed for DB foreign keys)."
    has_order    = labels.set_index(ORDER_KEY).index.isin(orders.set_index(ORDER_KEY).index)
    has_customer = labels.set_index(CUSTOMER_KEY).index.isin(customers.set_index(CUSTOMER_KEY).index)
    audit.update(labels_orphan_no_order=int((~has_order).sum()), labels_orphan_no_customer=int((~has_customer).sum()),
                 labels_dropped_orphans_total=int((~(has_order & has_customer)).sum()),
                 orders_without_label=int((~orders.set_index(ORDER_KEY).index.isin(labels.set_index(ORDER_KEY).index)).sum()),
                 customers_without_labelled_orders=int((~customers.set_index(CUSTOMER_KEY).index.isin(labels.set_index(CUSTOMER_KEY).index)).sum()))
    labels = labels[has_order & has_customer].reset_index(drop=True)
    audit["labels_final"] = len(labels)
    return labels
