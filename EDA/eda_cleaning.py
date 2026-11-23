from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

customers_raw = pd.read_csv("customers_base.csv", low_memory=False)
orders_raw = pd.read_csv("orders_base.csv", low_memory=False)
labels_raw = pd.read_csv("labels_base.csv", low_memory=False)

cleaning_summary = {}

PAYMENT_ALIASES = {"on delivery": "payment on delivery"}
BOOL_MAP = {"true": True, "yes": True, "y": True, "t": True, "1": True, "false": False, "no": False, "n": False, "f": False, "0": False}
ORDER_DATE_FORMATS = ["%Y/%m/%d", "%Y/%b/%d", "%Y-%m-%d"]

def create_key(df, id_col):
    return df["country_code"] + "_" + df[id_col]
def normalize_country(s):
    return s.astype("string").str.strip().str.upper()

def normalize_id(s):
    return s.astype("string").str.strip().str.lower()

def to_bool(s):
    return s.astype("string").str.strip().str.lower().map(BOOL_MAP).astype("boolean")

# Tries every known format. At last resort, we ask pandas "mixed" to help infer.
def parse_order_date(s):
    s = s.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in ORDER_DATE_FORMATS:
        parsed = pd.to_datetime(s, format=fmt, errors="coerce").astype("datetime64[ns]")
        result = result.fillna(parsed)
    leftover = result.isna() & s.notna()
    if leftover.any():
        result[leftover] = pd.to_datetime(s[leftover], format="mixed", errors="coerce").astype("datetime64[ns]")
    return result

def clean_customers(df):
    df = df.copy()
    n_before = len(df)
    raw_cc = df["country_code"].astype("string").str.strip()
    df["country_code"] = normalize_country(df["country_code"])
    cleaning_summary["Customers: lowercase country codes fixed"] = int((raw_cc != df["country_code"]).sum())
    df["customer_id"] = normalize_id(df["customer_id"])

    is_yes = df["mobile_verified"].astype("string").str.strip().str.lower() == "yes"
    cleaning_summary["Customers: 'yes' in mobile_verified fixed"] = int(is_yes.sum())
    df["mobile_verified"] = to_bool(df["mobile_verified"]).fillna(False).astype(bool)
    df["first_order_datetime"] = pd.to_datetime(df["first_order_datetime"], errors="coerce").astype("datetime64[ns]")

    num_cols = ["num_orders_last_50days", "num_cancelled_orders_last_50days", "num_refund_orders_last_50days", "total_payment_last_50days", "num_associated_customers"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        neg = df[c] < 0
        if neg.any():
            cleaning_summary[f"Customers: negative {c} (set to missing)"] = int(neg.sum())
            df.loc[neg, c] = np.nan

    df = df.drop_duplicates(["country_code", "customer_id"])
    cleaning_summary["Customers: rows before cleaning"] = n_before
    cleaning_summary["Customers: duplicates dropped"] = n_before - len(df)
    cleaning_summary["Customers: rows after cleaning"] = len(df)
    return df.reset_index(drop=True)

def clean_orders(df):
    df = df.copy()
    n_before = len(df)
    df["country_code"] = normalize_country(df["country_code"])
    df["order_id"] = normalize_id(df["order_id"])
    df["collect_type"] = df["collect_type"].astype("string").str.strip().str.lower().fillna("unknown")

    pm = df["payment_method"].astype("string").str.strip().str.lower()
    cleaning_summary["Orders: missing payment_method (set to 'unknown')"] = int(pm.isna().sum())
    df["payment_method"] = pm.replace(PAYMENT_ALIASES).fillna("unknown")

    df["order_date"] = parse_order_date(df["order_date"])

    for c in ["order_value", "refund_value"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        neg = df[c] < 0
        if neg.any():
            cleaning_summary[f"Orders: negative {c} (set to missing)"] = int(neg.sum())
            df.loc[neg, c] = np.nan

    items = pd.to_numeric(df["num_items_ordered"], errors="coerce")
    bad_items = items.isna() | (items < 1)  # order has at least 1 item
    cleaning_summary["Orders: missing or invalid num_items_ordered (dropped)"] = int(bad_items.sum())
    df = df[~bad_items].copy()
    df["num_items_ordered"] = items[~bad_items].astype("int64")

    n_valid = len(df)
    df = df.drop_duplicates(["country_code", "order_id"])
    cleaning_summary["Orders: rows before cleaning"] = n_before
    cleaning_summary["Orders: duplicates dropped"] = n_valid - len(df)
    cleaning_summary["Orders: rows after cleaning"] = len(df)
    return df.reset_index(drop=True)

def clean_labels(df):
    df = df.copy()
    n_before = len(df)
    raw_cc = df["country_code"].astype("string").str.strip()
    df["country_code"] = normalize_country(df["country_code"])
    cleaning_summary["Labels: lowercase country codes fixed"] = int((raw_cc != df["country_code"]).sum())
    df["order_id"] = normalize_id(df["order_id"])
    df["customer_id"] = normalize_id(df["customer_id"])

    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")
    valid = df["is_fraud"].isin([0, 1])
    cleaning_summary["Labels: invalid is_fraud values dropped"] = int((~valid).sum())
    df = df[valid].copy()
    df["is_fraud"] = df["is_fraud"].astype("int8")

    n_valid = len(df)
    df = df.drop_duplicates(["country_code", "order_id"])
    cleaning_summary["Labels: rows before cleaning"] = n_before
    cleaning_summary["Labels: duplicates dropped"] = n_valid - len(df)
    cleaning_summary["Labels: rows after cleaning"] = len(df)
    return df.reset_index(drop=True)

def drop_orphans(customers, orders, labels):
    has_order = create_key(labels, "order_id").isin(create_key(orders, "order_id"))
    has_customer = create_key(labels, "customer_id").isin(create_key(customers, "customer_id"))

    cleaning_summary["Labels: no matching order"] = int((~has_order).sum())
    cleaning_summary["Labels: no matching customer"] = int((~has_customer).sum())
    cleaning_summary["Labels: orphans dropped in total"] = int((~(has_order & has_customer)).sum())

    labels = labels[has_order & has_customer].reset_index(drop=True)
    cleaning_summary["Labels: final rows"] = len(labels)
    return labels

customers = clean_customers(customers_raw)
orders = clean_orders(orders_raw)
labels = clean_labels(labels_raw)
labels = drop_orphans(customers, orders, labels)
display(pd.Series(cleaning_summary, name="value"))

summary_backup = dict(cleaning_summary)  # because the checks below call the cleaning functions again

all_countries = set(customers["country_code"]) | set(orders["country_code"]) | set(labels["country_code"])
assert all_countries <= {"BD", "MY", "PH", "PK", "TH"}
assert not customers.duplicated(["country_code", "customer_id"]).any()
assert not orders.duplicated(["country_code", "order_id"]).any()
assert not labels.duplicated(["country_code", "order_id"]).any()
assert set(orders["collect_type"]) <= {"delivery", "pickup"}
assert "on delivery" not in set(orders["payment_method"])
assert customers["mobile_verified"].dtype == bool
assert orders["order_date"].notna().all()
assert orders["num_items_ordered"].notna().all()
assert create_key(labels, "order_id").isin(create_key(orders, "order_id")).all()
assert create_key(labels, "customer_id").isin(create_key(customers, "customer_id")).all()

assert clean_customers(customers).equals(customers)
assert clean_orders(orders).equals(orders)
assert clean_labels(labels).equals(labels)
print("Pass!")

# AI-generated testcases.
test_customers = pd.DataFrame({
    "country_code": ["my "], "customer_id": ["CCCCCCCCC1"], "mobile_verified": ["yes"],
    "num_orders_last_50days": [3], "num_cancelled_orders_last_50days": [0], "num_refund_orders_last_50days": [0],
    "total_payment_last_50days": [10.0], "num_associated_customers": [1], "first_order_datetime": ["2023-01-01 10:00:00"],
})
test_orders = pd.DataFrame({
    "country_code": ["MY", "my", "MY"],
    "order_id": ["AAAAAAAAA1", "aaaaaaaaa2", "aaaaaaaaa3"],
    "collect_type": ["Delivery", "pickup", "delivery"],
    "payment_method": ["on Delivery", None, "Online Banking"],
    "order_value": [10.0, 5.0, 3.0],
    "num_items_ordered": [2, 1, None],  # last order has no item count, so it is dropped
    "refund_value": [0.0, 0.0, 0.0],
    "order_date": ["2023/Apr/16", "2023-03-09", "2023/03/09"],
})
test_labels = pd.DataFrame({
    "country_code": ["MY", "my", "MY"],
    "order_id": ["aaaaaaaaa1", "aaaaaaaaa3", "aaaaaaaaa9"],  # 2nd: its order is dropped, 3rd: order never existed
    "customer_id": ["ccccccccc1", "ccccccccc1", "ccccccccc1"],
    "is_fraud": [1, 0, 0],
})

c = clean_customers(test_customers)
o = clean_orders(test_orders)
l = drop_orphans(c, o, clean_labels(test_labels))

assert c["country_code"].tolist() == ["MY"] and c["customer_id"].tolist() == ["ccccccccc1"]
assert c["mobile_verified"].tolist() == [True]
assert o["order_id"].tolist() == ["aaaaaaaaa1", "aaaaaaaaa2"]
assert o["country_code"].tolist() == ["MY", "MY"]
assert o["collect_type"].tolist() == ["delivery", "pickup"]
assert o["payment_method"].tolist() == ["payment on delivery", "unknown"]
assert o["order_date"].tolist() == [pd.Timestamp("2023-04-16"), pd.Timestamp("2023-03-09")]
assert l["order_id"].tolist() == ["aaaaaaaaa1"]
print("Pass!")

cleaning_summary.clear()
cleaning_summary.update(summary_backup)

Path("cleaned").mkdir(exist_ok=True)
customers.to_csv("cleaned/customers_clean.csv", index=False)
orders.to_csv("cleaned/orders_clean.csv", index=False)
labels.to_csv("cleaned/labels_clean.csv", index=False)
print(f"customers: {len(customers):,}, orders: {len(orders):,}, labels: {len(labels):,}")