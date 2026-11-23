from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

customers_raw = pd.read_csv("customers_base.csv", low_memory=False)
orders_raw = pd.read_csv("orders_base.csv", low_memory=False)
labels_raw = pd.read_csv("labels_base.csv", low_memory=False)

for name, df in [("Customers", customers_raw), ("Orders", orders_raw), ("Labels", labels_raw)]:
    print(f"- {name} -")
    df.info()
    display(df.head(3))
    print("\n")

def profile(df):
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_unique": df.nunique(),
        "examples": [df[c].dropna().unique().tolist() for c in df.columns],
    })

for name, df in {"customers": customers_raw, "orders": orders_raw, "labels": labels_raw}.items():
    print(f"{name}: {df.duplicated().sum()} fully duplicated rows")
    display(profile(df))

tables = {"customers": customers_raw, "orders": orders_raw, "labels": labels_raw}
for name, df in tables.items():
    for col in [c for c in df.columns if c.endswith("_id")]:
        print(f"{name}.{col}: 10 characters {df[col].astype(str).str.len().eq(10).all()}")

rows = []
for name, df in tables.items():
    for col in [c for c in df.columns if c.endswith("_id")]:
        duplicated_mask = df[col].duplicated(keep=False)
        rows.append({
            "table": name,
            "column": col,
            "duplicated": df[col].duplicated().sum(),
        })
        
        if duplicated_mask.any():
            print(f"\n- Duplicate rows in {name}.{col} -")
            display(df[duplicated_mask].sort_values(col))

display(pd.DataFrame(rows))

for name, df in tables.items():
    for col in df.columns:
        if df[col].dtype in ["object", "str"] and df[col].nunique() <= 50:
            print(f"- {name}.{col} - ")
            display(df[col].value_counts(dropna=False).to_frame().T)

            values = df[col].dropna().astype(str)
            cleaned = values.str.strip().str.lower()
            groups = values.groupby(cleaned).unique()

            for k, vals in groups.items():
                if len(vals) > 1:
                    print("!! Identical values:", list(vals))

def shape(s):
    return s.astype(str).str.replace(r"\d", "9", regex=True).str.replace(r"[A-Za-z]", "a", regex=True)

print("orders.order_date shapes:")
display(shape(orders_raw["order_date"]).value_counts())
print("customers.first_order_datetime shapes (non-missing):")
display(shape(customers_raw["first_order_datetime"].dropna()).value_counts())

parsed = pd.to_datetime(orders_raw["order_date"], errors="coerce")
inconsistent_dates = orders_raw.loc[parsed.isna(), "order_date"]
print(inconsistent_dates.value_counts())

for name, df in tables.items():
    print(f"--- {name} ---")
    for col in df.select_dtypes(include="number").columns:
        if col == "is_fraud": continue
        s = df[col]
        print(f"{col}: min={s.min()}, med={s.median()}, 99%={s.quantile(0.99)}, max={s.max()}, <0={(s < 0).sum()}, ==0={(s == 0).sum()}")

print("cancelled > orders:", (customers_raw["num_cancelled_orders_last_50days"] > customers_raw["num_orders_last_50days"]).sum())
print("refunded > orders:", (customers_raw["num_refund_orders_last_50days"] > customers_raw["num_orders_last_50days"]).sum())
print("refund_value > order_value:", (orders_raw["refund_value"] > orders_raw["order_value"]).sum())

miss = pd.concat({"customers": customers_raw.isna().sum(), "orders": orders_raw.isna().sum()})
display(miss[miss > 0])

def norm_keys(df):
    df = df.copy()
    df["country_code"] = df["country_code"].str.upper() # normalize country_code first
    return df

joined = norm_keys(labels_raw)
joined = joined.merge(norm_keys(orders_raw), on=["country_code", "order_id"])
joined = joined.merge(norm_keys(customers_raw), on=["country_code", "customer_id"], how="left")

print("fraud rate if payment_method is missing:")
display(joined.groupby(joined["payment_method"].isna())["is_fraud"].agg(["mean", "count"]))
print("fraud rate if first_order_datetime is missing:")
display(joined.groupby(joined["first_order_datetime"].isna())["is_fraud"].agg(["mean", "count"]))
del joined

# Use this helper function to create a truly unique key
def create_key(df, id_col):
    return df["country_code"] + "_" + df[id_col] # order_id is not unique within a country so we will fix this

C = norm_keys(customers_raw)
O = norm_keys(orders_raw)
L = norm_keys(labels_raw)

no_order = ~create_key(L, "order_id").isin(create_key(O, "order_id"))
no_customer = ~create_key(L, "customer_id").isin(create_key(C, "customer_id"))
unlabelled_orders = O[~create_key(O, "order_id").isin(create_key(L, "order_id"))]
customer_unlabelled = ~create_key(C, "customer_id").isin(create_key(L, "customer_id"))

print(f"labels with no matching order: {no_order.sum():,}")
print(f"labels with no matching customer: {no_customer.sum():,}")
print(f"labels with neither: {(no_order & no_customer).sum():,}")
print(f"orders with no label: {len(unlabelled_orders):,}")
print(f"customers with no labelled order: {customer_unlabelled.sum():,} ({customer_unlabelled.mean():.0%} of customers)")
display(L[no_order & no_customer].head(6))

cleaning_summary = {}

PAYMENT_ALIASES = {"on delivery": "payment on delivery"}
BOOL_MAP = {"true": True, "yes": True, "y": True, "t": True, "1": True, "false": False, "no": False, "n": False, "f": False, "0": False}
ORDER_DATE_FORMATS = ["%Y/%m/%d", "%Y/%b/%d", "%Y-%m-%d"]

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

eda = (
    labels.merge(orders, on=["country_code", "order_id"], validate="one_to_one")
    .merge(customers, on=["country_code", "customer_id"], how="left", validate="many_to_one")
)

age = (eda.order_date.dt.normalize() - eda.first_order_datetime.dt.normalize()).dt.days
eda["account_age_days"] = age.clip(lower=0)
eda["account_age_inconsistent"] = age < 0  # first order recorded AFTER this order?
n_orders = eda.num_orders_last_50days
eda["cancel_rate"] = np.where(n_orders > 0, eda.num_cancelled_orders_last_50days / n_orders, 0.0).clip(0, 1)
eda["payment_without_orders"] = (n_orders == 0) & (eda.total_payment_last_50days > 0)

base_rate = eda["is_fraud"].mean()
print(f"{len(eda):,} labelled orders, fraud rate {base_rate:.2%}")

def fraud_rate_by_category(df, col, ax, min_n=500, title=None):
    g = df.groupby(col, observed=True)["is_fraud"].agg(rate="mean", n="size")
    g = g[g.n >= min_n].sort_values("rate")
    ax.barh(g.index.astype(str), g.rate)
    ax.set_title(title or f"Fraud rate by {col}")

def fraud_rate_by_bin(df, col, bins, labels, ax, title):
    b = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    g = df.groupby(b, observed=True)["is_fraud"].mean()
    ax.bar(g.index.astype(str), g.values)
    ax.set_title(title)

n_fraud = int(eda["is_fraud"].sum())
n_legit = len(eda) - n_fraud
print(f"{n_fraud:,} fraud vs {n_legit:,} legitimate orders (about 1 in {n_legit / n_fraud:.0f})")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
fraud_rate_by_category(eda, "country_code", ax[0], title="Fraud rate by country")
m = eda.groupby(eda.order_date.dt.to_period("M"))["is_fraud"].mean()
ax[1].plot(m.index.astype(str), m.values)
ax[1].set_title("Fraud rate by order month")
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
fraud_rate_by_category(eda, "payment_method", ax[0], min_n=500)
fraud_rate_by_category(eda, "collect_type", ax[1], min_n=1)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(2, 2, figsize=(12, 7))
fraud_rate_by_bin(eda, "account_age_days", [-1, 0, 7, 30, 90, 365, 1000, 10_000],
            ["same day", "1-7d", "8-30d", "31-90d", "91-365d", "1-2.7y", ">2.7y"],
            ax[0, 0], "Account age at order time")
fraud_rate_by_bin(eda, "num_associated_customers", [0, 1, 2, 3, 5, 10, 50, 200],
            ["1", "2", "3", "4-5", "6-10", "11-50", ">50"],
            ax[0, 1], "Associated customers (linked accounts)")
fraud_rate_by_bin(eda, "num_orders_last_50days", [-1, 0, 1, 5, 20, 50, 100, 3000],
            ["0", "1", "2-5", "6-20", "21-50", "51-100", ">100"],
            ax[1, 0], "Orders in last 50 days")
fraud_rate_by_bin(eda, "cancel_rate", [-0.001, 0, 0.1, 0.3, 0.6, 1.0],
            ["0%", "<=10%", "10-30%", "30-60%", ">60%"],
            ax[1, 1], "Cancellation rate (last 50 days)")
plt.tight_layout()
plt.show()

checks = {
    "first_order_datetime is AFTER the order date": eda.account_age_inconsistent,
    "0 orders in last 50d but total_payment > 0": eda.payment_without_orders,
    "total_payment_last_50days == 0": eda.total_payment_last_50days == 0,
    "order_value == 0": eda.order_value == 0,
    "refund_value > order_value": eda.refund_value > eda.order_value,
    "num_items_ordered >= 100": eda.num_items_ordered >= 100,
}
summary = {}
for name, mask in checks.items():
    summary[name] = {
        "rows": int(mask.sum()),
        "% of orders": mask.mean(),
        "fraud rate inside": eda.loc[mask, "is_fraud"].mean(),
        "fraud rate outside": eda.loc[~mask, "is_fraud"].mean(),
    }
display(pd.DataFrame(summary).T)

skew_cols = ["order_value", "num_items_ordered", "num_orders_last_50days", "total_payment_last_50days"]
samp = eda.sample(100_000, random_state=0)
fig, ax = plt.subplots(1, 4, figsize=(14, 3))
for j, col in enumerate(skew_cols):
    sns.histplot(samp[col].astype(float), bins=60, ax=ax[j])
    ax[j].set_title(col)
plt.tight_layout()
plt.show()

rows = {}
for col in ["order_value", "num_items_ordered", "num_orders_last_50days", "num_cancelled_orders_last_50days",
            "total_payment_last_50days", "num_associated_customers"]:
    x = eda[col].astype(float)
    p999 = x.quantile(0.999)
    rows[col] = {
        "skew": x.skew(),
        "median": x.median(),
        "p99.9": p999,
        "max": x.max(),
        "fraud rate <= p99.9": eda.loc[x <= p999, "is_fraud"].mean(),
        "fraud rate > p99.9": eda.loc[x > p999, "is_fraud"].mean(),
    }
display(pd.DataFrame(rows).T)

num_for_corr = ["order_value", "num_items_ordered", "refund_value", "num_orders_last_50days",
                "num_cancelled_orders_last_50days", "num_refund_orders_last_50days", "total_payment_last_50days",
                "num_associated_customers", "account_age_days", "is_fraud"]
corr = eda[num_for_corr].astype(float).sample(200000, random_state=0).corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", ax=ax)
ax.set_title("Spearman correlation")
plt.show()

display(pd.crosstab(eda.refund_value > 0, eda["is_fraud"], margins=True))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
g = eda.groupby(eda.refund_value > 0)["is_fraud"].mean().rename({False: "refund = 0", True: "refund > 0"})
ax[0].bar(g.index, g.values)
ax[0].set_title("Fraud rate: refund_value > 0 vs = 0")

ref = eda[eda.refund_value > 0]
ratio = (ref.refund_value / ref.order_value.replace(0, np.nan)).clip(upper=4)
sns.histplot(ratio.dropna(), bins=60, ax=ax[1])
ax[1].set_title("refund_value / order_value (refunded orders, clipped at 4)")
plt.tight_layout()
plt.show()
share = (ref.refund_value > ref.order_value).mean()
print(f"Among refunded orders, refund exceeds order value in {share:.0%} of cases.")

cust = eda.groupby(["country_code", "customer_id"])["is_fraud"].agg(["count", "sum"])
cust.columns = ["orders", "frauds"]
cust["assoc"] = eda.groupby(["country_code", "customer_id"])["num_associated_customers"].first()
cust["fraud_rate"] = cust["frauds"] / cust["orders"]
fraudsters = cust[cust["frauds"] > 0]

n_top = max(1, int(0.01 * len(fraudsters)))
top1 = fraudsters["frauds"].sort_values(ascending=False).head(n_top).sum()
mixed = ((cust["frauds"] > 0) & (cust["frauds"] < cust["orders"])).sum()

print(f"{len(cust):,} customers placed orders; {len(fraudsters):,} ({len(fraudsters) / len(cust):.1%}) "
      "have at least 1 fraud order.")
print(f"The top 1% of those customers account for {top1 / cust['frauds'].sum():.0%} of all fraud orders.")
print(f"Customers with BOTH fraud and non-fraud orders: {mixed:,} (label is per order, not per customer)")
display(fraudsters.sort_values("frauds", ascending=False).head(5))
