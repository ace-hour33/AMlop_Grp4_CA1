from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

ORDER_KEY    = ["country_code", "order_id"]        # order_id alone is NOT unique (see 2.1)
CUSTOMER_KEY = ["country_code", "customer_id"]
TARGET       = "is_fraud"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.labelsize": 9, "figure.autolayout": True})
pd.options.display.float_format = "{:,.3f}".format
pd.options.display.width = 200

customers_raw = pd.read_csv("customers_base.csv", low_memory=False)
orders_raw    = pd.read_csv("orders_base.csv",    low_memory=False)
labels_raw    = pd.read_csv("labels_base.csv",    low_memory=False)

overview = pd.DataFrame({
    name: {"rows": len(df), "columns": df.shape[1], "MB in memory": df.memory_usage(deep=True).sum() / 1e6}
    for name, df in {"customers": customers_raw, "orders": orders_raw, "labels": labels_raw}.items()
}).T
display(overview)
display(orders_raw.head(3)); display(customers_raw.head(3)); display(labels_raw.head(3))

dups = orders_raw[orders_raw.order_id.duplicated(keep=False)].sort_values("order_id")
print(f"orders: {orders_raw.order_id.duplicated().sum()} order_ids repeat across rows, "
      f"but (country_code, order_id) repeats {orders_raw.duplicated(['country_code','order_id']).sum()} times")
display(dups)

cc = pd.concat({n: d.country_code.value_counts() for n, d in
                {"customers": customers_raw, "orders": orders_raw, "labels": labels_raw}.items()}, axis=1).fillna(0).astype(int)
print("country_code — lower-case variants appear as separate categories:"); display(cc)

print("customers.mobile_verified:");
display(customers_raw.mobile_verified.astype(str).value_counts().to_frame("rows"))
print("orders.collect_type:");      display(orders_raw.collect_type.value_counts().to_frame("rows"))
print("orders.payment_method (note 'on Delivery' / 'payment on delivery' / 'payment on Delivery', 'Online Banking' / 'online banking'):")
display(orders_raw.payment_method.value_counts(dropna=False).to_frame("rows"))

s = orders_raw.order_date.astype(str)
fmt = np.select([s.str.fullmatch(r"\d{4}/\d{2}/\d{2}"), s.str.fullmatch(r"\d{4}/[A-Za-z]{3}/\d{2}"), s.str.fullmatch(r"\d{4}-\d{2}-\d{2}")],
                ["2023/04/09", "2023/Apr/16", "2023-03-09 (ISO)"], "other")
display(pd.Series(fmt).value_counts().to_frame("rows"))
naive = pd.to_datetime(orders_raw.order_date, errors="coerce")
print(f"A naive pd.to_datetime(errors='coerce') silently turns {naive.isna().sum():,} dates into NaT (lost rows / wrong features).")

miss = pd.concat({"customers": customers_raw.isna().sum(), "orders": orders_raw.isna().sum()})
display(miss[miss > 0].to_frame("missing"))

def _norm(df, id_cols):
    df = df.copy()
    df["country_code"] = df.country_code.str.strip().str.upper()
    for c in id_cols: df[c] = df[c].str.strip().str.lower()
    return df

_j = (_norm(labels_raw, ["order_id", "customer_id"])
        .merge(_norm(orders_raw, ["order_id"]), on=ORDER_KEY)
        .merge(_norm(customers_raw, ["customer_id"]), on=CUSTOMER_KEY, how="left"))
display(pd.DataFrame({
    "payment_method missing":       _j.groupby(_j.payment_method.isna())[TARGET].agg(["mean", "size"]).stack(),
    "first_order_datetime missing": _j.groupby(_j.first_order_datetime.isna())[TARGET].agg(["mean", "size"]).stack(),
}))
del _j

def key_in(left, right, key):
    return left.set_index(key).index.isin(right.set_index(key).index)

C, O, L = _norm(customers_raw, ["customer_id"]), _norm(orders_raw, ["order_id"]), _norm(labels_raw, ["order_id", "customer_id"])
no_order, no_cust = ~key_in(L, O, ORDER_KEY), ~key_in(L, C, CUSTOMER_KEY)
unlabelled_orders = O[~key_in(O, L, ORDER_KEY)]

print(f"labels with no matching order    : {no_order.sum():>6,}")
print(f"labels with no matching customer : {no_cust.sum():>6,}")
print(f"orders with no label             : {len(unlabelled_orders):>6,}")
print(f"customers with no labelled order : {(~key_in(C, L, CUSTOMER_KEY)).sum():>6,}  ({(~key_in(C, L, CUSTOMER_KEY)).mean():.0%} of customers)")

def hamming(a, b): return sum(x != y for x, y in zip(a, b))
rows = []
for _, r in L[no_order & no_cust].iterrows():
    cand = unlabelled_orders[unlabelled_orders.country_code == r.country_code].order_id
    d, best = min(((hamming(r.order_id, o), o) for o in cand), default=(None, None))
    rows.append({"country": r.country_code, "label.order_id": r.order_id, "closest unlabelled order": best,
                 "chars different": d, "label.customer_id (not in customers)": r.customer_id})
display(pd.DataFrame(rows))
del C, O, L, no_order, no_cust, unlabelled_orders, rows        # free memory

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

audit = {}
customers = clean_customers(customers_raw, audit)
orders    = clean_orders(orders_raw, audit)
labels    = clean_labels(labels_raw, audit)
labels    = reconcile(customers, orders, labels, audit)
display(pd.Series(audit, name="value").to_frame())

# ---- verification: the cleaned data must satisfy every rule we found in §2 ----
assert set(customers.country_code) | set(orders.country_code) | set(labels.country_code) <= {"BD", "MY", "PH", "PK", "TH"}
assert not customers.duplicated(CUSTOMER_KEY).any() and not orders.duplicated(ORDER_KEY).any() and not labels.duplicated(ORDER_KEY).any()
assert set(orders.collect_type) <= {"delivery", "pickup"}
assert customers.mobile_verified.dtype == bool
assert orders.order_date.notna().all()
assert audit["orders_unparseable_order_date"] == 0
assert labels.set_index(ORDER_KEY).index.isin(orders.set_index(ORDER_KEY).index).all()
assert labels.set_index(CUSTOMER_KEY).index.isin(customers.set_index(CUSTOMER_KEY).index).all()
# idempotent: cleaning clean data changes nothing
_a = {}
assert clean_customers(customers, _a).equals(customers) and clean_orders(orders, _a).equals(orders) and clean_labels(labels, _a).equals(labels)
print("✔ all checks passed")
print("\npayment_method after cleaning:"); display(orders.payment_method.value_counts().to_frame("rows").T)

# hand-off to notebook 2
Path("cleaned").mkdir(exist_ok=True)
customers.to_csv("cleaned/customers_clean.csv", index=False)
orders.to_csv("cleaned/orders_clean.csv", index=False)
labels.to_csv("cleaned/labels_clean.csv", index=False)
del customers_raw, orders_raw, labels_raw            # free memory; the cleaned tables are what we use from here
print({k: len(v) for k, v in {"customers": customers, "orders": orders, "labels": labels}.items()})

eda = (labels.merge(orders, on=ORDER_KEY, validate="one_to_one")
             .merge(customers, on=CUSTOMER_KEY, how="left", validate="many_to_one"))

age = (eda.order_date.dt.normalize() - eda.first_order_datetime.dt.normalize()).dt.days
eda["account_age_days"] = age.clip(lower=0)
eda["account_age_inconsistent"] = age < 0                      # first order recorded AFTER this order
n_orders = eda.num_orders_last_50days
eda["cancel_rate"] = np.where(n_orders > 0, eda.num_cancelled_orders_last_50days / n_orders, 0.0).clip(0, 1)
eda["payment_without_orders"] = (n_orders == 0) & (eda.total_payment_last_50days > 0)

base_rate = eda[TARGET].mean()
print(f"{len(eda):,} labelled orders · fraud rate {base_rate:.2%}")

def rate_by_category(df, col, ax, min_n=500, title=None):
    g = df.groupby(col, observed=True)[TARGET].agg(rate="mean", n="size")
    g = g[g.n >= min_n].sort_values("rate")
    ax.barh(g.index.astype(str), g.rate, color=sns.color_palette("flare", len(g)))
    ax.axvline(base_rate, ls="--", c="grey", lw=1)
    for y, (r, n) in enumerate(zip(g.rate, g.n)):
        ax.text(r, y, f" {r:.1%}  (n={n:,})", va="center", fontsize=7.5)
    ax.set_xlim(0, g.rate.max() * 1.45); ax.set_title(title or f"Fraud rate by {col}"); ax.set_xlabel("")

def rate_by_bin(df, col, bins, labels, ax, title):
    b = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    g = df.groupby(b, observed=True)[TARGET].agg(rate="mean", n="size")
    ax.bar(g.index.astype(str), g.rate, color=sns.color_palette("flare", len(g)))
    ax.axhline(base_rate, ls="--", c="grey", lw=1)
    for x, (r, n) in enumerate(zip(g.rate, g.n)):
        ax.text(x, r, f"{r:.0%}\n(n={n/1000:,.0f}k)", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, g.rate.max() * 1.25); ax.set_title(title); ax.tick_params(axis="x", labelrotation=30, labelsize=8)

print(f"{int(eda[TARGET].sum()):,} fraud vs {int((1-eda[TARGET]).sum()):,} legitimate orders (about 1 : {(1-base_rate)/base_rate:.0f})")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
rate_by_category(eda, "country_code", ax[0], title="Fraud rate by country")
m = eda.groupby(eda.order_date.dt.to_period("M"))[TARGET].agg(["mean", "size"])
ax[1].plot(m.index.astype(str), m["mean"], marker="o"); ax[1].axhline(base_rate, ls="--", c="grey", lw=1)
ax[1].set_title("Fraud rate by order month (rising → drift)"); ax[1].set_ylim(0, m["mean"].max() * 1.3)
plt.show()    

fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
rate_by_category(eda, "payment_method", ax[0], min_n=500)
rate_by_category(eda, "collect_type", ax[1], min_n=1)
plt.show()

fig, ax = plt.subplots(2, 2, figsize=(12, 7))
rate_by_bin(eda, "account_age_days", [-1, 0, 7, 30, 90, 365, 1000, 10_000],
            ["same day", "1–7d", "8–30d", "31–90d", "91–365d", "1–2.7y", ">2.7y"], ax[0, 0], "Account age at order time")
rate_by_bin(eda, "num_associated_customers", [0, 1, 2, 3, 5, 10, 50, 200],
            ["1", "2", "3", "4–5", "6–10", "11–50", ">50"], ax[0, 1], "Associated customers (linked accounts)")
rate_by_bin(eda, "num_orders_last_50days", [-1, 0, 1, 5, 20, 50, 100, 3000],
            ["0", "1", "2–5", "6–20", "21–50", "51–100", ">100"], ax[1, 0], "Orders in last 50 days")
rate_by_bin(eda, "cancel_rate", [-0.001, 0, 0.1, 0.3, 0.6, 1.0],
            ["0%", "≤10%", "10–30%", "30–60%", ">60%"], ax[1, 1], "Cancellation rate (last 50 days)")
plt.show()

checks = {
    "first_order_datetime is AFTER the order date": eda.account_age_inconsistent,
    "0 orders in last 50d but total_payment > 0":   eda.payment_without_orders,
    "total_payment_last_50days == 0":               eda.total_payment_last_50days == 0,
    "order_value == 0":                             eda.order_value == 0,
    "refund_value > order_value":                   eda.refund_value > eda.order_value,
    "num_items_ordered >= 100":                     eda.num_items_ordered >= 100,
}
display(pd.DataFrame({k: {"rows": int(v.sum()), "% of orders": v.mean(), "fraud rate inside": eda.loc[v, TARGET].mean(),
                          "fraud rate outside": eda.loc[~v, TARGET].mean()} for k, v in checks.items()}).T)

skew_cols = ["order_value", "num_items_ordered", "num_orders_last_50days", "total_payment_last_50days"]
samp = eda.sample(100_000, random_state=0)
fig, ax = plt.subplots(1, 4, figsize=(14, 2.8))
for j, col in enumerate(skew_cols):
    sns.histplot(samp[col].astype(float), bins=60, ax=ax[j], color="#c0504d"); ax[j].set_title(col); ax[j].set_xlabel("")
plt.show()

rows = {}
for col in ["order_value", "num_items_ordered", "num_orders_last_50days", "num_cancelled_orders_last_50days",
            "total_payment_last_50days", "num_associated_customers"]:
    x = eda[col].astype(float); p999 = x.quantile(0.999)
    rows[col] = {"skew": x.skew(), "median": x.median(), "p99.9": p999, "max": x.max(),
                 "fraud rate ≤ p99.9": eda.loc[x <= p999, TARGET].mean(), "fraud rate > p99.9": eda.loc[x > p999, TARGET].mean()}
display(pd.DataFrame(rows).T)

num_for_corr = ["order_value", "num_items_ordered", "refund_value", "num_orders_last_50days", "num_cancelled_orders_last_50days",
                "num_refund_orders_last_50days", "total_payment_last_50days", "num_associated_customers", "account_age_days", TARGET]
corr = eda[num_for_corr].astype(float).sample(200_000, random_state=0).corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, cbar=False, annot_kws={"size": 7.5}, ax=ax)
ax.set_title("Spearman correlation (rank-based → robust to the skew)"); plt.show()

display(pd.crosstab(eda.refund_value > 0, eda[TARGET], margins=True).rename(
        index={False: "refund_value == 0", True: "refund_value > 0"}, columns={0: "not fraud", 1: "fraud"}))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
g = eda.groupby(eda.refund_value > 0)[TARGET].mean().rename({False: "refund = 0", True: "refund > 0"})
ax[0].bar(g.index, g.values, color=["#c0504d", "#4f81bd"]); ax[0].set_title("Fraud rate: refund_value > 0 vs = 0")
for x, v in enumerate(g.values): ax[0].text(x, v, f"{v:.1%}", ha="center", va="bottom")
ref = eda[eda.refund_value > 0]
ratio = (ref.refund_value / ref.order_value.replace(0, np.nan)).clip(upper=4)
sns.histplot(ratio.dropna(), bins=60, ax=ax[1], color="#4f81bd"); ax[1].set_title("refund_value / order_value (refunded orders, clipped at 4)")
plt.show()
print(f"Among refunded orders, refund exceeds order value in {(ref.refund_value > ref.order_value).mean():.0%} of cases.")

cust = eda.groupby(CUSTOMER_KEY).agg(orders=(TARGET, "size"), frauds=(TARGET, "sum"), assoc=("num_associated_customers", "first"))
fraudsters = cust[cust.frauds > 0]
top1 = fraudsters.frauds.sort_values(ascending=False).head(max(1, int(0.01 * len(fraudsters)))).sum()
print(f"{len(cust):,} customers placed orders; {len(fraudsters):,} ({len(fraudsters)/len(cust):.1%}) have ≥1 fraud order.")
print(f"The top 1% of those customers account for {top1/cust.frauds.sum():.0%} of all fraud orders.")
print(f"Customers with BOTH fraud and non-fraud orders: {((cust.frauds>0)&(cust.frauds<cust.orders)).sum():,}  → label is per order, not per customer")
display(fraudsters.assign(fraud_rate=lambda d: d.frauds / d.orders).sort_values("frauds", ascending=False).head(5))