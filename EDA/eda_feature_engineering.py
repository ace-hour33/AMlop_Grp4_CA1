import gc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ORDER_KEY    = ["country_code", "order_id"]
CUSTOMER_KEY = ["country_code", "customer_id"]
TARGET       = "is_fraud"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9, "figure.autolayout": True})
pd.options.display.float_format = "{:,.3f}".format
pd.options.display.width = 200

CLEAN = Path("cleaned")
if not (CLEAN / "labels_clean.csv").exists():
    raise FileNotFoundError("cleaned/*.csv not found - run 01_eda_and_cleaning.ipynb first.")

STR = "string"   # ids must stay strings (e.g. '1234567890' or '1e5...' must not become numbers)
customers = pd.read_csv(CLEAN / "customers_clean.csv", parse_dates=["first_order_datetime"],
                        dtype={"country_code": STR, "customer_id": STR})
orders    = pd.read_csv(CLEAN / "orders_clean.csv", parse_dates=["order_date"],
                        dtype={"country_code": STR, "order_id": STR, "collect_type": STR, "payment_method": STR})
labels    = pd.read_csv(CLEAN / "labels_clean.csv", dtype={"country_code": STR, "order_id": STR, "customer_id": STR})
orders["num_items_ordered"] = orders["num_items_ordered"].astype("Int64")

# one row per labelled order = labels + order attributes + customer attributes (composite keys!)
df = (labels.merge(orders, on=ORDER_KEY, how="inner", validate="one_to_one")
            .merge(customers, on=CUSTOMER_KEY, how="left", validate="many_to_one"))
assert len(df) == len(labels), "every label must match exactly one order and one customer"
print(f"training table: {df.shape[0]:,} rows × {df.shape[1]} columns · fraud rate {df[TARGET].mean():.2%}")
del customers, orders, labels; gc.collect()
df.head(3)

def engineer_features(d):
    "Add model features to a joined order+customer frame. Stateless: safe for any batch or a single order."
    d = d.copy()
    n_orders = d["num_orders_last_50days"]
    n_items  = d["num_items_ordered"].astype("float64")

    # --- order level
    d["unit_price"]       = d["order_value"] / n_items
    d["log_order_value"]  = np.log1p(d["order_value"])
    d["log_num_items"]    = np.log1p(n_items)
    d["log_unit_price"]   = np.log1p(d["unit_price"])
    d["is_pickup"]        = (d["collect_type"] == "pickup").astype("int8")

    # --- account age / newness
    age = (d["order_date"].dt.normalize() - d["first_order_datetime"].dt.normalize()).dt.days
    d["first_order_missing"]      = d["first_order_datetime"].isna().astype("int8")
    d["account_age_inconsistent"] = (age < 0).astype("int8")          # first order after this order
    age = age.clip(lower=0)
    d["log_account_age_days"] = np.log1p(age)
    d["is_first_order_day"]   = (age == 0).astype("int8")

    # --- customer behaviour, last 50 days
    has_orders = n_orders > 0
    d["has_no_recent_orders"]    = (~has_orders).astype("int8")
    d["payment_without_orders"]  = ((~has_orders) & (d["total_payment_last_50days"] > 0)).astype("int8")
    d["cancel_rate"]             = np.where(has_orders, d["num_cancelled_orders_last_50days"] / n_orders, 0.0).clip(0, 1)
    d["refund_rate"]             = np.where(has_orders, d["num_refund_orders_last_50days"] / n_orders, 0.0).clip(0, 1)
    d["avg_payment_per_order"]   = d["total_payment_last_50days"] / n_orders.clip(lower=1)
    for c in ["num_orders_last_50days", "num_cancelled_orders_last_50days", "num_refund_orders_last_50days",
              "total_payment_last_50days", "num_associated_customers", "avg_payment_per_order"]:
        d[f"log_{c}"] = np.log1p(d[c])

    d["mobile_verified_int"] = d["mobile_verified"].astype("int8")
    return d

NUMERIC_FEATURES = ["log_order_value", "log_num_items", "log_unit_price", "log_account_age_days",
                    "log_num_orders_last_50days", "log_num_cancelled_orders_last_50days", "log_num_refund_orders_last_50days",
                    "log_total_payment_last_50days", "log_num_associated_customers", "log_avg_payment_per_order",
                    "cancel_rate", "refund_rate"]
BINARY_FEATURES = ["is_pickup", "is_first_order_day", "first_order_missing", "account_age_inconsistent",
                   "has_no_recent_orders", "payment_without_orders", "mobile_verified_int"]
CATEGORICAL_FEATURES = ["country_code", "payment_method"]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

LEAKAGE_SUSPECTS = ["refund_value"]       # deliberately NOT in FEATURES, see §4

t = engineer_features(df)
del df; gc.collect()
print(f"{len(FEATURES)} model features ({len(NUMERIC_FEATURES)} numeric, {len(BINARY_FEATURES)} binary, {len(CATEGORICAL_FEATURES)} categorical)")
print("missing values in features:"); display(t[FEATURES].isna().sum()[lambda s: s > 0].to_frame("missing"))
display(t[FEATURES].describe().T[["count", "mean", "min", "max"]])

skew_cols = ["order_value", "num_items_ordered", "num_orders_last_50days", "total_payment_last_50days"]
samp = t.sample(100_000, random_state=0)
fig, ax = plt.subplots(2, 4, figsize=(14, 5))
for j, col in enumerate(skew_cols):
    sns.histplot(samp[col].astype(float), bins=60, ax=ax[0, j], color="#c0504d"); ax[0, j].set_title(f"{col}  (raw)")
    sns.histplot(np.log1p(samp[col].astype(float)), bins=60, ax=ax[1, j], color="#4f81bd"); ax[1, j].set_title(f"log1p({col})")
    ax[0, j].set_xlabel(""); ax[1, j].set_xlabel("")
plt.show()

pairs = [("order_value", "log_order_value"), ("num_items_ordered", "log_num_items"), ("unit_price", "log_unit_price"),
         ("num_orders_last_50days", "log_num_orders_last_50days"), ("total_payment_last_50days", "log_total_payment_last_50days"),
         ("num_associated_customers", "log_num_associated_customers")]
display(pd.DataFrame({"raw skew": [t[a].astype(float).skew() for a, b in pairs],
                      "log1p skew": [t[b].skew() for a, b in pairs]}, index=[a for a, b in pairs]))

print("refund_value > 0  vs  is_fraud:")
display(pd.crosstab(t.refund_value > 0, t[TARGET], margins=True).rename(
        index={False: "refund_value == 0", True: "refund_value > 0"}, columns={0: "not fraud", 1: "fraud"}))

dow = t.groupby(t.order_date.dt.dayofweek)[TARGET].mean()
mon = t.groupby(t.order_date.dt.to_period("M"))[TARGET].mean()
base_rate = t[TARGET].mean()
print(f"\nday-of-week fraud rate ranges only {dow.min():.1%} – {dow.max():.1%} (base {base_rate:.1%}) → no signal, not added")
print(f"order month is a drift indicator ({mon.min():.1%} → {mon.max():.1%}), not a causal feature; a model cannot extrapolate to unseen months → not added")

def build_preprocessor(numeric=NUMERIC_FEATURES, binary=BINARY_FEATURES, categorical=CATEGORICAL_FEATURES,
                       scale=True, min_category_count=500):
    '''Fitted preprocessing - fit on the TRAIN split only (put it inside the Pipeline you log to MLflow).
    numeric    : median-impute (+ optional standardise for linear / NN models)
    binary     : pass through
    categorical: one-hot; categories rarer than `min_category_count` and categories unseen at fit time
                 are pooled into an 'infrequent' bucket instead of raising an error.'''
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), list(numeric)),
         ("bin", "passthrough", list(binary)),
         ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_category_count, sparse_output=False),
          list(categorical))],
        verbose_feature_names_out=False)


def split_by_customer(d, test_size=0.2, seed=42):
    '''Train/test split keeping all orders of a customer on the same side. Customer columns are identical across a
    customer's orders, so a row-level split lets a model memorise customers it is later "tested" on.'''
    groups = pd.factorize(pd.MultiIndex.from_frame(d[CUSTOMER_KEY]))[0]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(d, d[TARGET], groups))
    return d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)

# keep memory small: only the columns the experiments use
RAW_NUM = ["order_value", "num_items_ordered", "num_orders_last_50days", "num_cancelled_orders_last_50days",
           "num_refund_orders_last_50days", "total_payment_last_50days", "num_associated_customers"]
ml_cols = sorted(set(FEATURES + RAW_NUM + LEAKAGE_SUSPECTS + ["customer_id", "country_code", "collect_type", TARGET]))
t_ml = t[ml_cols].copy()

train, test = split_by_customer(t_ml, test_size=0.2, seed=42)
shared = set(zip(train.country_code, train.customer_id)) & set(zip(test.country_code, test.customer_id))
print(f"train {len(train):,} rows ({train[TARGET].mean():.2%} fraud) · test {len(test):,} rows ({test[TARGET].mean():.2%} fraud) · customers in both: {len(shared)}")

# robustness: an unseen payment method at scoring time must not break the fitted pipeline
pre = build_preprocessor().fit(train[FEATURES])
probe = test[FEATURES].head(3).copy(); probe["payment_method"] = "brand new gateway"
print("transform with an unseen category OK →", pre.transform(probe).shape, "| output columns:", len(pre.get_feature_names_out()))

def evaluate(name, num, binary, cat, tr=train, te=test, **hgb):
    cols = num + binary + cat
    pipe = make_pipeline(build_preprocessor(num, binary, cat, scale=False),
                         HistGradientBoostingClassifier(max_iter=120, random_state=0, **hgb))
    pipe.fit(tr[cols], tr[TARGET]); p = pipe.predict_proba(te[cols])[:, 1]
    y = te[TARGET].to_numpy(); top = np.argsort(-p)[: int(0.05 * len(te))]
    return {"experiment": name, "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "precision@5%": y[top].mean(), "recall@5%": y[top].sum() / y.sum()}

results = [
    evaluate("A  raw columns, no feature engineering", RAW_NUM, ["mobile_verified_int"], ["country_code", "payment_method", "collect_type"]),
    evaluate("B  engineered features (default)  ← recommended", NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES),
    evaluate("B + class_weight='balanced'", NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES, class_weight="balanced"),
    evaluate("C  B + refund_value  (LEAKAGE – do not use)", NUMERIC_FEATURES + LEAKAGE_SUSPECTS, BINARY_FEATURES, CATEGORICAL_FEATURES),
]
rtr, rte = train_test_split(t_ml, test_size=0.2, stratify=t_ml[TARGET], random_state=42)
results.append(evaluate("B evaluated with a ROW-level random split", NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES, tr=rtr, te=rte))
del rtr, rte; gc.collect()
res = pd.DataFrame(results).set_index("experiment")
display(res)

fig, ax = plt.subplots(figsize=(9, 3.3))
res["PR-AUC"].plot.barh(ax=ax, color=["#7f7f7f", "#4f81bd", "#4f81bd", "#c0504d", "#e0a030"])
ax.invert_yaxis(); ax.set_title(f"PR-AUC by experiment (random-guess baseline = {base_rate:.2f})"); ax.set_ylabel("")
for y_, v in enumerate(res["PR-AUC"]): ax.text(v, y_, f" {v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, 1); plt.show()