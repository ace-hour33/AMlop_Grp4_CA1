import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import find_dotenv, load_dotenv
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

customers = pd.read_csv("cleaned/customers_clean.csv", parse_dates=["first_order_datetime"], low_memory=False)
orders = pd.read_csv("cleaned/orders_clean.csv", parse_dates=["order_date"], low_memory=False)
labels = pd.read_csv("cleaned/labels_clean.csv", low_memory=False)

for name, df in [("Customers", customers), ("Orders", orders), ("Labels", labels)]:
    print(f"- {name} -")
    df.info()
    display(df.head(3))
    print("\n")

data = (
    labels.merge(orders, on=["country_code", "order_id"], validate="one_to_one")
    .merge(customers, on=["country_code", "customer_id"], how="left", validate="many_to_one")
)
print(f"Shape: {data.shape}, Fraud Rate {data['is_fraud'].mean():.2%}")
data.head()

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
    "log_order_value", "log_num_items", "log_unit_price", "log_account_age_days",
    "log_num_orders_last_50days", "log_num_cancelled_orders_last_50days", "log_num_refund_orders_last_50days",
    "log_total_payment_last_50days", "log_num_associated_customers", "log_avg_payment_per_order",
    "cancel_rate", "refund_rate",
]
BINARY_FEATURES = [
    "is_pickup", "is_first_order_day", "first_order_missing", "account_age_inconsistent",
    "has_no_recent_orders", "payment_without_orders", "mobile_verified_int",
]
CATEGORICAL_FEATURES = ["country_code", "payment_method"]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
print(f"{len(FEATURES)} model features ({len(NUMERIC_FEATURES)} numeric, {len(BINARY_FEATURES)} binary, {len(CATEGORICAL_FEATURES)} categorical)")

data = engineer_features(data)

missing = data[FEATURES].isna().sum()
print("missing values in features:")
display(missing[missing > 0])
display(data[FEATURES].describe().T[["count", "mean", "min", "max"]])

print("fraud rate by unit-price octile:")
display(data.groupby(pd.qcut(data["unit_price"], 8), observed=True)["is_fraud"].mean())
print(f"mobile verified: {data['mobile_verified'].mean():.1%}")

# Fit on the TRAIN split only.
def build_preprocessor(numeric, binary, categorical, scale=True, min_category_count=500):
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler() if scale else "passthrough")
    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_category_count, sparse_output=False)
    return ColumnTransformer(
        [("num", num_pipe, numeric), ("bin", "passthrough", binary), ("cat", one_hot, categorical)],
        verbose_feature_names_out=False,
    )

# All orders of a customer go to the same side.
def split_by_customer(d, test_size=0.2, seed=42):
    groups = pd.factorize(d["country_code"] + "_" + d["customer_id"])[0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(d, d["is_fraud"], groups))
    return d.iloc[train_idx].reset_index(drop=True), d.iloc[test_idx].reset_index(drop=True)

# keep memory small: only the columns the experiments use
RAW_NUM = [
    "order_value", "num_items_ordered", "num_orders_last_50days", "num_cancelled_orders_last_50days",
    "num_refund_orders_last_50days", "total_payment_last_50days", "num_associated_customers",
]
ml_cols = FEATURES + RAW_NUM + ["refund_value", "customer_id", "collect_type", "is_fraud"]
data_ml = data[ml_cols].copy()

train, test = split_by_customer(data_ml, test_size=0.2, seed=42)
train_customers = set(train["country_code"] + "_" + train["customer_id"])
test_customers = set(test["country_code"] + "_" + test["customer_id"])
print(f"train: {len(train):,} rows ({train['is_fraud'].mean():.2%} fraud)")
print(f"test: {len(test):,} rows ({test['is_fraud'].mean():.2%} fraud)")
print(f"customers in both: {len(train_customers & test_customers)}")

pre = build_preprocessor(NUMERIC_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES)
pre.fit(train[FEATURES])
probe = test[FEATURES].head(3).copy()
probe["payment_method"] = "brand new gateway"
print("transform with an unseen category OK:", pre.transform(probe).shape, "| output columns:", len(pre.get_feature_names_out()))