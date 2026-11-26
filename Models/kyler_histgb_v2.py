from Pipeline.load_db import connect
from Pipeline.training_data import fetch_training_data
from DataProcessing.features import engineer_features, FEATURES
from DataProcessing.transformation import build_preprocessor, split_by_customer

from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

# 1. Retrieve historical training data
with connect() as conn:
    data = fetch_training_data(conn)

# Sort first so repeated experiments sample the same records
data = (
    data.sort_values(["country_code", "order_id"])
    .sample(n=100000, random_state=42)
    .reset_index(drop=True)
)

# 2. Feature engineering
data = engineer_features(data)

# 3. Split by customer to prevent leakage
train, test = split_by_customer(data, test_size=0.2, seed=42)

# 4. Identify feature types
categorical = ["country_code", "payment_method"]
binary = [
    "is_pickup", "is_first_order_day",
    "first_order_missing", "account_age_inconsistent",
    "has_no_recent_orders", "payment_without_orders",
    "mobile_verified_int",
]
numeric = [f for f in FEATURES if f not in categorical + binary]

# 5. Create preprocessing and model pipeline
model = Pipeline([
    ("preprocessor", build_preprocessor(numeric, binary, categorical)),
    ("classifier", HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42,
    )),
])

# 6. Train on training data only
print("Training HistGradientBoosting V2...")
model.fit(train[FEATURES], train["is_fraud"])

# 7. Evaluate on unseen customers
y_test = test["is_fraud"]
predictions = model.predict(test[FEATURES])
probabilities = model.predict_proba(test[FEATURES])[:, 1]

print("\n=== MODEL V2 RESULTS ===")
print("Training records:", len(train))
print("Testing records:", len(test))
print("\nClassification Report:")
print(classification_report(y_test, predictions, digits=3, zero_division=0))
print("PR-AUC:", round(average_precision_score(y_test, probabilities), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
print("Test fraud rate:", round(y_test.mean(), 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
