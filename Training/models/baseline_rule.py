"""
Baseline (PBI #47)
Trust & Safety's current rule, which every model should beat.

It flags an order if its value is over X SGD and the account is less than 1 day old. X is the threshold that gives the best F1 on the training split.

(Logged as the order_value_threshold_sgd param.)
Log to MLFlow: python -m Training.train baseline_rule
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score

from Training.train import Version

class TrustAndSafetyTeamRule(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        y = np.asarray(y)
        new_account = X["is_first_order_day"] == 1
        order_values = np.expm1(X["log_order_value"])

        best_f1 = -1
        self.threshold_ = 0.0

        # Test candidate thresholds on new accounts to maximize F1
        candidates = np.percentile(order_values[new_account], np.linspace(0, 99, 100))
        for x in np.unique(candidates):
            preds = ((order_values > x) & new_account).astype(int)
            score = f1_score(y, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                self.threshold_ = float(x)

        self.classes_ = np.array([0, 1])
        self.fitted_params_ = {"order_value_threshold_sgd": self.threshold_}
        return self

    def predict(self, X):
        order_value = np.expm1(X["log_order_value"])
        return ((order_value > self.threshold_) & (X["is_first_order_day"] == 1)).astype(int).to_numpy()

    def predict_proba(self, X):
        preds = self.predict(X)
        return np.column_stack([1 - preds, preds])

VERSIONS = [
    Version(
        model="trust-and-safety-team-rule",
        classifier=TrustAndSafetyTeamRule(),
        notes="Trust & Safety rule: flag orders over X SGD from accounts < 1 day old (X maximize F1)",
        features=["log_order_value", "is_first_order_day"],
        preprocess=False,
    ),
]
