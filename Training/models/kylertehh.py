
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from Training.train import Version


VERSIONS = [
    # V1: Logistic Regression baseline
    Version(
        model="logistic-regression",
        classifier=LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        notes="Baseline fraud classifier using Logistic Regression.",
    ),

    # V2: Improved tree-based classifier
    Version(
        model="hist-gradient-boosting",
        classifier=HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=42,
        ),
        problem="V1 generated too many false fraud alerts.",
        change="Switched to gradient boosting to learn more complex patterns and reduce false positives.",
    ),
]