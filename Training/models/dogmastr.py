from sklearn.ensemble import HistGradientBoostingClassifier
from Training.train import Version

VERSIONS = [
    # v1
    Version(
        model="hist-gradient-boosting",
        classifier=HistGradientBoostingClassifier(),  # scikit-learn defaults
        notes="HistGradientBoostingClassifier with default settings (baseline)",
    ),

    # v2
    Version(
        model="hist-gradient-boosting",
        classifier=HistGradientBoostingClassifier(
            max_iter=1000,
            early_stopping=True,
            # RandomizedSearchCV winner (dogmastr.ipynb): cross-validation PR-AUC 0.6051
            learning_rate=0.05,
            max_leaf_nodes=100,
            min_samples_leaf=20,
            class_weight=None,
        ),
        problem="v1, the scikit-learn default, gives train PR-AUC 0.613 with test PR-AUC close behind at 0.602. It also catches only 42% of fraud. We may be able to find better hyperparameters that fit the fraud patterns better.",
        change="I tuned learning_rate=0.05, max_leaf_nodes=100, min_samples_leaf=20, class_weight=None to the best of 50 RandomizedSearchCV candidates, 3-fold customer-grouped CV, with max_iter=1000 and early stopping.",
        ),
]
