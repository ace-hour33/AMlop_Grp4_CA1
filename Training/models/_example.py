"""
Example model file. Copy it to Training/models/<github-username>.py: the file name is your member name
in MLflow. Then replace the versions below with your own.

From the repository root:
    python -m Training.train <github-username> --quick   # try your latest version on 10% of the data; nothing is logged
    python -m Training.train <github-username>           # train it on all the data and log it to MLflow

Add each new attempt to the end of VERSIONS, and don't delete or reorder the old ones: the first is v1,
the second v2, and so on. The ETL pipeline retrains only the last one. Files starting with _ (like this
one) are skipped by the pipeline.
"""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from Training.train import Version

VERSIONS = [
    # v1
    Version(
        model="logistic-regression",  # short name, used in the run name
        classifier=LogisticRegression(max_iter=1000), # Any unfitted scikit-learn classifier with predict_proba(). Its settings are logged as params
        notes="Linear model on all the shared features.",
    ),
    # v2 and later can't be logged without problem and change.
    Version(
        model="hist-gradient-boosting",
        classifier=HistGradientBoostingClassifier(learning_rate=0.1, max_iter=200),
        problem="Underfits: train and test PR-AUC are both low and almost equal, so a linear model is too simple.",
        change="Switched to gradient-boosted trees, which can learn interactions between features.",
    ),
]