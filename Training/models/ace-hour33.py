

from sklearn.ensemble import HistGradientBoostingClassifier
from lightgbm import LGBMClassifier

from Training.train import Version

VERSIONS = [
    # v1
    Version(
        model="LGBMClassifier",
        classifier=LGBMClassifier(max_iter=1000),
        notes="Gradient Boosted Decision Tree model, .",
    ),
    # v2, improved LGBMClassifier
    Version(
        model="Impr_LGBMClassifier",
        classifier=LGBMClassifier(
                max_iter=1000, 
                n_estimators=220,
                learning_rate=0.7,
                num_leaves=15,            # down from default 31 to curb leaf-wise overfitting
                max_depth=5,              # cap tree depth
                min_child_samples=100,     # require more orders per leaf before splitting
                subsample=0.8,            # row subsampling per tree
                subsample_freq=1,         # required for subsample to take effect in LightGBM
                colsample_bytree=0.8,     # feature subsampling per tree
                reg_alpha=1.0,            # L1 regularization
                reg_lambda=5.0,           # L2 regularization
                scale_pos_weight=3.0,  # or test scale_pos_weight=3 to 5 if precision drops too far
                random_state=42,
                n_jobs=-1,
                verbose=-1),
                problem="""gap between train_pr_auc vs pr_auc, same for train_roc_auc vs roc_auc.
                Generally means model is overfitting""",
                change="""added parameters to reduce the depth of the model and decrease ovr runtime to solve
                overfitting"""   
    )
]