"""Shared model preprocessing and train/test splitting from Notebook 2.

Call ``build_preprocessor`` to create an UNFITTED transformer. Fit it only
on the training split, never on the complete dataset or incoming CSV batch.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(numeric, binary, categorical, scale=True, min_category_count=500):
    # Fit on the TRAIN split only.
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler() if scale else "passthrough")
    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_category_count, sparse_output=False)
    return ColumnTransformer(
        [("num", num_pipe, numeric), ("bin", "passthrough", binary), ("cat", one_hot, categorical)],
        verbose_feature_names_out=False,
    )


def split_by_customer(d, test_size=0.2, seed=42):
    # All orders of a customer go to the same side.
    groups = pd.factorize(d["country_code"] + "_" + d["customer_id"])[0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(d, d["is_fraud"], groups))
    return d.iloc[train_idx].reset_index(drop=True), d.iloc[test_idx].reset_index(drop=True)
