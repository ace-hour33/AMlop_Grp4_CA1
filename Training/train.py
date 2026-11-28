"""
Shared training workflow for the fraud models (PBI #37).

Each member keeps their model versions in Training/models/<github-username>.py (a copy of
models/_example.py). From the repository root:

    python -m Training.train <github-username> --quick     # try the latest version on 10% of the data; nothing is logged
    python -m Training.train <github-username>             # train it on all the data and log it to MLflow
    python -m Training.train <github-username> --version 1 # an older version

training_template.ipynb does the same from Jupyter. The ETL pipeline calls train_all(), which
retrains every member's latest version.

Every run is trained and tested on the same customer-grouped split, scored with the same metrics
and logged to MLflow the same way, so all runs can be compared fairly.
"""

import argparse
import hashlib
import importlib
import inspect
import os
import pkgutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from DataProcessing.features import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    engineer_features,
    prepare_training_data,
)
from DataProcessing.transformation import build_preprocessor, split_by_customer

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(__file__).resolve().parent / "models"

DEFAULT_EXPERIMENT = "spbuy-fraud-detection"  # MLFLOW_EXPERIMENT_NAME in .env overrides it
PRIMARY_METRIC = "pr_auc"  # results tables are sorted by it
RANDOM_STATE = 67  # given to every classifier whose random_state isn't set
QUICK_FRAC = 0.1  # share of the training and test orders that --quick uses
# The ETL pipeline retrains every member's latest version and has to finish within 3 minutes.
TIME_BUDGET_S = 30

# The preprocessing always uses build_preprocessor's default, so it's logged as a param.
MIN_CATEGORY_COUNT = inspect.signature(build_preprocessor).parameters["min_category_count"].default

ID_COLS = {"country_code": str, "customer_id": str, "order_id": str}
# pymysql returns BOOLEAN columns as int and DATE columns at second resolution, so both sources are
# cast to the dtypes the CSVs give.
DTYPES = {
    **ID_COLS,
    "mobile_verified": bool,
    "order_date": "datetime64[us]",
    "first_order_datetime": "datetime64[us]",
}

# Metrics shown after each run, most important first.
REPORT_METRICS = [
    "pr_auc",
    "recall_at_5pct",
    "precision_at_5pct",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "train_pr_auc",
]


class SetupError(RuntimeError):
    """Something to fix before training can run. The command line shows it without a traceback."""


@dataclass
class Version:
    """One version of a member's model. List them in VERSIONS in Training/models/<github-username>.py.

    The shared code puts the team's preprocessing (DataProcessing.transformation.build_preprocessor)
    in front of the classifier, fits both on the training split only, and logs the classifier's
    settings as MLflow params.
    """

    model: str  # short name, e.g. "random-forest", used in the run name
    classifier: object  # an unfitted scikit-learn classifier with predict_proba()
    notes: str = ""  # v1: what this version is
    problem: str = ""  # v2 and later: which problem in the previous version this one targets
    change: str = ""  # v2 and later: what you changed to fix it
    features: list = field(default_factory=lambda: list(FEATURES))  # a subset of FEATURES
    preprocess: bool = True  # False gives the classifier the raw feature columns (e.g. a hand-written rule)

    # Set from the file name and the position in VERSIONS.
    member: str = field(default="", init=False)
    version: int = field(default=0, init=False)

    def run_name(self, batch):
        return f"{batch}-{self.member}-{self.model}-v{self.version}"

    def description(self):
        """The MLflow run description: v1's notes, or the problem and change for later versions."""
        if self.version == 1:
            return self.notes
        text = f"Problem in v{self.version - 1}: {self.problem}\nChange: {self.change}"
        return f"{text}\n{self.notes}" if self.notes else text


# ---------------------------------------------------------------------------------------------
# Model files


def member_names():
    """Members with a file in Training/models/. Files starting with _ (like _example.py) are skipped."""
    return sorted(m.name for m in pkgutil.iter_modules([str(MODELS_DIR)]) if not m.name.startswith("_"))


def load_versions(member):
    """Import Training/models/<member>.py (again, so edits are picked up) and return its checked VERSIONS."""
    path = f"Training/models/{member}.py"
    name = f"Training.models.{member}"
    importlib.invalidate_caches()  # sees files created since Python started
    try:
        module = importlib.reload(sys.modules[name]) if name in sys.modules else importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name == name:
            existing = ", ".join(member_names()) or "none yet"
            raise SetupError(
                f"{path} doesn't exist. Copy Training/models/_example.py to it. Member files: {existing}."
            ) from None
        raise SetupError(
            f"{path} imports {e.name}, which isn't installed. Install it, and add it to requirements.txt "
            "so the ETL pipeline can retrain your model."
        ) from None

    versions = getattr(module, "VERSIONS", None)
    if not isinstance(versions, list) or not versions:
        raise SetupError(f"{path} needs a VERSIONS list with at least one Version(...).")
    for number, v in enumerate(versions, start=1):
        _check(v, path, number)
        v.member, v.version = member, number
    return versions


def _check(v, path, number):
    where = f"{path}, version {number}"
    if not isinstance(v, Version):
        raise SetupError(f"{where}: VERSIONS can only contain Version(...) entries.")
    if not isinstance(v.model, str) or not v.model.strip():
        raise SetupError(f'{where}: give the model a short name, e.g. model="random-forest".')
    if isinstance(v.classifier, type):
        name = v.classifier.__name__
        raise SetupError(f"{where}: classifier needs an instance, e.g. {name}(), not {name}.")
    if not hasattr(v.classifier, "get_params") or not hasattr(v.classifier, "predict_proba"):
        raise SetupError(
            f"{where}: classifier must be a scikit-learn classifier with predict_proba(), not {v.classifier!r}."
        )
    unknown = [f for f in v.features if f not in FEATURES]
    if unknown or not v.features:
        raise SetupError(f"{where}: features must be a list from FEATURES (DataProcessing/features.py). Unknown: {unknown}.")


def _check_problem_and_change(v):
    """Logged runs of v2 and later must say what problem they target and what changed."""
    if v.version > 1 and not (v.problem.strip() and v.change.strip()):
        raise SetupError(
            f"Training/models/{v.member}.py, version {v.version}: fill in problem= (which problem in "
            f"v{v.version - 1} this version targets) and change= (what you changed) before logging it."
        )


# ---------------------------------------------------------------------------------------------
# Data


def _require_env(*names):
    load_dotenv(ROOT / ".env")  # doesn't override variables that are already set
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        raise SetupError(
            f"Not set: {', '.join(missing)}. Copy .env.example to .env in the repository root and fill it in."
        )


def _cast(df):
    return df.astype({col: dtype for col, dtype in DTYPES.items() if col in df})


def _read_csv():
    try:
        customers, orders, labels = (
            _cast(pd.read_csv(ROOT / "cleaned" / f"{table}_clean.csv", dtype=ID_COLS))
            for table in ("customers", "orders", "labels")
        )
    except FileNotFoundError as e:
        raise SetupError(
            f"{e.filename} not found. Run EDA/01_eda_and_cleaning.ipynb to create it, or use the RDS data (the default)."
        ) from None
    return prepare_training_data(customers, orders, labels)


def _read_rds():
    from Pipeline.load_db import connect
    from Pipeline.training_data import fetch_training_data

    _require_env("DB_HOST", "DB_USER", "DB_PASSWORD", "DB_NAME")
    try:
        conn = connect()
    except Exception as e:  # e.g. a wrong host or password, or the Learner Lab session isn't running
        raise SetupError(
            f"Couldn't connect to the RDS database ({e}). Check the DB_ settings in .env and that the "
            "Learner Lab session is running."
        ) from None
    with conn:
        return engineer_features(_cast(fetch_training_data(conn)))


def load_split(source="rds", prepared_data=None):
    """Load every labelled order with its features and split them 80/20 by customer.

    source: "rds" reads the RDS tables, "csv" reads cleaned/*_clean.csv (written by notebook 1).
    Returns (train, test, split_id). split_id is a fingerprint of the test orders: runs with the
    same split_id were tested on the same orders.
    """
    if prepared_data is not None:
        data = prepared_data
    elif source == "csv":
        data = _read_csv()
    elif source == "rds":
        data = _read_rds()
    else:
        raise SetupError(f'source must be "rds" or "csv", not {source!r}.')

    # split_by_customer's result depends on the row order, and the CSVs and RDS return rows in
    # different orders, so sort first to give everyone the same split.
    data = data.sort_values(["country_code", "order_id"], ignore_index=True)
    train, test = split_by_customer(data, test_size=0.2, seed=RANDOM_STATE)
    keys = sorted(test["country_code"] + "_" + test["order_id"])
    split_id = hashlib.sha256("\n".join(keys).encode()).hexdigest()[:12]
    return train, test, split_id


_loaded = {}


def load_data(source="rds"):
    """load_split(source), loaded once per Python session (e.g. per notebook kernel) and then reused."""
    if source not in _loaded:
        print(f"Loading the labelled orders from {source.upper()}...")
        start = time.perf_counter()
        _loaded[source] = load_split(source)
        train, test, split_id = _loaded[source]
        print(f"Loaded {len(train) + len(test):,} orders in {time.perf_counter() - start:.0f} s. Split: {split_id}")
    return _loaded[source]


# ---------------------------------------------------------------------------------------------
# Training and evaluation


def build_pipeline(v):
    """An unfitted Pipeline: the shared preprocessing for v's features, then a copy of v's classifier."""
    classifier = clone(v.classifier)
    # Use the team's seed wherever the member didn't set one, so reruns give the same model.
    unset = [name for name, value in classifier.get_params().items() if name.endswith("random_state") and value is None]
    classifier.set_params(**dict.fromkeys(unset, RANDOM_STATE))
    if not v.preprocess:
        return Pipeline([("classifier", classifier)])
    preprocessor = build_preprocessor(
        [f for f in NUMERIC_FEATURES if f in v.features],
        [f for f in BINARY_FEATURES if f in v.features],
        [f for f in CATEGORICAL_FEATURES if f in v.features],
    )
    return Pipeline([("preprocess", preprocessor), ("classifier", classifier)])


def evaluate(model, X, y):
    """Fraud-class (label 1) metrics, and a confusion-matrix figure."""
    y = np.asarray(y)
    score = model.predict_proba(X)[:, 1]  # fraud probability
    pred = model.predict(X)

    # Analysts can only review a small share of orders, so also score the 5% the model ranks most likely to be fraud.
    order = np.random.default_rng(0).permutation(len(y))
    top = order[np.argsort(-score[order], kind="stable")][: int(0.05 * len(y))]
    metrics = {
        "precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "recall": recall_score(y, pred, pos_label=1, zero_division=0),
        "f1": f1_score(y, pred, pos_label=1, zero_division=0),
        "pr_auc": average_precision_score(y, score, pos_label=1),
        "roc_auc": roc_auc_score(y, score),
        "precision_at_5pct": y[top].mean(),
        "recall_at_5pct": y[top].sum() / y.sum() if y.sum() else np.nan,  # no fraud in y
    }

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["not fraud", "fraud"], values_format=",d", colorbar=False, ax=ax
    )
    ax.set_title("Confusion matrix (test set)")
    plt.close(fig)
    return metrics, fig


def _fit_and_evaluate(v, train, test):
    X_train, X_test = train[v.features], test[v.features]
    y_train, y_test = train["is_fraud"].astype(int), test["is_fraud"].astype(int)

    model = build_pipeline(v)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    metrics, fig = evaluate(model, X_test, y_test)
    # Train-set AUCs well above the test ones show overfitting.
    train_score = model.predict_proba(X_train)[:, 1]
    metrics["train_pr_auc"] = average_precision_score(y_train, train_score, pos_label=1)
    metrics["train_roc_auc"] = roc_auc_score(y_train, train_score)
    metrics["train_time_s"] = train_time
    return model, metrics, fig


def _classifier_params(model):
    """The classifier's name and settings, as MLflow params."""
    classifier = model.named_steps["classifier"]
    params = {"classifier": type(classifier).__name__}
    for name, value in classifier.get_params().items():
        if value is None or isinstance(value, (bool, int, float, str, np.number)):
            params[name] = value
        elif hasattr(value, "get_params"):  # an estimator inside the classifier; its settings are listed too
            params[name] = type(value).__name__
        elif len(repr(value)) <= 250:  # e.g. class_weight={0: 1, 1: 5}
            params[name] = repr(value)
    return params


# ---------------------------------------------------------------------------------------------
# MLflow


def _start_mlflow():
    """Point MLflow at the team's server and experiment, and check the server can be reached."""
    _require_env("MLFLOW_TRACKING_URI")
    uri = os.environ["MLFLOW_TRACKING_URI"].rstrip("/")
    if uri.startswith(("http://", "https://")):
        try:
            requests.get(f"{uri}/health", timeout=10)
        except requests.RequestException:
            raise SetupError(
                f"Can't reach the MLflow server at {uri}. Check MLFLOW_TRACKING_URI in .env and that the "
                "Learner Lab session and the Elastic Beanstalk environment are running."
            ) from None
    mlflow.set_tracking_uri(uri)
    return mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT)


def _previous_metrics(v, split_id):
    """Metrics of the member's latest logged run of the previous version on the same split, or None."""
    if v.version == 1:
        return None
    runs = mlflow.search_runs(
        filter_string=(
            f"tags.member = '{v.member}' AND tags.version = '{v.version - 1}' AND tags.split_id = '{split_id}'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    return runs[0].data.metrics if runs else None


def _log_run(v, batch, source, split_id, model, metrics, fig, train, test):
    """Log a trained model as run {batch}-{member}-{model}-v{version}. Returns the MLflow run."""
    tags = {
        "member": v.member,
        "model": v.model,
        "version": str(v.version),
        "batch": batch,
        "source": source,
        "split_id": split_id,
    }
    if v.version > 1:
        tags.update(problem=v.problem, change=v.change)
    params = {
        **_classifier_params(model),
        **getattr(model[-1], "fitted_params_", {}),  # values the model chose in fit(), e.g. a rule's threshold
        "source": source,
        "n_train": len(train),
        "n_test": len(test),
        "test_fraud_rate": test["is_fraud"].astype(int).mean(),
        "n_features": len(v.features),
        "min_category_count": MIN_CATEGORY_COUNT if v.preprocess else None,
    }
    example = test[v.features].head(5)

    with mlflow.start_run(run_name=v.run_name(batch), tags=tags, description=v.description()) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_figure(fig, "confusion_matrix.png")
        mlflow.log_dict(v.features, "features.json")
        # predict_proba, so a registered model returns fraud probabilities instead of 0/1.
        # cloudpickle, not MLflow's default skops: skops rejects types it doesn't trust, even in a plain sklearn Pipeline.
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict_proba(example)),
            input_example=example,
            serialization_format="cloudpickle",
            pyfunc_predict_fn="predict_proba",
        )
    return run


def _run_url(experiment, run):
    uri = mlflow.get_tracking_uri().rstrip("/")
    if uri.startswith(("http://", "https://")):
        return f"{uri}/#/experiments/{experiment.experiment_id}/runs/{run.info.run_id}"
    return run.info.run_id


# ---------------------------------------------------------------------------------------------
# Entry points


def _report(v, metrics, previous, quick):
    table = pd.DataFrame({f"v{v.version}": [metrics[m] for m in REPORT_METRICS]}, index=REPORT_METRICS)
    if previous:
        table[f"v{v.version - 1}"] = [previous.get(m, np.nan) for m in REPORT_METRICS]
        table["change"] = table[f"v{v.version}"] - table[f"v{v.version - 1}"]
    print(table.to_string(float_format="{:.4f}".format, formatters={"change": "{:+.4f}".format}))
    if v.version > 1 and not previous and not quick:
        print(f"(No logged v{v.version - 1} run on this split to compare with.)")

    gap = metrics["train_pr_auc"] - metrics["pr_auc"]
    print(f"\nTrain PR-AUC minus test PR-AUC: {gap:.3f}. A large gap means the model is overfitting.")
    seconds = metrics["train_time_s"] / (QUICK_FRAC if quick else 1)
    estimate = "about " if quick else ""
    if seconds > TIME_BUDGET_S:
        print(
            f"Warning: training takes {estimate}{seconds:.0f} s on all the data. The ETL pipeline retrains every "
            f"member's latest version and has to finish within 3 minutes, so aim for under {TIME_BUDGET_S} s."
        )
    else:
        print(f"Training takes {estimate}{seconds:.0f} s on all the data.")


def train_member(member, version=None, quick=False, batch="base", source="rds"):
    """Train one of Training/models/<member>.py's versions (default: the latest) and log it to MLflow.

    quick: train and test on 10% of the data and log nothing, to check that the code runs.
    Returns (fitted model, metrics, confusion-matrix figure).
    """
    versions = load_versions(member)
    if version is None:
        v = versions[-1]
    elif 1 <= version <= len(versions):
        v = versions[version - 1]
    else:
        raise SetupError(f"Training/models/{member}.py has versions 1 to {len(versions)}, not {version}.")

    experiment = None
    if not quick:
        _check_problem_and_change(v)
        experiment = _start_mlflow()  # checked before training, so a wrong URL doesn't waste a run
    train, test, split_id = load_data(source)
    if quick:
        train = train.sample(frac=QUICK_FRAC, random_state=RANDOM_STATE)
        test = test.sample(frac=QUICK_FRAC, random_state=RANDOM_STATE)

    print(f"\nTraining {v.run_name(batch)}" + (" on 10% of the data. Nothing is logged." if quick else "..."))
    model, metrics, fig = _fit_and_evaluate(v, train, test)

    if quick:
        _report(v, metrics, None, quick)
    else:
        previous = _previous_metrics(v, split_id)
        run = _log_run(v, batch, source, split_id, model, metrics, fig, train, test)
        _report(v, metrics, previous, quick)
        print(f"\nLogged {v.run_name(batch)}: {_run_url(experiment, run)}")
    return model, metrics, fig


def train_all(batch, source="rds", latest_only=True, prepared_data=None):
    """Retrain every member's latest version (every version with latest_only=False) and log them.

    This is what the ETL pipeline calls after loading a batch: all models are trained on one split
    of the data that's in RDS now. Prints the results sorted by PRIMARY_METRIC. A model that fails
    doesn't stop the others; the failures are printed at the end and raised as a RuntimeError.
    Baselines (baseline_*.py) are skipped: they're logged once by hand to compare against.
    Each model uploads to MLflow in the background while the next one trains.
    """
    experiment = _start_mlflow()
    versions, failed = [], []
    for member in [m for m in member_names() if not m.startswith("baseline_")]:
        try:
            member_versions = load_versions(member)
        except Exception:
            failed.append((f"Training/models/{member}.py", traceback.format_exc()))
        else:
            versions += member_versions[-1:] if latest_only else member_versions

    # not load_data(): the batch has just been loaded
    train, test, split_id = load_split(
        source,
        prepared_data=prepared_data
    )
    print(f"Training {len(versions)} models on {len(train) + len(test):,} orders. Split: {split_id}")
    rows = []
    # Training uses every core but uploading mostly waits on the network, so each upload runs in a
    # thread while the next model trains. MLflow keeps the active run per thread.
    with ThreadPoolExecutor(max_workers=4) as pool:
        uploads = []
        for v in versions:
            try:
                _check_problem_and_change(v)
                model, metrics, fig = _fit_and_evaluate(v, train, test)
            except Exception:
                failed.append((v.run_name(batch), traceback.format_exc()))
                continue
            upload = pool.submit(_log_run, v, batch, source, split_id, model, metrics, fig, train, test)
            uploads.append((v, metrics, upload))

        for v, metrics, upload in uploads:
            try:
                upload.result()
                rows.append({"run": v.run_name(batch), **metrics})
            except Exception:
                failed.append((v.run_name(batch), traceback.format_exc()))

    if rows:
        results = pd.DataFrame(rows).sort_values(PRIMARY_METRIC, ascending=False)
        print(results.round(4).to_string(index=False))
        print(f"Logged to experiment {experiment.name}.")
    for name, error in failed:
        print(f"\n{name} failed:\n{error}", file=sys.stderr)
    if failed:
        raise RuntimeError(f"{len(failed)} failed: {', '.join(name for name, _ in failed)}")


def cli(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m Training.train",
        description="Train a fraud model from Training/models/ and log it to MLflow.",
    )
    parser.add_argument("member", nargs="?", help="your GitHub username: trains Training/models/<member>.py")
    parser.add_argument("--version", type=int, help="the version to train (default: the latest)")
    parser.add_argument("--quick", action="store_true", help="train and test on 10%% of the data, and log nothing")
    parser.add_argument("--all", action="store_true", help="retrain every member's latest version, as the ETL pipeline does")
    parser.add_argument("--batch", default="base", help="the data batch, used in run names (default: base)")
    parser.add_argument(
        "--source", choices=["rds", "csv"], default="rds", help="rds reads the RDS tables (default), csv reads cleaned/*_clean.csv"
    )
    args = parser.parse_args(argv)
    if args.all == bool(args.member):
        parser.error("give your GitHub username, or --all")

    plt.switch_backend("Agg")  # figures are only logged, never shown
    try:
        if args.all:
            train_all(args.batch, args.source)
        else:
            train_member(args.member, args.version, args.quick, args.batch, args.source)
    except SetupError as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Run cli() from the Training.train module rather than __main__, so the model files and this code
    # share one Version class.
    import Training.train

    sys.exit(Training.train.cli())
