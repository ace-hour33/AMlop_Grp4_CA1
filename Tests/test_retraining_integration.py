
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from sklearn.linear_model import LogisticRegression

from Training import train as training
from Pipeline.retraining import retrain_latest_models


class TestRetrainingIntegration(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "country_code": ["SG"] * 30,
            "order_id": [f"o{i:09d}" for i in range(30)],
            "customer_id": [f"c{i:09d}" for i in range(30)],
            "is_fraud": [i % 2 for i in range(30)],
        })

    def test_standalone_training_still_loads_rds(self):
        with patch.object(training, "_read_rds", return_value=self.data) as read:
            train, test, split_id = training.load_split()

        read.assert_called_once()
        self.assertEqual(len(train) + len(test), 30)

    def test_prepared_data_skips_rds(self):
        with patch.object(
            training, "_read_rds",
            side_effect=AssertionError("Unexpected RDS download")
        ) as read:
            train, test, split_id = training.load_split(
                prepared_data=self.data
            )

        read.assert_not_called()
        self.assertEqual(len(train) + len(test), 30)

    def test_splits_match(self):
        with patch.object(training, "_read_rds", return_value=self.data):
            standalone = training.load_split()

        integrated = training.load_split(prepared_data=self.data)

        self.assertEqual(standalone[2], integrated[2])
        self.assertEqual(len(standalone[0]), len(integrated[0]))
        self.assertEqual(len(standalone[1]), len(integrated[1]))

    def test_retraining_invokes_models_without_rds_download(self):
        version = training.Version(
            model="test-model",
            classifier=LogisticRegression()
        )
        version.member = "test"
        version.version = 1

        with (
            patch.object(training, "_read_rds",
                         side_effect=AssertionError("Unexpected download")) as read,
            patch.object(training, "_start_mlflow",
                         return_value=SimpleNamespace(name="test")),
            patch.object(training, "member_names", return_value=["test"]),
            patch.object(training, "load_versions", return_value=[version]),
            patch.object(training, "_fit_and_evaluate",
                         return_value=(object(), {"pr_auc": 0.5}, None)) as fit,
            patch.object(training, "_log_run") as log,
        ):
            retrain_latest_models(self.data, batch="test")

        read.assert_not_called()
        fit.assert_called_once()
        log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
