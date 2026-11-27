
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from Training import train as training


class TestAutomatedMLflow(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "country_code": ["SG"] * 30,
            "order_id": [f"o{i:09d}" for i in range(30)],
            "customer_id": [f"c{i:09d}" for i in range(30)],
            "is_fraud": [i % 2 for i in range(30)],
        })

    def fake_versions(self, member):
        version = training.Version(
            model="test-model",
            classifier=LogisticRegression(),
        )
        version.member = member
        version.version = 1
        return [version]

    def test_multiple_members_are_logged(self):
        with (
            patch.object(training, "_start_mlflow",
                         return_value=SimpleNamespace(name="test")),
            patch.object(training, "member_names",
                         return_value=["afzal", "kylertehh"]),
            patch.object(training, "load_versions",
                         side_effect=self.fake_versions),
            patch.object(training, "_read_rds",
                         side_effect=AssertionError("Duplicate RDS download")),
            patch.object(training, "_fit_and_evaluate",
                         return_value=(object(), {"pr_auc": 0.5}, None)),
            patch.object(training, "_log_run") as log,
        ):
            training.train_all(batch="test", prepared_data=self.data)

        self.assertEqual(log.call_count, 2)
        self.assertEqual(
            {call.args[0].member for call in log.call_args_list},
            {"afzal", "kylertehh"},
        )
        self.assertEqual(
            len({call.args[3] for call in log.call_args_list}), 1
        )

    def test_one_failure_does_not_stop_other_models(self):
        def fake_fit(version, train, test):
            if version.member == "afzal":
                raise RuntimeError("Simulated failure")
            return object(), {"pr_auc": 0.6}, None

        with (
            patch.object(training, "_start_mlflow",
                         return_value=SimpleNamespace(name="test")),
            patch.object(training, "member_names",
                         return_value=["afzal", "kylertehh"]),
            patch.object(training, "load_versions",
                         side_effect=self.fake_versions),
            patch.object(training, "_fit_and_evaluate",
                         side_effect=fake_fit) as fit,
            patch.object(training, "_log_run") as log,
        ):
            with self.assertRaisesRegex(RuntimeError, "afzal"):
                training.train_all(
                    batch="failure-test",
                    prepared_data=self.data,
                )

        self.assertEqual(fit.call_count, 2)
        log.assert_called_once()
        self.assertEqual(log.call_args.args[0].member, "kylertehh")

    def test_mlflow_metadata_and_artifacts(self):
        data = pd.DataFrame({
            "log_order_value": [1., 2., 3., 4., 5., 6.],
            "is_fraud": [0, 0, 0, 1, 1, 1],
        })

        version = training.Version(
            model="logistic-regression",
            classifier=LogisticRegression(),
            features=["log_order_value"],
        )
        version.member = "testmember"
        version.version = 1

        model = Pipeline([
            ("classifier", LogisticRegression())
        ])
        model.fit(data[version.features], data["is_fraud"])

        fake_mlflow = MagicMock()

        with (
            patch.object(training, "mlflow", fake_mlflow),
            patch.object(training, "infer_signature", return_value=None),
        ):
            training._log_run(
                version, "test-batch", "rds", "test-split",
                model, {"pr_auc": 0.6}, None, data, data,
            )

        tags = fake_mlflow.start_run.call_args.kwargs["tags"]
        self.assertEqual(tags["member"], "testmember")
        self.assertEqual(tags["version"], "1")
        self.assertEqual(tags["batch"], "test-batch")
        self.assertEqual(tags["split_id"], "test-split")

        fake_mlflow.log_params.assert_called_once()
        fake_mlflow.log_metrics.assert_called_once_with({"pr_auc": 0.6})
        fake_mlflow.log_figure.assert_called_once()
        fake_mlflow.log_dict.assert_called_once()
        fake_mlflow.sklearn.log_model.assert_called_once()

        self.assertEqual(
            fake_mlflow.sklearn.log_model.call_args.kwargs[
                "pyfunc_predict_fn"
            ],
            "predict_proba",
        )


if __name__ == "__main__":
    unittest.main()
