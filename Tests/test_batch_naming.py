import io
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

import pandas as pd
from Pipeline import pipeline


class TestBatchNaming(unittest.TestCase):

    def run_once(self, orders_url="https://example.com/orders_test.csv", batch=None):
        argv = [
            "pipeline",
            "--customers", "https://example.com/customers.csv",
            "--orders", orders_url,
            "--labels", "https://example.com/labels.csv",
        ]
        if batch:
            argv += ["--batch", batch]

        data = pd.DataFrame({"is_fraud": [0, 1]})

        with (
            patch.object(sys, "argv", argv),
            patch.object(pipeline, "ingest_batch", return_value=(data, data, data)),
            patch.object(pipeline, "clean_customers", side_effect=lambda x: x),
            patch.object(pipeline, "clean_orders", side_effect=lambda x: x),
            patch.object(pipeline, "clean_labels", side_effect=lambda x: x),
            patch.object(pipeline, "load_cleaned_batch"),
            patch.object(pipeline, "prepare_combined_training_data", return_value=data),
            patch.object(pipeline, "retrain_latest_models") as retrain,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            result = pipeline.main()

        self.assertEqual(result, 0)
        retrain.assert_called_once()
        return retrain.call_args.kwargs["batch"]

    def test_default_batch_name(self):
        name = self.run_once()
        self.assertTrue(name.startswith("test-"))

    def test_custom_batch_name(self):
        name = self.run_once(batch="live-test")
        self.assertTrue(name.startswith("live-test-"))

    def test_unique_batch_names(self):
        first = self.run_once()
        second = self.run_once()
        self.assertNotEqual(first, second)

    def test_skip_abbreviation_rejected(self):
        argv = [
            "pipeline",
            "--customers", "x",
            "--orders", "y",
            "--labels", "z",
            "--skip",
        ]
        with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                pipeline.main()

        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
