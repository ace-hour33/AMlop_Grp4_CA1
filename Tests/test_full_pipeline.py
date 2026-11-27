
import io
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch

import pandas as pd

from Pipeline import pipeline


class TestFullPipeline(unittest.TestCase):

    def run_pipeline(self, skip=False, load_error=False, retrain_error=False):
        events = []
        data = pd.DataFrame({"is_fraud": [0, 1]})

        def ingest(*args):
            events.append("ingest")
            return data.copy(), data.copy(), data.copy()

        def load(*args):
            events.append("load")
            if load_error:
                raise RuntimeError("Simulated RDS failure")

        def prepare():
            events.append("prepare")
            return data

        def retrain(*args, **kwargs):
            events.append("retrain")
            if retrain_error:
                raise RuntimeError("Simulated retraining failure")

        load_mock = Mock(side_effect=load)
        retrain_mock = Mock(side_effect=retrain)

        argv = [
            "pipeline",
            "--customers", "https://example.com/customers.csv",
            "--orders", "https://example.com/orders.csv",
            "--labels", "https://example.com/labels.csv",
        ]

        if skip:
            argv.append("--skip-retrain")

        with (
            patch.object(sys, "argv", argv),
            patch.object(pipeline, "ingest_batch", side_effect=ingest),
            patch.object(pipeline, "clean_customers", side_effect=lambda x: x),
            patch.object(pipeline, "clean_orders", side_effect=lambda x: x),
            patch.object(pipeline, "clean_labels", side_effect=lambda x: x),
            patch.object(pipeline, "load_cleaned_batch", load_mock),
            patch.object(pipeline, "prepare_combined_training_data",
                         side_effect=prepare),
            patch.object(pipeline, "retrain_latest_models", retrain_mock),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            result = pipeline.main()

        return result, events, data, load_mock, retrain_mock

    def test_complete_pipeline(self):
        result, events, data, load, retrain = self.run_pipeline()

        self.assertEqual(result, 0)
        self.assertEqual(events, ["ingest", "load", "prepare", "retrain"])
        load.assert_called_once()
        retrain.assert_called_once()
        self.assertIs(retrain.call_args.kwargs["training_data"], data)

    def test_skip_retraining(self):
        result, events, _, load, retrain = self.run_pipeline(skip=True)

        self.assertEqual(result, 0)
        self.assertEqual(events, ["ingest", "load", "prepare"])
        load.assert_called_once()
        retrain.assert_not_called()

    def test_rds_failure_stops_pipeline(self):
        result, events, _, load, retrain = self.run_pipeline(load_error=True)

        self.assertEqual(result, 1)
        self.assertEqual(events, ["ingest", "load"])
        load.assert_called_once()
        retrain.assert_not_called()

    def test_retraining_failure_reports_failure(self):
        result, events, _, load, retrain = self.run_pipeline(
            retrain_error=True
        )

        self.assertEqual(result, 1)
        self.assertEqual(events, ["ingest", "load", "prepare", "retrain"])
        load.assert_called_once()
        retrain.assert_called_once()


if __name__ == "__main__":
    unittest.main()
