
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from Pipeline import load_db


class TestOrphanLabels(unittest.TestCase):

    def setUp(self):
        self.conn = MagicMock()
        cursor = self.conn.cursor.return_value.__enter__.return_value

        cursor.fetchall.side_effect = [
            [
                ("SG", "new0000001"),
                ("SG", "old0000001"),
            ],
            [
                ("SG", f"o{i:09d}")
                for i in range(104)
            ],
        ]

        self.customers = pd.DataFrame({
            "country_code": ["SG"],
            "customer_id": ["new0000001"],
        })

        self.orders = pd.DataFrame({
            "country_code": ["SG"] * 104,
            "order_id": [f"o{i:09d}" for i in range(104)],
        })

        self.labels = pd.DataFrame({
            "country_code": ["SG"] * 104,
            "order_id": [f"o{i:09d}" for i in range(104)],
            "customer_id": (
                ["new0000001"] * 90
                + ["old0000001"] * 7
                + ["bad0000001"] * 7
            ),
            "is_fraud": [0] * 104,
        })

    def test_unknown_customers_skipped(self):
        saved = {}

        def fake_upsert(conn, table, data):
            saved[table] = data.copy()

        with patch.object(load_db, "upsert", side_effect=fake_upsert):
            load_db.load_to_rds(
                self.conn, self.customers, self.orders, self.labels
            )

        self.assertEqual(len(saved["orders"]), 104)
        self.assertEqual(len(saved["labels"]), 97)

        self.assertEqual(
            (saved["labels"]["customer_id"] == "old0000001").sum(),
            7,
        )
        self.assertEqual(
            (saved["labels"]["customer_id"] == "bad0000001").sum(),
            0,
        )

        self.conn.commit.assert_called_once()
        self.conn.rollback.assert_not_called()

    def test_database_failure_rolls_back(self):
        with patch.object(
            load_db,
            "upsert",
            side_effect=[None, None, RuntimeError("Simulated SQL error")],
        ):
            with self.assertRaisesRegex(RuntimeError, "Simulated SQL error"):
                load_db.load_to_rds(
                    self.conn,
                    self.customers,
                    self.orders,
                    self.labels,
                )

        self.conn.rollback.assert_called_once()
        self.conn.commit.assert_not_called()

    def test_missing_order_is_skipped(self):
        labels = self.labels.copy()

        # Valid customer, but the referenced order does not exist.
        labels.loc[0, "order_id"] = "missing0001"

        saved = {}

        def fake_upsert(conn, table, data):
            saved[table] = data.copy()

        with patch.object(
            load_db, "upsert", side_effect=fake_upsert
        ):
            load_db.load_to_rds(
                self.conn,
                self.customers,
                self.orders,
                labels,
            )

        # 7 unknown-customer labels + 1 missing-order label.
        self.assertEqual(len(saved["labels"]), 96)

        self.assertNotIn(
            "missing0001",
            saved["labels"]["order_id"].values,
        )

        self.conn.commit.assert_called_once()
        self.conn.rollback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
