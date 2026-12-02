"""Testy - Lekcja 14 - Zadanie 17 - Performance: Bulk Insert."""

import math
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
from hashlib import sha256
from contextlib import redirect_stdout
from io import StringIO

import pandas as pd

from pandas.errors import DatabaseError

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError

import zadanie17 as app


# ==================================================
# TESTY DATASETU
# ==================================================

class TestDataset(unittest.TestCase):

    def test_default_count(self):
        self.assertEqual(len(app.generate_dataset()), 10_000)

    def test_columns(self):
        self.assertEqual(
            list(app.generate_dataset(10).columns),
            ["name", "category", "price"]
        )

    def test_deterministic_dataset(self):
        pd.testing.assert_frame_equal(
            app.generate_dataset(100),
            app.generate_dataset(100)
        )

    def test_different_seed(self):
        self.assertFalse(
            app.generate_dataset(100).equals(
                app.generate_dataset(100, seed=43)
            )
        )

    def test_unique_names(self):
        self.assertTrue(
            app.generate_dataset()["name"].is_unique
        )

    def test_no_missing_values(self):
        self.assertFalse(
            app.generate_dataset().isna().any().any()
        )

    def test_price_range(self):
        prices = app.generate_dataset()["price"]

        self.assertTrue(
            prices.between(1, 9999.99).all()
        )

    def test_validation(self):
        self.assertTrue(
            app.validate_dataset(
                app.generate_dataset(100), 100
            )
        )

    def test_invalid_count(self):
        for count in [0, -1, 1.5, True]:

            with self.subTest(count=count):

                with self.assertRaises(ValueError):
                    app.generate_dataset(count)

    def test_checksum(self):
        df = app.generate_dataset(100)

        checksum = app.calculate_dataset_checksum(df)

        self.assertEqual(len(checksum), 64)

        self.assertEqual(
            checksum,
            app.calculate_dataset_checksum(df.copy())
        )

    def test_checksum_detects_change(self):
        df = app.generate_dataset(100)

        modified = df.copy()

        modified.loc[0, "price"] += 0.01

        self.assertNotEqual(
            app.calculate_dataset_checksum(df),
            app.calculate_dataset_checksum(modified)
        )


# ==================================================
# TESTY BAZY DANYCH I METOD ZAPISU
# ==================================================

class TestDatabase(unittest.TestCase):

    def setUp(self):

        self.directory = TemporaryDirectory()

        self.addCleanup(self.directory.cleanup)

        self.database = (
            Path(self.directory.name) / "test.db"
        )

        self.engine = create_engine(
            f"sqlite:///{self.database}",
            echo=False
        )

        self.addCleanup(self.engine.dispose)

        self.Session = sessionmaker(bind=self.engine)

        self.engine_patch = patch.object(
            app, "engine", self.engine
        )

        self.session_patch = patch.object(
            app, "SessionLocal", self.Session
        )

        self.engine_patch.start()
        self.addCleanup(self.engine_patch.stop)

        self.session_patch.start()
        self.addCleanup(self.session_patch.stop)

        self.counters = {
            "inserts": 0,
            "commits": 0,
            "rollbacks": 0
        }

        @event.listens_for(
            self.engine, "before_cursor_execute"
        )
        def count_inserts(
            conn, cursor, statement,
            parameters, context, executemany
        ):
            if statement.strip().upper().startswith("INSERT"):
                self.counters["inserts"] += 1

        @event.listens_for(self.engine, "commit")
        def count_commits(conn):
            self.counters["commits"] += 1

        @event.listens_for(self.engine, "rollback")
        def count_rollbacks(conn):
            self.counters["rollbacks"] += 1

        app.prepare_benchmark()

        self.reset_counters()

        self.df = app.generate_dataset(20)

    def reset_counters(self):

        for key in self.counters:
            self.counters[key] = 0

    def test_initial_empty_table(self):
        self.assertEqual(app.count_products(), 0)

    def test_integrity(self):
        self.assertEqual(
            app.check_connection()["integrity"],
            "ok"
        )

    def test_method_1(self):
        self.assertEqual(
            app.insert_with_add_commit(self.df),
            20
        )

        self.assertEqual(self.counters["inserts"], 20)
        self.assertEqual(self.counters["commits"], 20)
        self.assertEqual(app.count_products(), 20)

    def test_method_2(self):
        self.assertEqual(
            app.insert_with_add_all(self.df),
            20
        )

        self.assertEqual(self.counters["commits"], 1)
        self.assertEqual(app.count_products(), 20)

    def test_method_3(self):
        self.assertEqual(
            app.insert_with_to_sql(self.df),
            20
        )

        self.assertEqual(self.counters["inserts"], 1)
        self.assertEqual(self.counters["commits"], 1)
        self.assertEqual(app.count_products(), 20)

    def test_pandas_batching(self):
        df = app.generate_dataset(450)

        self.assertEqual(
            app.insert_with_to_sql(df),
            450
        )

        self.assertEqual(self.counters["inserts"], 3)
        self.assertEqual(self.counters["commits"], 1)

    def test_clear_table(self):
        app.insert_with_add_all(self.df)

        self.assertEqual(app.clear_products(), 20)
        self.assertEqual(app.count_products(), 0)

    def test_prepare_benchmark(self):
        app.insert_with_add_all(self.df)

        result = app.prepare_benchmark()

        self.assertEqual(result["count_before"], 20)
        self.assertEqual(result["deleted_count"], 20)
        self.assertEqual(result["count_after"], 0)
        self.assertTrue(result["ready"])

    def test_empty_table_guard(self):
        app.insert_with_add_all(self.df)

        with self.assertRaises(RuntimeError):
            app.ensure_empty_table()

    def test_product_count_guard(self):
        with self.assertRaises(RuntimeError):
            app.verify_product_count(20)

    def test_identical_data_all_methods(self):

        methods = [
            app.insert_with_add_commit,
            app.insert_with_add_all,
            app.insert_with_to_sql
        ]

        checksums = set()

        for method in methods:

            with self.subTest(method=method.__name__):

                app.prepare_benchmark()

                method(self.df)

                result = app.verify_saved_dataset(self.df)

                self.assertTrue(result["identical"])

                checksums.add(result["saved_checksum"])

        self.assertEqual(len(checksums), 1)

    def test_input_dataframe_unchanged(self):

        original = self.df.copy(deep=True)

        for method in [
            app.insert_with_add_commit,
            app.insert_with_add_all,
            app.insert_with_to_sql
        ]:

            app.prepare_benchmark()

            method(self.df)

            pd.testing.assert_frame_equal(
                self.df, original
            )

    def test_empty_dataframe(self):

        empty = self.df.iloc[:0]

        for method in [
            app.insert_with_add_commit,
            app.insert_with_add_all,
            app.insert_with_to_sql
        ]:

            with self.subTest(method=method.__name__):

                self.reset_counters()

                self.assertEqual(method(empty), 0)

                self.assertEqual(
                    self.counters["inserts"], 0
                )

                self.assertEqual(
                    self.counters["commits"], 0
                )

    def test_method_1_partial_commit(self):

        invalid = app.generate_dataset(3)

        invalid.loc[1, "price"] = -100.0

        with self.assertRaises(IntegrityError):
            app.insert_with_add_commit(invalid)

        self.assertEqual(app.count_products(), 1)

    def test_method_2_atomicity(self):

        invalid = app.generate_dataset(3)

        invalid.loc[1, "price"] = -100.0

        with self.assertRaises(IntegrityError):
            app.insert_with_add_all(invalid)

        self.assertEqual(app.count_products(), 0)

    def test_method_3_atomicity(self):

        invalid = app.generate_dataset(450)

        invalid.loc[250, "price"] = -100.0

        with self.assertRaises(
            (DatabaseError, IntegrityError)
        ):
            app.insert_with_to_sql(invalid)

        self.assertEqual(self.counters["commits"], 0)

        self.assertGreaterEqual(
            self.counters["rollbacks"], 1
        )

        self.assertEqual(app.count_products(), 0)

    def test_recovery_after_error(self):

        invalid = app.generate_dataset(3)

        invalid.loc[1, "price"] = -100.0

        with self.assertRaises(IntegrityError):
            app.insert_with_add_all(invalid)

        self.assertEqual(
            app.insert_with_add_all(self.df),
            20
        )

        self.assertTrue(
            app.verify_saved_dataset(self.df)["identical"]
        )


# ==================================================
# TESTY ANALIZY WYNIKOW
# ==================================================

class TestAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.payload = app.load_benchmark_results()

        cls.results = cls.payload["measurements"]

        cls.summaries = app.summarize_benchmarks(
            cls.results
        )

    def test_measurement_count(self):
        self.assertEqual(len(self.results), 9)

    def test_summary_count(self):
        self.assertEqual(len(self.summaries), 3)

    def test_repetitions(self):
        for summary in self.summaries:
            self.assertEqual(summary["repeats"], 3)

    def test_baseline_speedup(self):
        self.assertEqual(
            self.summaries[0]["speedup"], 1.0
        )

    def test_speedup_formula(self):

        baseline = self.summaries[0]["mean_seconds"]

        for summary in self.summaries:

            self.assertAlmostEqual(
                summary["speedup"],
                baseline / summary["mean_seconds"]
            )

    def test_known_results(self):

        results = deepcopy(self.results)

        times = {
            1: [9.0, 10.0, 11.0],
            2: [1.0, 2.0, 3.0],
            3: [0.5, 1.0, 1.5]
        }

        for result in results:

            result["elapsed_seconds"] = times[
                result["method_id"]
            ][result["repetition"] - 1]

        summaries = app.summarize_benchmarks(results)

        self.assertEqual(
            [s["mean_seconds"] for s in summaries],
            [10.0, 2.0, 1.0]
        )

        self.assertEqual(
            [s["speedup"] for s in summaries],
            [1.0, 5.0, 10.0]
        )

    def test_fastest_method(self):

        winner = app.get_fastest_method(
            self.summaries
        )

        self.assertEqual(
            winner["mean_seconds"],
            min(
                s["mean_seconds"]
                for s in self.summaries
            )
        )

    def test_full_bar(self):
        self.assertEqual(
            app.create_text_bar(10, 10),
            "█" * 40
        )

    def test_half_bar(self):
        self.assertEqual(
            app.create_text_bar(5, 10),
            "█" * 20
        )

    def test_minimum_bar(self):
        self.assertEqual(
            app.create_text_bar(0.001, 10),
            "█"
        )

    def test_invalid_bar(self):
        for value in [0, -1, math.inf, math.nan]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    app.create_text_bar(value, 10)

    def test_missing_measurement(self):
        with self.assertRaises(ValueError):
            app.summarize_benchmarks(
                self.results[:-1]
            )

    def test_invalid_elapsed_time(self):

        results = deepcopy(self.results)

        results[0]["elapsed_seconds"] = 0

        with self.assertRaises(ValueError):
            app.summarize_benchmarks(results)

    def test_invalid_checksum(self):

        results = deepcopy(self.results)

        results[0]["dataset_checksum"] = "invalid"

        with self.assertRaises(ValueError):
            app.summarize_benchmarks(results)

    def test_summary_output(self):

        output = StringIO()

        with redirect_stdout(output):

            app.print_benchmark_summary(
                self.summaries
            )

            app.print_benchmark_conclusion(
                self.summaries
            )

        displayed = output.getvalue()

        self.assertIn("Speedup", displayed)
        self.assertIn("█" * 40, displayed)
        self.assertIn("WNIOSEK KONCOWY", displayed)


# ==================================================
# TESTY RAPORTU
# ==================================================

class TestReport(unittest.TestCase):

    def test_report_generation(self):

        payload = app.load_benchmark_results()

        with TemporaryDirectory() as directory:

            path = Path(directory) / "report.md"

            generated = app.generate_benchmark_report(
                payload, path
            )

            self.assertEqual(generated, path)
            self.assertTrue(path.is_file())

            report = path.read_text(encoding="utf-8")

            self.assertIn(
                "# Lekcja 14 - Zadanie 17",
                report
            )

            self.assertIn("Performance: Bulk Insert", report)
            self.assertIn("90,000 rekordow", report)
            self.assertIn("█" * 40, report)
            self.assertIn("## 15. Wnioski koncowe", report)

    def test_deterministic_report(self):

        payload = app.load_benchmark_results()

        with TemporaryDirectory() as directory:

            first = Path(directory) / "first.md"
            second = Path(directory) / "second.md"

            app.generate_benchmark_report(payload, first)
            app.generate_benchmark_report(payload, second)

            self.assertEqual(
                first.read_bytes(),
                second.read_bytes()
            )

    def test_report_matches_original(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "report.md"

            app.generate_benchmark_report(path=path)

            self.assertEqual(
                path.read_bytes(),
                app.REPORT_PATH.read_bytes()
            )

    def test_payload_unchanged(self):

        payload = app.load_benchmark_results()

        original = deepcopy(payload)

        with TemporaryDirectory() as directory:

            app.generate_benchmark_report(
                payload,
                Path(directory) / "report.md"
            )

        self.assertEqual(payload, original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
