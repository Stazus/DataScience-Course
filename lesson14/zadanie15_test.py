"""
Lekcja 14 - Zadanie 15
Automatyczne testy optymalizacji typow danych.
"""

import hashlib
import unittest

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from sqlalchemy import create_engine, inspect, select
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

import zadanie15 as app


# ==================================================
# 1. TESTY BINARNEGO UUID
# ==================================================

class TestBinaryUUID(unittest.TestCase):

    def setUp(self):

        self.data_type = app.BinaryUUID()

        self.identifier = UUID(
            "550e8400-e29b-41d4-a716-446655440000"
        )

    def test_uuid_binary_length(self):

        result = self.data_type.process_bind_param(
            self.identifier, None
        )

        self.assertEqual(len(result), 16)

    def test_uuid_roundtrip(self):

        binary = self.data_type.process_bind_param(
            self.identifier, None
        )

        result = self.data_type.process_result_value(
            binary, None
        )

        self.assertEqual(result, self.identifier)

    def test_uuid_string(self):

        result = self.data_type.process_bind_param(
            str(self.identifier), None
        )

        self.assertEqual(
            result,
            self.identifier.bytes
        )

    def test_invalid_uuid(self):

        for value in ("invalid", b"short", 123):

            with self.subTest(value=value):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    self.data_type.process_bind_param(
                        value, None
                    )


# ==================================================
# 2. TESTY KWOT
# ==================================================

class TestMoneyCents(unittest.TestCase):

    def test_amount_normalization(self):

        self.assertEqual(
            app.normalize_amount("125.5"),
            Decimal("125.50")
        )

    def test_amount_to_cents(self):

        self.assertEqual(
            app.amount_to_cents("125.50"),
            12550
        )

    def test_cents_to_amount(self):

        self.assertEqual(
            app.cents_to_amount(12550),
            Decimal("125.50")
        )

    def test_amount_boundaries(self):

        self.assertEqual(
            app.amount_to_cents("0.00"),
            0
        )

        self.assertEqual(
            app.amount_to_cents("10000.00"),
            1_000_000
        )

    def test_invalid_amounts(self):

        for value in (
            -1, 10000.01, "0.001",
            "NaN", "Infinity", True, None
        ):

            with self.subTest(value=value):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    app.normalize_amount(value)


# ==================================================
# 3. TESTY STATUSOW
# ==================================================

class TestTransactionStatus(unittest.TestCase):

    def test_three_statuses(self):

        self.assertEqual(
            len(app.TransactionStatus),
            3
        )

    def test_status_codes(self):

        self.assertEqual(
            app.status_to_code("pending"), 1
        )

        self.assertEqual(
            app.status_to_code("completed"), 2
        )

        self.assertEqual(
            app.status_to_code("failed"), 3
        )

    def test_status_roundtrip(self):

        for status in app.TransactionStatus:

            with self.subTest(status=status):

                self.assertEqual(
                    app.code_to_status(
                        app.status_to_code(status)
                    ),
                    status
                )

    def test_invalid_status(self):

        for value in ("unknown", "", True, None):

            with self.subTest(value=value):

                with self.assertRaises(
                    (ValueError, TypeError)
                ):

                    app.normalize_status(value)

        with self.assertRaises(ValueError):

            app.code_to_status(4)


# ==================================================
# 4. TESTY MODELI ORM
# ==================================================

class TestTransactionModels(unittest.TestCase):

    def setUp(self):

        self.engines = {
            name: create_engine("sqlite:///:memory:")
            for name in app.TRANSACTION_MODELS
        }

        for name, model in app.TRANSACTION_MODELS.items():

            model.metadata.create_all(
                self.engines[name]
            )

    def tearDown(self):

        for engine in self.engines.values():

            engine.dispose()

    def test_model_columns(self):

        for name, model in app.TRANSACTION_MODELS.items():

            with self.subTest(model=name):

                self.assertEqual(
                    set(model.__table__.columns.keys()),
                    {"id", "amount", "status"}
                )

    def test_check_constraints(self):

        for name, engine in self.engines.items():

            with self.subTest(model=name):

                constraints = inspect(
                    engine
                ).get_check_constraints("transactions")

                self.assertEqual(len(constraints), 3)

    def test_orm_roundtrip(self):

        identifier = uuid4()

        for name, model in app.TRANSACTION_MODELS.items():

            with self.subTest(model=name):

                with Session(self.engines[name]) as session:

                    session.add(model(
                        id=identifier,
                        amount="125.50",
                        status="completed"
                    ))

                    session.commit()

                    row = session.scalars(
                        select(model)
                    ).one()

                    self.assertEqual(
                        str(row.id),
                        str(identifier)
                    )

                    self.assertEqual(
                        Decimal(str(row.amount)),
                        Decimal("125.50")
                    )

                    status = (
                        row.status
                        if name == "original"
                        else row.status.value
                    )

                    self.assertEqual(status, "completed")

    def test_invalid_orm_update(self):

        for name, model in app.TRANSACTION_MODELS.items():

            with self.subTest(model=name):

                row = model(
                    id=uuid4(),
                    amount="125.50",
                    status="pending"
                )

                with self.assertRaises(ValueError):

                    row.amount = -1

                with self.assertRaises(ValueError):

                    row.status = "unknown"

                with self.assertRaises(ValueError):

                    row.id = "invalid"

    def test_database_rejects_invalid_data(self):

        for name, engine in self.engines.items():

            with self.subTest(model=name):

                identifier = uuid4()

                identifier = (
                    str(identifier)
                    if name == "original"
                    else identifier.bytes
                )

                status = (
                    1 if name == "compact"
                    else "pending"
                )

                with self.assertRaises(IntegrityError):

                    with engine.begin() as connection:

                        connection.exec_driver_sql(
                            "INSERT INTO transactions "
                            "(id, amount, status) "
                            "VALUES (?, ?, ?)",
                            (identifier, -1, status)
                        )


# ==================================================
# 5. TESTY GENERATORA
# ==================================================

class TestGenerator(unittest.TestCase):

    def test_record_count(self):

        rows = list(
            app.generate_transactions(count=1000)
        )

        self.assertEqual(len(rows), 1000)

    def test_reproducibility(self):

        first = list(
            app.generate_transactions(count=100)
        )

        second = list(
            app.generate_transactions(count=100)
        )

        self.assertEqual(first, second)

    def test_different_seed(self):

        first = list(
            app.generate_transactions(
                count=100, seed=42
            )
        )

        second = list(
            app.generate_transactions(
                count=100, seed=43
            )
        )

        self.assertNotEqual(first, second)

    def test_batch_sizes(self):

        batches = list(
            app.generate_transaction_batches(
                count=25_005,
                batch_size=10_000
            )
        )

        self.assertEqual(
            [len(batch) for batch in batches],
            [10_000, 10_000, 5_005]
        )

    def test_batch_preparation(self):

        batch = list(
            app.generate_transactions(count=100)
        )

        original = app.prepare_batch(
            batch, "original"
        )

        optimized = app.prepare_batch(
            batch, "optimized"
        )

        compact = app.prepare_batch(
            batch, "compact"
        )

        self.assertEqual(optimized, compact)

        for a, b in zip(original, optimized):

            self.assertEqual(
                a["id"], str(b["id"])
            )

            self.assertEqual(
                Decimal(str(a["amount"])),
                b["amount"]
            )

            self.assertEqual(
                a["status"], b["status"].value
            )


# ==================================================
# 6. TESTY MASOWEGO ZAPISU
# ==================================================

class TestBulkInsert(unittest.TestCase):

    def setUp(self):

        self.engines = {
            name: create_engine("sqlite:///:memory:")
            for name in app.TRANSACTION_MODELS
        }

    def tearDown(self):

        for engine in self.engines.values():

            engine.dispose()

    def test_bulk_insert(self):

        result = app.populate_databases(
            count=1000,
            batch_size=300,
            target_engines=self.engines,
            progress=False
        )

        self.assertEqual(
            sum(result["inserted"].values()),
            3000
        )

        self.assertEqual(
            result["batch_count"],
            4
        )

    def test_protection_against_overwrite(self):

        app.populate_databases(
            count=10,
            target_engines=self.engines,
            progress=False
        )

        with self.assertRaises(RuntimeError):

            app.populate_databases(
                count=10,
                target_engines=self.engines,
                progress=False
            )

    def test_invalid_record_count(self):

        with self.assertRaises(ValueError):

            app.populate_databases(
                count=0,
                target_engines=self.engines,
                progress=False
            )


# ==================================================
# 7. TESTY KALKULACJI OSZCZEDNOSCI
# ==================================================

class TestSavings(unittest.TestCase):

    def test_saved_bytes(self):

        result = app.calculate_savings(
            100_000_000, 50_000_000
        )

        self.assertEqual(
            result["saved_bytes"],
            50_000_000
        )

    def test_saved_mb(self):

        result = app.calculate_savings(
            100_000_000, 50_000_000
        )

        self.assertEqual(
            result["saved_mb"], 50.0
        )

    def test_saved_percent(self):

        result = app.calculate_savings(
            100_000_000, 50_000_000
        )

        self.assertEqual(
            result["saved_percent"], 50.0
        )

    def test_invalid_sizes(self):

        for original, new in (
            (0, 100),
            (-1, 100),
            (100, -1),
            (100.5, 50)
        ):

            with self.subTest(
                original=original,
                new=new
            ):

                with self.assertRaises(ValueError):

                    app.calculate_savings(
                        original, new
                    )


# ==================================================
# 8. TESTY RAPORTU
# ==================================================

class TestReport(unittest.TestCase):

    def test_report_format(self):

        report = app.REPORT_PATH.read_text(
            encoding="utf-8"
        )

        self.assertGreater(
            len(report.splitlines()), 50
        )

        self.assertNotIn(r"\n", report)

        for number in range(1, 13):

            self.assertIn(
                f"## {number}.", report
            )

    def test_report_reproducibility(self):

        measurements = app.measure_all_databases()

        with TemporaryDirectory() as directory:

            path = Path(directory) / "report.md"

            app.generate_report(
                output_path=path,
                measurements=measurements
            )

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                app.REPORT_PATH.read_text(
                    encoding="utf-8"
                )
            )


# ==================================================
# 9. TESTY RZECZYWISTYCH BAZ DANYCH
# ==================================================

class TestRealDatabases(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.measurements = (
            app.measure_all_databases()
        )

    @classmethod
    def tearDownClass(cls):

        app.dispose_engines()

    def test_million_records_per_database(self):

        for name, data in self.measurements.items():

            with self.subTest(database=name):

                self.assertEqual(
                    data["record_count"],
                    1_000_000
                )

    def test_database_integrity(self):

        for name, data in self.measurements.items():

            with self.subTest(database=name):

                self.assertEqual(
                    data["integrity"], "ok"
                )

    def test_storage_optimization(self):

        original = self.measurements[
            "original"
        ]["file_size"]

        optimized = self.measurements[
            "optimized"
        ]["file_size"]

        compact = self.measurements[
            "compact"
        ]["file_size"]

        self.assertLess(optimized, original)
        self.assertLess(compact, optimized)

    def test_full_dataset_checksum(self):

        checksums = {}

        codes = {
            1: "pending",
            2: "completed",
            3: "failed"
        }

        for name, engine in app.engines.items():

            digest = hashlib.sha256()

            count = 0

            with engine.connect() as connection:

                result = connection.exec_driver_sql(
                    "SELECT id, amount, status "
                    "FROM transactions ORDER BY id"
                )

                for batch in result.partitions(10_000):

                    for identifier, amount, status in batch:

                        if name == "original":

                            identifier = UUID(
                                identifier
                            ).bytes

                        if name == "compact":

                            cents = amount

                            status = codes[status]

                        else:

                            cents = int(
                                Decimal(str(amount))
                                .quantize(Decimal("0.01"))
                                * 100
                            )

                        digest.update(identifier)

                        digest.update(
                            cents.to_bytes(4, "big")
                        )

                        digest.update(
                            bytes([
                                app.status_to_code(status)
                            ])
                        )

                        count += 1

            self.assertEqual(count, 1_000_000)

            checksums[name] = digest.hexdigest()

            print(
                f"\n{name.upper()} SHA-256: "
                f"{checksums[name]}"
            )

        self.assertEqual(
            checksums["original"],
            checksums["optimized"]
        )

        self.assertEqual(
            checksums["original"],
            checksums["compact"]
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
