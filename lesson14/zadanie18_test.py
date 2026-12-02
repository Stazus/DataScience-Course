"""
Lekcja 14 - Zadanie 18 - Soft Delete Pattern

Testy jednostkowe i integracyjne.
"""

import unittest

from decimal import Decimal
from datetime import timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from io import StringIO
from contextlib import redirect_stdout

from sqlalchemy import (
    create_engine,
    select,
    func,
    inspect,
    event
)

from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import InvalidRequestError

import zadanie18 as app


# ==================================================
# TESTY MODELU I OPERACJI ORM
# ==================================================

class TestSoftDelete(unittest.TestCase):

    def setUp(self):

        self.engine = create_engine(
            "sqlite:///:memory:"
        )

        self.addCleanup(self.engine.dispose)

        app.Base.metadata.create_all(self.engine)

        self.Session = sessionmaker(
            bind=self.engine,
            class_=app.SoftDeleteSession
        )

        self.session = self.Session()

        self.addCleanup(self.session.close)

        self.session.add_all([
            app.Product(**item)
            for item in app.generate_products()
        ])

        self.session.commit()

    def product(self, product_id=1):

        return app.get_product_by_id(
            self.session,
            product_id,
            include_deleted=True
        )

    def physical_count(self):

        return self.session.scalar(
            select(func.count())
            .select_from(app.Product.__table__)
        )

    def delete_product(self, product_id=1):

        product = self.product(product_id)

        self.session.delete(product)

        self.session.commit()

        return product

    # ==============================================
    # MODEL I DATASET
    # ==============================================

    def test_01_model_inheritance(self):

        self.assertTrue(
            issubclass(
                app.Product,
                app.SoftDeleteMixin
            )
        )

    def test_02_model_columns(self):

        self.assertEqual(
            set(app.Product.__table__.columns.keys()),
            {
                "id",
                "name",
                "category",
                "price",
                "is_deleted",
                "deleted_at"
            }
        )

    def test_03_initial_count(self):

        self.assertEqual(
            self.physical_count(),
            20
        )

    def test_04_default_flag(self):

        self.assertFalse(
            self.product().is_deleted
        )

    def test_05_default_date(self):

        self.assertIsNone(
            self.product().deleted_at
        )

    def test_06_dataset_repeatability(self):

        self.assertEqual(
            app.generate_products(),
            app.generate_products()
        )

    def test_07_initial_value(self):

        statistics = (
            app.get_soft_delete_statistics(
                self.session
            )
        )

        self.assertEqual(
            statistics["total_value"],
            Decimal("38727.20")
        )

    def test_08_invalid_delete_state(self):

        product = self.product()

        product.is_deleted = True
        product.deleted_at = None

        with self.assertRaises(IntegrityError):

            self.session.flush()

        self.session.rollback()

    def test_09_negative_price(self):

        product = self.product()

        product.price = Decimal("-1.00")

        with self.assertRaises(IntegrityError):

            self.session.flush()

        self.session.rollback()

    # ==============================================
    # SOFT DELETE
    # ==============================================

    def test_10_soft_delete_flag(self):

        product = self.product()

        product.soft_delete()

        self.assertTrue(product.is_deleted)

    def test_11_soft_delete_date(self):

        product = self.product()

        product.soft_delete()

        self.assertIsNotNone(
            product.deleted_at
        )

    def test_12_soft_delete_utc(self):

        product = self.delete_product()

        self.assertEqual(
            product.get_deleted_at_utc().tzinfo,
            timezone.utc
        )

    def test_13_soft_delete_idempotence(self):

        product = self.product()

        product.soft_delete()

        original_date = product.deleted_at

        product.soft_delete()

        self.assertEqual(
            product.deleted_at,
            original_date
        )

    def test_14_delete_alias(self):

        product = self.product()

        product.delete()

        self.assertTrue(product.is_deleted)

        self.assertIsNotNone(product.deleted_at)

    def test_15_session_delete(self):

        product = self.product()

        self.session.delete(product)

        self.assertTrue(product.is_deleted)

        self.assertNotIn(
            product,
            self.session.deleted
        )

    def test_16_soft_delete_preserves_row(self):

        self.delete_product()

        self.assertEqual(
            self.physical_count(),
            20
        )

    def test_17_soft_delete_preserves_data(self):

        product = self.product()

        original = (
            product.id,
            product.name,
            product.category,
            product.price
        )

        self.delete_product()

        product = self.product()

        self.assertEqual(
            (
                product.id,
                product.name,
                product.category,
                product.price
            ),
            original
        )

    def test_18_soft_delete_rollback(self):

        product = self.product()

        self.session.delete(product)

        self.session.flush()

        self.session.rollback()

        product = self.product()

        self.assertFalse(product.is_deleted)

        self.assertIsNone(product.deleted_at)

    # ==============================================
    # DOMYSLNE FILTROWANIE
    # ==============================================

    def test_19_default_query_scope(self):

        self.delete_product()

        products = self.session.scalars(
            select(app.Product)
        ).all()

        self.assertEqual(len(products), 19)

        self.assertNotIn(
            1,
            [p.id for p in products]
        )

    def test_20_include_deleted(self):

        self.delete_product()

        products = self.session.scalars(
            select(app.Product)
            .execution_options(
                include_deleted=True
            )
        ).all()

        self.assertEqual(len(products), 20)

    def test_21_active_products(self):

        self.delete_product()

        products = app.get_active_products(
            self.session
        )

        self.assertEqual(len(products), 19)

        self.assertTrue(
            all(not p.is_deleted for p in products)
        )

    def test_22_deleted_products(self):

        self.delete_product()

        products = app.get_deleted_products(
            self.session
        )

        self.assertEqual(
            [p.id for p in products],
            [1]
        )

    def test_23_all_products(self):

        self.delete_product()

        self.assertEqual(
            len(
                app.get_all_products(
                    self.session
                )
            ),
            20
        )

    def test_24_get_product_by_id_hidden(self):

        self.delete_product()

        self.assertIsNone(
            app.get_product_by_id(
                self.session,
                1
            )
        )

    def test_25_get_product_by_id_visible(self):

        self.delete_product()

        self.assertIsNotNone(
            self.product()
        )

    def test_26_statistics(self):

        self.delete_product()

        statistics = (
            app.get_soft_delete_statistics(
                self.session
            )
        )

        self.assertEqual(
            statistics["total"],
            20
        )

        self.assertEqual(
            statistics["active"],
            19
        )

        self.assertEqual(
            statistics["deleted"],
            1
        )

        self.assertEqual(
            statistics["total_value"],
            statistics["active_value"]
            + statistics["deleted_value"]
        )

    # ==============================================
    # RESTORE
    # ==============================================

    def test_27_restore_method(self):

        product = self.delete_product()

        product.restore()

        self.assertFalse(product.is_deleted)

        self.assertIsNone(product.deleted_at)

    def test_28_restore_function(self):

        self.delete_product()

        self.assertTrue(
            app.restore_product(
                self.session,
                1
            )
        )

        self.session.commit()

        self.assertIsNotNone(
            app.get_product_by_id(
                self.session,
                1
            )
        )

    def test_29_restore_active_rejected(self):

        self.assertFalse(
            app.restore_product(
                self.session,
                1
            )
        )

    def test_30_restore_missing_rejected(self):

        self.assertFalse(
            app.restore_product(
                self.session,
                999
            )
        )

    def test_31_restore_rollback(self):

        product = self.delete_product()

        original_date = (
            product.get_deleted_at_utc()
        )

        app.restore_product(
            self.session,
            1
        )

        self.session.flush()

        self.session.rollback()

        product = self.product()

        self.assertTrue(product.is_deleted)

        self.assertEqual(
            product.get_deleted_at_utc(),
            original_date
        )

    # ==============================================
    # PERMANENT DELETE
    # ==============================================

    def test_32_permanent_delete(self):

        self.delete_product()

        self.assertTrue(
            app.permanently_delete(
                self.session,
                1
            )
        )

        self.session.commit()

        self.assertEqual(
            self.physical_count(),
            19
        )

        self.assertIsNone(
            self.product()
        )

    def test_33_permanent_delete_active_rejected(self):

        self.assertFalse(
            app.permanently_delete(
                self.session,
                1
            )
        )

        self.assertEqual(
            self.physical_count(),
            20
        )

    def test_34_permanent_delete_missing(self):

        self.assertFalse(
            app.permanently_delete(
                self.session,
                999
            )
        )

    def test_35_permanent_delete_rollback(self):

        self.delete_product()

        app.permanently_delete(
            self.session,
            1
        )

        self.session.flush()

        self.assertEqual(
            self.physical_count(),
            19
        )

        self.session.rollback()

        self.assertEqual(
            self.physical_count(),
            20
        )

        self.assertTrue(
            self.product().is_deleted
        )

    def test_36_restore_after_permanent_delete(self):

        self.delete_product()

        app.permanently_delete(
            self.session,
            1
        )

        self.session.commit()

        self.assertFalse(
            app.restore_product(
                self.session,
                1
            )
        )

    def test_37_permanent_delete_pending_object(self):

        product = app.Product(
            name="Test",
            category="Test",
            price=Decimal("10.00")
        )

        with self.assertRaises(InvalidRequestError):

            self.session.permanently_delete(
                product
            )

    def test_38_permanent_delete_invalid_type(self):

        with self.assertRaises(TypeError):

            self.session.permanently_delete(
                object()
            )

    def test_39_soft_delete_sql(self):

        statements = []

        @event.listens_for(
            self.engine,
            "before_cursor_execute"
        )
        def capture(
            conn,
            cursor,
            statement,
            parameters,
            context,
            executemany
        ):

            statements.append(
                statement.strip().upper()
            )

        self.delete_product()

        self.assertTrue(
            any(
                sql.startswith("UPDATE")
                for sql in statements
            )
        )

        self.assertFalse(
            any(
                sql.startswith("DELETE")
                for sql in statements
            )
        )

    def test_40_permanent_delete_sql(self):

        self.delete_product()

        statements = []

        @event.listens_for(
            self.engine,
            "before_cursor_execute"
        )
        def capture(
            conn,
            cursor,
            statement,
            parameters,
            context,
            executemany
        ):

            statements.append(
                statement.strip().upper()
            )

        app.permanently_delete(
            self.session,
            1
        )

        self.session.commit()

        self.assertTrue(
            any(
                sql.startswith("DELETE")
                for sql in statements
            )
        )


# ==================================================
# TESTY DEMONSTRACJI I RAPORTU
# ==================================================

class TestDemoAndReport(unittest.TestCase):

    def test_41_complete_demo(self):

        results = app.run_soft_delete_demo(
            verbose=False
        )

        self.assertTrue(results["success"])

        self.assertEqual(
            results["final"]["total"],
            18
        )

        self.assertEqual(
            results["final"]["active"],
            17
        )

        self.assertEqual(
            results["final"]["deleted"],
            1
        )

    def test_42_demo_repeatability(self):

        first = app.run_soft_delete_demo(
            verbose=False
        )

        second = app.run_soft_delete_demo(
            verbose=False
        )

        self.assertEqual(first, second)

    def test_43_demo_financial_results(self):

        results = app.run_soft_delete_demo(
            verbose=False
        )

        self.assertEqual(
            results["final"]["total_value"],
            Decimal("36533.68")
        )

        self.assertEqual(
            results["final"]["active_value"],
            Decimal("36357.05")
        )

        self.assertEqual(
            results["final"]["deleted_value"],
            Decimal("176.63")
        )

    def test_44_demo_identifiers(self):

        results = app.run_soft_delete_demo(
            verbose=False
        )

        self.assertEqual(
            results["soft_deleted_ids"],
            [2, 5, 8, 13, 18]
        )

        self.assertEqual(
            results["restored_ids"],
            [2, 13]
        )

        self.assertEqual(
            results["permanently_deleted_ids"],
            [5, 8]
        )

        self.assertEqual(
            results["final_deleted_ids"],
            [18]
        )

    def test_45_demo_silent_mode(self):

        output = StringIO()

        with redirect_stdout(output):

            app.run_soft_delete_demo(
                verbose=False
            )

        self.assertEqual(
            output.getvalue(),
            ""
        )

    def test_46_report_generation(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "report.md"

            result = app.generate_soft_delete_report(
                report_path=path
            )

            self.assertEqual(result, path)

            self.assertTrue(path.is_file())

            self.assertGreater(
                path.stat().st_size,
                0
            )

    def test_47_report_content(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "report.md"

            app.generate_soft_delete_report(
                report_path=path
            )

            content = path.read_text(
                encoding="utf-8"
            )

            self.assertIn("erDiagram", content)

            self.assertIn("flowchart TD", content)

            self.assertIn("36533.68", content)

            self.assertIn("2193.52", content)

            self.assertEqual(
                content.count("| PASS |"),
                6
            )

            self.assertNotIn(
                "| FAIL |",
                content
            )

    def test_48_original_files_unchanged(self):

        paths = [
            app.DATABASE_PATH,
            app.REPORT_PATH
        ]

        def fingerprints():

            return {
                path: (
                    sha256(
                        path.read_bytes()
                    ).hexdigest()
                    if path.exists()
                    else None
                )
                for path in paths
            }

        before = fingerprints()

        results = app.run_soft_delete_demo(
            verbose=False
        )

        with TemporaryDirectory() as directory:

            app.generate_soft_delete_report(
                results,
                report_path=(
                    Path(directory) / "report.md"
                )
            )

        self.assertEqual(
            before,
            fingerprints()
        )


# ==================================================
# PROGRAM GLOWNY TESTOW
# ==================================================

if __name__ == "__main__":

    unittest.main(verbosity=2)
