"""Automatyczne testy zadania 19 - Auditing."""

import unittest

from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from uuid import UUID

from sqlalchemy import (
    create_engine,
    select,
    func,
    inspect,
    event,
    text
)

from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError

import zadanie19 as app


# ==================================================
# 1. MODELE I SERIALIZACJA
# ==================================================

class TestModelsAndSerialization(unittest.TestCase):

    def test_01_audit_log_columns(self):

        self.assertEqual(
            set(app.AuditLog.__table__.columns.keys()),
            {
                "id", "table_name", "record_id",
                "action", "old_value", "new_value",
                "timestamp", "user"
            }
        )

    def test_02_product_columns(self):

        self.assertEqual(
            set(app.Product.__table__.columns.keys()),
            {
                "id", "name", "category",
                "price", "stock"
            }
        )

    def test_03_table_names(self):

        self.assertEqual(
            app.AuditLog.__tablename__,
            "audit_log"
        )

        self.assertEqual(
            app.Product.__tablename__,
            "products"
        )

    def test_04_decimal_serialization(self):

        self.assertEqual(
            app.serialize_value(Decimal("3500.00")),
            "3500.00"
        )

    def test_05_datetime_serialization(self):

        value = datetime(
            2026, 12, 4, 12, 0,
            tzinfo=timezone.utc
        )

        self.assertEqual(
            app.serialize_value(value),
            "2026-12-04T12:00:00+00:00"
        )

    def test_06_uuid_serialization(self):

        value = UUID(
            "12345678-1234-5678-1234-567812345678"
        )

        self.assertEqual(
            app.serialize_value(value),
            str(value)
        )

    def test_07_nested_serialization(self):

        value = {
            "price": Decimal("12.50"),
            "items": [1, True, None]
        }

        self.assertEqual(
            app.serialize_mapping(value),
            {
                "price": "12.50",
                "items": [1, True, None]
            }
        )

    def test_08_invalid_float(self):

        with self.assertRaises(ValueError):

            app.serialize_value(float("nan"))

    def test_09_invalid_mapping(self):

        with self.assertRaises(TypeError):

            app.serialize_mapping({1: "value"})

    def test_10_user_validation(self):

        self.assertEqual(
            app.normalize_audit_user(" admin "),
            "admin"
        )

        with self.assertRaises(ValueError):

            app.normalize_audit_user(" ")

        with self.assertRaises(ValueError):

            app.normalize_audit_user("a" * 101)

        with self.assertRaises(TypeError):

            app.normalize_audit_user(123)


# ==================================================
# 2. BAZA TESTOWA I EVENT LISTENERS
# ==================================================

class TestAuditDatabase(unittest.TestCase):

    def setUp(self):

        self.engine = create_engine(
            "sqlite:///:memory:"
        )

        self.addCleanup(self.engine.dispose)

        app.Base.metadata.create_all(self.engine)

        self.Session = sessionmaker(
            bind=self.engine
        )

        self.session = self.Session()

        self.addCleanup(self.session.close)

    def create_product(self, user="admin"):

        app.set_audit_user(
            self.session,
            user
        )

        product = app.Product(
            name="Laptop",
            category="Komputery",
            price=Decimal("3000.00"),
            stock=10
        )

        self.session.add(product)
        self.session.commit()

        return product

    def get_logs(self):

        return self.session.scalars(
            select(app.AuditLog)
            .order_by(app.AuditLog.id)
        ).all()

    def count_products(self):

        return self.session.scalar(
            select(func.count())
            .select_from(app.Product)
        )

    def count_logs(self):

        return self.session.scalar(
            select(func.count())
            .select_from(app.AuditLog)
        )

    def test_11_schema(self):

        inspector = inspect(self.engine)

        self.assertEqual(
            set(inspector.get_table_names()),
            {"products", "audit_log"}
        )

        self.assertEqual(
            len(
                inspector.get_columns("audit_log")
            ),
            8
        )

    def test_12_registered_listeners(self):

        listeners = (
            ("after_insert", app.audit_after_insert),
            ("before_update", app.audit_before_update),
            ("before_delete", app.audit_before_delete),
            ("after_delete", app.audit_after_delete)
        )

        for name, listener in listeners:

            with self.subTest(event=name):

                self.assertTrue(
                    event.contains(
                        app.Product,
                        name,
                        listener
                    )
                )

    def test_13_insert_log(self):

        product = self.create_product()

        logs = self.get_logs()

        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0].action, "INSERT")
        self.assertEqual(logs[0].record_id, product.id)
        self.assertEqual(logs[0].table_name, "products")
        self.assertEqual(logs[0].user, "admin")
        self.assertIsNone(logs[0].old_value)

    def test_14_insert_snapshot(self):

        product = self.create_product()

        self.assertEqual(
            self.get_logs()[0].new_value,
            product.to_dict()
        )

    def test_15_default_user(self):

        product = app.Product(
            name="Monitor",
            category="Komputery",
            price=Decimal("850.50")
        )

        self.session.add(product)
        self.session.commit()

        log = self.get_logs()[0]

        self.assertEqual(log.user, "system")
        self.assertEqual(log.new_value["stock"], 0)

    def test_16_update_log(self):

        product = self.create_product()

        app.set_audit_user(
            self.session,
            "manager"
        )

        product.price = Decimal("3500.00")
        product.stock = 8

        self.session.commit()

        logs = self.get_logs()

        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[1].action, "UPDATE")
        self.assertEqual(logs[1].user, "manager")

        self.assertEqual(
            logs[1].old_value["price"],
            "3000.00"
        )

        self.assertEqual(
            logs[1].new_value["price"],
            "3500.00"
        )

        self.assertEqual(
            logs[1].new_value["stock"],
            8
        )

    def test_17_update_history_continuity(self):

        product = self.create_product()

        product.price = Decimal("3500.00")

        self.session.commit()

        logs = self.get_logs()

        self.assertEqual(
            logs[0].new_value,
            logs[1].old_value
        )

    def test_18_no_op_update(self):

        product = self.create_product()

        product.name = "Laptop"

        self.session.commit()

        self.assertEqual(
            self.count_logs(),
            1
        )

    def test_19_delete_log(self):

        product = self.create_product()

        snapshot = product.to_dict()

        app.set_audit_user(
            self.session,
            "operator"
        )

        self.session.delete(product)
        self.session.commit()

        logs = self.get_logs()

        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[1].action, "DELETE")
        self.assertEqual(logs[1].user, "operator")
        self.assertEqual(logs[1].old_value, snapshot)
        self.assertIsNone(logs[1].new_value)
        self.assertEqual(self.count_products(), 0)

    def test_20_complete_lifecycle(self):

        product = self.create_product()

        product.price = Decimal("3500.00")
        product.stock = 8

        self.session.commit()

        self.session.delete(product)
        self.session.commit()

        logs = self.get_logs()

        self.assertEqual(
            [log.action for log in logs],
            ["INSERT", "UPDATE", "DELETE"]
        )

        self.assertEqual(
            logs[0].new_value,
            logs[1].old_value
        )

        self.assertEqual(
            logs[1].new_value,
            logs[2].old_value
        )

        self.assertEqual(
            self.count_products(),
            0
        )

    def test_21_insert_rollback(self):

        product = app.Product(
            name="Tablet",
            category="Elektronika",
            price=Decimal("1200.99"),
            stock=8
        )

        self.session.add(product)
        self.session.flush()

        self.assertEqual(self.count_logs(), 1)

        self.session.rollback()

        self.assertEqual(self.count_logs(), 0)
        self.assertEqual(self.count_products(), 0)

    def test_22_update_rollback(self):

        product = self.create_product()

        product.price = Decimal("3500.00")

        self.session.flush()

        self.assertEqual(self.count_logs(), 2)

        self.session.rollback()

        self.assertEqual(self.count_logs(), 1)

        self.assertEqual(
            product.price,
            Decimal("3000.00")
        )

    def test_23_delete_rollback(self):

        product = self.create_product()

        self.session.delete(product)
        self.session.flush()

        self.assertEqual(self.count_products(), 0)
        self.assertEqual(self.count_logs(), 2)

        self.session.rollback()

        self.assertEqual(self.count_products(), 1)
        self.assertEqual(self.count_logs(), 1)

    def test_24_invalid_product(self):

        product = app.Product(
            name="Laptop",
            category="Komputery",
            price=Decimal("-1.00"),
            stock=10
        )

        self.session.add(product)

        with self.assertRaises(IntegrityError):

            self.session.flush()

        self.session.rollback()

        self.assertEqual(self.count_products(), 0)
        self.assertEqual(self.count_logs(), 0)

    def test_25_audit_failure_rollback(self):

        with patch.object(
            app,
            "write_audit_log",
            side_effect=RuntimeError("Audit failure")
        ):

            product = app.Product(
                name="Laptop",
                category="Komputery",
                price=Decimal("3000.00"),
                stock=10
            )

            self.session.add(product)

            with self.assertRaises(RuntimeError):

                self.session.flush()

        self.session.rollback()

        self.assertEqual(self.count_products(), 0)
        self.assertEqual(self.count_logs(), 0)

    def test_26_timestamp_utc(self):

        self.create_product()

        timestamp = (
            self.get_logs()[0].get_timestamp_utc()
        )

        self.assertEqual(
            timestamp.tzinfo,
            timezone.utc
        )

    def test_27_filter_by_action(self):

        product = self.create_product()

        product.stock = 8

        self.session.commit()

        logs = app.get_audit_logs(
            self.session,
            action="UPDATE"
        )

        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0].action, "UPDATE")

    def test_28_filter_by_user(self):

        product = self.create_product()

        app.set_audit_user(
            self.session,
            "manager"
        )

        product.stock = 8

        self.session.commit()

        logs = app.get_audit_logs(
            self.session,
            user="manager"
        )

        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0].user, "manager")

    def test_29_filter_by_record(self):

        product = self.create_product()

        logs = app.get_audit_logs(
            self.session,
            table_name="products",
            record_id=product.id
        )

        self.assertEqual(len(logs), 1)

    def test_30_restore_previous_snapshot(self):

        product = self.create_product()

        original = product.to_dict()

        product.price = Decimal("3500.00")

        self.session.commit()

        log = self.get_logs()[1]

        self.assertEqual(
            app.get_state_before_change(
                self.session,
                log.id
            ),
            original
        )

    def test_31_restore_deleted_snapshot(self):

        product = self.create_product()

        original = product.to_dict()

        self.session.delete(product)
        self.session.commit()

        log = self.get_logs()[1]

        self.assertEqual(
            app.get_state_before_change(
                self.session,
                log.id
            ),
            original
        )

        self.assertEqual(self.count_products(), 0)

    def test_32_record_versions(self):

        product = self.create_product()

        record_id = product.id

        product.stock = 8

        self.session.commit()

        self.session.delete(product)
        self.session.commit()

        versions = app.get_record_versions(
            session=self.session,
            table_name="products",
            record_id=record_id
        )

        self.assertEqual(len(versions), 3)

    def test_33_record_history_integrity(self):

        product = self.create_product()

        result = app.verify_record_history(
            session=self.session,
            table_name="products",
            record_id=product.id
        )

        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])

    def test_34_database_audit_integrity(self):

        self.create_product()

        result = app.verify_audit_integrity(
            self.session
        )

        self.assertTrue(result["valid"])

    def test_35_detect_unaudited_change(self):

        product = self.create_product()

        self.session.execute(
            text(
                "UPDATE products "
                "SET stock = 99 "
                "WHERE id = :id"
            ),
            {"id": product.id}
        )

        self.session.expire_all()

        result = app.verify_audit_integrity(
            self.session
        )

        self.assertFalse(result["valid"])

        self.session.rollback()

        self.assertTrue(
            app.verify_audit_integrity(
                self.session
            )["valid"]
        )


# ==================================================
# 3. DEMONSTRACJA I RAPORT
# ==================================================

class TestDemoAndReport(unittest.TestCase):

    def test_36_demo_statistics(self):

        result = app.run_audit_demo(
            verbose=False
        )

        self.assertEqual(
            result["statistics"]["total_logs"],
            10
        )

        self.assertEqual(
            result["statistics"]["by_action"],
            {
                "INSERT": 5,
                "UPDATE": 4,
                "DELETE": 1
            }
        )

        self.assertEqual(
            len(result["active_products"]),
            4
        )

    def test_37_demo_integrity(self):

        result = app.run_audit_demo(
            verbose=False
        )

        self.assertTrue(
            result["integrity"]["valid"]
        )

        self.assertTrue(
            result["rollback"]["verified"]
        )

        self.assertEqual(
            Decimal(str(result["inventory_value"])),
            Decimal("35601.68")
        )

    def test_38_verbose_demo(self):

        output = StringIO()

        with redirect_stdout(output):

            app.run_audit_demo(verbose=True)

        content = output.getvalue()

        self.assertIn(
            "PELNA HISTORIA AUDYTU",
            content
        )

        self.assertIn(
            "ODTWORZONY STAN TABLETU",
            content
        )

        self.assertIn(
            "Status: PASS",
            content
        )

    def test_39_report_generation(self):

        result = app.run_audit_demo(
            verbose=False
        )

        with TemporaryDirectory() as directory:

            path = (
                Path(directory) / "report.md"
            )

            report = app.generate_audit_report(
                result,
                path
            )

            self.assertTrue(report.is_file())

            content = report.read_text(
                encoding="utf-8"
            )

            sections = [
                line
                for line in content.splitlines()
                if line.startswith("## ")
            ]

            self.assertEqual(len(sections), 18)

            self.assertEqual(
                content.count("```mermaid"),
                2
            )

            self.assertIn("35601.68", content)

    def test_40_report_reproducibility(self):

        with TemporaryDirectory() as directory:

            path1 = Path(directory) / "report1.md"
            path2 = Path(directory) / "report2.md"

            app.generate_audit_report(
                app.run_audit_demo(verbose=False),
                path1
            )

            app.generate_audit_report(
                app.run_audit_demo(verbose=False),
                path2
            )

            self.assertEqual(
                path1.read_bytes(),
                path2.read_bytes()
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
