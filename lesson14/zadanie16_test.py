"""Testy koncowe projektu Image Annotation Database."""

import json
import random
import shutil
import sqlite3
import subprocess
import sys
import unittest

from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sqlalchemy import create_engine, event, select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

import zadanie16 as app


# ==================================================
# KONFIGURACJA TESTOW
# ==================================================

class TestImageAnnotationDatabase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.temp_directory = TemporaryDirectory()

        cls.addClassCleanup(
            cls.temp_directory.cleanup
        )

        cls.directory = Path(
            cls.temp_directory.name
        )

        cls.database_path = (
            cls.directory / "test_annotations.db"
        )

        cls.report_path = (
            cls.directory / "test_report.md"
        )

        cls.engine = create_engine(
            f"sqlite:///{cls.database_path}"
        )

        cls.addClassCleanup(cls.engine.dispose)

        event.listen(
            cls.engine,
            "connect",
            app.enable_foreign_keys
        )

        cls.Session = sessionmaker(
            bind=cls.engine
        )

        patches = {
            "engine": cls.engine,
            "SessionLocal": cls.Session,
            "DATABASE_PATH": cls.database_path,
            "REPORT_PATH": cls.report_path
        }

        for name, value in patches.items():

            patcher = patch.object(
                app,
                name,
                value
            )

            patcher.start()

            cls.addClassCleanup(patcher.stop)

        app.initialize_database()

        app.generate_reference_data()

        app.generate_annotations()

        app.generate_report()

    def setUp(self):

        self.session = self.Session()

    def tearDown(self):

        self.session.rollback()

        self.session.close()

    def first_annotation(self):

        return self.session.scalar(
            select(app.Annotation)
            .order_by(app.Annotation.id)
        )


    # ==============================================
    # 1. KONFIGURACJA I SCHEMAT BAZY
    # ==============================================

    def test_01_database_connection(self):

        result = app.check_connection()

        self.assertTrue(
            result["sqlite_version"]
        )

        self.assertEqual(
            result["integrity"],
            "ok"
        )

    def test_02_foreign_keys_enabled(self):

        self.assertEqual(
            app.check_connection()["foreign_keys"],
            1
        )

    def test_03_four_tables(self):

        schema = app.get_database_schema()

        self.assertEqual(
            set(schema["tables"]),
            {
                "users",
                "images",
                "labels",
                "annotations"
            }
        )

    def test_04_primary_keys(self):

        schema = app.get_database_schema()

        for name, table in schema["tables"].items():

            with self.subTest(table=name):

                self.assertEqual(
                    table["primary_key"][
                        "constrained_columns"
                    ],
                    ["id"]
                )

    def test_05_foreign_key_schema(self):

        schema = app.get_database_schema()

        keys = schema["tables"][
            "annotations"
        ]["foreign_keys"]

        actual = {
            (
                key["constrained_columns"][0],
                key["referred_table"],
                key["referred_columns"][0]
            )
            for key in keys
        }

        self.assertEqual(
            actual,
            {
                ("image_id", "images", "id"),
                ("user_id", "users", "id"),
                ("label_id", "labels", "id")
            }
        )

    def test_06_json_column(self):

        schema = app.get_database_schema()

        columns = schema["tables"][
            "annotations"
        ]["columns"]

        bbox = next(
            column
            for column in columns
            if column["name"] == "bbox"
        )

        self.assertEqual(
            str(bbox["type"]).upper(),
            "JSON"
        )

        self.assertFalse(bbox["nullable"])

    def test_07_annotation_indexes(self):

        schema = app.get_database_schema()

        indexes = schema["tables"][
            "annotations"
        ]["indexes"]

        self.assertEqual(
            {
                index["name"]
                for index in indexes
            },
            {
                "ix_annotations_image_id",
                "ix_annotations_user_id",
                "ix_annotations_label_id"
            }
        )

    def test_08_database_triggers(self):

        schema = app.get_database_schema()

        self.assertEqual(
            {
                trigger["name"]
                for trigger in schema["triggers"]
            },
            {
                "trg_annotations_bbox_insert",
                "trg_annotations_bbox_update",
                "trg_images_resize"
            }
        )


    # ==============================================
    # 2. MODELE I RELACJE ORM
    # ==============================================

    def test_09_image_properties(self):

        image = app.Image(
            filename="test.jpg",
            width=1920,
            height=1080
        )

        self.assertEqual(
            image.area,
            2073600
        )

        self.assertEqual(
            image.resolution,
            "1920x1080"
        )

    def test_10_image_annotation_relationship(self):

        annotation = self.first_annotation()

        self.assertEqual(
            annotation.image.id,
            annotation.image_id
        )

        self.assertIn(
            annotation,
            annotation.image.annotations
        )

    def test_11_user_annotation_relationship(self):

        annotation = self.first_annotation()

        self.assertEqual(
            annotation.user.id,
            annotation.user_id
        )

        self.assertIn(
            annotation,
            annotation.user.annotations
        )

    def test_12_label_annotation_relationship(self):

        annotation = self.first_annotation()

        self.assertEqual(
            annotation.label.id,
            annotation.label_id
        )

        self.assertIn(
            annotation,
            annotation.label.annotations
        )

    def test_13_unique_username(self):

        existing = self.session.scalar(
            select(app.User)
        )

        duplicate = app.User(
            username=existing.username,
            email="duplicate@example.com"
        )

        self.session.add(duplicate)

        with self.assertRaises(IntegrityError):

            self.session.flush()

        self.session.rollback()


    # ==============================================
    # 3. BOUNDING BOX I WALIDACJA
    # ==============================================

    def test_14_valid_bbox(self):

        self.assertTrue(
            app.validate_bbox(
                {
                    "x": 120,
                    "y": 80,
                    "width": 200,
                    "height": 150
                },
                640,
                480
            )
        )

    def test_15_bbox_properties(self):

        annotation = app.Annotation(
            bbox={
                "x": 120,
                "y": 80,
                "width": 200,
                "height": 150
            }
        )

        self.assertEqual(
            annotation.bbox_area,
            30000
        )

        self.assertEqual(
            annotation.bbox_right,
            320
        )

        self.assertEqual(
            annotation.bbox_bottom,
            230
        )

    def test_16_missing_bbox_keys(self):

        with self.assertRaises(ValueError):

            app.validate_bbox(
                {
                    "x": 0,
                    "y": 0,
                    "width": 100
                }
            )

    def test_17_invalid_bbox_types(self):

        for value in (True, 1.5, "10", None):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    app.validate_bbox(
                        {
                            "x": value,
                            "y": 0,
                            "width": 10,
                            "height": 10
                        }
                    )

    def test_18_negative_coordinates(self):

        for key in ("x", "y"):

            bbox = {
                "x": 0,
                "y": 0,
                "width": 10,
                "height": 10
            }

            bbox[key] = -1

            with self.subTest(key=key):

                with self.assertRaises(ValueError):

                    app.validate_bbox(bbox)

    def test_19_nonpositive_dimensions(self):

        for key in ("width", "height"):

            for value in (0, -1):

                bbox = {
                    "x": 0,
                    "y": 0,
                    "width": 10,
                    "height": 10
                }

                bbox[key] = value

                with self.subTest(
                    key=key,
                    value=value
                ):

                    with self.assertRaises(ValueError):

                        app.validate_bbox(bbox)

    def test_20_bbox_outside_image(self):

        with self.assertRaises(ValueError):

            app.validate_bbox(
                {
                    "x": 90,
                    "y": 90,
                    "width": 20,
                    "height": 20
                },
                100,
                100
            )

    def test_21_database_rejects_invalid_bbox(self):

        annotation = self.first_annotation()

        invalid = app.Annotation(
            image_id=annotation.image_id,
            user_id=annotation.user_id,
            label_id=annotation.label_id,
            bbox={
                "x": -1,
                "y": 0,
                "width": 10,
                "height": 10
            }
        )

        self.session.add(invalid)

        with self.assertRaises(IntegrityError):

            self.session.flush()

        self.session.rollback()

    def test_22_mutable_json_update(self):

        annotation = self.first_annotation()

        original = dict(annotation.bbox)

        annotation.bbox["x"] = -1

        self.assertTrue(
            self.session.is_modified(annotation)
        )

        with self.assertRaises(IntegrityError):

            self.session.flush()

        self.session.rollback()

        self.assertEqual(
            dict(annotation.bbox),
            original
        )


    # ==============================================
    # 4. GENEROWANIE DATASETU
    # ==============================================

    def test_23_dataset_counts(self):

        self.assertEqual(
            app.get_record_counts(self.session),
            {
                "users": 5,
                "images": 100,
                "labels": 10,
                "annotations": 500
            }
        )

    def test_24_reference_data_deterministic(self):

        self.assertEqual(
            app.build_reference_data(),
            app.build_reference_data()
        )

    def test_25_reference_generator_idempotent(self):

        before = sha256(
            self.database_path.read_bytes()
        ).hexdigest()

        result = app.generate_reference_data()

        self.assertEqual(
            result["status"],
            "already_exists"
        )

        self.assertEqual(
            sha256(
                self.database_path.read_bytes()
            ).hexdigest(),
            before
        )

    def test_26_annotation_generator_idempotent(self):

        before = sha256(
            self.database_path.read_bytes()
        ).hexdigest()

        result = app.generate_annotations()

        self.assertEqual(
            result["status"],
            "already_exists"
        )

        self.assertEqual(
            sha256(
                self.database_path.read_bytes()
            ).hexdigest(),
            before
        )

    def test_27_all_annotations_valid(self):

        annotations = self.session.scalars(
            select(app.Annotation)
        ).all()

        self.assertEqual(
            len(annotations),
            500
        )

        for annotation in annotations:

            with self.subTest(
                annotation_id=annotation.id
            ):

                self.assertTrue(
                    app.validate_bbox(
                        annotation.bbox,
                        annotation.image.width,
                        annotation.image.height
                    )
                )

        self.assertEqual(
            len({a.image_id for a in annotations}),
            100
        )

        self.assertEqual(
            len({a.user_id for a in annotations}),
            5
        )

        self.assertEqual(
            len({a.label_id for a in annotations}),
            10
        )


    # ==============================================
    # 5. WYMAGANE ZAPYTANIA ORM
    # ==============================================

    def test_28_count_annotations_by_id(self):

        image = self.session.scalar(
            select(app.Image).where(
                app.Image.filename == "image_027.jpg"
            )
        )

        self.assertEqual(
            app.count_image_annotations(
                self.session,
                image.id
            ),
            3
        )

    def test_29_count_annotations_by_filename(self):

        self.assertEqual(
            app.count_image_annotations_by_filename(
                self.session,
                "image_027.jpg"
            ),
            3
        )

    def test_30_images_with_cat_label(self):

        images = app.get_images_by_label(
            self.session,
            "cat"
        )

        actual_ids = {
            image.id
            for image in images
        }

        annotations = self.session.scalars(
            select(app.Annotation)
        ).all()

        expected_ids = {
            annotation.image_id
            for annotation in annotations
            if annotation.label.name == "cat"
        }

        self.assertEqual(len(images), 49)

        self.assertEqual(len(actual_ids), 49)

        self.assertEqual(
            actual_ids,
            expected_ids
        )

    def test_31_image_annotation_details(self):

        image = self.session.scalar(
            select(app.Image).where(
                app.Image.filename == "image_027.jpg"
            )
        )

        annotations = app.get_image_annotations(
            self.session,
            image.id
        )

        self.assertEqual(
            len(annotations),
            3
        )

        self.assertEqual(
            app.count_image_annotations(
                self.session,
                image.id
            ),
            len(annotations)
        )


    # ==============================================
    # 6. STATYSTYKI ADNOTACJI
    # ==============================================

    def test_32_user_ranking(self):

        ranking = app.get_user_ranking(
            self.session
        )

        self.assertEqual(
            len(ranking),
            5
        )

        self.assertEqual(
            ranking[0]["username"],
            "annotator_03"
        )

        self.assertEqual(
            ranking[0]["annotation_count"],
            110
        )

        self.assertEqual(
            sum(
                row["annotation_count"]
                for row in ranking
            ),
            500
        )

    def test_33_label_ranking(self):

        ranking = app.get_label_ranking(
            self.session
        )

        self.assertEqual(
            len(ranking),
            10
        )

        self.assertEqual(
            ranking[0]["name"],
            "person"
        )

        self.assertEqual(
            ranking[0]["annotation_count"],
            63
        )

        self.assertEqual(
            sum(
                row["annotation_count"]
                for row in ranking
            ),
            500
        )

    def test_34_image_distribution(self):

        distribution = (
            app.get_annotation_distribution(
                self.session
            )
        )

        self.assertEqual(
            sum(distribution.values()),
            100
        )

        self.assertEqual(
            sum(
                count * images
                for count, images
                in distribution.items()
            ),
            500
        )

        ranking = app.get_image_ranking(
            self.session,
            limit=10
        )

        self.assertEqual(len(ranking), 10)

        self.assertEqual(
            ranking[0]["filename"],
            "image_008.jpg"
        )

        self.assertEqual(
            ranking[0]["annotation_count"],
            10
        )

    def test_35_bbox_statistics(self):

        stats = app.get_bbox_statistics(
            self.session
        )

        self.assertEqual(
            stats["count"],
            500
        )

        self.assertEqual(
            stats["total_area"],
            42783086
        )

        self.assertAlmostEqual(
            stats["mean_area"],
            85566.172,
            places=3
        )

        self.assertAlmostEqual(
            stats["mean_relative_area"],
            6.0315,
            places=4
        )

        annotations = self.session.scalars(
            select(app.Annotation)
        ).all()

        expected_area = sum(
            a.bbox["width"] * a.bbox["height"]
            for a in annotations
        )

        self.assertEqual(
            stats["total_area"],
            expected_area
        )

    def test_36_matrix_and_class_balance(self):

        stats = app.get_annotation_statistics(
            self.session
        )

        matrix = stats["user_label_matrix"]

        self.assertEqual(len(matrix), 5)

        self.assertTrue(
            all(
                len(row) == 10
                for row in matrix.values()
            )
        )

        self.assertEqual(
            sum(
                sum(row.values())
                for row in matrix.values()
            ),
            500
        )

        self.assertEqual(
            stats["mean_per_image"],
            5
        )

        self.assertEqual(
            stats["mean_per_user"],
            100
        )

        self.assertEqual(
            stats["mean_per_label"],
            50
        )

        self.assertEqual(
            stats["class_imbalance_ratio"],
            1.5
        )


    # ==============================================
    # 7. RAPORT MARKDOWN
    # ==============================================

    def test_37_report_content(self):

        report = self.report_path.read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "| RAZEM | 615 |",
            report
        )

        self.assertIn(
            "```mermaid\n",
            report
        )

        self.assertIn(
            "erDiagram",
            report
        )

        self.assertIn(
            "Liczba unikalnych obrazow: **49**",
            report
        )

        self.assertIn(
            "Liczba adnotacji cat: **58**",
            report
        )

        for number in range(1, 18):

            with self.subTest(section=number):

                self.assertIn(
                    f"## {number}. ",
                    report
                )

        self.assertNotIn(r"\n", report)

    def test_38_report_reproducibility(self):

        before = sha256(
            self.database_path.read_bytes()
        ).hexdigest()

        second_path = (
            self.directory / "second_report.md"
        )

        app.generate_report(second_path)

        self.assertEqual(
            self.report_path.read_bytes(),
            second_path.read_bytes()
        )

        self.assertEqual(
            sha256(
                self.database_path.read_bytes()
            ).hexdigest(),
            before
        )


# ==================================================
# 8. TESTY INTEGRACYJNE PROGRAMU GLOWNEGO
# ==================================================

class TestMainProgram(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.temp_directory = TemporaryDirectory()

        cls.addClassCleanup(
            cls.temp_directory.cleanup
        )

        cls.directory = Path(
            cls.temp_directory.name
        )

        cls.script = (
            cls.directory / "zadanie16.py"
        )

        cls.database = (
            cls.directory / "image_annotation.db"
        )

        cls.report = (
            cls.directory / "zadanie16_raport.md"
        )

        shutil.copy2(
            Path(app.__file__).resolve(),
            cls.script
        )

        cls.first_result = cls.run_program()

    @classmethod
    def run_program(cls):

        return subprocess.run(
            [sys.executable, str(cls.script)],
            cwd=cls.directory,
            capture_output=True,
            text=True,
            timeout=120
        )

    def test_39_fresh_installation(self):

        self.assertEqual(
            self.first_result.returncode,
            0,
            self.first_result.stderr
        )

        self.assertIn(
            "IMAGE ANNOTATION DATABASE - SUCCESS",
            self.first_result.stdout
        )

        self.assertTrue(self.database.is_file())

        self.assertTrue(self.report.is_file())

        connection = sqlite3.connect(
            self.database
        )

        try:

            expected = {
                "users": 5,
                "images": 100,
                "labels": 10,
                "annotations": 500
            }

            for table, count in expected.items():

                with self.subTest(table=table):

                    actual = connection.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0]

                    self.assertEqual(
                        actual,
                        count
                    )

            self.assertEqual(
                connection.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0],
                "ok"
            )

            self.assertEqual(
                connection.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall(),
                []
            )

        finally:

            connection.close()

    def test_40_repeated_execution(self):

        self.assertEqual(
            self.first_result.returncode,
            0,
            self.first_result.stderr
        )

        database_before = sha256(
            self.database.read_bytes()
        ).hexdigest()

        report_before = sha256(
            self.report.read_bytes()
        ).hexdigest()

        result = self.run_program()

        self.assertEqual(
            result.returncode,
            0,
            result.stderr
        )

        self.assertEqual(
            sha256(
                self.database.read_bytes()
            ).hexdigest(),
            database_before
        )

        self.assertEqual(
            sha256(
                self.report.read_bytes()
            ).hexdigest(),
            report_before
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
