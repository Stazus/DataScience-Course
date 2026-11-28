"""
Lekcja 14 - Zadanie 14
Automatyczne testy MLflow Tracking Database.

Testy wykorzystuja izolowana baze SQLite w pamieci.
"""

import math
import unittest
import warnings

from unittest.mock import patch

from sqlalchemy import (
    create_engine,
    event,
    select,
    func,
    inspect
)

from sqlalchemy.exc import (
    IntegrityError,
    SAWarning
)

from sqlalchemy.orm import sessionmaker

import zadanie14 as app


class TestMLflowTracking(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = create_engine(
            "sqlite:///:memory:",
            echo=False
        )

        cls.addClassCleanup(
            cls.engine.dispose
        )

        @event.listens_for(
            cls.engine, "connect"
        )
        def enable_foreign_keys(
            dbapi_connection,
            connection_record
        ):

            cursor = dbapi_connection.cursor()
            cursor.execute(
                "PRAGMA foreign_keys=ON"
            )
            cursor.close()

        cls.Session = sessionmaker(
            bind=cls.engine
        )

        engine_patch = patch.object(
            app, "engine", cls.engine
        )

        session_patch = patch.object(
            app, "SessionLocal", cls.Session
        )

        engine_patch.start()
        cls.addClassCleanup(
            engine_patch.stop
        )

        session_patch.start()
        cls.addClassCleanup(
            session_patch.stop
        )

        warning_context = (
            warnings.catch_warnings()
        )

        warning_context.__enter__()

        cls.addClassCleanup(
            warning_context.__exit__,
            None, None, None
        )

        warnings.simplefilter(
            "error", SAWarning
        )

        app.init_db()
        app.seed_demo_data()

    def setUp(self):

        self.session = self.Session()

        self.addCleanup(
            self.session.close
        )

        self.addCleanup(
            self.session.rollback
        )

    def get_counts(self):

        return {
            model.__tablename__:
                self.session.scalar(
                    select(func.count())
                    .select_from(model)
                )
            for model in (
                app.Experiment,
                app.Run,
                app.Metric,
                app.Param
            )
        }

    def get_experiment(self, name):

        return self.session.scalar(
            select(app.Experiment)
            .where(
                app.Experiment.name == name
            )
        )

    def create_test_run(self):

        experiment = app.create_experiment(
            self.session,
            "Unit Test Experiment"
        )

        return app.start_run(
            self.session,
            experiment.id,
            "Unit Test Run"
        )

    # ==================================================
    # SCHEMAT I DANE
    # ==================================================

    def test_01_schema(self):

        tables = inspect(
            self.engine
        ).get_table_names()

        self.assertEqual(
            set(tables),
            {
                "experiments",
                "runs",
                "metrics",
                "params"
            }
        )

    def test_02_foreign_keys_enabled(self):

        result = (
            self.session.connection()
            .exec_driver_sql(
                "PRAGMA foreign_keys"
            )
            .scalar()
        )

        self.assertEqual(result, 1)

    def test_03_demo_counts(self):

        self.assertEqual(
            self.get_counts(),
            {
                "experiments": 3,
                "runs": 18,
                "metrics": 72,
                "params": 90
            }
        )

    def test_04_experiment_names(self):

        names = set(
            self.session.scalars(
                select(app.Experiment.name)
            ).all()
        )

        self.assertEqual(
            names,
            {
                "House Price Prediction",
                "Sales Forecasting",
                "Energy Consumption Prediction"
            }
        )

    def test_05_experiment_runs(self):

        experiments = (
            self.session.scalars(
                select(app.Experiment)
            ).all()
        )

        for experiment in experiments:

            with self.subTest(
                experiment=experiment.name
            ):

                self.assertEqual(
                    len(experiment.runs), 6
                )

                for run in experiment.runs:

                    self.assertIs(
                        run.experiment,
                        experiment
                    )

    def test_06_run_relationships(self):

        runs = self.session.scalars(
            select(app.Run)
        ).all()

        for run in runs:

            with self.subTest(run=run.id):

                self.assertEqual(
                    len(run.metrics), 4
                )

                self.assertEqual(
                    len(run.params), 5
                )

                for metric in run.metrics:

                    self.assertIs(
                        metric.run, run
                    )

                for param in run.params:

                    self.assertIs(
                        param.run, run
                    )

    def test_07_demo_metrics(self):

        runs = self.session.scalars(
            select(app.Run)
        ).all()

        for run in runs:

            with self.subTest(run=run.id):

                metrics = {
                    metric.key: metric.value
                    for metric in run.metrics
                }

                self.assertEqual(
                    set(metrics),
                    {"mse", "rmse", "mae", "r2"}
                )

                self.assertAlmostEqual(
                    metrics["rmse"],
                    math.sqrt(metrics["mse"])
                )

                self.assertLessEqual(
                    metrics["mae"],
                    metrics["rmse"]
                )

                self.assertLessEqual(
                    metrics["r2"], 1
                )

    def test_08_demo_statuses(self):

        runs = self.session.scalars(
            select(app.Run)
        ).all()

        for run in runs:

            self.assertEqual(
                run.status, "FINISHED"
            )

            self.assertIsNotNone(
                run.finished_at
            )

            self.assertGreaterEqual(
                app.normalize_datetime(
                    run.finished_at
                ),
                app.normalize_datetime(
                    run.started_at
                )
            )

    def test_09_seed_idempotency(self):

        before = self.get_counts()

        result = app.seed_demo_data()

        self.assertEqual(
            result, before
        )

        self.assertEqual(
            self.get_counts(), before
        )

    # ==================================================
    # API
    # ==================================================

    def test_10_create_experiment(self):

        experiment = app.create_experiment(
            self.session,
            "New Experiment",
            "Test description"
        )

        self.assertIsNotNone(
            experiment.id
        )

        self.assertEqual(
            experiment.name,
            "New Experiment"
        )

    def test_11_start_run(self):

        run = self.create_test_run()

        self.assertIsNotNone(run.id)

        self.assertEqual(
            run.status, "RUNNING"
        )

        self.assertIsNone(
            run.finished_at
        )

    def test_12_log_param(self):

        run = self.create_test_run()

        app.log_param(
            self.session,
            run.id,
            "n_estimators",
            100
        )

        param = self.session.scalar(
            select(app.Param)
            .where(
                app.Param.run_id == run.id,
                app.Param.key == "n_estimators"
            )
        )

        self.assertIsNotNone(param)

        self.assertEqual(
            param.value, "100"
        )

    def test_13_log_metric(self):

        run = self.create_test_run()

        app.log_metric(
            self.session,
            run.id,
            " MSE ",
            1250,
            step=2
        )

        metric = self.session.scalar(
            select(app.Metric)
            .where(
                app.Metric.run_id == run.id
            )
        )

        self.assertEqual(
            metric.key, "mse"
        )

        self.assertEqual(
            metric.value, 1250
        )

        self.assertEqual(
            metric.step, 2
        )

    def test_14_end_run(self):

        run = self.create_test_run()

        app.end_run(
            self.session,
            run.id
        )

        self.assertEqual(
            run.status, "FINISHED"
        )

        self.assertIsNotNone(
            run.finished_at
        )

    def test_15_failed_run(self):

        run = self.create_test_run()

        app.end_run(
            self.session,
            run.id,
            "FAILED"
        )

        self.assertEqual(
            run.status, "FAILED"
        )

    # ==================================================
    # WALIDACJA
    # ==================================================

    def test_16_invalid_experiment_name(self):

        with self.assertRaises(ValueError):

            app.Experiment(name="   ")

    def test_17_invalid_run_status(self):

        with self.assertRaises(ValueError):

            app.Run(status="UNKNOWN")

    def test_18_invalid_metric_values(self):

        for value in [
            -1,
            float("inf"),
            float("nan"),
            True
        ]:

            with self.subTest(value=value):

                with self.assertRaises(
                    ValueError
                ):

                    app.Metric(
                        key="mse",
                        value=value
                    )

    def test_19_invalid_r2(self):

        with self.assertRaises(ValueError):

            app.Metric(
                key="r2",
                value=1.1
            )

    def test_20_invalid_step(self):

        for step in [-1, 1.5, True]:

            with self.subTest(step=step):

                with self.assertRaises(
                    ValueError
                ):

                    app.Metric(
                        key="mse",
                        value=10,
                        step=step
                    )

    def test_21_invalid_param_length(self):

        with self.assertRaises(ValueError):

            app.Param(
                key="model",
                value="x" * 501
            )

    def test_22_database_unique_param(self):

        run = self.create_test_run()

        app.log_param(
            self.session,
            run.id,
            "alpha",
            1.0
        )

        with self.assertRaises(
            IntegrityError
        ):

            with self.session.begin_nested():

                self.session.add(
                    app.Param(
                        run_id=run.id,
                        key="alpha",
                        value="2.0"
                    )
                )

                self.session.flush()

    def test_23_database_foreign_key(self):

        with self.assertRaises(
            IntegrityError
        ):

            with self.session.begin_nested():

                self.session.add(
                    app.Run(
                        experiment_id=-999,
                        run_name="Invalid FK"
                    )
                )

                self.session.flush()

    # ==================================================
    # RANKING
    # ==================================================

    def test_24_best_mse(self):

        expected = {
            "House Price Prediction":
                ("Random Forest", 1250),
            "Sales Forecasting":
                ("Gradient Boosting", 480),
            "Energy Consumption Prediction":
                ("Random Forest", 180)
        }

        for name, result in expected.items():

            with self.subTest(
                experiment=name
            ):

                experiment = (
                    self.get_experiment(name)
                )

                best = app.get_best_run(
                    self.session,
                    experiment.id,
                    "mse"
                )

                self.assertEqual(
                    best["run"].run_name,
                    result[0]
                )

                self.assertEqual(
                    best["value"],
                    result[1]
                )

    def test_25_best_r2(self):

        experiment = self.get_experiment(
            "House Price Prediction"
        )

        best = app.get_best_run(
            self.session,
            experiment.id,
            "r2"
        )

        self.assertEqual(
            best["run"].run_name,
            "Random Forest"
        )

        self.assertAlmostEqual(
            best["value"], 0.875
        )

    def test_26_ranking_limit(self):

        experiment = self.get_experiment(
            "House Price Prediction"
        )

        ranking = app.get_run_ranking(
            self.session,
            experiment.id,
            "mse",
            limit=3
        )

        self.assertEqual(
            [item["value"] for item in ranking],
            [1250, 1380, 1820]
        )

    def test_27_latest_metric_step(self):

        run = self.create_test_run()

        app.log_metric(
            self.session,
            run.id,
            "mse",
            10,
            step=0
        )

        app.log_metric(
            self.session,
            run.id,
            "mse",
            100,
            step=2
        )

        app.log_metric(
            self.session,
            run.id,
            "mse",
            50,
            step=1
        )

        app.end_run(
            self.session,
            run.id
        )

        best = app.get_best_run(
            self.session,
            run.experiment_id
        )

        self.assertEqual(
            best["step"], 2
        )

        self.assertEqual(
            best["value"], 100
        )

    def test_28_excluded_statuses(self):

        run = self.create_test_run()

        app.log_metric(
            self.session,
            run.id,
            "mse",
            1
        )

        self.assertIsNone(
            app.get_best_run(
                self.session,
                run.experiment_id
            )
        )

        app.end_run(
            self.session,
            run.id,
            "FAILED"
        )

        self.assertIsNone(
            app.get_best_run(
                self.session,
                run.experiment_id
            )
        )

    def test_29_empty_ranking(self):

        experiment = app.create_experiment(
            self.session,
            "Empty Experiment"
        )

        self.assertEqual(
            app.get_run_ranking(
                self.session,
                experiment.id
            ),
            []
        )

        self.assertIsNone(
            app.get_best_run(
                self.session,
                experiment.id
            )
        )

    def test_30_invalid_ranking_limit(self):

        experiment = self.get_experiment(
            "House Price Prediction"
        )

        for limit in [0, -1, True, 1.5]:

            with self.subTest(limit=limit):

                with self.assertRaises(
                    ValueError
                ):

                    app.get_run_ranking(
                        self.session,
                        experiment.id,
                        limit=limit
                    )

    # ==================================================
    # CASCADE DELETE I INTEGRALNOSC
    # ==================================================

    def test_31_cascade_delete_run(self):

        run = self.session.scalar(
            select(app.Run)
            .order_by(app.Run.id)
        )

        self.session.delete(run)
        self.session.flush()

        self.assertEqual(
            self.get_counts(),
            {
                "experiments": 3,
                "runs": 17,
                "metrics": 68,
                "params": 85
            }
        )

    def test_32_cascade_delete_experiment(self):

        experiment = (
            self.get_experiment(
                "House Price Prediction"
            )
        )

        self.session.delete(experiment)
        self.session.flush()

        self.assertEqual(
            self.get_counts(),
            {
                "experiments": 2,
                "runs": 12,
                "metrics": 48,
                "params": 60
            }
        )

    def test_33_database_integrity(self):

        connection = (
            self.session.connection()
        )

        self.assertEqual(
            connection.exec_driver_sql(
                "PRAGMA integrity_check"
            ).scalar(),
            "ok"
        )

        self.assertEqual(
            connection.exec_driver_sql(
                "PRAGMA foreign_key_check"
            ).fetchall(),
            []
        )

    def test_34_final_demo_counts(self):

        self.assertEqual(
            self.get_counts(),
            {
                "experiments": 3,
                "runs": 18,
                "metrics": 72,
                "params": 90
            }
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
