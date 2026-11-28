# Lekcja 14 - Zadanie 14
# MLflow Tracking Database

import math
from numbers import Real
from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import (
    create_engine,
    event,
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    Float,
    UniqueConstraint,
    CheckConstraint,
    inspect,
    select
)

from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
    relationship,
    validates
)


# ==================================================
# 1. KONFIGURACJA BAZY DANYCH
# ==================================================

DATABASE_PATH = (
    Path(__file__).resolve().parent
    / "mlflow_tracking.db"
)

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

engine = create_engine(
    DATABASE_URL,
    echo=True
)

Base = declarative_base()

SessionLocal = sessionmaker(bind=engine)


@event.listens_for(engine, "connect")
def enable_foreign_keys(
    dbapi_connection,
    connection_record
):

    cursor = dbapi_connection.cursor()

    cursor.execute(
        "PRAGMA foreign_keys=ON"
    )

    cursor.close()






# ==================================================
# FUNKCJE WALIDACYJNE
# ==================================================

VALID_RUN_STATUSES = {
    "RUNNING",
    "FINISHED",
    "FAILED",
    "KILLED"
}


def validate_text(
    value,
    field,
    max_length
):

    if not isinstance(value, str):
        raise ValueError(
            f"{field} musi byc tekstem."
        )

    value = value.strip()

    if not value:
        raise ValueError(
            f"{field} nie moze byc puste."
        )

    if len(value) > max_length:
        raise ValueError(
            f"{field} przekracza "
            f"{max_length} znakow."
        )

    return value


def validate_metric_value(key, value):

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
    ):
        raise ValueError(
            "Metryka musi byc liczba."
        )

    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(
            "Niepoprawna wartosc metryki."
        ) from None

    if not math.isfinite(value):
        raise ValueError(
            "Metryka musi byc skonczona."
        )

    if key in {"mse", "rmse", "mae"}:

        if value < 0:
            raise ValueError(
                f"{key} nie moze byc ujemne."
            )

    if key == "r2" and value > 1:
        raise ValueError(
            "R2 nie moze przekraczac 1."
        )

    return value


def normalize_datetime(value):

    if not isinstance(value, datetime):
        raise ValueError(
            "Wymagany obiekt datetime."
        )

    if value.tzinfo is None:
        return value.replace(
            tzinfo=timezone.utc
        )

    return value.astimezone(
        timezone.utc
    )


# ==================================================
# MODEL EXPERIMENT
# ==================================================

class Experiment(Base):

    __tablename__ = "experiments"

    __table_args__ = (
        CheckConstraint(
            "length(trim(name)) BETWEEN 1 AND 150",
            name="ck_experiments_name"
        ),
    )



    runs = relationship(
        "Run",
        back_populates="experiment",
        cascade="all, delete-orphan"
    )


    id = Column(
        Integer,
        primary_key=True
    )

    name = Column(
        String(150),
        nullable=False,
        unique=True
    )

    description = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )


    @validates("name")
    def validate_name(self, key, value):

        return validate_text(
            value,
            "Nazwa eksperymentu",
            150
        )

    def __repr__(self):
        return (
            f"Experiment(id={self.id}, "
            f"name={self.name!r})"
        )




# ==================================================
# MODEL RUN
# ==================================================

class Run(Base):

    __tablename__ = "runs"

    __table_args__ = (
        CheckConstraint(
            "length(trim(run_name)) "
            "BETWEEN 1 AND 150",
            name="ck_runs_name"
        ),
        CheckConstraint(
            "status IN "
            "('RUNNING', 'FINISHED', "
            "'FAILED', 'KILLED')",
            name="ck_runs_status"
        ),
        CheckConstraint(
            "finished_at IS NULL "
            "OR finished_at >= started_at",
            name="ck_runs_dates"
        ),
    )



    experiment = relationship(
        "Experiment",
        back_populates="runs"
    )

    metrics = relationship(
        "Metric",
        back_populates="run",
        cascade="all, delete-orphan"
    )

    params = relationship(
        "Param",
        back_populates="run",
        cascade="all, delete-orphan"
    )


    id = Column(
        Integer,
        primary_key=True
    )

    experiment_id = Column(
        Integer,
        ForeignKey("experiments.id"),
        nullable=False,
        index=True
    )

    run_name = Column(
        String(150),
        nullable=False
    )

    status = Column(
        String(20),
        nullable=False,
        default="RUNNING"
    )

    started_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    finished_at = Column(
        DateTime(timezone=True),
        nullable=True
    )


    @validates("run_name")
    def validate_run_name(self, key, value):

        return validate_text(
            value,
            "Nazwa uruchomienia",
            150
        )

    @validates("status")
    def validate_status(self, key, value):

        if not isinstance(value, str):
            raise ValueError(
                "Status musi byc tekstem."
            )

        value = value.strip().upper()

        if value not in VALID_RUN_STATUSES:
            raise ValueError(
                "Niepoprawny status Run."
            )

        return value

    @validates("started_at", "finished_at")
    def validate_dates(self, key, value):

        if value is None:

            if key == "finished_at":
                return None

            raise ValueError(
                "Data rozpoczecia jest wymagana."
            )

        value = normalize_datetime(value)

        if (
            key == "finished_at"
            and self.started_at is not None
            and value < normalize_datetime(
                self.started_at
            )
        ):
            raise ValueError(
                "Zakonczenie przed rozpoczeciem."
            )

        if (
            key == "started_at"
            and self.finished_at is not None
            and value > normalize_datetime(
                self.finished_at
            )
        ):
            raise ValueError(
                "Rozpoczecie po zakonczeniu."
            )

        return value

    def __repr__(self):
        return (
            f"Run(id={self.id}, "
            f"experiment_id={self.experiment_id}, "
            f"run_name={self.run_name!r}, "
            f"status={self.status!r})"
        )




# ==================================================
# MODEL METRIC
# ==================================================

class Metric(Base):

    __tablename__ = "metrics"

    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "key",
            "step",
            name="uq_metrics_run_key_step"
        ),
        CheckConstraint(
            "length(trim(key)) BETWEEN 1 AND 100",
            name="ck_metrics_key"
        ),
        CheckConstraint(
            "step >= 0",
            name="ck_metrics_step"
        ),
        CheckConstraint(
            "key NOT IN ('mse', 'rmse', 'mae') "
            "OR value >= 0",
            name="ck_metrics_error_value"
        ),
        CheckConstraint(
            "key != 'r2' OR value <= 1",
            name="ck_metrics_r2"
        ),
        CheckConstraint(
            "value BETWEEN "
            "-1.7976931348623157e308 "
            "AND 1.7976931348623157e308",
            name="ck_metrics_finite"
        ),
    )



    run = relationship(
        "Run",
        back_populates="metrics"
    )


    id = Column(
        Integer,
        primary_key=True
    )

    run_id = Column(
        Integer,
        ForeignKey("runs.id"),
        nullable=False,
        index=True
    )

    key = Column(
        String(100),
        nullable=False
    )

    value = Column(
        Float,
        nullable=False
    )

    step = Column(
        Integer,
        nullable=False,
        default=0
    )

    timestamp = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )


    @validates("key")
    def validate_key(self, key, value):

        value = validate_text(
            value,
            "Nazwa metryki",
            100
        ).lower()

        if self.value is not None:

            validate_metric_value(
                value,
                self.value
            )

        return value

    @validates("value")
    def validate_value(self, key, value):

        return validate_metric_value(
            self.key,
            value
        )

    @validates("step")
    def validate_step(self, key, value):

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(
                "Step musi byc liczba "
                "calkowita nieujemna."
            )

        return value

    def __repr__(self):
        return (
            f"Metric(id={self.id}, "
            f"run_id={self.run_id}, "
            f"key={self.key!r}, "
            f"value={self.value}, "
            f"step={self.step})"
        )




# ==================================================
# MODEL PARAM
# ==================================================

class Param(Base):

    __tablename__ = "params"


    run = relationship(
        "Run",
        back_populates="params"
    )


    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "key",
            name="uq_params_run_key"
        ),
        CheckConstraint(
            "length(trim(key)) BETWEEN 1 AND 100",
            name="ck_params_key"
        ),
        CheckConstraint(
            "length(value) <= 500",
            name="ck_params_value"
        ),
    )

    id = Column(
        Integer,
        primary_key=True
    )

    run_id = Column(
        Integer,
        ForeignKey("runs.id"),
        nullable=False,
        index=True
    )

    key = Column(
        String(100),
        nullable=False
    )

    value = Column(
        String(500),
        nullable=False
    )


    @validates("key")
    def validate_key(self, key, value):

        return validate_text(
            value,
            "Nazwa parametru",
            100
        )

    @validates("value")
    def validate_value(self, key, value):

        if not isinstance(value, str):
            raise ValueError(
                "Wartosc parametru "
                "musi byc tekstem."
            )

        if len(value) > 500:
            raise ValueError(
                "Parametr przekracza 500 znakow."
            )

        return value

    def __repr__(self):
        return (
            f"Param(id={self.id}, "
            f"run_id={self.run_id}, "
            f"key={self.key!r}, "
            f"value={self.value!r})"
        )




# ==================================================
# INICJALIZACJA BAZY DANYCH
# ==================================================

def init_db():

    Base.metadata.create_all(
        bind=engine
    )

    inspector = inspect(engine)

    tables = sorted(
        inspector.get_table_names()
    )

    print("\nSchemat bazy danych utworzony.")
    print(f"Liczba tabel: {len(tables)}")

    for table_name in tables:

        columns = inspector.get_columns(
            table_name
        )

        print(
            f"  {table_name:<20} "
            f"Kolumny: {len(columns)}"
        )

    return tables




# ==================================================
# API MLFLOW TRACKING
# ==================================================

def create_experiment(
    session,
    name,
    description=None
):

    name = validate_text(
        name,
        "Nazwa eksperymentu",
        150
    )

    existing = session.scalar(
        select(Experiment).where(
            Experiment.name == name
        )
    )

    if existing is not None:
        return existing

    experiment = Experiment(
        name=name,
        description=description
    )

    session.add(experiment)
    session.flush()

    return experiment


def get_experiment(session, experiment_id):

    experiment = session.get(
        Experiment,
        experiment_id
    )

    if experiment is None:
        raise ValueError(
            f"Eksperyment {experiment_id} "
            f"nie istnieje."
        )

    return experiment


def start_run(
    session,
    experiment_id,
    run_name
):

    run_name = validate_text(
        run_name,
        "Nazwa Run",
        150
    )

    experiment = get_experiment(
        session,
        experiment_id
    )

    run = Run(
        experiment=experiment,
        run_name=run_name,
        status="RUNNING",
        started_at=datetime.now(timezone.utc)
    )

    session.add(run)
    session.flush()

    return run


def get_run(session, run_id):

    run = session.get(
        Run,
        run_id
    )

    if run is None:
        raise ValueError(
            f"Run {run_id} nie istnieje."
        )

    return run


def require_running_run(session, run_id):

    run = get_run(session, run_id)

    if run.status != "RUNNING":
        raise ValueError(
            f"Run {run_id} nie jest aktywny. "
            f"Status: {run.status}"
        )

    return run


def log_param(
    session,
    run_id,
    key,
    value
):

    run = require_running_run(
        session,
        run_id
    )

    key = validate_text(
        key,
        "Nazwa parametru",
        100
    )

    value = str(value)

    if len(value) > 500:
        raise ValueError(
            "Parametr przekracza 500 znakow."
        )

    existing = session.scalar(
        select(Param).where(
            Param.run_id == run_id,
            Param.key == key
        )
    )

    if existing is not None:

        if existing.value != value:
            raise ValueError(
                f"Parametr {key} zostal juz "
                f"zarejestrowany z inna wartoscia."
            )

        return existing

    param = Param(
        run=run,
        key=key,
        value=value
    )

    session.add(param)
    session.flush()

    return param


def log_metric(
    session,
    run_id,
    key,
    value,
    step=0
):

    run = require_running_run(
        session,
        run_id
    )

    key = validate_text(
        key,
        "Nazwa metryki",
        100
    ).lower()

    value = validate_metric_value(
        key,
        value
    )

    if (
        isinstance(step, bool)
        or not isinstance(step, int)
        or step < 0
    ):
        raise ValueError(
            "Step musi byc liczba "
            "calkowita nieujemna."
        )

    existing = session.scalar(
        select(Metric).where(
            Metric.run_id == run_id,
            Metric.key == key,
            Metric.step == step
        )
    )

    if existing is not None:

        if existing.value != value:
            raise ValueError(
                f"Metryka {key} w kroku {step} "
                f"zostala juz zarejestrowana "
                f"z inna wartoscia."
            )

        return existing

    metric = Metric(
        run=run,
        key=key,
        value=value,
        step=step,
        timestamp=datetime.now(timezone.utc)
    )

    session.add(metric)
    session.flush()

    return metric


def end_run(
    session,
    run_id,
    status="FINISHED"
):

    run = require_running_run(
        session,
        run_id
    )

    if not isinstance(status, str):
        raise ValueError(
            "Status musi byc tekstem."
        )

    status = status.strip().upper()

    if status not in {
        "FINISHED",
        "FAILED",
        "KILLED"
    }:
        raise ValueError(
            "Niepoprawny status koncowy."
        )

    run.finished_at = datetime.now(
        timezone.utc
    )

    run.status = status

    session.flush()

    return run




# ==================================================
# GENEROWANIE DANYCH PRZYKLADOWYCH
# ==================================================

def seed_demo_data():

    from math import sqrt
    from sqlalchemy import func

    experiments_data = [
        {
            "name": "House Price Prediction",
            "description": (
                "Symulacja predykcji cen nieruchomosci."
            ),
            "variance": 10000.0,
            "mse": [
                2800.0, 2100.0, 2350.0,
                1820.0, 1250.0, 1380.0
            ]
        },
        {
            "name": "Sales Forecasting",
            "description": (
                "Symulacja prognozowania sprzedazy."
            ),
            "variance": 5000.0,
            "mse": [
                950.0, 820.0, 870.0,
                690.0, 540.0, 480.0
            ]
        },
        {
            "name": "Energy Consumption Prediction",
            "description": (
                "Symulacja prognozowania zuzycia energii."
            ),
            "variance": 2000.0,
            "mse": [
                420.0, 350.0, 380.0,
                290.0, 180.0, 210.0
            ]
        }
    ]

    models_data = [
        (
            "Linear Regression",
            "LinearRegression",
            {
                "fit_intercept": True,
                "positive": False
            }
        ),
        (
            "Ridge Regression",
            "Ridge",
            {
                "alpha": 1.0,
                "solver": "auto"
            }
        ),
        (
            "Lasso Regression",
            "Lasso",
            {
                "alpha": 0.1,
                "max_iter": 1000
            }
        ),
        (
            "Decision Tree",
            "DecisionTreeRegressor",
            {
                "max_depth": 10,
                "min_samples_split": 4
            }
        ),
        (
            "Random Forest",
            "RandomForestRegressor",
            {
                "n_estimators": 100,
                "max_depth": 10
            }
        ),
        (
            "Gradient Boosting",
            "GradientBoostingRegressor",
            {
                "n_estimators": 150,
                "learning_rate": 0.05
            }
        )
    ]

    expected_counts = {
        "experiments": 3,
        "runs": 18,
        "metrics": 72,
        "params": 90
    }

    def get_counts(session):

        return {
            model.__tablename__: session.scalar(
                select(func.count())
                .select_from(model)
            )
            for model in (
                Experiment,
                Run,
                Metric,
                Param
            )
        }

    with SessionLocal.begin() as session:

        counts = get_counts(session)

        if counts == expected_counts:

            print(
                "Baza zawiera juz docelowa "
                "liczbe rekordow."
            )

            print(
                "Pominieto generowanie danych."
            )

            return counts

        if any(counts.values()):

            raise RuntimeError(
                "Baza nie jest pusta i nie ma "
                "oczekiwanej liczby rekordow. "
                "Generowanie przerwane."
            )

        print("\nGENEROWANIE DANYCH MLFLOW")
        print("=" * 70)

        for experiment_data in experiments_data:

            experiment = create_experiment(
                session,
                experiment_data["name"],
                experiment_data["description"]
            )

            print(
                f"\nEksperyment: {experiment.name}"
            )

            print("-" * 70)

            for index, (
                run_name,
                model_name,
                model_params
            ) in enumerate(models_data):

                run = start_run(
                    session,
                    experiment.id,
                    run_name
                )

                parameters = {
                    "model": model_name,
                    "random_state": 42,
                    "test_size": 0.2,
                    **model_params
                }

                for key, value in parameters.items():

                    log_param(
                        session,
                        run.id,
                        key,
                        value
                    )

                mse = experiment_data["mse"][index]

                rmse = sqrt(mse)

                mae = rmse * 0.8

                r2 = (
                    1.0
                    - mse / experiment_data["variance"]
                )

                metrics = {
                    "mse": mse,
                    "rmse": rmse,
                    "mae": mae,
                    "r2": r2
                }

                for key, value in metrics.items():

                    log_metric(
                        session,
                        run.id,
                        key,
                        value,
                        step=0
                    )

                end_run(
                    session,
                    run.id
                )

                print(
                    f"{run.run_name:<25} "
                    f"MSE: {mse:>8.2f} "
                    f"R2: {r2:.4f} "
                    f"{run.status}"
                )

        counts = get_counts(session)

        if counts != expected_counts:

            raise RuntimeError(
                f"Niepoprawna liczba rekordow: "
                f"{counts}"
            )

    print("\nDane zapisane w bazie (COMMIT).")

    print("\nPODSUMOWANIE")
    print("-" * 70)

    for table_name, count in counts.items():

        print(
            f"{table_name:<20}: {count}"
        )

    print(
        f"Lacznie: {sum(counts.values())} rekordow"
    )

    return counts




# ==================================================
# RANKING MODELI ML
# ==================================================

def get_run_ranking(
    session,
    experiment_id,
    metric="mse",
    direction=None,
    limit=None
):

    get_experiment(
        session,
        experiment_id
    )

    metric = validate_text(
        metric,
        "Nazwa metryki",
        100
    ).lower()

    if direction is None:

        if metric in {"mse", "rmse", "mae"}:
            direction = "min"

        elif metric == "r2":
            direction = "max"

        else:
            raise ValueError(
                "Dla niestandardowej metryki "
                "podaj direction='min' lub 'max'."
            )

    if direction not in {"min", "max"}:
        raise ValueError(
            "Direction musi wynosic min lub max."
        )

    if limit is not None:

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise ValueError(
                "Limit musi byc dodatnia "
                "liczba calkowita."
            )

    latest_step = (
        select(Metric.step)
        .where(
            Metric.run_id == Run.id,
            Metric.key == metric
        )
        .order_by(Metric.step.desc())
        .limit(1)
        .correlate(Run)
        .scalar_subquery()
    )

    order = (
        Metric.value.asc()
        if direction == "min"
        else Metric.value.desc()
    )

    statement = (
        select(
            Run,
            Metric.value.label("metric_value"),
            Metric.step.label("metric_step")
        )
        .join(Run.metrics)
        .where(
            Run.experiment_id == experiment_id,
            Run.status == "FINISHED",
            Metric.key == metric,
            Metric.step == latest_step
        )
        .order_by(
            order,
            Run.id.asc()
        )
    )

    if limit is not None:
        statement = statement.limit(limit)

    rows = session.execute(
        statement
    ).all()

    return [
        {
            "rank": rank,
            "run": row[0],
            "metric": metric,
            "value": row.metric_value,
            "step": row.metric_step
        }
        for rank, row in enumerate(
            rows,
            start=1
        )
    ]


def get_best_run(
    session,
    experiment_id,
    metric="mse",
    direction=None
):

    ranking = get_run_ranking(
        session,
        experiment_id,
        metric=metric,
        direction=direction,
        limit=1
    )

    return ranking[0] if ranking else None


def print_run_ranking(
    session,
    experiment_id,
    metric="mse",
    direction=None,
    limit=None
):

    experiment = get_experiment(
        session,
        experiment_id
    )

    ranking = get_run_ranking(
        session,
        experiment_id,
        metric=metric,
        direction=direction,
        limit=limit
    )

    print(f"\nEksperyment: {experiment.name}")
    print(f"Metryka: {metric.strip().upper()}")
    print("-" * 70)

    print(
        f"{'Rank':<7}"
        f"{'Run ID':<9}"
        f"{'Model':<27}"
        f"{'Wartosc':>12}"
        f"{'Step':>7}"
    )

    for item in ranking:

        run = item["run"]

        print(
            f"{item['rank']:<7}"
            f"{run.id:<9}"
            f"{run.run_name:<27}"
            f"{item['value']:>12.4f}"
            f"{item['step']:>7}"
        )

    if ranking:

        best = ranking[0]

        print(
            f"\nNajlepszy Run: "
            f"{best['run'].run_name}"
        )

        print(
            f"{best['metric'].upper()}: "
            f"{best['value']:.4f}"
        )

    else:

        print("Brak zakonczonych runs z ta metryka.")

    return ranking


# ==================================================
# 2. PROGRAM GLOWNY
# ==================================================

if __name__ == "__main__":

    print("=" * 70)
    print("ZADANIE 14 - MLFLOW TRACKING DATABASE")
    print("=" * 70)

    print(f"\nBaza danych: {DATABASE_PATH}")

    print(f"Connection string: {DATABASE_URL}")

    print(f"Dialekt: {engine.dialect.name}")

    with engine.connect() as connection:

        foreign_keys = connection.exec_driver_sql(
            "PRAGMA foreign_keys"
        ).scalar()

        print(
            f"Klucze obce aktywne: "
            f"{foreign_keys == 1}"
        )

    print(
        f"Baza danych istnieje: "
        f"{DATABASE_PATH.exists()}"
    )

    init_db()


    engine.echo = False

    seed_demo_data()

    with SessionLocal() as session:

        experiments = session.scalars(
            select(Experiment)
            .order_by(Experiment.id)
        ).all()

        print("\n" + "=" * 70)
        print("RANKING MODELI WEDLUG MSE")
        print("=" * 70)

        for experiment in experiments:

            print_run_ranking(
                session,
                experiment.id,
                metric="mse"
            )

    engine.dispose()


    print(
        "\nKonfiguracja zakonczona pomyslnie."
    )
