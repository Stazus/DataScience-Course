"""
Lekcja 14 - Zadanie 15
Optymalizacja typow danych.

Porownanie trzech modeli przechowywania
1 000 000 transakcji w bazach SQLite.
"""

import sys
from decimal import Decimal, InvalidOperation
from enum import Enum, IntEnum
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import (
    create_engine,
    Column,
    String,
    Float,
    Numeric,
    Integer,
    Enum as SAEnum,
    CheckConstraint
)
from sqlalchemy.types import TypeDecorator, LargeBinary
from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
    validates
)


# ==================================================
# 1. KONFIGURACJA
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RECORD_COUNT = 1_000_000

BATCH_SIZE = 10_000

RANDOM_SEED = 42

DATABASE_PATHS = {
    "original": (
        BASE_DIR / "transactions_original.db"
    ),
    "optimized": (
        BASE_DIR / "transactions_optimized.db"
    ),
    "compact": (
        BASE_DIR / "transactions_compact.db"
    )
}

DATABASE_URLS = {
    name: f"sqlite:///{path}"
    for name, path in DATABASE_PATHS.items()
}


# ==================================================
# 2. SILNIKI SQLALCHEMY
# ==================================================

engines = {
    name: create_engine(
        url,
        echo=False
    )
    for name, url in DATABASE_URLS.items()
}

original_engine = engines["original"]

optimized_engine = engines["optimized"]

compact_engine = engines["compact"]


# ==================================================
# 3. ODDZIELNE MODELE DEKLARATYWNE
# ==================================================

OriginalBase = declarative_base()

OptimizedBase = declarative_base()

CompactBase = declarative_base()


# ==================================================
# 4. FABRYKI SESJI
# ==================================================

OriginalSession = sessionmaker(
    bind=original_engine
)

OptimizedSession = sessionmaker(
    bind=optimized_engine
)

CompactSession = sessionmaker(
    bind=compact_engine
)






# ==================================================
# WLASNY TYP DANYCH - BINARY UUID
# ==================================================

class BinaryUUID(TypeDecorator):

    """UUID przechowywany jako 16 bajtow."""

    impl = LargeBinary(16)

    cache_ok = True

    @property
    def python_type(self):

        return UUID

    def process_bind_param(self, value, dialect):

        if value is None:

            return None

        if isinstance(value, UUID):

            return value.bytes

        if isinstance(value, str):

            return UUID(value).bytes

        if isinstance(value, bytes):

            if len(value) != 16:

                raise ValueError(
                    "Binarny UUID musi miec 16 bajtow."
                )

            return value

        raise TypeError(
            "UUID musi byc obiektem UUID, "
            "tekstem lub 16 bajtami."
        )

    def process_result_value(self, value, dialect):

        if value is None:

            return None

        return UUID(bytes=value)




# ==================================================
# KONFIGURACJA KWOT TRANSAKCJI
# ==================================================

MIN_AMOUNT = Decimal("0.00")

MAX_AMOUNT = Decimal("10000.00")

CENT = Decimal("0.01")

MAX_AMOUNT_CENTS = 1_000_000


# ==================================================
# WALIDACJA I KONWERSJA KWOT
# ==================================================

def normalize_amount(value):

    if isinstance(value, bool):

        raise TypeError(
            "Boolean nie jest poprawna kwota."
        )

    if not isinstance(
        value,
        (Decimal, int, float, str)
    ):

        raise TypeError(
            "Nieobslugiwany typ kwoty."
        )

    try:

        amount = Decimal(str(value))

    except InvalidOperation as error:

        raise ValueError(
            "Niepoprawna kwota."
        ) from error

    if not amount.is_finite():

        raise ValueError(
            "Kwota musi byc liczba skonczona."
        )

    if not MIN_AMOUNT <= amount <= MAX_AMOUNT:

        raise ValueError(
            "Kwota musi nalezec do zakresu "
            "0 - 10000."
        )

    normalized = amount.quantize(CENT)

    if normalized != amount:

        raise ValueError(
            "Kwota moze miec maksymalnie "
            "dwa miejsca po przecinku."
        )

    return normalized


def amount_to_cents(value):

    amount = normalize_amount(value)

    return int(amount * 100)


def cents_to_amount(value):

    if isinstance(value, bool):

        raise TypeError(
            "Boolean nie jest liczba groszy."
        )

    if not isinstance(value, int):

        raise TypeError(
            "Liczba groszy musi byc Integer."
        )

    if not 0 <= value <= MAX_AMOUNT_CENTS:

        raise ValueError(
            "Liczba groszy poza zakresem."
        )

    return (
        Decimal(value) / 100
    ).quantize(CENT)


# ==================================================
# WLASNY TYP DANYCH - MONEY CENTS
# ==================================================

class MoneyCents(TypeDecorator):

    """Kwota Decimal zapisywana jako Integer."""

    impl = Integer

    cache_ok = True

    @property
    def python_type(self):

        return Decimal

    def process_bind_param(self, value, dialect):

        if value is None:

            return None

        return amount_to_cents(value)

    def process_result_value(self, value, dialect):

        if value is None:

            return None

        return cents_to_amount(value)




# ==================================================
# ENUM - STATUSY TRANSAKCJI
# ==================================================

class TransactionStatus(str, Enum):

    PENDING = "pending"

    COMPLETED = "completed"

    FAILED = "failed"


class TransactionStatusCode(IntEnum):

    PENDING = 1

    COMPLETED = 2

    FAILED = 3


# ==================================================
# WALIDACJA I KONWERSJA STATUSOW
# ==================================================

def normalize_status(value):

    if isinstance(value, TransactionStatus):

        return value

    if not isinstance(value, str):

        raise TypeError(
            "Status musi byc tekstem lub Enum."
        )

    try:

        return TransactionStatus(value)

    except ValueError as error:

        raise ValueError(
            f"Niepoprawny status: {value!r}"
        ) from error


def status_to_code(value):

    status = normalize_status(value)

    return int(
        TransactionStatusCode[status.name]
    )


def code_to_status(value):

    if isinstance(value, bool):

        raise TypeError(
            "Boolean nie jest kodem statusu."
        )

    if not isinstance(value, int):

        raise TypeError(
            "Kod statusu musi byc Integer."
        )

    try:

        code = TransactionStatusCode(value)

    except ValueError as error:

        raise ValueError(
            f"Niepoprawny kod statusu: {value}"
        ) from error

    return TransactionStatus[code.name]


# ==================================================
# SQLALCHEMY ENUM
# ==================================================

def create_status_enum():

    return SAEnum(
        TransactionStatus,
        values_callable=lambda enum_class: [
            member.value
            for member in enum_class
        ],
        native_enum=False,
        create_constraint=True,
        validate_strings=True,
        name="transaction_status"
    )


# ==================================================
# WLASNY TYP DANYCH - STATUS CODE
# ==================================================

class StatusCode(TypeDecorator):

    """Status Enum przechowywany jako Integer."""

    impl = Integer

    cache_ok = True

    @property
    def python_type(self):

        return TransactionStatus

    def process_bind_param(self, value, dialect):

        if value is None:

            return None

        if isinstance(value, bool):

            raise TypeError(
                "Boolean nie jest kodem statusu."
            )

        if isinstance(value, int):

            return status_to_code(
                code_to_status(value)
            )

        return status_to_code(value)

    def process_result_value(self, value, dialect):

        if value is None:

            return None

        return code_to_status(value)




# ==================================================
# WALIDACJA UUID TRANSAKCJI
# ==================================================

def validate_transaction_uuid(value):

    if isinstance(value, UUID):

        return value

    if isinstance(value, str):

        try:

            return UUID(value)

        except ValueError as error:

            raise ValueError(
                f"Niepoprawny UUID: {value!r}"
            ) from error

    raise TypeError(
        "Identyfikator musi byc UUID lub String."
    )


# ==================================================
# ORYGINALNY MODEL TRANSAKCJI
# ==================================================

class TransactionOriginal(OriginalBase):

    __tablename__ = "transactions"

    __table_args__ = (
        CheckConstraint(
            "typeof(id) = 'text' AND length(id) = 36",
            name='ck_original_uuid'
        ),
        CheckConstraint(
            "typeof(amount) IN ('integer', 'real') AND amount BETWEEN 0 AND 10000",
            name='ck_original_amount'
        ),
        CheckConstraint(
            "status IN ('pending', 'completed', 'failed')",
            name='ck_original_status'
        ),
    )


    @validates("id")
    def validate_id(self, key, value):

        return str(validate_transaction_uuid(value))

    @validates("amount")
    def validate_amount(self, key, value):

        return float(normalize_amount(value))

    @validates("status")
    def validate_status(self, key, value):

        return normalize_status(value).value


    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4())
    )

    amount = Column(
        Float,
        nullable=False
    )

    status = Column(
        String(20),
        nullable=False
    )

    def __repr__(self):

        return (
            f"TransactionOriginal("
            f"id={self.id!r}, "
            f"amount={self.amount:.2f}, "
            f"status={self.status!r})"
        )






# ==================================================
# ZOPTYMALIZOWANY MODEL TRANSAKCJI
# ==================================================

class TransactionOptimized(OptimizedBase):

    __tablename__ = "transactions"

    __table_args__ = (
        CheckConstraint(
            "typeof(id) = 'blob' AND length(id) = 16",
            name='ck_optimized_uuid'
        ),
        CheckConstraint(
            "typeof(amount) IN ('integer', 'real') AND amount BETWEEN 0 AND 10000",
            name='ck_optimized_amount'
        ),
    )


    @validates("id")
    def validate_id(self, key, value):

        return validate_transaction_uuid(value)

    @validates("amount")
    def validate_amount(self, key, value):

        return normalize_amount(value)

    @validates("status")
    def validate_status(self, key, value):

        return normalize_status(value)


    id = Column(
        BinaryUUID(),
        primary_key=True,
        default=uuid4
    )

    amount = Column(
        Numeric(7, 2),
        nullable=False
    )

    status = Column(
        create_status_enum(),
        nullable=False
    )

    def __repr__(self):

        return (
            f"TransactionOptimized("
            f"id={self.id!r}, "
            f"amount={self.amount!r}, "
            f"status={self.status!r})"
        )


# ==================================================
# KOMPAKTOWY MODEL TRANSAKCJI
# ==================================================

class TransactionCompact(CompactBase):

    __tablename__ = "transactions"

    __table_args__ = (
        CheckConstraint(
            "typeof(id) = 'blob' AND length(id) = 16",
            name='ck_compact_uuid'
        ),
        CheckConstraint(
            "typeof(amount) = 'integer' AND amount BETWEEN 0 AND 1000000",
            name='ck_compact_amount'
        ),
        CheckConstraint(
            "typeof(status) = 'integer' AND status IN (1, 2, 3)",
            name='ck_compact_status'
        ),
    )


    @validates("id")
    def validate_id(self, key, value):

        return validate_transaction_uuid(value)

    @validates("amount")
    def validate_amount(self, key, value):

        return normalize_amount(value)

    @validates("status")
    def validate_status(self, key, value):

        return normalize_status(value)


    id = Column(
        BinaryUUID(),
        primary_key=True,
        default=uuid4
    )

    amount = Column(
        MoneyCents(),
        nullable=False
    )

    status = Column(
        StatusCode(),
        nullable=False
    )

    def __repr__(self):

        return (
            f"TransactionCompact("
            f"id={self.id!r}, "
            f"amount={self.amount!r}, "
            f"status={self.status!r})"
        )


# ==================================================
# ANALIZA ROZMIAROW OBIEKTOW PYTHONA
# ==================================================

def analyze_python_sizes():

    sample_uuid = UUID(
        "550e8400-e29b-41d4-a716-446655440000"
    )

    sample_amount = Decimal("125.50")

    samples = {
        "uuid_string": str(sample_uuid),
        "uuid_object": sample_uuid,
        "uuid_binary": sample_uuid.bytes,

        "amount_float": float(sample_amount),
        "amount_decimal": sample_amount,
        "amount_cents": int(sample_amount * 100),

        "status_pending": "pending",
        "status_completed": "completed",
        "status_failed": "failed",
        "status_code": 1
    }

    sizes = {
        name: sys.getsizeof(value)
        for name, value in samples.items()
    }

    print("\nANALIZA ROZMIAROW OBIEKTOW PYTHONA")
    print("-" * 70)

    print(
        f"{'Nazwa':<25}"
        f"{'Typ Python':<20}"
        f"{'Rozmiar [B]':>15}"
    )

    for name, value in samples.items():

        print(
            f"{name:<25}"
            f"{type(value).__name__:<20}"
            f"{sizes[name]:>15}"
        )

    print("\nROZMIARY WARTOSCI UUID")
    print("-" * 70)

    print(
        f"UUID tekstowy: "
        f"{len(str(sample_uuid).encode('utf-8'))} B"
    )

    print(
        f"UUID binarny: "
        f"{len(sample_uuid.bytes)} B"
    )

    average_status_size = sum(
        sizes[name]
        for name in (
            "status_pending",
            "status_completed",
            "status_failed"
        )
    ) / 3

    original_size = (
        sizes["uuid_string"]
        + sizes["amount_float"]
        + average_status_size
    )

    optimized_size = (
        sizes["uuid_binary"]
        + sizes["amount_decimal"]
        + average_status_size
    )

    compact_size = (
        sizes["uuid_binary"]
        + sizes["amount_cents"]
        + sizes["status_code"]
    )

    print("\nSUMA ROZMIAROW OBIEKTOW NA REKORD")
    print("-" * 70)

    print(
        f"Original:  {original_size:.2f} B"
    )

    print(
        f"Optimized: {optimized_size:.2f} B"
    )

    print(
        f"Compact:   {compact_size:.2f} B"
    )

    return {
        "sizes": sizes,
        "original_size": original_size,
        "optimized_size": optimized_size,
        "compact_size": compact_size
    }


# ==================================================
# 5. WERYFIKACJA POLACZEN
# ==================================================

def check_connections():

    results = {}

    for name, engine in engines.items():

        with engine.connect() as connection:

            sqlite_version = (
                connection.exec_driver_sql(
                    "SELECT sqlite_version()"
                ).scalar()
            )

            page_size = (
                connection.exec_driver_sql(
                    "PRAGMA page_size"
                ).scalar()
            )

            integrity = (
                connection.exec_driver_sql(
                    "PRAGMA integrity_check"
                ).scalar()
            )

        results[name] = {
            "sqlite_version": sqlite_version,
            "page_size": page_size,
            "integrity": integrity
        }

        print(f"\nBaza: {name.upper()}")
        print("-" * 60)

        print(
            f"Plik: {DATABASE_PATHS[name]}"
        )

        print(
            f"SQLite: {sqlite_version}"
        )

        print(
            f"Rozmiar strony: {page_size} B"
        )

        print(
            f"Integralnosc: {integrity}"
        )

    return results


def dispose_engines():

    for engine in engines.values():

        engine.dispose()


# ==================================================
# 6. PROGRAM GLOWNY
# ==================================================



# ==================================================
# GENERATOR TRANSAKCJI
# ==================================================

from random import Random
from itertools import islice
from uuid import uuid5, NAMESPACE_URL


def generate_transactions(
    count=RECORD_COUNT,
    seed=RANDOM_SEED
):

    """Generuje powtarzalne dane transakcji."""

    if type(count) is not int or count < 0:

        raise ValueError(
            "Liczba rekordow musi byc "
            "nieujemna liczba calkowita."
        )

    rng = Random(seed)

    statuses = tuple(TransactionStatus)

    namespace = uuid5(
        NAMESPACE_URL,
        f"learnit-lesson14-task15-{seed}"
    )

    for index in range(count):

        identifier = uuid5(
            namespace,
            str(index)
        )

        cents = rng.randint(
            0,
            MAX_AMOUNT_CENTS
        )

        amount = cents_to_amount(cents)

        status = rng.choice(statuses)

        yield {
            "id": identifier,
            "amount": amount,
            "status": status
        }


# ==================================================
# GENEROWANIE PARTII TRANSAKCJI
# ==================================================

def generate_transaction_batches(
    count=RECORD_COUNT,
    batch_size=BATCH_SIZE,
    seed=RANDOM_SEED
):

    """Generuje partie bez wczytywania calosci do RAM."""

    if type(batch_size) is not int or batch_size <= 0:

        raise ValueError(
            "Rozmiar partii musi byc "
            "dodatnia liczba calkowita."
        )

    transactions = generate_transactions(
        count=count,
        seed=seed
    )

    while True:

        batch = list(
            islice(
                transactions,
                batch_size
            )
        )

        if not batch:

            break

        yield batch


# ==================================================
# PRZYGOTOWANIE DANYCH DO ZAPISU
# ==================================================

def prepare_batch(batch, model_name):

    """Dostosowuje dane do wybranego modelu."""

    if model_name == "original":

        return [
            {
                "id": str(row["id"]),
                "amount": float(row["amount"]),
                "status": row["status"].value
            }
            for row in batch
        ]

    if model_name in ("optimized", "compact"):

        return [
            {
                "id": row["id"],
                "amount": row["amount"],
                "status": row["status"]
            }
            for row in batch
        ]

    raise ValueError(
        f"Nieznany model: {model_name}"
    )




# ==================================================
# MASOWY ZAPIS TRANSAKCJI
# ==================================================

from contextlib import ExitStack
from time import perf_counter
from sqlalchemy import inspect, select, func


TRANSACTION_MODELS = {
    "original": TransactionOriginal,
    "optimized": TransactionOptimized,
    "compact": TransactionCompact
}


def populate_databases(
    count=RECORD_COUNT,
    batch_size=BATCH_SIZE,
    seed=RANDOM_SEED,
    target_engines=None,
    progress=True
):

    """Zapisuje identyczne dane w trzech bazach."""

    if type(count) is not int or count <= 0:

        raise ValueError(
            "Liczba rekordow musi byc dodatnia."
        )

    if type(batch_size) is not int or batch_size <= 0:

        raise ValueError(
            "Rozmiar partii musi byc dodatni."
        )

    if target_engines is None:

        target_engines = engines

    if set(target_engines) != set(TRANSACTION_MODELS):

        raise ValueError(
            "Wymagane sa trzy silniki baz danych."
        )

    if len({
        id(engine)
        for engine in target_engines.values()
    }) != 3:

        raise ValueError(
            "Silniki musza byc niezalezne."
        )

    # Ochrona istniejacych danych.

    for name, engine in target_engines.items():

        if inspect(engine).get_table_names():

            raise RuntimeError(
                f"Baza {name} zawiera juz tabele. "
                "Zapis przerwany."
            )

    # Utworzenie tabel.

    for name, model in TRANSACTION_MODELS.items():

        model.metadata.create_all(
            bind=target_engines[name]
        )

    inserted = {
        name: 0
        for name in TRANSACTION_MODELS
    }

    insert_times = {
        name: 0.0
        for name in TRANSACTION_MODELS
    }

    start = perf_counter()

    batch_count = 0

    # Jedna transakcja na kazda baze.

    with ExitStack() as stack:

        connections = {
            name: stack.enter_context(
                engine.begin()
            )
            for name, engine in target_engines.items()
        }

        for batch in generate_transaction_batches(
            count=count,
            batch_size=batch_size,
            seed=seed
        ):

            batch_count += 1

            for name, model in TRANSACTION_MODELS.items():

                batch_start = perf_counter()

                prepared = prepare_batch(
                    batch,
                    name
                )

                connections[name].execute(
                    model.__table__.insert(),
                    prepared
                )

                insert_times[name] += (
                    perf_counter() - batch_start
                )

                inserted[name] += len(prepared)

            if progress and (
                batch_count % 10 == 0
                or inserted["original"] == count
            ):

                completed = inserted["original"]

                print(
                    f"Partia {batch_count:>3} | "
                    f"Original: {inserted['original']:,} | "
                    f"Optimized: {inserted['optimized']:,} | "
                    f"Compact: {inserted['compact']:,} | "
                    f"Postep: {completed / count * 100:.0f}%",
                    flush=True
                )

    elapsed = perf_counter() - start

    # Weryfikacja rzeczywistej liczby rekordow.

    for name, model in TRANSACTION_MODELS.items():

        with target_engines[name].connect() as connection:

            actual = connection.scalar(
                select(func.count()).select_from(
                    model.__table__
                )
            )

            if actual != count:

                raise RuntimeError(
                    f"Baza {name}: "
                    f"oczekiwano {count}, "
                    f"zapisano {actual}."
                )

    return {
        "inserted": inserted,
        "insert_times": insert_times,
        "batch_count": batch_count,
        "elapsed": elapsed
    }




# ==================================================
# POMIAR ROZMIAROW BAZ DANYCH
# ==================================================

def measure_database(name):

    """Mierzy rzeczywisty rozmiar bazy SQLite."""

    if name not in DATABASE_PATHS:

        raise ValueError(
            f"Nieznana baza: {name}"
        )

    path = DATABASE_PATHS[name]

    if not path.is_file() or path.stat().st_size == 0:

        raise RuntimeError(
            f"Baza {name} nie zawiera danych."
        )

    engine = engines[name]

    with engine.connect() as connection:

        record_count = connection.exec_driver_sql(
            "SELECT COUNT(*) FROM transactions"
        ).scalar()

        page_size = connection.exec_driver_sql(
            "PRAGMA page_size"
        ).scalar()

        page_count = connection.exec_driver_sql(
            "PRAGMA page_count"
        ).scalar()

        freelist_count = connection.exec_driver_sql(
            "PRAGMA freelist_count"
        ).scalar()

        journal_mode = connection.exec_driver_sql(
            "PRAGMA journal_mode"
        ).scalar()

        integrity = connection.exec_driver_sql(
            "PRAGMA integrity_check"
        ).scalar()

        compile_options = {
            row[0]
            for row in connection.exec_driver_sql(
                "PRAGMA compile_options"
            )
        }

        dbstat_available = (
            "ENABLE_DBSTAT_VTAB" in compile_options
        )

        objects = []

        if dbstat_available:

            rows = connection.exec_driver_sql(
                """
                SELECT
                    name,
                    COUNT(*) AS pages,
                    SUM(pgsize) AS allocated_bytes,
                    SUM(payload) AS payload_bytes,
                    SUM(unused) AS unused_bytes
                FROM dbstat
                GROUP BY name
                ORDER BY name
                """
            ).mappings().all()

            objects = [
                dict(row)
                for row in rows
            ]

    file_size = path.stat().st_size

    sidecar_bytes = sum(
        candidate.stat().st_size
        for candidate in (
            Path(str(path) + "-wal"),
            Path(str(path) + "-shm"),
            Path(str(path) + "-journal")
        )
        if candidate.exists()
    )

    return {
        "name": name,
        "record_count": record_count,
        "file_size": file_size,
        "size_mb": file_size / 1_000_000,
        "size_mib": file_size / (1024 ** 2),
        "page_size": page_size,
        "page_count": page_count,
        "freelist_count": freelist_count,
        "free_bytes": freelist_count * page_size,
        "allocated_bytes": page_count * page_size,
        "bytes_per_record": (
            file_size / record_count
            if record_count else 0
        ),
        "journal_mode": journal_mode,
        "integrity": integrity,
        "sidecar_bytes": sidecar_bytes,
        "dbstat_available": dbstat_available,
        "objects": objects
    }


# ==================================================
# POMIAR WSZYSTKICH BAZ
# ==================================================

def measure_all_databases():

    return {
        name: measure_database(name)
        for name in DATABASE_PATHS
    }


# ==================================================
# KALKULACJA OSZCZEDNOSCI
# ==================================================

def calculate_savings(original_bytes, new_bytes):

    if (
        type(original_bytes) is not int
        or type(new_bytes) is not int
        or original_bytes <= 0
        or new_bytes < 0
    ):

        raise ValueError(
            "Niepoprawne rozmiary baz danych."
        )

    saved_bytes = original_bytes - new_bytes

    return {
        "saved_bytes": saved_bytes,
        "saved_mb": saved_bytes / 1_000_000,
        "saved_mib": saved_bytes / (1024 ** 2),
        "saved_percent": (
            saved_bytes / original_bytes * 100
        )
    }




# ==================================================
# GENERATOR RAPORTU OPTYMALIZACJI
# ==================================================

REPORT_PATH = BASE_DIR / "zadanie15_raport.md"


def generate_report(
    output_path=REPORT_PATH,
    measurements=None
):

    """Generuje raport Markdown z wynikami pomiarow."""

    if measurements is None:

        measurements = measure_all_databases()

    original = measurements["original"]["file_size"]

    optimized = measurements["optimized"]["file_size"]

    compact = measurements["compact"]["file_size"]

    optimized_savings = calculate_savings(
        original, optimized
    )

    compact_savings = calculate_savings(
        original, compact
    )

    extra_savings = calculate_savings(
        optimized, compact
    )

    python_sizes = analyze_python_sizes()

    lines = [
        "# Lekcja 14 - Zadanie 15",
        "## Optymalizacja typów danych",
        "",
        "## 1. Cel zadania",
        "",
        "Optymalizacja tabeli transactions zawierającej "
        "1 000 000 rekordów oraz pomiar oszczędności "
        "przestrzeni dyskowej.",
        "",
        "## 2. Środowisko testowe",
        "",
        f"- Python: {sys.version.split()[0]}",
        "- SQLAlchemy ORM i Core",
        "- SQLite",
        "- Trzy niezależne bazy danych",
        f"- Random seed: {RANDOM_SEED}",
        f"- Rozmiar partii: {BATCH_SIZE:,}",
        "",
        "## 3. Porównanie modeli",
        "",
        "| Pole | Original | Optimized | Compact |",
        "|---|---|---|---|",
        "| id | String(36) | BinaryUUID | BinaryUUID |",
        "| amount | Float | Numeric(7,2) | MoneyCents |",
        "| status | String(20) | Enum | StatusCode |",
        "",
        "BinaryUUID zapisuje UUID jako 16 bajtów.",
        "MoneyCents zapisuje kwoty jako całkowitą "
        "liczbę groszy.",
        "StatusCode zapisuje status jako liczbę 1, 2 lub 3.",
        "",
        "## 4. Analiza sys.getsizeof()",
        "",
        "| Obiekt Python | Rozmiar w bajtach |",
        "|---|---:|"
    ]

    for name, size in python_sizes["sizes"].items():

        lines.append(
            f"| {name} | {size} |"
        )

    lines.extend([
        "",
        "| Reprezentacja | Suma rozmiarów obiektów [B] |",
        "|---|---:|",
        f"| Original | {python_sizes['original_size']:.2f} |",
        f"| Optimized | {python_sizes['optimized_size']:.2f} |",
        f"| Compact | {python_sizes['compact_size']:.2f} |",
        "",
        "sys.getsizeof() mierzy płytki rozmiar obiektów "
        "Python, a nie rzeczywiste zużycie pamięci całej "
        "aplikacji ani rozmiar pliku SQLite.",
        "",
        "Porównywane reprezentacje są przybliżeniem "
        "typów używanych do przechowywania danych. "
        "Nie są pomiarem kompletnych obiektów ORM.",
        "",
        "## 5. Teoretyczna kalkulacja oszczędności",
        "",
        "UUID tekstowy: 36 bajtów.",
        "UUID binarny: 16 bajtów.",
        "",
        "Oszczędność na jednym UUID: 20 bajtów.",
        "",
        "20 B x 1 000 000 = 20 000 000 B = 20 MB.",
        "",
        "Uproszczone założenia:",
        "",
        "- Float i Numeric: szacunkowo 8 B.",
        "- Średnia długość statusu tekstowego: 22/3 B.",
        "- Kwota w groszach: maksymalnie 3 B "
        "ładunku liczby całkowitej SQLite.",
        "- Średni ładunek kodu statusu: 2/3 B "
        "przy równomiernym rozkładzie.",
        "",
        "| Model | Szacunkowy ładunek pól [B/rekord] |",
        "|---|---:|",
        "| Original | 51.33 |",
        "| Optimized | 31.33 |",
        "| Compact | 19.67 |",
        "",
        "Teoretyczna oszczędność dla miliona rekordów:",
        "",
        "- Optimized: około 20.00 MB.",
        "- Compact: około 31.67 MB.",
        "",
        "Szacunki nie uwzględniają indeksów, nagłówków "
        "rekordów, stron B-tree ani wolnego miejsca "
        "wewnątrz stron. SQLite stosuje zmienną "
        "długość reprezentacji liczb.",
        "",
        "## 6. Metodologia eksperymentu",
        "",
        "- Identyczne dane dla wszystkich trzech modeli.",
        "- Powtarzalne identyfikatory UUID v5.",
        "- Kwoty od 0 do 10000, z dokładnością do grosza.",
        "- Trzy dozwolone statusy.",
        "- Masowy zapis SQLAlchemy Core.",
        "- Identyczna struktura logiczna tabel.",
        "- Klucz główny i indeks UUID w każdej bazie.",
        "- Brak operacji VACUUM po zapisie.",
        "",
        "## 7. Rzeczywiste rozmiary baz danych",
        "",
        "| Model | Rekordy | Bajty | MB | MiB | B/rekord |",
        "|---|---:|---:|---:|---:|---:|"
    ])

    for name, data in measurements.items():

        lines.append(
            f"| {name.title()} "
            f"| {data['record_count']:,} "
            f"| {data['file_size']:,} "
            f"| {data['size_mb']:.4f} "
            f"| {data['size_mib']:.4f} "
            f"| {data['bytes_per_record']:.4f} |"
        )

    lines.extend([
        "",
        "MB = 1 000 000 B.",
        "MiB = 1 048 576 B.",
        "",
        "## 8. Rzeczywiste oszczędności",
        "",
        "| Porównanie | Bajty | MB | MiB | Procent |",
        "|---|---:|---:|---:|---:|"
    ])

    comparisons = {
        "Optimized vs Original": optimized_savings,
        "Compact vs Original": compact_savings,
        "Compact vs Optimized": extra_savings
    }

    for name, data in comparisons.items():

        lines.append(
            f"| {name} "
            f"| {data['saved_bytes']:,} "
            f"| {data['saved_mb']:.4f} "
            f"| {data['saved_mib']:.4f} "
            f"| {data['saved_percent']:.4f}% |"
        )

    lines.extend([
        "",
        "## 9. Analiza tabel i indeksów",
        "",
        "| Model | Strony | Wolne strony | "
        "Rozmiar strony [B] | Integralność |",
        "|---|---:|---:|---:|---|"
    ])

    for name, data in measurements.items():

        lines.append(
            f"| {name.title()} "
            f"| {data['page_count']:,} "
            f"| {data['freelist_count']} "
            f"| {data['page_size']} "
            f"| {data['integrity']} |"
        )

    lines.extend([
        "",
        "| Model | Obiekt | Strony | "
        "Rozmiar MB | Payload MB | Unused MB |",
        "|---|---|---:|---:|---:|---:|"
    ])

    for name, data in measurements.items():

        if not data["dbstat_available"]:

            lines.append(
                f"| {name.title()} | "
                "DBSTAT niedostępny | - | - | - | - |"
            )

        for obj in data["objects"]:

            lines.append(
                f"| {name.title()} "
                f"| {obj['name']} "
                f"| {obj['pages']:,} "
                f"| {obj['allocated_bytes']/1_000_000:.4f} "
                f"| {obj['payload_bytes']/1_000_000:.4f} "
                f"| {obj['unused_bytes']/1_000_000:.4f} |"
            )

    lines.extend([
        "",
        "## 10. Prognoza skalowania",
        "",
        "| Rekordy | Original GB | Optimized GB | "
        "Compact GB | Oszczędność Compact GB |",
        "|---|---:|---:|---:|---:|"
    ])

    for count in (
        1_000_000,
        10_000_000,
        100_000_000,
        1_000_000_000
    ):

        original_gb = (
            original
            / measurements["original"]["record_count"]
            * count / 1_000_000_000
        )

        optimized_gb = (
            optimized
            / measurements["optimized"]["record_count"]
            * count / 1_000_000_000
        )

        compact_gb = (
            compact
            / measurements["compact"]["record_count"]
            * count / 1_000_000_000
        )

        lines.append(
            f"| {count:,} "
            f"| {original_gb:.4f} "
            f"| {optimized_gb:.4f} "
            f"| {compact_gb:.4f} "
            f"| {original_gb - compact_gb:.4f} |"
        )

    lines.extend([
        "",
        "Prognoza liniowa, a nie rzeczywisty pomiar "
        "większych baz danych.",
        "",
        "## 11. Ograniczenia i wnioski",
        "",
        "- SQLite nie rezerwuje 20 bajtów dla String(20).",
        "- Enum SQLAlchemy jest przechowywany "
        "w SQLite jako tekst z ograniczeniem CHECK.",
        "- Numeric w SQLite nie gwarantuje dokładnego "
        "dziesiętnego formatu zapisu.",
        "- MoneyCents zapewnia dokładny zapis groszy.",
        "- Agregacje MoneyCents należy wykonywać "
        "na surowych liczbach całkowitych, a następnie "
        "przeliczać wynik na jednostki pieniężne.",
        "- Walidatory ORM nie są uruchamiane przez "
        "masowe operacje SQLAlchemy Core.",
        "- Wyniki zależą od danych, indeksów "
        "i silnika bazodanowego.",
        "- Wyników SQLite nie należy bezpośrednio "
        "przenosić na PostgreSQL.",
        "- Niezależne transakcje trzech baz nie "
        "zapewniają wspólnej atomowości zapisu.",
        "",
        "## 12. Rekomendowany model",
        "",
        "TransactionOptimized realizuje podstawowe "
        "wymagania zadania: BinaryUUID, Numeric i Enum.",
        "",
        "TransactionCompact stanowi dodatkową "
        "optymalizację dostosowaną do SQLite.",
        "",
        f"Model Optimized oszczędza "
        f"{optimized_savings['saved_mb']:.4f} MB "
        f"({optimized_savings['saved_percent']:.4f}%).",
        "",
        f"Model Compact oszczędza "
        f"{compact_savings['saved_mb']:.4f} MB "
        f"({compact_savings['saved_percent']:.4f}%).",
        "",
        "Rekomendowany dla badanego przypadku: "
        "**TransactionCompact**.",
        "",
        "Model zapewnia najmniejszy rozmiar bazy, "
        "dokładne przechowywanie kwot w groszach "
        "oraz czytelne typy Python dzięki TypeDecorator.",
        ""
    ])

    output_path = Path(output_path)

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return output_path


if __name__ == "__main__":

    print("=" * 70)
    print("ZADANIE 15 - OPTYMALIZACJA TYPOW DANYCH")
    print("=" * 70)

    print(
        f"Liczba transakcji: {RECORD_COUNT:,}"
    )

    print(
        f"Rozmiar partii: {BATCH_SIZE:,}"
    )

    print(
        f"Liczba partii: "
        f"{RECORD_COUNT // BATCH_SIZE}"
    )

    print(f"Random seed: {RANDOM_SEED}")

    try:

        check_connections()

    finally:

        dispose_engines()

    print("\nKonfiguracja zakonczona pomyslnie.")
