"""Lekcja 14 - Zadanie 17 - Performance: Bulk Insert."""

import time

from pathlib import Path

import numpy as np
import pandas as pd

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker


# ==================================================
# KONFIGURACJA PROJEKTU
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "bulk_insert.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

REPORT_PATH = BASE_DIR / "zadanie17_raport.md"

RANDOM_SEED = 42

PRODUCT_COUNT = 10_000

BENCHMARK_REPEATS = 3

METHOD_COUNT = 3

PANDAS_CHUNK_SIZE = 200

BAR_WIDTH = 40


# ==================================================
# KONFIGURACJA SQLALCHEMY
# ==================================================

engine = create_engine(
    DATABASE_URL,
    echo=False
)

Base = declarative_base()

SessionLocal = sessionmaker(
    bind=engine
)


# ==================================================
# KONTROLA POLACZENIA
# ==================================================

def check_connection():

    """Sprawdza polaczenie i konfiguracje SQLite."""

    with engine.connect() as connection:

        return {
            "sqlite_version": connection.execute(
                text("SELECT sqlite_version()")
            ).scalar_one(),

            "integrity": connection.execute(
                text("PRAGMA integrity_check")
            ).scalar_one(),

            "journal_mode": connection.execute(
                text("PRAGMA journal_mode")
            ).scalar_one(),

            "synchronous": connection.execute(
                text("PRAGMA synchronous")
            ).scalar_one(),

            "page_size": connection.execute(
                text("PRAGMA page_size")
            ).scalar_one()
        }


# ==================================================
# PROGRAM GLOWNY
# ==================================================


# ==================================================
# MODEL PRODUCT
# ==================================================

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    CheckConstraint
)


class Product(Base):

    """Model produktu wykorzystywany w benchmarkach."""

    __tablename__ = "products"

    id = Column(
        Integer,
        primary_key=True
    )

    name = Column(
        String(100),
        nullable=False
    )

    category = Column(
        String(50),
        nullable=False
    )

    price = Column(
        Float,
        nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "price >= 0",
            name="ck_product_price_nonnegative"
        ),
        CheckConstraint(
            "length(trim(name)) BETWEEN 1 AND 100",
            name="ck_product_name_length"
        ),
        CheckConstraint(
            "length(trim(category)) BETWEEN 1 AND 50",
            name="ck_product_category_length"
        ),
    )

    def __repr__(self):

        return (
            f"Product("
            f"id={self.id}, "
            f"name={self.name!r}, "
            f"category={self.category!r}, "
            f"price={self.price}"
            f")"
        )


# ==================================================
# INICJALIZACJA BAZY DANYCH
# ==================================================

def initialize_database():

    """Tworzy wymagane tabele bez usuwania danych."""

    Base.metadata.create_all(engine)



# ==================================================
# KONFIGURACJA DATASETU
# ==================================================

PRODUCT_CATEGORIES = (
    "Elektronika",
    "Komputery",
    "AGD",
    "Odziez",
    "Obuwie",
    "Sport",
    "Ksiazki",
    "Zabawki",
    "Dom i ogrod",
    "Kosmetyki"
)

DATASET_COLUMNS = (
    "name",
    "category",
    "price"
)

MIN_PRICE_CENTS = 100

MAX_PRICE_CENTS = 999_999


# ==================================================
# GENEROWANIE DATASETU
# ==================================================

def generate_dataset(
    count=PRODUCT_COUNT,
    seed=RANDOM_SEED
):

    """Generuje deterministyczny DataFrame produktow."""

    if type(count) is not int or count <= 0:

        raise ValueError(
            "Liczba produktow musi byc dodatnia liczba calkowita."
        )

    rng = np.random.default_rng(seed)

    names = [
        f"Produkt_{number:05d}"
        for number in range(1, count + 1)
    ]

    categories = rng.choice(
        PRODUCT_CATEGORIES,
        size=count
    )

    prices_cents = rng.integers(
        MIN_PRICE_CENTS,
        MAX_PRICE_CENTS + 1,
        size=count
    )

    prices = prices_cents.astype(
        np.float64
    ) / 100

    df = pd.DataFrame({
        "name": names,
        "category": categories,
        "price": prices
    })

    return df


# ==================================================
# WALIDACJA DATASETU
# ==================================================

def validate_dataset(df, expected_count=None):

    """Sprawdza strukture i poprawnosc datasetu."""

    if not isinstance(df, pd.DataFrame):

        raise ValueError(
            "Dataset musi byc obiektem DataFrame."
        )

    if tuple(df.columns) != DATASET_COLUMNS:

        raise ValueError(
            "Niepoprawne kolumny datasetu."
        )

    if df.empty:

        raise ValueError(
            "Dataset nie moze byc pusty."
        )

    if expected_count is not None:

        if len(df) != expected_count:

            raise ValueError(
                "Niepoprawna liczba produktow."
            )

    if df.isna().any().any():

        raise ValueError(
            "Dataset zawiera brakujace wartosci."
        )

    if not df["name"].map(
        lambda value: isinstance(value, str)
    ).all():

        raise ValueError(
            "Nazwy musza byc tekstem."
        )

    if not df["name"].str.strip().str.len().between(
        1, 100
    ).all():

        raise ValueError(
            "Niepoprawna dlugosc nazwy."
        )

    if not df["name"].is_unique:

        raise ValueError(
            "Nazwy produktow nie sa unikalne."
        )

    if not df["category"].isin(
        PRODUCT_CATEGORIES
    ).all():

        raise ValueError(
            "Niepoprawna kategoria produktu."
        )

    if (
        not pd.api.types.is_numeric_dtype(df["price"])
        or pd.api.types.is_bool_dtype(df["price"])
        or pd.api.types.is_complex_dtype(df["price"])
    ):

        raise ValueError(
            "Ceny musza byc liczbami rzeczywistymi."
        )

    prices = df["price"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(prices).all():

        raise ValueError(
            "Ceny musza byc skonczone."
        )

    if not df["price"].between(
        MIN_PRICE_CENTS / 100,
        MAX_PRICE_CENTS / 100
    ).all():

        raise ValueError(
            "Cena poza dopuszczalnym zakresem."
        )

    if not np.allclose(
        prices * 100,
        np.rint(prices * 100),
        rtol=0,
        atol=1e-8
    ):

        raise ValueError(
            "Cena ma wiecej niz dwa miejsca po przecinku."
        )

    return True


# ==================================================
# STATYSTYKI DATASETU
# ==================================================

def get_dataset_statistics(df):

    """Zwraca podstawowe statystyki produktow."""

    validate_dataset(df)

    return {
        "product_count": len(df),

        "category_count": int(
            df["category"].nunique()
        ),

        "unique_names": int(
            df["name"].nunique()
        ),

        "missing_values": int(
            df.isna().sum().sum()
        ),

        "min_price": float(
            df["price"].min()
        ),

        "max_price": float(
            df["price"].max()
        ),

        "mean_price": float(
            df["price"].mean()
        ),

        "median_price": float(
            df["price"].median()
        ),

        "total_price": float(
            df["price"].sum()
        ),

        "memory_bytes": int(
            df.memory_usage(deep=True).sum()
        ),

        "category_distribution": (
            df["category"]
            .value_counts()
            .sort_index()
            .to_dict()
        )
    }


def print_dataset_summary(df):

    """Wyswietla podsumowanie wygenerowanych danych."""

    stats = get_dataset_statistics(df)

    print("=" * 70)
    print("DATASET - BULK INSERT")
    print("=" * 70)

    print("\nPIERWSZE 10 PRODUKTOW")
    print("-" * 70)

    print(
        df.head(10).to_string(index=False)
    )

    print("\nOSTATNIE 5 PRODUKTOW")
    print("-" * 70)

    print(
        df.tail(5).to_string(index=False)
    )

    print("\nTYPY DANYCH")
    print("-" * 70)

    print(df.dtypes)

    print("\nSTATYSTYKI DATASETU")
    print("-" * 70)

    print(f"Produkty:          {stats['product_count']:,}")
    print(f"Kategorie:         {stats['category_count']}")
    print(f"Unikalne nazwy:    {stats['unique_names']:,}")
    print(f"Brakujace wartosci:{stats['missing_values']:>5}")

    print(f"Cena minimalna:    {stats['min_price']:,.2f} zl")
    print(f"Cena maksymalna:   {stats['max_price']:,.2f} zl")
    print(f"Cena srednia:      {stats['mean_price']:,.2f} zl")
    print(f"Mediana ceny:      {stats['median_price']:,.2f} zl")
    print(f"Suma cen:          {stats['total_price']:,.2f} zl")

    print(
        f"Pamiec DataFrame:  "
        f"{stats['memory_bytes'] / 1024**2:.4f} MiB"
    )

    print("\nROZKLAD KATEGORII")
    print("-" * 70)

    for category, count in (
        stats["category_distribution"].items()
    ):

        percent = count / len(df) * 100

        print(
            f"{category:<20}"
            f"{count:>6}"
            f"{percent:>9.2f}%"
        )



# ==================================================
# PRZYGOTOWANIE TABELI DO BENCHMARKOW
# ==================================================

from sqlalchemy import select, func, delete


def count_products():

    """Zwraca aktualna liczbe produktow w bazie."""

    with SessionLocal() as session:

        return session.scalar(
            select(func.count()).select_from(
                Product
            )
        )


def clear_products():

    """Usuwa wszystkie produkty i zatwierdza transakcje."""

    with SessionLocal.begin() as session:

        result = session.execute(
            delete(Product)
        )

        deleted_count = result.rowcount

    return deleted_count


def ensure_empty_table():

    """Sprawdza, czy tabela products jest pusta."""

    count = count_products()

    if count != 0:

        raise RuntimeError(
            f"Tabela products nie jest pusta. "
            f"Liczba rekordow: {count}."
        )

    return True


def prepare_benchmark():

    """Przygotowuje pusta tabele do kolejnego pomiaru."""

    initialize_database()

    count_before = count_products()

    deleted_count = clear_products()

    ensure_empty_table()

    count_after = count_products()

    if deleted_count != count_before:

        raise RuntimeError(
            "Niepoprawna liczba usunietych rekordow."
        )

    return {
        "count_before": count_before,
        "deleted_count": deleted_count,
        "count_after": count_after,
        "ready": True
    }


def verify_product_count(expected_count=PRODUCT_COUNT):

    """Sprawdza liczbe produktow po wykonaniu zapisu."""

    if type(expected_count) is not int or expected_count < 0:

        raise ValueError(
            "Oczekiwana liczba rekordow musi byc "
            "nieujemna liczba calkowita."
        )

    actual_count = count_products()

    if actual_count != expected_count:

        raise RuntimeError(
            f"Oczekiwano {expected_count} produktow, "
            f"otrzymano {actual_count}."
        )

    return True



# ==================================================
# METODA 1 - ADD + COMMIT PER ROW
# ==================================================

def insert_with_add_commit(df):

    """Dodaje produkty z osobnym commitem dla kazdego rekordu."""

    inserted_count = 0

    with SessionLocal() as session:

        for name, category, price in df.itertuples(
            index=False,
            name=None
        ):

            product = Product(
                name=name,
                category=category,
                price=float(price)
            )

            session.add(product)

            session.commit()

            inserted_count += 1

    return inserted_count



# ==================================================
# METODA 2 - ADD_ALL + SINGLE COMMIT
# ==================================================

def insert_with_add_all(df):

    """Dodaje wszystkie produkty w jednej transakcji."""

    if df.empty:

        return 0

    products = [
        Product(
            name=name,
            category=category,
            price=float(price)
        )
        for name, category, price in df.itertuples(
            index=False,
            name=None
        )
    ]

    with SessionLocal() as session:

        session.add_all(products)

        session.commit()

    return len(products)



# ==================================================
# METODA 3 - PANDAS TO_SQL MULTI
# ==================================================

def insert_with_to_sql(df):

    """Zapisuje DataFrame partiami w jednej transakcji."""

    if df.empty:

        return 0

    with engine.begin() as connection:

        inserted_count = df.to_sql(
            name=Product.__tablename__,
            con=connection,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=PANDAS_CHUNK_SIZE
        )

    return int(inserted_count)



# ==================================================
# MECHANIZM BENCHMARKOW
# ==================================================

import math


def get_benchmark_methods():

    """Zwraca rejestr dostepnych metod zapisu."""

    return {
        1: {
            "name": "add() + commit per row",
            "function": insert_with_add_commit
        },
        2: {
            "name": "add_all() + single commit",
            "function": insert_with_add_all
        },
        3: {
            "name": "Pandas to_sql(multi)",
            "function": insert_with_to_sql
        }
    }


def get_benchmark_order(repeats=BENCHMARK_REPEATS):

    """Generuje rotacyjna kolejnosc pomiarow."""

    if type(repeats) is not int:

        raise ValueError(
            "Liczba powtorzen musi byc int."
        )

    if repeats <= 0:

        raise ValueError(
            "Liczba powtorzen musi byc dodatnia."
        )

    method_ids = list(get_benchmark_methods())

    order = []

    for repetition in range(1, repeats + 1):

        shift = (repetition - 1) % len(method_ids)

        rotated = (
            method_ids[shift:]
            + method_ids[:shift]
        )

        for method_id in rotated:

            order.append(
                (repetition, method_id)
            )

    return order


def benchmark_method(df, method_id, repetition=1):

    """Wykonuje pojedynczy pomiar wydajnosci."""

    methods = get_benchmark_methods()

    if (
        type(method_id) is not int
        or method_id not in methods
    ):

        raise ValueError(
            "Niepoprawny identyfikator metody."
        )

    if (
        type(repetition) is not int
        or repetition <= 0
    ):

        raise ValueError(
            "Niepoprawny numer powtorzenia."
        )

    validate_dataset(
        df,
        expected_count=len(df)
    )

    expected_count = len(df)

    method = methods[method_id]

    # Przygotowanie poza pomiarem czasu.

    preparation = prepare_benchmark()

    if not preparation["ready"]:

        raise RuntimeError(
            "Tabela nie jest gotowa."
        )

    ensure_empty_table()

    # ==============================================
    # POCZATEK POMIARU
    # ==============================================

    start = time.perf_counter()

    inserted_count = method["function"](df)

    elapsed = time.perf_counter() - start

    # ==============================================
    # KONIEC POMIARU
    # ==============================================

    if not math.isfinite(elapsed) or elapsed <= 0:

        raise RuntimeError(
            "Niepoprawny czas pomiaru."
        )

    if inserted_count != expected_count:

        raise RuntimeError(
            "Niepoprawna liczba zapisanych produktow."
        )

    verify_product_count(expected_count)

    verification = verify_saved_dataset(df)

    return {
        "data_verified": verification["identical"],
        "dataset_checksum": verification["saved_checksum"],
        "method_id": method_id,
        "method_name": method["name"],
        "repetition": repetition,
        "product_count": expected_count,
        "inserted_count": inserted_count,
        "elapsed_seconds": elapsed,
        "records_per_second": (
            inserted_count / elapsed
        )
    }


def run_benchmarks(
    df,
    repeats=BENCHMARK_REPEATS,
    verbose=True
):

    """Wykonuje wszystkie zaplanowane pomiary."""

    order = get_benchmark_order(repeats)

    validate_dataset(
        df,
        expected_count=len(df)
    )

    original_df = df.copy(deep=True)

    results = []

    total = len(order)

    for position, (
        repetition,
        method_id
    ) in enumerate(order, start=1):

        if verbose:

            print(
                f"\nPomiar {position}/{total}: "
                f"metoda {method_id}, "
                f"powtorzenie {repetition}",
                flush=True
            )

        result = benchmark_method(
            df,
            method_id,
            repetition
        )

        if not df.equals(original_df):

            raise RuntimeError(
                "Dataset zostal zmodyfikowany."
            )

        results.append(result)

        if verbose:

            print(
                f"Zapisano: "
                f"{result['inserted_count']:,}"
            )

            print(
                f"Czas: "
                f"{result['elapsed_seconds']:.6f} s"
            )

            print(
                f"Rekordy/s: "
                f"{result['records_per_second']:,.2f}"
            )

    return results


def print_benchmark_measurements(results):

    """Wyswietla surowe wyniki pomiarow."""

    print("\n" + "=" * 85)
    print("SUROWE WYNIKI BENCHMARKOW")
    print("=" * 85)

    print(
        f"{'Metoda':<30}"
        f"{'Powt.':>8}"
        f"{'Rekordy':>12}"
        f"{'Czas [s]':>15}"
        f"{'Rekordy/s':>18}"
    )

    print("-" * 85)

    for result in results:

        print(
            f"{result['method_name']:<30}"
            f"{result['repetition']:>8}"
            f"{result['inserted_count']:>12,}"
            f"{result['elapsed_seconds']:>15.6f}"
            f"{result['records_per_second']:>18,.2f}"
        )

    print("-" * 85)

    print(
        f"Liczba pomiarow: {len(results)}"
    )

    print(
        f"Lacznie zapisano: "
        f"{sum(r['inserted_count'] for r in results):,}"
    )

    print(
        f"Laczny czas zapisu: "
        f"{sum(r['elapsed_seconds'] for r in results):.6f} s"
    )



# ==================================================
# WERYFIKACJA IDENTYCZNOSCI DANYCH
# ==================================================

import json

from hashlib import sha256


def read_saved_products():

    """Odczytuje produkty w kolejnosci identyfikatorow."""

    statement = select(
        Product.id,
        Product.name,
        Product.category,
        Product.price
    ).order_by(Product.id)

    with engine.connect() as connection:

        saved = pd.read_sql(
            statement,
            connection
        )

    return saved


def calculate_dataset_checksum(df):

    """Oblicza logiczna sume kontrolna datasetu."""

    validate_dataset(df)

    digest = sha256()

    for name, category, price in df.itertuples(
        index=False,
        name=None
    ):

        price_cents = int(
            round(float(price) * 100)
        )

        record = json.dumps(
            [name, category, price_cents],
            ensure_ascii=False,
            separators=(",", ":")
        )

        digest.update(
            (record + "\n").encode("utf-8")
        )

    return digest.hexdigest()


def compare_saved_dataset(df):

    """Porownuje dane zrodlowe z zapisanymi."""

    validate_dataset(df)

    saved = read_saved_products()

    expected_count = len(df)

    saved_count = len(saved)

    saved_data = saved[
        list(DATASET_COLUMNS)
    ]

    expected_prices = df["price"].to_numpy(
        dtype=np.float64
    )

    saved_prices = saved_data["price"].to_numpy(
        dtype=np.float64
    )

    expected_cents = np.rint(
        expected_prices * 100
    ).astype(np.int64)

    expected_checksum = calculate_dataset_checksum(
        df
    )

    saved_checksum = None

    saved_total_cents = None

    try:

        validate_dataset(saved_data)

        saved_cents = np.rint(
            saved_prices * 100
        ).astype(np.int64)

        saved_total_cents = int(
            saved_cents.sum()
        )

        saved_checksum = calculate_dataset_checksum(
            saved_data
        )

    except ValueError:

        pass

    checks = {
        "count_match": (
            saved_count == expected_count
        ),

        "ids_match": (
            saved["id"].tolist()
            == list(range(1, expected_count + 1))
        ),

        "names_match": (
            saved_data["name"].tolist()
            == df["name"].tolist()
        ),

        "categories_match": (
            saved_data["category"].tolist()
            == df["category"].tolist()
        ),

        "prices_match": (
            np.array_equal(
                expected_prices,
                saved_prices
            )
        ),

        "total_price_match": (
            saved_total_cents
            == int(expected_cents.sum())
        ),

        "checksum_match": (
            expected_checksum == saved_checksum
        )
    }

    return {
        "expected_count": expected_count,
        "saved_count": saved_count,
        "expected_checksum": expected_checksum,
        "saved_checksum": saved_checksum,
        "expected_total_cents": int(
            expected_cents.sum()
        ),
        "saved_total_cents": saved_total_cents,
        "checks": checks,
        "identical": all(checks.values())
    }


def verify_saved_dataset(df):

    """Przerywa benchmark przy niezgodnosci danych."""

    result = compare_saved_dataset(df)

    if not result["identical"]:

        failed = [
            name
            for name, passed in result["checks"].items()
            if not passed
        ]

        raise RuntimeError(
            "Niezgodnosc zapisanych danych: "
            + ", ".join(failed)
        )

    return result



# ==================================================
# ANALIZA WYNIKOW BENCHMARKOW
# ==================================================

from statistics import mean, stdev

RESULTS_PATH = BASE_DIR / "zadanie17_wyniki.json"


def load_benchmark_results(path=None):

    """Wczytuje zapisane wyniki benchmarku."""

    path = RESULTS_PATH if path is None else Path(path)

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    if payload.get("lesson") != 14:
        raise ValueError("Niepoprawny numer lekcji.")

    if payload.get("task") != 17:
        raise ValueError("Niepoprawny numer zadania.")

    if not payload.get("measurements"):
        raise ValueError("Brak pomiarow.")

    return payload


def summarize_benchmarks(
    results,
    expected_repeats=BENCHMARK_REPEATS
):

    """Oblicza statystyki dla trzech metod."""

    if (
        type(expected_repeats) is not int
        or expected_repeats <= 0
    ):
        raise ValueError("Niepoprawna liczba powtorzen.")

    methods = get_benchmark_methods()

    groups = {
        method_id: []
        for method_id in methods
    }

    product_counts = set()
    checksums = set()

    for result in results:

        method_id = result["method_id"]

        if (
            type(method_id) is not int
            or method_id not in groups
        ):
            raise ValueError("Nieznana metoda.")

        elapsed = result["elapsed_seconds"]

        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Niepoprawny czas.")

        if result["data_verified"] is not True:
            raise ValueError("Dane niezweryfikowane.")

        count = result["inserted_count"]

        if type(count) is not int or count <= 0:
            raise ValueError("Niepoprawna liczba rekordow.")

        if result["product_count"] != count:
            raise ValueError("Niezgodna liczba rekordow.")

        product_counts.add(count)
        checksums.add(result["dataset_checksum"])

        groups[method_id].append(result)

    if len(product_counts) != 1:
        raise ValueError("Rozne rozmiary datasetow.")

    if len(checksums) != 1:
        raise ValueError("Rozne sumy kontrolne.")

    product_count = next(iter(product_counts))

    summaries = []

    for method_id, measurements in groups.items():

        if len(measurements) != expected_repeats:
            raise ValueError(
                "Niepoprawna liczba pomiarow."
            )

        repetitions = [
            r["repetition"]
            for r in measurements
        ]

        if sorted(repetitions) != list(
            range(1, expected_repeats + 1)
        ):
            raise ValueError(
                "Niepoprawne numery powtorzen."
            )

        measurements = sorted(
            measurements,
            key=lambda r: r["repetition"]
        )

        times = [
            r["elapsed_seconds"]
            for r in measurements
        ]

        average = mean(times)

        deviation = (
            stdev(times)
            if len(times) > 1
            else 0.0
        )

        summaries.append({
            "method_id": method_id,
            "method_name": methods[method_id]["name"],
            "product_count": product_count,
            "repeats": len(times),
            "times": times,
            "mean_seconds": average,
            "min_seconds": min(times),
            "max_seconds": max(times),
            "total_seconds": sum(times),
            "std_seconds": deviation,
            "cv_percent": deviation / average * 100,
            "records_per_second": product_count / average
        })

    baseline = summaries[0]["mean_seconds"]

    for summary in summaries:

        average = summary["mean_seconds"]

        summary["speedup"] = baseline / average

        summary["time_reduction_percent"] = (
            (1 - average / baseline) * 100
        )

    return summaries


def create_text_bar(
    elapsed,
    maximum,
    width=BAR_WIDTH
):

    """Tworzy slupek skalowany do najwolniejszej metody."""

    if type(width) is not int or width <= 0:
        raise ValueError("Niepoprawna szerokosc slupka.")

    if (
        not math.isfinite(elapsed)
        or not math.isfinite(maximum)
        or elapsed <= 0
        or maximum <= 0
        or elapsed > maximum
    ):
        raise ValueError("Niepoprawne czasy slupka.")

    length = max(
        1,
        round(elapsed / maximum * width)
    )

    return "█" * min(length, width)


def get_fastest_method(summaries):

    """Zwraca metode z najkrotszym srednim czasem."""

    if not summaries:
        raise ValueError("Brak wynikow.")

    return min(
        summaries,
        key=lambda s: (
            s["mean_seconds"],
            s["method_id"]
        )
    )


def print_benchmark_summary(summaries):

    """Wyswietla tabele i tekstowe slupki."""

    print("\n" + "=" * 100)
    print("POROWNANIE WYDAJNOSCI METOD")
    print("=" * 100)

    print(
        f"{'Metoda':<30}"
        f"{'Srednia [s]':>15}"
        f"{'Rekordy/s':>18}"
        f"{'Speedup':>15}"
        f"{'Redukcja':>15}"
    )

    print("-" * 100)

    for summary in summaries:

        print(
            f"{summary['method_name']:<30}"
            f"{summary['mean_seconds']:>15.6f}"
            f"{summary['records_per_second']:>18,.2f}"
            f"{summary['speedup']:>14.2f}x"
            f"{summary['time_reduction_percent']:>14.2f}%"
        )

    print("\nSTATYSTYKI POMIAROW")
    print("-" * 100)

    print(
        f"{'Metoda':<30}"
        f"{'Min [s]':>15}"
        f"{'Max [s]':>15}"
        f"{'Std [s]':>15}"
        f"{'CV [%]':>12}"
    )

    for summary in summaries:

        print(
            f"{summary['method_name']:<30}"
            f"{summary['min_seconds']:>15.6f}"
            f"{summary['max_seconds']:>15.6f}"
            f"{summary['std_seconds']:>15.6f}"
            f"{summary['cv_percent']:>12.2f}"
        )

    maximum = max(
        s["mean_seconds"]
        for s in summaries
    )

    print("\nTEKSTOWE POROWNANIE CZASOW")
    print("-" * 100)

    for summary in summaries:

        bar = create_text_bar(
            summary["mean_seconds"],
            maximum
        )

        print(
            f"{summary['method_name']:<30} "
            f"{bar:<{BAR_WIDTH}} "
            f"{summary['mean_seconds']:.6f} s"
        )

    print(
        "\nKrotszy slupek oznacza lepszy wynik."
    )

    print(
        "Minimalna dlugosc dodatniego slupka: 1 znak."
    )


def print_benchmark_conclusion(summaries):

    """Wyswietla wnioski na podstawie pomiarow."""

    winner = get_fastest_method(summaries)

    ranking = sorted(
        summaries,
        key=lambda s: (
            s["mean_seconds"],
            s["method_id"]
        )
    )

    print("\n" + "=" * 100)
    print("WNIOSEK KONCOWY")
    print("=" * 100)

    print(
        f"Najszybsza metoda: "
        f"{winner['method_name']}"
    )

    print(
        f"Sredni czas: "
        f"{winner['mean_seconds']:.6f} s"
    )

    print(
        f"Speedup wzgledem metody 1: "
        f"{winner['speedup']:.2f}x"
    )

    print(
        f"Redukcja czasu: "
        f"{winner['time_reduction_percent']:.2f}%"
    )

    print("\nRANKING")

    for position, summary in enumerate(
        ranking,
        start=1
    ):

        print(
            f"{position}. {summary['method_name']} - "
            f"{summary['mean_seconds']:.6f} s"
        )

    explanations = {
        1: (
            "W tym eksperymencie zapis pojedynczych "
            "rekordow okazal sie najszybszy."
        ),
        2: (
            "Jeden commit ogranicza koszt transakcji. "
            "SQLAlchemy zarzadza zapisem obiektow ORM."
        ),
        3: (
            "Jeden commit oraz wielowierszowe INSERT "
            "ograniczaja koszt transakcji i liczbe "
            "instrukcji SQL. Pandas nie wymaga "
            "tworzenia osobnego obiektu ORM "
            "dla kazdego produktu."
        )
    }

    print("\nWYJASNIENIE")
    print(explanations[winner["method_id"]])

    print(
        "\nWyniki dotycza badanego srodowiska, "
        "datasetu i konfiguracji SQLite."
    )



# ==================================================
# GENERATOR RAPORTU MARKDOWN
# ==================================================

def generate_benchmark_report(
    payload=None,
    path=None
):

    """Generuje raport na podstawie wynikow benchmarku."""

    if payload is None:
        payload = load_benchmark_results()

    path = REPORT_PATH if path is None else Path(path)

    results = payload["measurements"]
    config = payload["configuration"]
    environment = payload["environment"]
    stats = payload["dataset_statistics"]

    summaries = summarize_benchmarks(
        results,
        expected_repeats=config["repeats"]
    )

    winner = get_fastest_method(summaries)

    ranking = sorted(
        summaries,
        key=lambda s: (
            s["mean_seconds"],
            s["method_id"]
        )
    )

    maximum = max(
        s["mean_seconds"]
        for s in summaries
    )

    count = config["product_count"]
    repeats = config["repeats"]
    chunk_size = config["pandas_chunk_size"]

    chunks = math.ceil(count / chunk_size)

    lines = []

    def add(*values):
        lines.extend(values)

    add(
        "# Lekcja 14 - Zadanie 17",
        "",
        "## Performance: Bulk Insert",
        "",
        "## 1. Cel eksperymentu",
        "",
        "Porownanie wydajnosci trzech metod "
        "zapisu produktow do bazy SQLite.",
        "",
        "Kazda metoda zapisuje identyczny dataset.",
        "",
        "## 2. Srodowisko techniczne",
        "",
        "| Parametr | Wartosc |",
        "|---|---|"
    )

    for key, value in environment.items():

        add(f"| {key} | {value} |")

    add(
        "",
        f"- Rozpoczecie: {payload['started_at']}",
        f"- Zakonczenie: {payload['finished_at']}",
        "",
        "## 3. Charakterystyka datasetu",
        "",
        "| Parametr | Wartosc |",
        "|---|---:|",
        f"| Produkty | {count:,} |",
        f"| Kategorie | {stats['category_count']} |",
        f"| Unikalne nazwy | {stats['unique_names']:,} |",
        f"| Brakujace wartosci | {stats['missing_values']} |",
        f"| Random seed | {config['random_seed']} |",
        f"| Minimalna cena | {stats['min_price']:.2f} PLN |",
        f"| Maksymalna cena | {stats['max_price']:.2f} PLN |",
        f"| Srednia cena | {stats['mean_price']:.2f} PLN |",
        f"| Mediana ceny | {stats['median_price']:.2f} PLN |",
        f"| Suma cen | {stats['total_price']:,.2f} PLN |",
        f"| Pamiec DataFrame | {stats['memory_bytes'] / 1024**2:.4f} MiB |",
        "",
        "### Rozklad kategorii",
        "",
        "| Kategoria | Produkty | Udzial |",
        "|---|---:|---:|"
    )

    for category, quantity in sorted(
        stats["category_distribution"].items()
    ):

        add(
            f"| {category} | {quantity:,} | "
            f"{quantity / count * 100:.2f}% |"
        )

    add(
        "",
        "## 4. Porownywane metody",
        "",
        "### Metoda 1 - add() + commit per row",
        "",
        "- Osobny obiekt ORM dla kazdego produktu.",
        "- Osobny commit dla kazdego rekordu.",
        f"- {count:,} transakcji zapisu na pomiar.",
        "",
        "### Metoda 2 - add_all() + single commit",
        "",
        "- Utworzenie listy obiektow ORM.",
        "- Dodanie wszystkich obiektow przez add_all().",
        "- Jeden commit na koncu.",
        "",
        "### Metoda 3 - Pandas to_sql(multi)",
        "",
        "- Bez tworzenia obiektow Product dla kazdego rekordu.",
        "- Wielowierszowe instrukcje INSERT.",
        f"- Rozmiar partii: {chunk_size} produktow.",
        f"- Liczba partii na pomiar: {chunks}.",
        "- Jedna transakcja dla wszystkich partii.",
        "",
        "## 5. Metodologia pomiarow",
        "",
        f"- Liczba produktow na pomiar: {count:,}.",
        f"- Powtorzenia kazdej metody: {repeats}.",
        f"- Laczna liczba pomiarow: {len(results)}.",
        "- Pomiar czasu: time.perf_counter().",
        "- Identyczny DataFrame dla wszystkich metod.",
        "- Czyszczenie tabeli przed kazdym pomiarem.",
        "- Rotacyjna kolejnosc metod.",
        "- Generowanie danych poza pomiarem.",
        "- Weryfikacja danych poza pomiarem.",
        "- Commit i przygotowanie obiektow wewnatrz metody "
        "sa uwzglednione w czasie.",
        "",
        "## 6. Surowe wyniki",
        "",
        "| Metoda | Powtorzenie | Rekordy | Czas [s] | Rekordy/s |",
        "|---|---:|---:|---:|---:|"
    )

    names = {
        s["method_id"]: s["method_name"]
        for s in summaries
    }

    for result in results:

        add(
            f"| {names[result['method_id']]} "
            f"| {result['repetition']} "
            f"| {result['inserted_count']:,} "
            f"| {result['elapsed_seconds']:.6f} "
            f"| {result['records_per_second']:,.2f} |"
        )

    add(
        "",
        f"Lacznie zapisano: "
        f"**{sum(r['inserted_count'] for r in results):,} rekordow**.",
        "",
        f"Czas samego zapisu: "
        f"{payload['total_insert_seconds']:.6f} s.",
        "",
        f"Czas calego benchmarku: "
        f"{payload['wall_elapsed_seconds']:.6f} s.",
        "",
        "## 7. Porownanie wydajnosci",
        "",
        "| Metoda | Srednia [s] | Rekordy/s | Speedup | Redukcja czasu |",
        "|---|---:|---:|---:|---:|"
    )

    for summary in summaries:

        add(
            f"| {summary['method_name']} "
            f"| {summary['mean_seconds']:.6f} "
            f"| {summary['records_per_second']:,.2f} "
            f"| {summary['speedup']:.2f}x "
            f"| {summary['time_reduction_percent']:.2f}% |"
        )

    add(
        "",
        "Speedup = sredni czas metody 1 / sredni czas badanej metody.",
        "",
        "Rekordy/s = liczba rekordow / sredni czas zapisu.",
        "",
        "## 8. Analiza statystyczna",
        "",
        "| Metoda | Minimum [s] | Maksimum [s] | Std [s] | CV [%] |",
        "|---|---:|---:|---:|---:|"
    )

    for summary in summaries:

        add(
            f"| {summary['method_name']} "
            f"| {summary['min_seconds']:.6f} "
            f"| {summary['max_seconds']:.6f} "
            f"| {summary['std_seconds']:.6f} "
            f"| {summary['cv_percent']:.2f} |"
        )

    stable = min(
        summaries,
        key=lambda s: s["cv_percent"]
    )

    add(
        "",
        "Odchylenie standardowe obliczono dla proby.",
        "",
        "CV = odchylenie standardowe / srednia * 100%.",
        "",
        f"Najmniejsza zmiennosc: **{stable['method_name']}**, "
        f"CV = {stable['cv_percent']:.2f}%.",
        "",
        "## 9. Tekstowe porownanie czasow",
        "",
        "```text"
    )

    for summary in summaries:

        bar = create_text_bar(
            summary["mean_seconds"],
            maximum
        )

        add(
            f"{summary['method_name']:<30} "
            f"{bar:<{BAR_WIDTH}} "
            f"{summary['mean_seconds']:.6f} s"
        )

    add(
        "```",
        "",
        "Krotszy slupek oznacza lepszy wynik.",
        "",
        "Najwolniejsza metoda otrzymuje 40 znakow.",
        "Minimalna dlugosc dodatniego slupka to jeden znak.",
        "",
        "## 10. Transakcje i batching",
        "",
        "| Parametr | Metoda 1 | Metoda 2 | Metoda 3 |",
        "|---|---:|---:|---:|",
        f"| Rekordy na pomiar | {count:,} | {count:,} | {count:,} |",
        f"| Commity na pomiar | {count:,} | 1 | 1 |",
        f"| Commity we wszystkich powtorzeniach | "
        f"{count * repeats:,} | {repeats} | {repeats} |",
        f"| Partie Pandas na pomiar | - | - | {chunks} |",
        "",
        "Czeste commity zwiekszaja koszt obslugi transakcji "
        "i synchronizacji danych z dyskiem.",
        "",
        "Metoda 2 ogranicza liczbe commitow.",
        "",
        "Metoda 3 dodatkowo wykorzystuje wielowierszowe INSERT.",
        "",
        "Liczby commitow wynikaja z implementacji metod. "
        "Nie byly mierzone licznikami zdarzen "
        "podczas wlasciwego benchmarku.",
        "",
        "## 11. Weryfikacja identycznosci danych",
        "",
        "Logiczna suma kontrolna SHA-256:",
        "",
        "```text",
        config["dataset_checksum"],
        "```",
        "",
        "| Pomiar | Metoda | Zgodnosc |",
        "|---:|---|---|"
    )

    for number, result in enumerate(results, start=1):

        verified = (
            result["data_verified"] is True
            and result["dataset_checksum"]
            == config["dataset_checksum"]
        )

        add(
            f"| {number} "
            f"| {names[result['method_id']]} "
            f"| {'OK' if verified else 'BLAD'} |"
        )

    add(
        "",
        "Weryfikacja obejmuje liczbe rekordow, identyfikatory, "
        "nazwy, kategorie, ceny, sume cen i SHA-256.",
        "",
        "## 12. Atomowosc transakcji",
        "",
        "| Metoda | Zachowanie w przypadku bledu zapisu |",
        "|---|---|",
        "| Metoda 1 | Wczesniejsze commity pozostaja w bazie |",
        "| Metoda 2 | Wycofanie calej transakcji |",
        "| Metoda 3 | Wycofanie wszystkich partii transakcji |",
        "",
        "Zachowanie potwierdzono we wczesniejszych "
        "testach na tymczasowych bazach SQLite.",
        "",
        "## 13. Ranking metod",
        ""
    )

    for position, summary in enumerate(ranking, start=1):

        add(
            f"{position}. **{summary['method_name']}** - "
            f"{summary['mean_seconds']:.6f} s."
        )

    add(
        "",
        "## 14. Ograniczenia eksperymentu",
        "",
        "- Wyniki dotycza konkretnego komputera i srodowiska WSL2.",
        "- Wykorzystano SQLite, a nie serwerowa baze danych.",
        "- Wykonano tylko trzy powtorzenia kazdej metody.",
        "- Wyniki moga zalezec od obciazenia systemu i dysku.",
        "- Czyszczenie tabeli nie odtwarza fizycznie pliku bazy.",
        "- Rozmiar partii Pandas wynosi 200 rekordow.",
        "- Nie badano innych rozmiarow partii.",
        "- Typ Float nie jest optymalnym typem "
        "dla produkcyjnych danych finansowych.",
        "- Wyniki nie dowodza uniwersalnej przewagi "
        "jednej metody we wszystkich zastosowaniach.",
        "",
        "## 15. Wnioski koncowe",
        "",
        f"Najszybsza metoda: **{winner['method_name']}**.",
        "",
        f"- Sredni czas: {winner['mean_seconds']:.6f} s.",
        f"- Speedup: {winner['speedup']:.2f}x.",
        f"- Redukcja czasu: {winner['time_reduction_percent']:.2f}%.",
        f"- Wydajnosc: {winner['records_per_second']:,.2f} rekordow/s.",
        ""
    )

    explanations = {
        1: (
            "W badanym eksperymencie najszybszy byl "
            "zapis pojedynczych rekordow."
        ),
        2: (
            "Ograniczenie liczby commitow zmniejsza "
            "koszt obslugi transakcji."
        ),
        3: (
            "Jeden commit, wielowierszowe INSERT oraz "
            "brak koniecznosci tworzenia osobnego obiektu ORM "
            "dla kazdego produktu ograniczaja narzut zapisu."
        )
    }

    add(
        explanations[winner["method_id"]],
        "",
        "Eksperyment pokazuje znaczenie transakcji "
        "oraz batchingu w procesach przetwarzania danych.",
        "",
        "Raport wygenerowany automatycznie "
        "na podstawie zapisanych pomiarow.",
        ""
    )

    report = "\n".join(lines)

    path.write_text(
        report,
        encoding="utf-8"
    )

    return path



# ==================================================
# PROGRAM GLOWNY - CLI
# ==================================================

import argparse
import platform

from datetime import datetime
from importlib.metadata import version


def run_new_experiment():

    """Uruchamia benchmark bez nadpisywania oryginalnych plikow."""

    global engine, SessionLocal, DATABASE_PATH

    directory = (
        BASE_DIR
        / "benchmark_runs"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    directory.mkdir(
        parents=True,
        exist_ok=False
    )

    database_path = directory / "bulk_insert.db"
    results_path = directory / "zadanie17_wyniki.json"
    report_path = directory / "zadanie17_raport.md"

    original_engine = engine
    original_session = SessionLocal
    original_database_path = DATABASE_PATH

    benchmark_engine = create_engine(
        f"sqlite:///{database_path}",
        echo=False
    )

    try:

        engine = benchmark_engine
        SessionLocal = sessionmaker(bind=engine)
        DATABASE_PATH = database_path

        initialize_database()

        df = generate_dataset()

        validate_dataset(df, PRODUCT_COUNT)

        print_dataset_summary(df)

        environment = {
            "Python": platform.python_version(),
            "System": platform.platform(),
            "SQLAlchemy": version("sqlalchemy"),
            "Pandas": pd.__version__,
            "NumPy": np.__version__,
            **check_connection()
        }

        started_at = datetime.now().isoformat(
            timespec="seconds"
        )

        started = time.perf_counter()

        results = run_benchmarks(
            df,
            repeats=BENCHMARK_REPEATS,
            verbose=True
        )

        wall_elapsed = time.perf_counter() - started

        finished_at = datetime.now().isoformat(
            timespec="seconds"
        )

        payload = {
            "lesson": 14,
            "task": 17,
            "started_at": started_at,
            "finished_at": finished_at,
            "environment": environment,
            "configuration": {
                "product_count": PRODUCT_COUNT,
                "repeats": BENCHMARK_REPEATS,
                "random_seed": RANDOM_SEED,
                "pandas_chunk_size": PANDAS_CHUNK_SIZE,
                "dataset_checksum": calculate_dataset_checksum(df)
            },
            "dataset_statistics": get_dataset_statistics(df),
            "measurements": results,
            "total_insert_seconds": sum(
                r["elapsed_seconds"]
                for r in results
            ),
            "wall_elapsed_seconds": wall_elapsed
        }

        summaries = summarize_benchmarks(
            results,
            expected_repeats=BENCHMARK_REPEATS
        )

        results_path.write_text(
            json.dumps(
                payload,
                indent=4,
                ensure_ascii=False
            ) + "\n",
            encoding="utf-8"
        )

        generate_benchmark_report(
            payload,
            report_path
        )

        print_benchmark_summary(summaries)
        print_benchmark_conclusion(summaries)

        print("\nPLIKI NOWEGO EKSPERYMENTU")
        print(f"Baza:   {database_path}")
        print(f"Wyniki: {results_path}")
        print(f"Raport: {report_path}")

        return directory

    finally:

        benchmark_engine.dispose()

        engine = original_engine
        SessionLocal = original_session
        DATABASE_PATH = original_database_path


def main():

    """Obsluguje argumenty wiersza polecen."""

    parser = argparse.ArgumentParser(
        description="Lekcja 14 - Performance: Bulk Insert"
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--benchmark",
        action="store_true",
        help="Uruchamia nowy benchmark w osobnym katalogu."
    )

    modes.add_argument(
        "--report",
        action="store_true",
        help="Generuje raport z zapisanych wynikow."
    )

    args = parser.parse_args()

    try:

        if args.benchmark:

            run_new_experiment()

            return 0

        payload = load_benchmark_results()

        summaries = summarize_benchmarks(
            payload["measurements"],
            expected_repeats=payload["configuration"]["repeats"]
        )

        if args.report:

            path = generate_benchmark_report(payload)

            print(f"Wygenerowano raport: {path}")

            return 0

        print_benchmark_measurements(
            payload["measurements"]
        )

        print_benchmark_summary(summaries)

        print_benchmark_conclusion(summaries)

        print(f"\nWyniki: {RESULTS_PATH}")
        print(f"Raport: {REPORT_PATH}")

        return 0

    finally:

        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
