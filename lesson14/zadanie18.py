"""
Lekcja 14 - Zadanie 18 - Soft Delete Pattern

Implementacja logicznego usuwania rekordow
z wykorzystaniem SQLAlchemy ORM.
"""

from pathlib import Path
from datetime import datetime, timezone

import sqlite3
import sqlalchemy
import random

from decimal import Decimal

from sqlalchemy import (
    create_engine,
    text,
    Column,
    Boolean,
    DateTime,
    Integer,
    String,
    Numeric,
    CheckConstraint,
    inspect,
    select,
    func,
    false
)
from sqlalchemy.orm import declarative_base, sessionmaker


# ==================================================
# KONFIGURACJA
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "soft_delete.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

REPORT_PATH = BASE_DIR / "zadanie18_raport.md"

RANDOM_SEED = 42

PRODUCT_COUNT = 20


# ==================================================
# SQLALCHEMY
# ==================================================

engine = create_engine(
    DATABASE_URL,
    echo=False
)

SessionLocal = sessionmaker(bind=engine)

Base = declarative_base()



# ==================================================
# SOFT DELETE MIXIN
# ==================================================

class SoftDeleteMixin:

    """
    Klasa wielokrotnego uzytku dla modeli ORM.

    is_deleted:
        Informuje, czy rekord zostal logicznie usuniety.

    deleted_at:
        Przechowuje date i czas logicznego usuniecia
        w UTC.
    """

    is_deleted = Column(
        Boolean,
        nullable=False,
        default=False,
        server_default=false()
    )

    deleted_at = Column(
        DateTime(timezone=True),
        nullable=True,
        default=None
    )

    def soft_delete(self):

        """
        Oznacza rekord jako logicznie usuniety.

        Zwraca True, jezeli zmieniono stan rekordu.
        Zwraca False, jezeli rekord byl juz usuniety.

        Nie wykonuje commit.
        """

        if self.is_deleted:

            return False

        self.is_deleted = True

        self.deleted_at = datetime.now(timezone.utc)

        return True

    def delete(self):

        """Logiczne usuniecie zamiast fizycznego."""

        return self.soft_delete()

    def get_deleted_at_utc(self):

        """Zwraca date usuniecia ze strefa UTC."""

        if self.deleted_at is None:

            return None

        if self.deleted_at.tzinfo is None:

            return self.deleted_at.replace(
                tzinfo=timezone.utc
            )

        return self.deleted_at.astimezone(
            timezone.utc
        )

    def restore(self):

        """
        Przywraca logicznie usuniety rekord.

        Zwraca True, jezeli stan zostal zmieniony.
        Zwraca False, jezeli rekord byl juz aktywny.

        Nie wykonuje commit().
        """

        if not self.is_deleted:

            return False

        self.is_deleted = False

        self.deleted_at = None

        return True


# ==================================================
# MODEL PRODUCT
# ==================================================

class Product(SoftDeleteMixin, Base):

    """Model produktu z mechanizmem Soft Delete."""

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
        Numeric(10, 2),
        nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "length(trim(name)) BETWEEN 1 AND 100",
            name="ck_product_name"
        ),

        CheckConstraint(
            "length(trim(category)) BETWEEN 1 AND 50",
            name="ck_product_category"
        ),

        CheckConstraint(
            "price >= 0 AND price <= 99999999.99",
            name="ck_product_price"
        ),

        CheckConstraint(
            "is_deleted IN (0, 1)",
            name="ck_product_deleted_flag"
        ),

        CheckConstraint(
            "(is_deleted = 0 AND deleted_at IS NULL) "
            "OR "
            "(is_deleted = 1 AND deleted_at IS NOT NULL)",
            name="ck_product_delete_state"
        )
    )

    def __repr__(self):

        return (
            f"Product("
            f"id={self.id}, "
            f"name={self.name!r}, "
            f"category={self.category!r}, "
            f"price={self.price}, "
            f"is_deleted={self.is_deleted}, "
            f"deleted_at={self.deleted_at!r})"
        )


# ==================================================
# KONTROLA POLACZENIA
# ==================================================

def check_connection():

    """Sprawdza polaczenie i integralnosc bazy danych."""

    with engine.connect() as connection:

        sqlite_version = connection.execute(
            text("SELECT sqlite_version()")
        ).scalar_one()

        integrity = connection.execute(
            text("PRAGMA integrity_check")
        ).scalar_one()

        tables = connection.execute(
            text(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' "
                "ORDER BY name"
            )
        ).scalars().all()

    return {
        "database_path": str(DATABASE_PATH),
        "database_exists": DATABASE_PATH.is_file(),
        "sqlalchemy_version": sqlalchemy.__version__,
        "sqlite_version": sqlite_version,
        "integrity": integrity,
        "tables": tables
    }



# ==================================================
# INICJALIZACJA BAZY DANYCH
# ==================================================

def initialize_database():

    """Tworzy brakujace tabele bez usuwania danych."""

    Base.metadata.create_all(
        bind=engine
    )

    information = check_connection()

    if information["integrity"] != "ok":

        raise RuntimeError(
            "Niepoprawna integralnosc bazy danych."
        )

    if "products" not in information["tables"]:

        raise RuntimeError(
            "Nie utworzono tabeli products."
        )

    return information


# ==================================================
# ODCZYT SCHEMATU BAZY DANYCH
# ==================================================

def get_database_schema():

    """Odczytuje rzeczywisty schemat bazy SQLite."""

    inspector = inspect(engine)

    schema = {}

    for table_name in inspector.get_table_names():

        schema[table_name] = {
            "columns": inspector.get_columns(
                table_name
            ),

            "primary_key": inspector.get_pk_constraint(
                table_name
            ),

            "foreign_keys": inspector.get_foreign_keys(
                table_name
            ),

            "check_constraints": inspector.get_check_constraints(
                table_name
            ),

            "indexes": inspector.get_indexes(
                table_name
            ),

            "unique_constraints": inspector.get_unique_constraints(
                table_name
            )
        }

    return schema


# ==================================================
# WYSWIETLANIE SCHEMATU
# ==================================================

def print_database_schema():

    """Wyswietla strukture tabel i ograniczen."""

    schema = get_database_schema()

    print("=" * 75)
    print("SCHEMAT BAZY DANYCH - SOFT DELETE")
    print("=" * 75)

    print(f"Baza: {DATABASE_PATH.name}")
    print(f"Liczba tabel: {len(schema)}")

    for table_name, information in schema.items():

        print(f"\nTABELA: {table_name}")
        print("-" * 75)

        print(
            f"{'Kolumna':15} "
            f"{'Typ':20} "
            f"{'Nullable':10} "
            f"{'Default':15}"
        )

        print("-" * 75)

        for column in information["columns"]:

            print(
                f"{column['name']:15} "
                f"{str(column['type']):20} "
                f"{str(column['nullable']):10} "
                f"{str(column['default']):15}"
            )

        print("\nKLUCZ GLOWNY")

        print(
            information["primary_key"][
                "constrained_columns"
            ]
        )

        print("\nOGRANICZENIA CHECK")

        for constraint in sorted(
            information["check_constraints"],
            key=lambda item: item["name"]
        ):

            print(f"\n{constraint['name']}")
            print(f"  {constraint['sqltext']}")

        print("\nPODSUMOWANIE TABELI")

        print(
            f"Kolumny: "
            f"{len(information['columns'])}"
        )

        print(
            f"Klucze obce: "
            f"{len(information['foreign_keys'])}"
        )

        print(
            f"Ograniczenia CHECK: "
            f"{len(information['check_constraints'])}"
        )

        print(
            f"Indeksy: "
            f"{len(information['indexes'])}"
        )

        print(
            f"Ograniczenia UNIQUE: "
            f"{len(information['unique_constraints'])}"
        )

    return schema



# ==================================================
# GENEROWANIE PRODUKTOW
# ==================================================

PRODUCT_CATEGORIES = {
    "Komputery": (
        "Laptop",
        "Monitor",
        "Klawiatura",
        "Mysz"
    ),

    "Elektronika": (
        "Smartfon",
        "Tablet",
        "Sluchawki",
        "Smartwatch"
    ),

    "AGD": (
        "Lodowka",
        "Pralka",
        "Odkurzacz",
        "Ekspres"
    ),

    "Sport": (
        "Rower",
        "Hantle",
        "Bieznia",
        "Mata"
    ),

    "Dom i ogrod": (
        "Biurko",
        "Fotel",
        "Lampa",
        "Kosiarka"
    )
}


def generate_products(seed=RANDOM_SEED):

    """Generuje deterministyczny zestaw produktow."""

    rng = random.Random(seed)

    products = []

    for category, names in PRODUCT_CATEGORIES.items():

        for name in names:

            price = (
                Decimal(rng.randint(1000, 500000))
                / Decimal("100")
            ).quantize(Decimal("0.01"))

            products.append({
                "name": name,
                "category": category,
                "price": price,
                "is_deleted": False,
                "deleted_at": None
            })

    if len(products) != PRODUCT_COUNT:

        raise RuntimeError(
            "Niepoprawna liczba produktow."
        )

    return products


# ==================================================
# ZAPIS PRODUKTOW
# ==================================================

def seed_products():

    """Zapisuje produkty, nie nadpisujac istniejacych."""

    initialize_database()

    data = generate_products()

    with SessionLocal() as session:

        existing = session.execute(
            select(Product.__table__)
        ).mappings().all()

        if existing:

            expected = {
                (
                    item["name"],
                    item["category"],
                    item["price"]
                )
                for item in data
            }

            actual = {
                (
                    item["name"],
                    item["category"],
                    item["price"]
                )
                for item in existing
            }

            if (
                len(existing) != PRODUCT_COUNT
                or actual != expected
            ):

                raise RuntimeError(
                    "Baza zawiera inny lub niepelny dataset. "
                    "Istniejace dane nie zostaly zmienione."
                )

            return {
                "inserted": 0,
                "existing": len(existing),
                "total": len(existing)
            }

        products = [
            Product(**item)
            for item in data
        ]

        session.add_all(products)

        session.commit()

        return {
            "inserted": len(products),
            "existing": 0,
            "total": len(products)
        }


# ==================================================
# STATYSTYKI PRODUKTOW
# ==================================================

def get_product_statistics():

    """Zwraca statystyki wszystkich produktow."""

    with SessionLocal() as session:

        rows = session.execute(
            select(Product.__table__)
            .order_by(Product.__table__.c.id)
        ).mappings().all()

    active = sum(
        not row["is_deleted"]
        for row in rows
    )

    deleted = sum(
        bool(row["is_deleted"])
        for row in rows
    )

    distribution = {}

    for row in rows:

        category = row["category"]

        distribution[category] = (
            distribution.get(category, 0) + 1
        )

    total_price = sum(
        (row["price"] for row in rows),
        Decimal("0.00")
    )

    return {
        "total": len(rows),
        "active": active,
        "deleted": deleted,
        "category_count": len(distribution),
        "category_distribution": dict(
            sorted(distribution.items())
        ),
        "total_price": total_price
    }


# ==================================================
# WYSWIETLANIE PRODUKTOW
# ==================================================

def print_products():

    """Wyswietla wszystkie fizycznie istniejace rekordy."""

    with SessionLocal() as session:

        rows = session.execute(
            select(Product.__table__)
            .order_by(Product.__table__.c.id)
        ).mappings().all()

    print("=" * 90)
    print("LISTA PRODUKTOW")
    print("=" * 90)

    print(
        f"{'ID':5} "
        f"{'Nazwa':20} "
        f"{'Kategoria':18} "
        f"{'Cena [zl]':>12} "
        f"{'Status':15}"
    )

    print("-" * 90)

    for row in rows:

        status = (
            "USUNIETY"
            if row["is_deleted"]
            else "AKTYWNY"
        )

        print(
            f"{row['id']:5} "
            f"{row['name']:20} "
            f"{row['category']:18} "
            f"{row['price']:12.2f} "
            f"{status:15}"
        )

    print("-" * 90)

    print(f"Liczba produktow: {len(rows)}")

    return rows


def print_product_statistics():

    """Wyswietla statystyki datasetu."""

    statistics = get_product_statistics()

    print("=" * 75)
    print("STATYSTYKI PRODUKTOW")
    print("=" * 75)

    print(f"Wszystkie: {statistics['total']}")
    print(f"Aktywne:   {statistics['active']}")
    print(f"Usuniete:  {statistics['deleted']}")
    print(f"Kategorie: {statistics['category_count']}")

    print(
        f"Suma cen:  "
        f"{statistics['total_price']:,.2f} zl"
    )

    print("\nROZKLAD KATEGORII")

    for category, count in (
        statistics["category_distribution"].items()
    ):

        print(f"{category:20}: {count}")

    return statistics



# ==================================================
# BEZPIECZNA SESJA SOFT DELETE
# ==================================================

from sqlalchemy.orm import Session
from sqlalchemy.exc import InvalidRequestError


class SoftDeleteSession(Session):

    """Sesja obslugujaca logiczne usuwanie rekordow."""

    def delete(self, instance):

        """
        Przechwytuje standardowa operacje delete().

        Modele SoftDeleteMixin sa usuwane logicznie.
        Pozostale modele sa usuwane fizycznie.
        """

        if isinstance(instance, SoftDeleteMixin):

            state = inspect(instance)

            if (
                not state.persistent
                or state.session is not self
            ):

                raise InvalidRequestError(
                    "Obiekt musi nalezec do aktywnej sesji."
                )

            instance.soft_delete()

            return None

        return super().delete(instance)

    def permanently_delete(self, instance):

        """
        Fizycznie usuwa logicznie usuniety rekord.

        Zwraca True po zaplanowaniu usuniecia.
        Zwraca False dla aktywnego rekordu lub
        rekordu juz przeznaczonego do usuniecia.

        Nie wykonuje commit().
        """

        if not isinstance(instance, SoftDeleteMixin):

            raise TypeError(
                "Model musi dziedziczyc po SoftDeleteMixin."
            )

        state = inspect(instance)

        if (
            state.session is not self
            or not state.persistent
        ):

            raise InvalidRequestError(
                "Obiekt musi nalezec do aktywnej sesji."
            )

        if instance in self.deleted:

            return False

        if not instance.is_deleted:

            return False

        super().delete(instance)

        return True



# Zachowanie dotychczasowej konfiguracji sesji.

SessionLocal = sessionmaker(
    class_=SoftDeleteSession,
    **SessionLocal.kw
)



# ==================================================
# DOMYSLNE FILTROWANIE SOFT DELETE
# ==================================================

from sqlalchemy import event
from sqlalchemy.orm import with_loader_criteria


@event.listens_for(
    SoftDeleteSession,
    "do_orm_execute"
)
def apply_soft_delete_filter(execute_state):

    """
    Automatycznie ukrywa logicznie usuniete rekordy
    w standardowych zapytaniach ORM SELECT.

    Opcja include_deleted=True wylacza filtrowanie.
    """

    if (
        execute_state.is_select
        and not execute_state.is_column_load
        and not execute_state.is_relationship_load
        and not execute_state.execution_options.get(
            "include_deleted",
            False
        )
    ):

        execute_state.statement = (
            execute_state.statement.options(
                with_loader_criteria(
                    SoftDeleteMixin,
                    lambda cls: cls.is_deleted.is_(False),
                    include_aliases=True
                )
            )
        )



# ==================================================
# ZAPYTANIA SOFT DELETE
# ==================================================

from sqlalchemy import select, func
from decimal import Decimal


def get_active_products(session):

    """Zwraca tylko aktywne produkty."""

    statement = (
        select(Product)
        .where(Product.is_deleted.is_(False))
        .order_by(Product.id)
    )

    return session.scalars(statement).all()


def get_deleted_products(session):

    """Zwraca tylko logicznie usuniete produkty."""

    statement = (
        select(Product)
        .where(Product.is_deleted.is_(True))
        .execution_options(include_deleted=True)
        .order_by(Product.id)
    )

    return session.scalars(statement).all()


def get_all_products(session):

    """Zwraca wszystkie fizycznie istniejace produkty."""

    statement = (
        select(Product)
        .execution_options(include_deleted=True)
        .order_by(Product.id)
    )

    return session.scalars(statement).all()


def get_product_by_id(
    session,
    product_id,
    include_deleted=False
):

    """Wyszukuje produkt wedlug identyfikatora."""

    statement = (
        select(Product)
        .where(Product.id == product_id)
        .execution_options(
            include_deleted=include_deleted
        )
    )

    if not include_deleted:

        statement = statement.where(
            Product.is_deleted.is_(False)
        )

    return session.scalars(
        statement
    ).one_or_none()


# ==================================================
# STATYSTYKI SOFT DELETE
# ==================================================

def get_soft_delete_statistics(session):

    """Oblicza statystyki wszystkich stanow rekordow."""

    def calculate(deleted=None):

        statement = select(
            func.count(Product.id),
            func.sum(Product.price)
        ).execution_options(
            include_deleted=True
        )

        if deleted is not None:

            statement = statement.where(
                Product.is_deleted.is_(deleted)
            )

        count, value = session.execute(
            statement
        ).one()

        return (
            count,
            Decimal(str(value or 0)).quantize(
                Decimal("0.01")
            )
        )

    total, total_value = calculate()

    active, active_value = calculate(False)

    deleted, deleted_value = calculate(True)

    return {
        "total": total,
        "active": active,
        "deleted": deleted,
        "total_value": total_value,
        "active_value": active_value,
        "deleted_value": deleted_value,
        "active_percentage": (
            active / total * 100
            if total else 0.0
        ),
        "deleted_percentage": (
            deleted / total * 100
            if total else 0.0
        )
    }


# ==================================================
# PREZENTACJA DANYCH
# ==================================================

def print_product_list(products, title):

    """Wyswietla liste produktow wraz ze stanem."""

    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)

    print(
        f"{'ID':>3} "
        f"{'Nazwa':20} "
        f"{'Kategoria':15} "
        f"{'Cena [zl]':>12} "
        f"{'Status':12} "
        f"{'Data usuniecia UTC'}"
    )

    print("-" * 110)

    for product in products:

        status = (
            "USUNIETY"
            if product.is_deleted
            else "AKTYWNY"
        )

        deleted_at = product.get_deleted_at_utc()

        date_text = (
            deleted_at.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            if deleted_at is not None
            else "-"
        )

        print(
            f"{product.id:3} "
            f"{product.name:20} "
            f"{product.category:15} "
            f"{product.price:12.2f} "
            f"{status:12} "
            f"{date_text}"
        )

    if not products:

        print("Brak produktow.")

    print("-" * 110)

    print(f"Liczba produktow: {len(products)}")


def print_soft_delete_summary(session):

    """Wyswietla podsumowanie stanu rekordow."""

    statistics = get_soft_delete_statistics(
        session
    )

    print("\n" + "=" * 75)
    print("PODSUMOWANIE SOFT DELETE")
    print("=" * 75)

    print(
        f"Wszystkie produkty: "
        f"{statistics['total']}"
    )

    print(
        f"Aktywne produkty:   "
        f"{statistics['active']}"
    )

    print(
        f"Usuniete produkty:  "
        f"{statistics['deleted']}"
    )

    print("-" * 75)

    print(
        f"Wartosc wszystkich: "
        f"{statistics['total_value']:.2f} zl"
    )

    print(
        f"Wartosc aktywnych:  "
        f"{statistics['active_value']:.2f} zl"
    )

    print(
        f"Wartosc usunietych: "
        f"{statistics['deleted_value']:.2f} zl"
    )

    print("-" * 75)

    print(
        f"Aktywne:  "
        f"{statistics['active_percentage']:.2f}%"
    )

    print(
        f"Usuniete: "
        f"{statistics['deleted_percentage']:.2f}%"
    )

    print("=" * 75)

    return statistics



# ==================================================
# PRZYWRACANIE PRODUKTOW
# ==================================================

def restore_product(session, product_id):

    """
    Przywraca produkt wedlug identyfikatora.

    Zwraca True po zmianie stanu.
    Zwraca False dla aktywnego lub nieistniejacego
    produktu.

    Transakcja jest zarzadzana przez wywolujacego.
    """

    product = get_product_by_id(
        session,
        product_id,
        include_deleted=True
    )

    if product is None:

        return False

    return product.restore()



# ==================================================
# TRWALE USUWANIE PRODUKTOW
# ==================================================

def permanently_delete(session, product_id):

    """
    Fizycznie usuwa produkt wedlug identyfikatora.

    Produkt musi byc wczesniej usuniety logicznie.

    Zwraca True po zaplanowaniu usuniecia.
    Zwraca False dla aktywnego lub nieistniejacego
    produktu.

    Transakcja jest zarzadzana przez wywolujacego.
    """

    if not isinstance(session, SoftDeleteSession):

        raise TypeError(
            "Wymagana jest sesja SoftDeleteSession."
        )

    product = get_product_by_id(
        session,
        product_id,
        include_deleted=True
    )

    if product is None:

        return False

    return session.permanently_delete(product)



# ==================================================
# KOMPLEKSOWA DEMONSTRACJA SOFT DELETE
# ==================================================

def run_soft_delete_demo(verbose=True):

    """
    Demonstruje pelny cykl zycia rekordow.

    Wszystkie operacje wykonywane sa w niezaleznej
    bazie SQLite w pamieci RAM.

    Oryginalna baza danych nie jest modyfikowana.
    """

    demo_engine = create_engine(
        "sqlite:///:memory:",
        echo=False
    )

    DemoSession = sessionmaker(
        bind=demo_engine,
        class_=SoftDeleteSession
    )

    results = {}

    def snapshot(session, key, title):

        statistics = get_soft_delete_statistics(
            session
        )

        results[key] = statistics

        if verbose:

            print("\n" + "=" * 75)
            print(title)
            print("=" * 75)

            print_soft_delete_summary(session)

        return statistics

    try:

        Base.metadata.create_all(demo_engine)

        with DemoSession() as session:

            # ======================================
            # ETAP 1 - POCZATKOWY DATASET
            # ======================================

            session.add_all([
                Product(**item)
                for item in generate_products()
            ])

            session.commit()

            snapshot(
                session,
                "initial",
                "ETAP 1 - POCZATKOWY DATASET"
            )

            # ======================================
            # ETAP 2 - SOFT DELETE
            # ======================================

            deleted_ids = [2, 5, 8, 13, 18]

            for product_id in deleted_ids:

                product = get_product_by_id(
                    session,
                    product_id
                )

                session.delete(product)

            session.commit()

            results["soft_deleted_ids"] = deleted_ids

            snapshot(
                session,
                "after_soft_delete",
                "ETAP 2 - LOGICZNE USUWANIE"
            )

            results["default_filter_works"] = all(
                get_product_by_id(session, product_id)
                is None
                for product_id in deleted_ids
            )

            results["include_deleted_works"] = all(
                get_product_by_id(
                    session,
                    product_id,
                    include_deleted=True
                ) is not None
                for product_id in deleted_ids
            )

            if verbose:

                print_product_list(
                    get_deleted_products(session),
                    "PRODUKTY LOGICZNIE USUNIETE"
                )

            # ======================================
            # ETAP 3 - RESTORE
            # ======================================

            restored_ids = [2, 13]

            for product_id in restored_ids:

                assert restore_product(
                    session,
                    product_id
                ) is True

            session.commit()

            results["restored_ids"] = restored_ids

            snapshot(
                session,
                "after_restore",
                "ETAP 3 - PRZYWRACANIE"
            )

            # ======================================
            # ETAP 4 - HARD DELETE
            # ======================================

            results["active_product_protected"] = (
                permanently_delete(session, 1)
                is False
            )

            permanently_deleted_ids = [5, 8]

            for product_id in permanently_deleted_ids:

                assert permanently_delete(
                    session,
                    product_id
                ) is True

            session.commit()

            results["permanently_deleted_ids"] = (
                permanently_deleted_ids
            )

            snapshot(
                session,
                "after_permanent_delete",
                "ETAP 4 - TRWALE USUWANIE"
            )

            results["permanent_delete_confirmed"] = all(
                get_product_by_id(
                    session,
                    product_id,
                    include_deleted=True
                ) is None
                for product_id in permanently_deleted_ids
            )

            results["restore_after_hard_delete_rejected"] = (
                restore_product(session, 5) is False
            )

            # ======================================
            # ETAP 5 - ROLLBACK
            # ======================================

            product = get_product_by_id(
                session,
                18,
                include_deleted=True
            )

            original_date = product.get_deleted_at_utc()

            assert permanently_delete(
                session,
                18
            ) is True

            session.flush()

            snapshot(
                session,
                "before_rollback",
                "ETAP 5A - PRZED ROLLBACK"
            )

            session.rollback()

            restored = get_product_by_id(
                session,
                18,
                include_deleted=True
            )

            results["rollback_works"] = (
                restored is not None
                and restored.is_deleted is True
                and restored.get_deleted_at_utc()
                == original_date
            )

            snapshot(
                session,
                "final",
                "ETAP 5B - PO ROLLBACK"
            )

            results["final_active_ids"] = [
                p.id
                for p in get_active_products(session)
            ]

            results["final_deleted_ids"] = [
                p.id
                for p in get_deleted_products(session)
            ]

            results["final_all_ids"] = [
                p.id
                for p in get_all_products(session)
            ]

            if verbose:

                print_product_list(
                    get_active_products(session),
                    "KONCOWA LISTA AKTYWNYCH PRODUKTOW"
                )

                print_product_list(
                    get_deleted_products(session),
                    "KONCOWA LISTA USUNIETYCH PRODUKTOW"
                )

        # ==========================================
        # WALIDACJA REZULTATOW
        # ==========================================

        expected_states = {
            "initial": (20, 20, 0),
            "after_soft_delete": (20, 15, 5),
            "after_restore": (20, 17, 3),
            "after_permanent_delete": (18, 17, 1),
            "before_rollback": (17, 17, 0),
            "final": (18, 17, 1)
        }

        for key, expected in expected_states.items():

            statistics = results[key]

            actual = (
                statistics["total"],
                statistics["active"],
                statistics["deleted"]
            )

            assert actual == expected, (
                key, actual, expected
            )

        for key in [
            "default_filter_works",
            "include_deleted_works",
            "active_product_protected",
            "permanent_delete_confirmed",
            "restore_after_hard_delete_rejected",
            "rollback_works"
        ]:

            assert results[key], key

        assert results["final_deleted_ids"] == [18]

        assert results["final_all_ids"] == [
            i for i in range(1, 21)
            if i not in {5, 8}
        ]

        results["success"] = True

        if verbose:

            print("\n" + "=" * 75)
            print("DEMONSTRACJA ZAKONCZONA POMYSLNIE")
            print("=" * 75)

        return results

    finally:

        demo_engine.dispose()



# ==================================================
# GENEROWANIE RAPORTU
# ==================================================

def generate_soft_delete_report(
    results=None,
    report_path=None
):

    """Generuje raport Markdown z demonstracji."""

    if results is None:

        results = run_soft_delete_demo(
            verbose=False
        )

    if report_path is None:

        report_path = REPORT_PATH

    report_path = Path(report_path)

    assert results["success"] is True

    initial = results["initial"]

    final = results["final"]

    restored_value = (
        results["after_restore"]["active_value"]
        - results["after_soft_delete"]["active_value"]
    )

    permanently_deleted_value = (
        initial["total_value"]
        - final["total_value"]
    )

    lines = [
        "# Lekcja 14 - Zadanie 18",
        "",
        "## Soft Delete Pattern",
        "",
        "## 1. Cel zadania",
        "",
        "Implementacja logicznego usuwania rekordow "
        "z wykorzystaniem SQLAlchemy ORM.",
        "",
        "Rekord usuniety logicznie pozostaje w bazie, "
        "ale nie jest widoczny w domyslnych zapytaniach.",
        "",
        "## 2. Srodowisko",
        "",
        f"- SQLAlchemy: {sqlalchemy.__version__}",
        f"- SQLite: {sqlite3.sqlite_version}",
        "- Baza lokalna: soft_delete.db",
        "- Demonstracja: SQLite in-memory",
        f"- Random seed: {RANDOM_SEED}",
        f"- Liczba produktow: {PRODUCT_COUNT}",
        "",
        "## 3. Model danych",
        "",
        "| Kolumna | Typ | Ograniczenia |",
        "|---|---|---|",
        "| id | Integer | Primary Key |",
        "| name | String(100) | NOT NULL |",
        "| category | String(50) | NOT NULL |",
        "| price | Numeric(10,2) | NOT NULL |",
        "| is_deleted | Boolean | NOT NULL, default False |",
        "| deleted_at | DateTime | Nullable |",
        "",
        "## 4. Schemat modelu",
        "",
        "```mermaid",
        "erDiagram",
        "    PRODUCTS {",
        "        int id PK",
        "        string name",
        "        string category",
        "        decimal price",
        "        boolean is_deleted",
        "        datetime deleted_at",
        "    }",
        "```",
        "",
        "## 5. SoftDeleteMixin",
        "",
        "Klasa wielokrotnego uzytku udostepnia "
        "kolumny is_deleted oraz deleted_at.",
        "",
        "Metody:",
        "",
        "- soft_delete()",
        "- delete()",
        "- restore()",
        "- get_deleted_at_utc()",
        "",
        "## 6. SoftDeleteSession",
        "",
        "Nadpisana metoda Session.delete() wykonuje "
        "logiczne usuwanie modeli SoftDeleteMixin.",
        "",
        "Pozostale modele zachowuja standardowe "
        "zachowanie SQLAlchemy.",
        "",
        "## 7. Domyslny zakres zapytan",
        "",
        "Mechanizm do_orm_execute oraz "
        "with_loader_criteria automatycznie "
        "filtruje aktywne rekordy ORM.",
        "",
        "```python",
        "select(Product)",
        "```",
        "",
        "Odczyt wszystkich rekordow:",
        "",
        "```python",
        "select(Product).execution_options(",
        "    include_deleted=True",
        ")",
        "```",
        "",
        "## 8. Funkcje dostepu do danych",
        "",
        "| Funkcja | Przeznaczenie |",
        "|---|---|",
        "| get_active_products() | Aktywne produkty |",
        "| get_deleted_products() | Usuniete logicznie |",
        "| get_all_products() | Wszystkie rekordy |",
        "| get_product_by_id() | Wyszukiwanie wedlug ID |",
        "| get_soft_delete_statistics() | Statystyki |",
        "| restore_product() | Przywracanie wedlug ID |",
        "| permanently_delete() | Trwale usuwanie |",
        "",
        "## 9. Cykl zycia rekordu",
        "",
        "```mermaid",
        "flowchart TD",
        "    A[Aktywny rekord]",
        "    B[Logicznie usuniety]",
        "    C[Fizycznie usuniety]",
        "    A -->|soft_delete| B",
        "    B -->|restore| A",
        "    B -->|permanently_delete| C",
        "```",
        "",
        "## 10. Wyniki demonstracji",
        "",
        "| Etap | Wszystkie | Aktywne | Usuniete |",
        "|---|---:|---:|---:|"
    ]

    stages = [
        ("initial", "Poczatkowy dataset"),
        ("after_soft_delete", "Soft Delete"),
        ("after_restore", "Restore"),
        ("after_permanent_delete", "Permanent Delete"),
        ("before_rollback", "Przed rollback"),
        ("final", "Po rollback")
    ]

    for key, label in stages:

        statistics = results[key]

        lines.append(
            f"| {label} "
            f"| {statistics['total']} "
            f"| {statistics['active']} "
            f"| {statistics['deleted']} |"
        )

    lines.extend([
        "",
        "## 11. Operacje na produktach",
        "",
        f"- Logicznie usuniete ID: "
        f"{results['soft_deleted_ids']}",
        f"- Przywrocone ID: "
        f"{results['restored_ids']}",
        f"- Fizycznie usuniete ID: "
        f"{results['permanently_deleted_ids']}",
        f"- Koncowe logicznie usuniete ID: "
        f"{results['final_deleted_ids']}",
        "",
        "## 12. Statystyki finansowe",
        "",
        "| Parametr | Wartosc PLN |",
        "|---|---:|",
        f"| Poczatkowa wartosc produktow "
        f"| {initial['total_value']:.2f} |",
        f"| Wartosc przywroconych produktow "
        f"| {restored_value:.2f} |",
        f"| Wartosc fizycznie usunietych "
        f"| {permanently_deleted_value:.2f} |",
        f"| Koncowa wartosc wszystkich "
        f"| {final['total_value']:.2f} |",
        f"| Koncowa wartosc aktywnych "
        f"| {final['active_value']:.2f} |",
        f"| Koncowa wartosc usunietych "
        f"| {final['deleted_value']:.2f} |",
        "",
        "## 13. Instrukcje SQL",
        "",
        "Logiczne usuwanie:",
        "",
        "```sql",
        "UPDATE products",
        "SET is_deleted = 1, deleted_at = ?",
        "WHERE id = ?;",
        "```",
        "",
        "Przywracanie:",
        "",
        "```sql",
        "UPDATE products",
        "SET is_deleted = 0, deleted_at = NULL",
        "WHERE id = ?;",
        "```",
        "",
        "Trwale usuwanie:",
        "",
        "```sql",
        "DELETE FROM products WHERE id = ?;",
        "```",
        "",
        "## 14. Zabezpieczenia",
        "",
        "- Piec ograniczen CHECK.",
        "- Spojnosc is_deleted i deleted_at.",
        "- Ochrona aktywnych rekordow przed hard delete.",
        "- Kontrola przynaleznosci obiektu do sesji.",
        "- Brak automatycznego commit() w metodach.",
        "- Obsluga rollback().",
        "- Idempotentne logiczne usuwanie i przywracanie.",
        "",
        "## 15. Walidacja demonstracji",
        "",
        "| Mechanizm | Wynik |",
        "|---|---|"
    ])

    validations = [
        (
            "default_filter_works",
            "Domyslny filtr"
        ),
        (
            "include_deleted_works",
            "Odczyt usunietych rekordow"
        ),
        (
            "active_product_protected",
            "Ochrona aktywnego produktu"
        ),
        (
            "permanent_delete_confirmed",
            "Trwale usuwanie"
        ),
        (
            "restore_after_hard_delete_rejected",
            "Brak restore po hard delete"
        ),
        (
            "rollback_works",
            "Rollback"
        )
    ]

    for key, label in validations:

        status = "PASS" if results[key] else "FAIL"

        lines.append(
            f"| {label} | {status} |"
        )

    lines.extend([
        "",
        "## 16. Ograniczenia",
        "",
        "- SQLite nie zachowuje informacji o strefie "
        "czasowej w typie DateTime.",
        "- Daty usuniecia interpretowane sa jako UTC.",
        "- SQLite Numeric nie zapewnia natywnej "
        "dokladnej arytmetyki dziesietnej.",
        "- Surowy SQL oraz operacje bulk DELETE "
        "moga ominac zabezpieczenia sesji.",
        "- Session.get() moze korzystac z identity map.",
        "- Zalecana funkcja get_product_by_id() "
        "wykonuje jawne zapytanie z filtrem.",
        "- Przywracanie nie zachowuje historii "
        "poprzednich usuniec.",
        "- Rozwiazanie nie implementuje pelnego audytu "
        "ani kontroli uprawnien uzytkownikow.",
        "",
        "## 17. Realizacja wymagan",
        "",
        "| Wymaganie | Status |",
        "|---|---|",
        "| Model z Soft Delete | Zrealizowane |",
        "| is_deleted Boolean | Zrealizowane |",
        "| deleted_at DateTime | Zrealizowane |",
        "| Metoda soft_delete() | Zrealizowane |",
        "| Nadpisanie delete() | Zrealizowane |",
        "| Domyslny query scope | Zrealizowane |",
        "| permanently_delete() | Zrealizowane |",
        "| Demonstracja dzialania | Zrealizowane |",
        "",
        "## 18. Wnioski",
        "",
        "Soft Delete pozwala zachowac rekordy "
        "i przywracac je bez ponownego tworzenia.",
        "",
        "Permanent Delete umozliwia fizyczne "
        "usuniecie rekordow.",
        "",
        "Demonstracja wykonuje operacje w niezaleznej "
        "bazie w pamieci RAM.",
        "",
        "Wszystkie etapy demonstracji zakonczone "
        "pomyslnie.",
        ""
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return report_path



# ==================================================
# PROGRAM GLOWNY
# ==================================================

def main():

    """Uruchamia demonstracje mechanizmu Soft Delete."""

    import argparse

    parser = argparse.ArgumentParser(
        description="Zadanie 18 - Soft Delete Pattern"
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Demonstracja bez szczegolowych tabel"
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--schema",
        action="store_true",
        help="Wyswietla schemat lokalnej bazy"
    )

    modes.add_argument(
        "--report-only",
        action="store_true",
        help="Generuje raport Markdown"
    )

    args = parser.parse_args()

    try:

        if args.schema:

            initialize_database()

            print_database_schema()

            return 0

        print("=" * 75)
        print("ZADANIE 18 - SOFT DELETE PATTERN")
        print("=" * 75)

        results = run_soft_delete_demo(
            verbose=not (
                args.quiet or args.report_only
            )
        )

        report = generate_soft_delete_report(
            results
        )

        final = results["final"]

        print("\nKONCOWE PODSUMOWANIE")
        print("-" * 75)

        print(
            "Wszystkie produkty:",
            final["total"]
        )

        print(
            "Aktywne produkty:",
            final["active"]
        )

        print(
            "Logicznie usuniete:",
            final["deleted"]
        )

        print(
            "Fizycznie usuniete:",
            len(results["permanently_deleted_ids"])
        )

        print(
            f"Wartosc produktow: "
            f"{final['total_value']:.2f} zl"
        )

        print(
            f"Wartosc aktywnych: "
            f"{final['active_value']:.2f} zl"
        )

        print(
            f"Wartosc usunietych: "
            f"{final['deleted_value']:.2f} zl"
        )

        print("\nRaport:", report)

        print(
            "Rozmiar raportu:",
            report.stat().st_size,
            "B"
        )

        print(
            "\nZADANIE 18 ZAKONCZONE POMYSLNIE."
        )

        return 0

    finally:

        engine.dispose()


if __name__ == "__main__":

    raise SystemExit(main())
