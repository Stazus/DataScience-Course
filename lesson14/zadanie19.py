"""
Lekcja 14 - Zadanie 19
Auditing - Historia zmian

System automatycznego rejestrowania zmian
z wykorzystaniem SQLAlchemy ORM.
"""

# ==================================================
# IMPORTY
# ==================================================

from pathlib import Path
from datetime import datetime, timezone

import sqlite3
import sqlalchemy

from sqlalchemy import (
    create_engine,
    text,
    inspect
)

from sqlalchemy.orm import (
    declarative_base,
    sessionmaker
)


# ==================================================
# KONFIGURACJA
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "auditing.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

REPORT_PATH = BASE_DIR / "zadanie19_raport.md"

RANDOM_SEED = 42

DEFAULT_USER = "system"

AUDIT_ACTIONS = (
    "INSERT",
    "UPDATE",
    "DELETE"
)


# ==================================================
# KONFIGURACJA SQLALCHEMY
# ==================================================

engine = create_engine(
    DATABASE_URL,
    echo=False
)

SessionLocal = sessionmaker(
    bind=engine
)

Base = declarative_base()


# ==================================================
# KONTROLA POLACZENIA
# ==================================================

def check_connection():

    """Sprawdza polaczenie i integralnosc bazy."""

    with engine.connect() as connection:

        connection_test = connection.execute(
            text("SELECT 1")
        ).scalar_one()

        integrity = connection.execute(
            text("PRAGMA integrity_check")
        ).scalar_one()

        foreign_keys = connection.execute(
            text("PRAGMA foreign_keys")
        ).scalar_one()

        tables = inspect(
            connection
        ).get_table_names()

    return {
        "database_path": str(DATABASE_PATH),
        "database_exists": DATABASE_PATH.is_file(),
        "database_url": DATABASE_URL,
        "sqlalchemy_version": sqlalchemy.__version__,
        "sqlite_version": sqlite3.sqlite_version,
        "connection_test": connection_test,
        "integrity": integrity,
        "foreign_keys": foreign_keys,
        "tables": tables
    }



# ==================================================
# IMPORTY MODELU AUDYTOWEGO
# ==================================================

from sqlalchemy import (
    Column,
    Integer,
    String,
    JSON,
    DateTime,
    CheckConstraint,
    Index
)


# ==================================================
# MODEL AUDIT LOG
# ==================================================

class AuditLog(Base):

    """Przechowuje historie zmian rekordow."""

    __tablename__ = "audit_log"

    id = Column(
        Integer,
        primary_key=True
    )

    table_name = Column(
        String(100),
        nullable=False
    )

    record_id = Column(
        Integer,
        nullable=False
    )

    action = Column(
        String(10),
        nullable=False
    )

    old_value = Column(
        JSON(none_as_null=True),
        nullable=True
    )

    new_value = Column(
        JSON(none_as_null=True),
        nullable=True
    )

    timestamp = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )

    user = Column(
        String(100),
        nullable=False,
        default=DEFAULT_USER
    )

    __table_args__ = (

        CheckConstraint(
            "length(trim(table_name)) BETWEEN 1 AND 100",
            name="ck_audit_table_name"
        ),

        CheckConstraint(
            "record_id > 0",
            name="ck_audit_record_id"
        ),

        CheckConstraint(
            "action IN ('INSERT', 'UPDATE', 'DELETE')",
            name="ck_audit_action"
        ),

        CheckConstraint(
            "length(trim(user)) BETWEEN 1 AND 100",
            name="ck_audit_user"
        ),

        CheckConstraint(
            """
            (
                action = 'INSERT'
                AND old_value IS NULL
                AND new_value IS NOT NULL
            )
            OR
            (
                action = 'UPDATE'
                AND old_value IS NOT NULL
                AND new_value IS NOT NULL
            )
            OR
            (
                action = 'DELETE'
                AND old_value IS NOT NULL
                AND new_value IS NULL
            )
            """,
            name="ck_audit_action_values"
        ),

        CheckConstraint(
            """
            (old_value IS NULL OR json_type(old_value) = 'object')
            AND
            (new_value IS NULL OR json_type(new_value) = 'object')
            """,
            name="ck_audit_json_objects"
        ),

        Index(
            "ix_audit_table_record",
            "table_name",
            "record_id"
        ),

        Index(
            "ix_audit_timestamp",
            "timestamp"
        ),

        Index(
            "ix_audit_user_action",
            "user",
            "action"
        ),

        {
            "sqlite_autoincrement": True
        }
    )

    def get_timestamp_utc(self):

        """Zwraca czas operacji w UTC."""

        if self.timestamp is None:

            return None

        if self.timestamp.tzinfo is None:

            return self.timestamp.replace(
                tzinfo=timezone.utc
            )

        return self.timestamp.astimezone(
            timezone.utc
        )

    def to_dict(self):

        """Zwraca wpis audytowy jako slownik."""

        timestamp = self.get_timestamp_utc()

        return {
            "id": self.id,
            "table_name": self.table_name,
            "record_id": self.record_id,
            "action": self.action,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "timestamp": (
                timestamp.isoformat()
                if timestamp is not None
                else None
            ),
            "user": self.user
        }

    def __repr__(self):

        return (
            f"AuditLog("
            f"id={self.id}, "
            f"table_name={self.table_name!r}, "
            f"record_id={self.record_id}, "
            f"action={self.action!r}, "
            f"user={self.user!r}, "
            f"timestamp={self.timestamp!r}"
            f")"
        )



# ==================================================
# IMPORTY MODELU PRODUCT
# ==================================================

from decimal import Decimal

from sqlalchemy import Numeric


# ==================================================
# MODEL PRODUCT
# ==================================================

class Product(Base):

    """Model produktu podlegajacego audytowi."""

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

    stock = Column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0")
    )

    __table_args__ = (

        CheckConstraint(
            """
            length(trim(name)) >= 1
            AND length(name) <= 100
            """,
            name="ck_product_name"
        ),

        CheckConstraint(
            """
            length(trim(category)) >= 1
            AND length(category) <= 50
            """,
            name="ck_product_category"
        ),

        CheckConstraint(
            "price >= 0 AND price <= 99999999.99",
            name="ck_product_price"
        ),

        CheckConstraint(
            "stock >= 0 AND typeof(stock) = 'integer'",
            name="ck_product_stock"
        ),

        Index(
            "ix_product_category",
            "category"
        ),

        {
            "sqlite_autoincrement": True
        }
    )

    def to_dict(self):

        """Zwraca pelna migawke produktu."""

        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "price": (
                format(
                    Decimal(str(self.price)),
                    ".2f"
                )
                if self.price is not None
                else None
            ),
            "stock": self.stock
        }

    def __repr__(self):

        return (
            f"Product("
            f"id={self.id}, "
            f"name={self.name!r}, "
            f"category={self.category!r}, "
            f"price={self.price!r}, "
            f"stock={self.stock}"
            f")"
        )



# ==================================================
# ZARZADZANIE SCHEMATEM BAZY
# ==================================================

def create_tables():

    """Tworzy brakujace tabele bez usuwania danych."""

    Base.metadata.create_all(
        bind=engine,
        checkfirst=True
    )

    return inspect(engine).get_table_names()


def get_database_schema():

    """Zwraca fizyczna strukture bazy danych."""

    inspector = inspect(engine)

    schema = {}

    for table_name in inspector.get_table_names():

        columns = inspector.get_columns(
            table_name
        )

        primary_key = inspector.get_pk_constraint(
            table_name
        )

        foreign_keys = inspector.get_foreign_keys(
            table_name
        )

        constraints = inspector.get_check_constraints(
            table_name
        )

        indexes = inspector.get_indexes(
            table_name
        )

        schema[table_name] = {
            "columns": [
                {
                    "name": column["name"],
                    "type": str(column["type"]),
                    "nullable": column["nullable"],
                    "default": column.get("default")
                }
                for column in columns
            ],
            "primary_key": primary_key[
                "constrained_columns"
            ],
            "foreign_keys": foreign_keys,
            "check_constraints": constraints,
            "indexes": indexes
        }

    return schema


def print_database_schema():

    """Wyswietla szczegoly struktury bazy."""

    schema = get_database_schema()

    print("=" * 75)
    print("STRUKTURA BAZY AUDITING.DB")
    print("=" * 75)

    for table_name, information in schema.items():

        print(f"\nTABELA: {table_name}")

        print("-" * 75)

        print("\nKOLUMNY")

        for column in information["columns"]:

            print(
                f"{column['name']:20} "
                f"{column['type']:20} "
                f"nullable={column['nullable']}"
            )

        print(
            "\nKLUCZ GLOWNY:",
            information["primary_key"]
        )

        print("\nOGRANICZENIA CHECK")

        for constraint in information[
            "check_constraints"
        ]:

            print(
                constraint["name"],
                ":",
                constraint["sqltext"]
            )

        print("\nINDEKSY")

        for index in information["indexes"]:

            print(
                index["name"],
                index["column_names"]
            )

        print(
            "\nKLUCZE OBCE:",
            len(information["foreign_keys"])
        )

    print("\n" + "=" * 75)
    print("PODSUMOWANIE SCHEMATU")
    print("=" * 75)

    print("Liczba tabel:", len(schema))

    print(
        "Liczba kolumn:",
        sum(
            len(item["columns"])
            for item in schema.values()
        )
    )

    print(
        "Liczba kluczy glownych:",
        sum(
            bool(item["primary_key"])
            for item in schema.values()
        )
    )

    print(
        "Liczba ograniczen CHECK:",
        sum(
            len(item["check_constraints"])
            for item in schema.values()
        )
    )

    print(
        "Liczba indeksow:",
        sum(
            len(item["indexes"])
            for item in schema.values()
        )
    )

    print(
        "Liczba kluczy obcych:",
        sum(
            len(item["foreign_keys"])
            for item in schema.values()
        )
    )

    return schema



# ==================================================
# IMPORTY SERIALIZACJI I KONTEKSTU AUDYTU
# ==================================================

import json
import math

from datetime import date
from collections.abc import Mapping
from uuid import UUID

from sqlalchemy.orm import object_session


# ==================================================
# SERIALIZACJA DANYCH
# ==================================================

def serialize_value(value):

    """Konwertuje wartosc do formatu zgodnego z JSON."""

    if value is None:

        return None

    if isinstance(value, Decimal):

        if not value.is_finite():

            raise ValueError(
                "Decimal musi byc liczba skonczona."
            )

        return format(value, "f")

    if isinstance(value, datetime):

        if value.tzinfo is None:

            value = value.replace(
                tzinfo=timezone.utc
            )

        return value.astimezone(
            timezone.utc
        ).isoformat()

    if isinstance(value, date):

        return value.isoformat()

    if isinstance(value, UUID):

        return str(value)

    if isinstance(value, float):

        if not math.isfinite(value):

            raise ValueError(
                "Float musi byc liczba skonczona."
            )

        return value

    if isinstance(value, (str, int, bool)):

        return value

    if isinstance(value, Mapping):

        if not all(
            isinstance(key, str)
            for key in value
        ):

            raise TypeError(
                "Klucze JSON musza byc tekstem."
            )

        return {
            key: serialize_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            serialize_value(item)
            for item in value
        ]

    raise TypeError(
        f"Nieobslugiwany typ: "
        f"{type(value).__name__}"
    )


def serialize_mapping(mapping):

    """Tworzy migawke danych odczytanych z bazy."""

    if not isinstance(mapping, Mapping):

        raise TypeError(
            "Oczekiwano obiektu Mapping."
        )

    return serialize_value(mapping)


def serialize_record(record):

    """Serializuje wszystkie mapowane kolumny ORM."""

    mapper = inspect(record).mapper

    snapshot = {}

    for attribute in mapper.column_attrs:

        value = getattr(
            record,
            attribute.key
        )

        column = attribute.columns[0]

        if (
            value is not None
            and isinstance(column.type, Numeric)
            and column.type.scale is not None
        ):

            value = Decimal(str(value))

            if not value.is_finite():

                raise ValueError(
                    "Wartosc Numeric musi byc skonczona."
                )

            snapshot[attribute.key] = format(
                value,
                f".{column.type.scale}f"
            )

        else:

            snapshot[attribute.key] = (
                serialize_value(value)
            )

    return snapshot


def snapshot_to_json(snapshot):

    """Konwertuje migawke na tekst JSON."""

    if snapshot is not None:

        snapshot = serialize_mapping(
            snapshot
        )

    return json.dumps(
        snapshot,
        ensure_ascii=False,
        indent=4,
        sort_keys=True,
        allow_nan=False
    )


# ==================================================
# IDENTYFIKACJA UZYTKOWNIKA
# ==================================================

AUDIT_USER_KEY = "audit_user"


def normalize_audit_user(user):

    """Sprawdza i normalizuje nazwe uzytkownika."""

    if not isinstance(user, str):

        raise TypeError(
            "Uzytkownik musi byc tekstem."
        )

    user = user.strip()

    if not user:

        raise ValueError(
            "Uzytkownik nie moze byc pusty."
        )

    if len(user) > 100:

        raise ValueError(
            "Uzytkownik moze miec maksymalnie "
            "100 znakow."
        )

    return user


def set_audit_user(session, user):

    """Przypisuje uzytkownika do sesji ORM."""

    user = normalize_audit_user(user)

    session.info[AUDIT_USER_KEY] = user

    return user


def get_audit_user(session):

    """Odczytuje uzytkownika z kontekstu sesji."""

    if session is None:

        return DEFAULT_USER

    return normalize_audit_user(
        session.info.get(
            AUDIT_USER_KEY,
            DEFAULT_USER
        )
    )


def get_target_audit_user(target):

    """Odczytuje uzytkownika dla obiektu ORM."""

    session = object_session(target)

    return get_audit_user(session)


# ==================================================
# CZAS OPERACJI
# ==================================================

def get_utc_timestamp():

    """Zwraca aktualny czas ze strefa UTC."""

    return datetime.now(timezone.utc)



# ==================================================
# IMPORTY MECHANIZMU AUDYTU
# ==================================================

from sqlalchemy import event, select


# ==================================================
# WSPOLNY MECHANIZM ZAPISU AUDYTU
# ==================================================

def write_audit_log(
    connection,
    table_name,
    record_id,
    action,
    old_value,
    new_value,
    user
):

    """Zapisuje historie w tej samej transakcji."""

    if action not in (
        "INSERT",
        "UPDATE",
        "DELETE"
    ):

        raise ValueError(
            f"Niepoprawna operacja: {action}"
        )

    if old_value is not None:

        old_value = serialize_mapping(
            old_value
        )

    if new_value is not None:

        new_value = serialize_mapping(
            new_value
        )

    statement = (
        AuditLog.__table__.insert()
        .values(
            table_name=table_name,
            record_id=record_id,
            action=action,
            old_value=old_value,
            new_value=new_value,
            timestamp=get_utc_timestamp(),
            user=normalize_audit_user(user)
        )
    )

    connection.execute(statement)


def read_product_snapshot(
    connection,
    record_id
):

    """Odczytuje rzeczywisty stan produktu z bazy."""

    statement = (
        select(Product.__table__)
        .where(
            Product.__table__.c.id
            == record_id
        )
    )

    row = (
        connection.execute(statement)
        .mappings()
        .one_or_none()
    )

    if row is None:

        return None

    return serialize_mapping(row)


# ==================================================
# EVENT LISTENER AFTER_INSERT
# ==================================================

@event.listens_for(Product, "after_insert")
def audit_after_insert(
    mapper,
    connection,
    target
):

    """Automatycznie rejestruje dodanie produktu."""

    new_snapshot = read_product_snapshot(
        connection,
        target.id
    )

    if new_snapshot is None:

        raise RuntimeError(
            "Nie znaleziono dodanego produktu."
        )

    write_audit_log(
        connection=connection,
        table_name=target.__tablename__,
        record_id=target.id,
        action="INSERT",
        old_value=None,
        new_value=new_snapshot,
        user=get_target_audit_user(target)
    )



# ==================================================
# EVENT LISTENER BEFORE_UPDATE
# ==================================================

@event.listens_for(Product, "before_update")
def audit_before_update(
    mapper,
    connection,
    target
):

    """Automatycznie rejestruje aktualizacje produktu."""

    state = inspect(target)

    if state.identity is None:

        raise RuntimeError(
            "Produkt nie posiada tozsamosci ORM."
        )

    record_id = state.identity[0]

    if target.id != record_id:

        raise ValueError(
            "Zmiana identyfikatora produktu "
            "nie jest dozwolona."
        )

    old_snapshot = read_product_snapshot(
        connection,
        record_id
    )

    if old_snapshot is None:

        raise RuntimeError(
            "Nie znaleziono produktu przed aktualizacja."
        )

    new_snapshot = serialize_record(target)

    if old_snapshot == new_snapshot:

        return

    write_audit_log(
        connection=connection,
        table_name=target.__tablename__,
        record_id=record_id,
        action="UPDATE",
        old_value=old_snapshot,
        new_value=new_snapshot,
        user=get_target_audit_user(target)
    )



# ==================================================
# EVENT LISTENER BEFORE_DELETE
# ==================================================

@event.listens_for(Product, "before_delete")
def audit_before_delete(
    mapper,
    connection,
    target
):

    """Zabezpiecza rzeczywisty stan przed usunieciem."""

    state = inspect(target)

    if state.identity is None:

        raise RuntimeError(
            "Produkt nie posiada tozsamosci ORM."
        )

    record_id = state.identity[0]

    if target.id != record_id:

        raise ValueError(
            "Zmiana identyfikatora produktu "
            "nie jest dozwolona."
        )

    old_snapshot = read_product_snapshot(
        connection,
        record_id
    )

    if old_snapshot is None:

        raise RuntimeError(
            "Nie znaleziono produktu przed usunieciem."
        )

    state.info["audit_delete_snapshot"] = old_snapshot


# ==================================================
# EVENT LISTENER AFTER_DELETE
# ==================================================

@event.listens_for(Product, "after_delete")
def audit_after_delete(
    mapper,
    connection,
    target
):

    """Automatycznie rejestruje usuniecie produktu."""

    state = inspect(target)

    old_snapshot = state.info.pop(
        "audit_delete_snapshot",
        None
    )

    if old_snapshot is None:

        raise RuntimeError(
            "Brak migawki produktu przed usunieciem."
        )

    write_audit_log(
        connection=connection,
        table_name=target.__tablename__,
        record_id=old_snapshot["id"],
        action="DELETE",
        old_value=old_snapshot,
        new_value=None,
        user=get_target_audit_user(target)
    )



# ==================================================
# WYSZUKIWANIE HISTORII AUDYTU
# ==================================================

from sqlalchemy import func


def validate_positive_id(value, name):

    """Sprawdza poprawnosc identyfikatora."""

    if type(value) is not int or value <= 0:

        raise ValueError(
            f"{name} musi byc dodatnia liczba calkowita."
        )

    return value


def normalize_audit_datetime(value):

    """Normalizuje date do UTC dla SQLite."""

    if not isinstance(value, datetime):

        raise ValueError(
            "Data musi byc obiektem datetime."
        )

    if value.tzinfo is None:

        return value

    return value.astimezone(
        timezone.utc
    ).replace(tzinfo=None)


def get_audit_logs(
    session,
    table_name=None,
    record_id=None,
    action=None,
    user=None,
    date_from=None,
    date_to=None,
    descending=False,
    limit=None,
    offset=0
):

    """Pobiera historie z opcjonalnymi filtrami."""

    statement = select(AuditLog)

    if table_name is not None:

        if (
            not isinstance(table_name, str)
            or not table_name.strip()
            or len(table_name.strip()) > 100
        ):

            raise ValueError(
                "Niepoprawna nazwa tabeli."
            )

        statement = statement.where(
            AuditLog.table_name
            == table_name.strip()
        )

    if record_id is not None:

        validate_positive_id(
            record_id,
            "record_id"
        )

        statement = statement.where(
            AuditLog.record_id == record_id
        )

    if action is not None:

        if not isinstance(action, str):

            raise ValueError(
                "Operacja musi byc tekstem."
            )

        action = action.strip().upper()

        if action not in AUDIT_ACTIONS:

            raise ValueError(
                f"Niepoprawna operacja: {action}"
            )

        statement = statement.where(
            AuditLog.action == action
        )

    if user is not None:

        statement = statement.where(
            AuditLog.user
            == normalize_audit_user(user)
        )

    if date_from is not None:

        date_from = normalize_audit_datetime(
            date_from
        )

        statement = statement.where(
            AuditLog.timestamp >= date_from
        )

    if date_to is not None:

        date_to = normalize_audit_datetime(
            date_to
        )

        statement = statement.where(
            AuditLog.timestamp <= date_to
        )

    if (
        date_from is not None
        and date_to is not None
        and date_from > date_to
    ):

        raise ValueError(
            "Data poczatkowa jest pozniejsza "
            "od daty koncowej."
        )

    if type(descending) is not bool:

        raise ValueError(
            "descending musi byc typu bool."
        )

    if descending:

        statement = statement.order_by(
            AuditLog.id.desc()
        )

    else:

        statement = statement.order_by(
            AuditLog.id.asc()
        )

    if limit is not None:

        validate_positive_id(
            limit,
            "limit"
        )

        statement = statement.limit(limit)

    if type(offset) is not int or offset < 0:

        raise ValueError(
            "offset musi byc nieujemna liczba calkowita."
        )

    if offset:

        statement = statement.offset(offset)

    return session.scalars(statement).all()


def get_audit_log_by_id(
    session,
    audit_id
):

    """Pobiera pojedynczy wpis audytowy."""

    validate_positive_id(
        audit_id,
        "audit_id"
    )

    return session.get(
        AuditLog,
        audit_id
    )


def get_record_history(
    session,
    record_id,
    table_name="products",
    descending=False
):

    """Pobiera kompletna historie rekordu."""

    return get_audit_logs(
        session=session,
        table_name=table_name,
        record_id=record_id,
        descending=descending
    )


def get_latest_audit_log(
    session,
    record_id,
    table_name="products"
):

    """Pobiera ostatni wpis historii rekordu."""

    logs = get_audit_logs(
        session=session,
        table_name=table_name,
        record_id=record_id,
        descending=True,
        limit=1
    )

    return logs[0] if logs else None


# ==================================================
# STATYSTYKI AUDYTU
# ==================================================

def get_audit_statistics(
    session,
    table_name=None
):

    """Oblicza statystyki historii zmian."""

    action_statement = (
        select(
            AuditLog.action,
            func.count(AuditLog.id)
        )
        .group_by(AuditLog.action)
    )

    user_statement = (
        select(
            AuditLog.user,
            func.count(AuditLog.id)
        )
        .group_by(AuditLog.user)
        .order_by(AuditLog.user)
    )

    record_statement = (
        select(
            AuditLog.table_name,
            AuditLog.record_id
        )
        .distinct()
    )

    if table_name is not None:

        if (
            not isinstance(table_name, str)
            or not table_name.strip()
            or len(table_name.strip()) > 100
        ):

            raise ValueError(
                "Niepoprawna nazwa tabeli."
            )

        table_name = table_name.strip()

        condition = (
            AuditLog.table_name == table_name
        )

        action_statement = (
            action_statement.where(condition)
        )

        user_statement = (
            user_statement.where(condition)
        )

        record_statement = (
            record_statement.where(condition)
        )

    by_action = {
        action: 0
        for action in AUDIT_ACTIONS
    }

    by_action.update(
        dict(
            session.execute(
                action_statement
            ).all()
        )
    )

    by_user = dict(
        session.execute(
            user_statement
        ).all()
    )

    distinct_records = session.scalar(
        select(func.count())
        .select_from(
            record_statement.subquery()
        )
    )

    return {
        "total_logs": sum(by_action.values()),
        "by_action": by_action,
        "by_user": by_user,
        "distinct_records": distinct_records,
        "distinct_users": len(by_user)
    }


# ==================================================
# ANALIZA ZMIENIONYCH POL
# ==================================================

def get_changed_fields(log):

    """Zwraca pola zmienione w operacji UPDATE."""

    if log.action != "UPDATE":

        return {}

    old_value = log.old_value or {}
    new_value = log.new_value or {}

    keys = sorted(
        set(old_value) | set(new_value)
    )

    return {
        key: {
            "old": old_value.get(key),
            "new": new_value.get(key)
        }
        for key in keys
        if (
            old_value.get(key)
            != new_value.get(key)
            or (key in old_value)
            != (key in new_value)
        )
    }


# ==================================================
# WYSWIETLANIE HISTORII
# ==================================================

def print_audit_history(logs):

    """Wyswietla historie zmian w terminalu."""

    print("=" * 75)
    print("HISTORIA AUDYTU")
    print("=" * 75)

    if not logs:

        print("Brak wpisow audytowych.")
        return

    for log in logs:

        print(
            f"Log ID: {log.id} | "
            f"Tabela: {log.table_name} | "
            f"Record ID: {log.record_id}"
        )

        print(
            f"Operacja: {log.action} | "
            f"User: {log.user}"
        )

        print(
            "Timestamp:",
            log.get_timestamp_utc().isoformat()
        )

        print(
            "Old value:",
            snapshot_to_json(log.old_value)
        )

        print(
            "New value:",
            snapshot_to_json(log.new_value)
        )

        changes = get_changed_fields(log)

        if changes:

            print("Zmienione pola:")

            for field, values in changes.items():

                print(
                    f"  {field}: "
                    f"{values['old']} -> "
                    f"{values['new']}"
                )

        print("-" * 75)

    print(f"Liczba wpisow: {len(logs)}")



# ==================================================
# ODTWARZANIE STANU HISTORYCZNEGO
# ==================================================

from copy import deepcopy


def require_audit_log(session, audit_id):

    """Pobiera wymagany wpis audytowy."""

    log = get_audit_log_by_id(
        session,
        audit_id
    )

    if log is None:

        raise LookupError(
            f"Nie istnieje wpis audytu ID {audit_id}."
        )

    return log


def get_state_before_change(
    session,
    audit_id
):

    """Odtwarza stan rekordu przed operacja."""

    log = require_audit_log(
        session,
        audit_id
    )

    return deepcopy(log.old_value)


def get_state_after_change(
    session,
    audit_id
):

    """Odtwarza stan rekordu po operacji."""

    log = require_audit_log(
        session,
        audit_id
    )

    return deepcopy(log.new_value)


def reconstruct_record_at_log(
    session,
    record_id,
    audit_id,
    table_name="products"
):

    """Odtwarza stan po wskazanym etapie audytu."""

    validate_positive_id(
        audit_id,
        "audit_id"
    )

    logs = get_record_history(
        session,
        record_id,
        table_name=table_name,
        descending=True
    )

    for log in logs:

        if log.id <= audit_id:

            return deepcopy(
                log.new_value
            )

    return None


def reconstruct_record_at_time(
    session,
    record_id,
    timestamp,
    table_name="products"
):

    """Odtwarza stan wedlug czasu audytu."""

    validate_positive_id(
        record_id,
        "record_id"
    )

    timestamp = normalize_audit_datetime(
        timestamp
    )

    logs = get_audit_logs(
        session=session,
        table_name=table_name,
        record_id=record_id,
        date_to=timestamp,
        descending=True,
        limit=1
    )

    if not logs:

        return None

    return deepcopy(
        logs[0].new_value
    )


# ==================================================
# HISTORYCZNE WERSJE REKORDU
# ==================================================

def get_record_versions(
    session,
    record_id,
    table_name="products"
):

    """Zwraca wszystkie historyczne stany rekordu."""

    logs = get_record_history(
        session,
        record_id,
        table_name=table_name
    )

    versions = []

    for number, log in enumerate(
        logs,
        start=1
    ):

        versions.append({
            "version": number,
            "audit_id": log.id,
            "record_id": log.record_id,
            "action": log.action,
            "user": log.user,
            "timestamp": (
                log.get_timestamp_utc().isoformat()
            ),
            "exists": log.new_value is not None,
            "state_before": deepcopy(
                log.old_value
            ),
            "state_after": deepcopy(
                log.new_value
            )
        })

    return versions


# ==================================================
# WERYFIKACJA CIAGLOSCI HISTORII
# ==================================================

def verify_record_history(
    session,
    record_id,
    table_name="products"
):

    """Sprawdza logiczna ciaglosc migawek."""

    logs = get_record_history(
        session,
        record_id,
        table_name=table_name
    )

    errors = []

    previous_state = None

    for log in logs:

        prefix = f"Log ID {log.id}"

        if log.old_value != previous_state:

            errors.append(
                f"{prefix}: brak ciaglosci historii."
            )

        if log.action == "INSERT":

            if (
                previous_state is not None
                or log.old_value is not None
                or log.new_value is None
            ):

                errors.append(
                    f"{prefix}: niepoprawny INSERT."
                )

        elif log.action == "UPDATE":

            if (
                log.old_value is None
                or log.new_value is None
                or log.old_value == log.new_value
            ):

                errors.append(
                    f"{prefix}: niepoprawny UPDATE."
                )

        elif log.action == "DELETE":

            if (
                log.old_value is None
                or log.new_value is not None
            ):

                errors.append(
                    f"{prefix}: niepoprawny DELETE."
                )

        else:

            errors.append(
                f"{prefix}: nieznana operacja."
            )

        for snapshot in (
            log.old_value,
            log.new_value
        ):

            if snapshot is not None:

                if (
                    not isinstance(snapshot, dict)
                    or snapshot.get("id") != record_id
                ):

                    errors.append(
                        f"{prefix}: niepoprawne ID migawki."
                    )

        previous_state = deepcopy(
            log.new_value
        )

    return {
        "table_name": table_name,
        "record_id": record_id,
        "has_history": bool(logs),
        "valid": bool(logs) and not errors,
        "total_logs": len(logs),
        "errors": errors,
        "latest_state": previous_state,
        "record_exists": previous_state is not None
    }


def print_record_versions(versions):

    """Wyswietla historyczne wersje rekordu."""

    print("=" * 75)
    print("HISTORYCZNE WERSJE REKORDU")
    print("=" * 75)

    if not versions:

        print("Brak historii rekordu.")
        return

    for version in versions:

        print(
            f"Wersja: {version['version']} | "
            f"Log ID: {version['audit_id']}"
        )

        print(
            f"Operacja: {version['action']} | "
            f"User: {version['user']}"
        )

        print(
            "Timestamp:",
            version["timestamp"]
        )

        print(
            "Stan przed:",
            snapshot_to_json(
                version["state_before"]
            )
        )

        print(
            "Stan po:",
            snapshot_to_json(
                version["state_after"]
            )
        )

        print(
            "Rekord istnieje:",
            version["exists"]
        )

        print("-" * 75)

    print(
        f"Liczba wersji: {len(versions)}"
    )



# ==================================================
# KONTROLA INTEGRALNOSCI AUDYTU
# ==================================================

def verify_audit_integrity(session):

    """Sprawdza zgodnosc historii z aktualnymi danymi."""

    logs = get_audit_logs(
        session,
        table_name="products"
    )

    products = session.scalars(
        select(Product).order_by(Product.id)
    ).all()

    current_products = {
        product.id: product.to_dict()
        for product in products
    }

    record_ids = sorted(
        {log.record_id for log in logs}
        | set(current_products)
    )

    errors = []

    active_records = 0
    deleted_records = 0
    verified_records = 0

    for record_id in record_ids:

        history = verify_record_history(
            session,
            record_id
        )

        record_errors = []

        if not history["has_history"]:

            record_errors.append(
                "Brak historii audytowej."
            )

        else:

            record_errors.extend(
                history["errors"]
            )

        actual_state = current_products.get(
            record_id
        )

        expected_state = history["latest_state"]

        if actual_state != expected_state:

            record_errors.append(
                "Stan produktu niezgodny z historia."
            )

        if actual_state is not None:

            active_records += 1

        elif (
            history["has_history"]
            and expected_state is None
        ):

            deleted_records += 1

        if record_errors:

            errors.extend(
                f"Record ID {record_id}: {error}"
                for error in record_errors
            )

        else:

            verified_records += 1

    database_integrity = session.execute(
        text("PRAGMA integrity_check")
    ).scalar_one()

    if database_integrity != "ok":

        errors.append(
            f"Blad integralnosci SQLite: "
            f"{database_integrity}"
        )

    return {
        "valid": not errors,
        "database_integrity": database_integrity,
        "total_logs": len(logs),
        "total_records": len(record_ids),
        "active_records": active_records,
        "deleted_records": deleted_records,
        "verified_records": verified_records,
        "errors": errors
    }


def print_audit_integrity(result):

    """Wyswietla raport integralnosci audytu."""

    print("=" * 75)
    print("KONTROLA INTEGRALNOSCI AUDYTU")
    print("=" * 75)

    print(
        "Status:",
        "PASS" if result["valid"] else "FAIL"
    )

    print(
        "Integralnosc SQLite:",
        result["database_integrity"]
    )

    print(
        "Liczba logow:",
        result["total_logs"]
    )

    print(
        "Wszystkie rekordy:",
        result["total_records"]
    )

    print(
        "Aktywne rekordy:",
        result["active_records"]
    )

    print(
        "Usuniete rekordy:",
        result["deleted_records"]
    )

    print(
        "Zweryfikowane rekordy:",
        result["verified_records"]
    )

    if result["errors"]:

        print("\nWykryte bledy:")

        for error in result["errors"]:

            print("-", error)

    else:

        print("\nNie wykryto niespojnosci.")

    print("=" * 75)



# ==================================================
# KOMPLEKSOWA DEMONSTRACJA SYSTEMU AUDYTU
# ==================================================

def run_audit_demo(verbose=True):

    """Uruchamia demonstracje w niezaleznej bazie RAM."""

    demo_engine = create_engine(
        "sqlite:///:memory:"
    )

    DemoSession = sessionmaker(
        bind=demo_engine
    )

    try:

        Base.metadata.create_all(demo_engine)

        with DemoSession() as session:

            # 1. Dodawanie produktow.

            set_audit_user(session, "admin")

            sample_data = [
                ("Laptop", "Komputery", "3000.00", 10),
                ("Monitor", "Komputery", "850.50", 5),
                ("Tablet", "Elektronika", "1200.99", 8),
                ("Klawiatura", "Akcesoria", "199.99", 15),
                ("Mysz", "Akcesoria", "89.99", 20)
            ]

            products = [
                Product(
                    name=name,
                    category=category,
                    price=Decimal(price),
                    stock=stock
                )
                for name, category, price, stock
                in sample_data
            ]

            session.add_all(products)
            session.commit()

            laptop, monitor, tablet, keyboard, mouse = products

            product_ids = {
                product.name: product.id
                for product in products
            }

            initial_products = [
                product.to_dict()
                for product in products
            ]

            # 2. Aktualizacje managera.

            set_audit_user(session, "manager")

            laptop.price = Decimal("3500.00")
            laptop.stock = 8

            monitor.stock = 4

            session.commit()

            # 3. Aktualizacja i usuniecie.

            set_audit_user(session, "operator")

            laptop.name = "Laptop Pro"

            session.commit()

            session.delete(tablet)
            session.commit()

            # 4. Aktualizacja magazynowa.

            set_audit_user(session, "warehouse")

            keyboard.stock = 12

            session.commit()

            # 5. Symulacja wycofanej operacji.

            set_audit_user(session, "manager")

            logs_before = len(
                get_audit_logs(session)
            )

            mouse_before = mouse.to_dict()

            mouse.price = Decimal("999.99")

            session.flush()

            logs_during = len(
                get_audit_logs(session)
            )

            session.rollback()

            logs_after = len(
                get_audit_logs(session)
            )

            mouse_after = mouse.to_dict()

            rollback_verified = (
                logs_during == logs_before + 1
                and logs_after == logs_before
                and mouse_before == mouse_after
            )

            # 6. Pobranie wynikow.

            active_products = [
                product.to_dict()
                for product in session.scalars(
                    select(Product).order_by(Product.id)
                ).all()
            ]

            logs = get_audit_logs(session)

            statistics = get_audit_statistics(session)

            laptop_versions = get_record_versions(
                session,
                product_ids["Laptop"]
            )

            tablet_versions = get_record_versions(
                session,
                product_ids["Tablet"]
            )

            delete_log = get_latest_audit_log(
                session,
                product_ids["Tablet"]
            )

            restored_tablet = get_state_before_change(
                session,
                delete_log.id
            )

            integrity = verify_audit_integrity(
                session
            )

            inventory_value = sum(
                (
                    Decimal(product["price"])
                    * product["stock"]
                    for product in active_products
                ),
                Decimal("0.00")
            )

            result = {
                "initial_products": initial_products,
                "active_products": active_products,
                "product_ids": product_ids,
                "logs": [
                    log.to_dict()
                    for log in logs
                ],
                "statistics": statistics,
                "laptop_versions": laptop_versions,
                "tablet_versions": tablet_versions,
                "restored_tablet": restored_tablet,
                "integrity": integrity,
                "inventory_value": format(
                    inventory_value,
                    ".2f"
                ),
                "rollback": {
                    "verified": rollback_verified,
                    "logs_before": logs_before,
                    "logs_during": logs_during,
                    "logs_after": logs_after,
                    "state_before": mouse_before,
                    "state_after": mouse_after
                }
            }

            if verbose:

                print("=" * 75)
                print("ZADANIE 19 - DEMONSTRACJA AUDYTU")
                print("=" * 75)

                print("\n1. PRODUKTY POCZATKOWE")

                for product in initial_products:

                    print(product)

                print("\n2. PELNA HISTORIA AUDYTU")

                print_audit_logs(logs)

                print("\n3. AKTYWNE PRODUKTY")

                for product in active_products:

                    print(product)

                print("\n4. HISTORIA LAPTOPA")

                print_record_versions(
                    laptop_versions
                )

                print("\n5. HISTORIA USUNIETEGO TABLETU")

                print_record_versions(
                    tablet_versions
                )

                print("\n6. ODTWORZONY STAN TABLETU")

                print(
                    snapshot_to_json(restored_tablet)
                )

                print("\n7. STATYSTYKI")

                for key, value in statistics.items():

                    print(f"{key}: {value}")

                print("\n8. ROLLBACK")

                print("Logi przed:", logs_before)
                print("Logi podczas:", logs_during)
                print("Logi po:", logs_after)
                print("Rollback poprawny:", rollback_verified)

                print("\n9. WARTOSC MAGAZYNU")

                print(
                    f"{inventory_value:.2f} PLN"
                )

                print("\n10. INTEGRALNOSC")

                print_audit_integrity(integrity)

            return result

    finally:

        demo_engine.dispose()



# ==================================================
# GENERATOR RAPORTU MARKDOWN
# ==================================================

def generate_audit_report(result, report_path=None):

    """Generuje raport na podstawie wynikow demonstracji."""

    if report_path is None:

        report_path = REPORT_PATH

    report_path = Path(report_path)

    stats = result["statistics"]
    integrity = result["integrity"]
    rollback = result["rollback"]

    lines = [
        "# Zadanie 19 - Auditing - Historia zmian",
        "",
        "## 1. Cel zadania",
        "",
        "Implementacja automatycznego audytu operacji ORM",
        "INSERT, UPDATE i DELETE przy uzyciu SQLAlchemy.",
        "",
        "## 2. Technologie",
        "",
        f"- SQLAlchemy: {sqlalchemy.__version__}",
        f"- SQLite: {sqlite3.sqlite_version}",
        "- Python, JSON, SQLAlchemy ORM.",
        "",
        "## 3. Architektura bazy danych",
        "",
        "```mermaid",
        "erDiagram",
        "    products {",
        "        int id PK",
        "        string name",
        "        string category",
        "        decimal price",
        "        int stock",
        "    }",
        "    audit_log {",
        "        int id PK",
        "        string table_name",
        "        int record_id",
        "        string action",
        "        json old_value",
        "        json new_value",
        "        datetime timestamp",
        "        string user",
        "    }",
        "    products ||..o{ audit_log : historia_logiczna",
        "```",
        "",
        "Relacja jest logiczna, bez klucza obcego.",
        "Historia pozostaje dostepna po usunieciu produktu.",
        "",
        "## 4. Event listeners",
        "",
        "| Listener | Przeznaczenie |",
        "|---|---|",
        "| after_insert | Zapis nowego stanu |",
        "| before_update | Zapis starego i nowego stanu |",
        "| before_delete | Pobranie stanu przed usunieciem |",
        "| after_delete | Zapis historii usuniecia |",
        "",
        "## 5. Mechanizm transakcyjny",
        "",
        "```mermaid",
        "flowchart TD",
        "    A[Operacja ORM] --> B[Event listener]",
        "    B --> C[Zapis produktu i audytu]",
        "    C --> D{Wynik transakcji}",
        "    D -->|Commit| E[Zapis obu operacji]",
        "    D -->|Rollback| F[Wycofanie obu operacji]",
        "```",
        "",
        "## 6. Dane poczatkowe",
        "",
        "| ID | Produkt | Kategoria | Cena PLN | Ilosc |",
        "|---:|---|---|---:|---:|"
    ]

    for product in result["initial_products"]:

        lines.append(
            f"| {product['id']} "
            f"| {product['name']} "
            f"| {product['category']} "
            f"| {product['price']} "
            f"| {product['stock']} |"
        )

    lines.extend([
        "",
        "## 7. Pelna historia audytu",
        "",
        "| Log ID | Record ID | Operacja | Uzytkownik |",
        "|---:|---:|---|---|"
    ])

    for log in result["logs"]:

        lines.append(
            f"| {log['id']} "
            f"| {log['record_id']} "
            f"| {log['action']} "
            f"| {log['user']} |"
        )

    lines.extend([
        "",
        "## 8. Migawki JSON",
        ""
    ])

    for log in result["logs"]:

        lines.extend([
            f"### Log {log['id']} - {log['action']}",
            "",
            f"Uzytkownik: `{log['user']}`",
            "",
            "**Stan przed operacja:**",
            "",
            "```json",
            snapshot_to_json(log["old_value"]),
            "```",
            "",
            "**Stan po operacji:**",
            "",
            "```json",
            snapshot_to_json(log["new_value"]),
            "```",
            ""
        ])

    lines.extend([
        "## 9. Statystyki operacji",
        "",
        "| Operacja | Liczba |",
        "|---|---:|"
    ])

    for action in AUDIT_ACTIONS:

        lines.append(
            f"| {action} | "
            f"{stats['by_action'].get(action, 0)} |"
        )

    lines.extend([
        f"| Lacznie | {stats['total_logs']} |",
        "",
        "## 10. Statystyki uzytkownikow",
        "",
        "| Uzytkownik | Liczba operacji |",
        "|---|---:|"
    ])

    for user, count in sorted(
        stats["by_user"].items()
    ):

        lines.append(
            f"| {user} | {count} |"
        )

    lines.extend([
        "",
        "## 11. Historyczne wersje laptopa",
        "",
        "| Wersja | Operacja | Nazwa | Cena | Ilosc |",
        "|---:|---|---|---:|---:|"
    ])

    for version in result["laptop_versions"]:

        state = version["state_after"] or {}

        lines.append(
            f"| {version['version']} "
            f"| {version['action']} "
            f"| {state.get('name', '-')} "
            f"| {state.get('price', '-')} "
            f"| {state.get('stock', '-')} |"
        )

    lines.extend([
        "",
        "## 12. Odtwarzanie usunietego produktu",
        "",
        "Stan tabletu przed operacja DELETE:",
        "",
        "```json",
        snapshot_to_json(result["restored_tablet"]),
        "```",
        "",
        "Odtwarzanie jest operacja odczytu.",
        "Nie powoduje ponownego utworzenia produktu.",
        "",
        "## 13. Aktualny stan magazynu",
        "",
        "| Produkt | Cena PLN | Ilosc | Wartosc PLN |",
        "|---|---:|---:|---:|"
    ])

    for product in result["active_products"]:

        value = (
            Decimal(product["price"])
            * product["stock"]
        )

        lines.append(
            f"| {product['name']} "
            f"| {product['price']} "
            f"| {product['stock']} "
            f"| {value:.2f} |"
        )

    lines.extend([
        "",
        f"Wartosc magazynu: **{result['inventory_value']} PLN**",
        "",
        "## 14. Kontrola rollback",
        "",
        f"- Logi przed operacja: {rollback['logs_before']}",
        f"- Logi podczas operacji: {rollback['logs_during']}",
        f"- Logi po rollback: {rollback['logs_after']}",
        "- Status: " + (
            "PASS" if rollback["verified"] else "FAIL"
        ),
        "",
        "## 15. Kontrola integralnosci",
        "",
        f"- Integralnosc SQLite: {integrity['database_integrity']}",
        f"- Wszystkie logi: {integrity['total_logs']}",
        f"- Wszystkie rekordy: {integrity['total_records']}",
        f"- Aktywne rekordy: {integrity['active_records']}",
        f"- Usuniete rekordy: {integrity['deleted_records']}",
        f"- Zweryfikowane rekordy: {integrity['verified_records']}",
        f"- Liczba bledow: {len(integrity['errors'])}",
        "- Status: " + (
            "PASS" if integrity["valid"] else "FAIL"
        ),
        "",
        "## 16. Realizacja wymagan",
        "",
        "| Wymaganie | Status demonstracji |",
        "|---|---|",
        "| Model AuditLog | PASS |",
        "| Automatyczny INSERT | "
        + ("PASS" if stats["by_action"].get("INSERT") == 5 else "FAIL")
        + " |",
        "| Automatyczny UPDATE | "
        + ("PASS" if stats["by_action"].get("UPDATE") == 4 else "FAIL")
        + " |",
        "| Automatyczny DELETE | "
        + ("PASS" if stats["by_action"].get("DELETE") == 1 else "FAIL")
        + " |",
        "| Historia zmian | "
        + ("PASS" if integrity["valid"] else "FAIL")
        + " |",
        "| Odtwarzanie stanu sprzed zmiany | "
        + ("PASS" if result["restored_tablet"] else "FAIL")
        + " |",
        "| Rollback | "
        + ("PASS" if rollback["verified"] else "FAIL")
        + " |",
        "",
        "## 17. Ograniczenia",
        "",
        "- Audyt obejmuje standardowe operacje ORM.",
        "- Bezposredni SQL i bulk DML moga ominac listenery.",
        "- Pole user jest kontekstem sesji, nie systemem uwierzytelniania.",
        "- Historia nie jest kryptograficznie zabezpieczona.",
        "- Kontrola spojnosci nie wykrywa kazdej manipulacji.",
        "- SQLite nie gwarantuje dokladnej arytmetyki Decimal.",
        "- Timestamp oznacza czas operacji, nie czas commit.",
        "- Demonstracja wykorzystuje niezalezna baze w pamieci.",
        "",
        "## 18. Wnioski",
        "",
        "System zapisuje migawki przed i po operacjach ORM.",
        "Historia pozwala odtworzyc stan usunietych rekordow.",
        "Zmiany danych i wpisy audytowe sa objete wspolna transakcja.",
        "Wyniki dotycza przeprowadzonej demonstracji.",
        ""
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return report_path



# ==================================================
# WYSWIETLANIE HISTORII AUDYTU
# ==================================================

def print_audit_logs(logs):

    """Wyswietla kompletna historie audytowa."""

    print("=" * 75)
    print("PELNA HISTORIA AUDYTU")
    print("=" * 75)

    if not logs:

        print("Brak wpisow audytowych.")
        return

    for log in logs:

        print(f"Log ID: {log.id}")
        print(f"Tabela: {log.table_name}")
        print(f"Record ID: {log.record_id}")
        print(f"Operacja: {log.action}")
        print(f"Uzytkownik: {log.user}")

        print(
            "Timestamp:",
            log.get_timestamp_utc().isoformat()
        )

        print(
            "Stan przed:",
            snapshot_to_json(log.old_value)
        )

        print(
            "Stan po:",
            snapshot_to_json(log.new_value)
        )

        print("-" * 75)

    print(f"Liczba logow: {len(logs)}")



# ==================================================
# PROGRAM GLOWNY
# ==================================================

import argparse


def main(argv=None):

    """Obsluguje uruchamianie programu z terminala."""

    parser = argparse.ArgumentParser(
        description=(
            "Zadanie 19 - Auditing - Historia zmian"
        )
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--quiet",
        action="store_true",
        help="Uruchamia demonstracje bez szczegolowych logow."
    )

    modes.add_argument(
        "--report-only",
        action="store_true",
        help="Generuje raport bez wyswietlania demonstracji."
    )

    modes.add_argument(
        "--schema",
        action="store_true",
        help="Tworzy i wyswietla schemat lokalnej bazy."
    )

    args = parser.parse_args(argv)

    try:

        if args.schema:

            tables = create_tables()

            print("Utworzone tabele:", tables)

            print_database_schema()

            information = check_connection()

            print(
                "Integralnosc SQLite:",
                information["integrity"]
            )

            return (
                0 if information["integrity"] == "ok"
                else 1
            )

        result = run_audit_demo(
            verbose=not (
                args.quiet or args.report_only
            )
        )

        if not result["integrity"]["valid"]:

            print("BLAD: niespojna historia audytu.")
            return 1

        if not result["rollback"]["verified"]:

            print("BLAD: niepoprawny rollback.")
            return 1

        report = generate_audit_report(result)

        if not args.report_only:

            print("\n" + "=" * 75)
            print("PODSUMOWANIE ZADANIA 19")
            print("=" * 75)

            print(
                "Liczba logow:",
                result["statistics"]["total_logs"]
            )

            print(
                "Aktywne produkty:",
                len(result["active_products"])
            )

            print(
                "Wartosc magazynu:",
                result["inventory_value"],
                "PLN"
            )

            print("Rollback: PASS")
            print("Integralnosc audytu: PASS")

        print("\nRaport:", report)
        print("Rozmiar raportu:", report.stat().st_size, "B")

        print("\nZadanie 19 zakonczone pomyslnie.")

        return 0

    finally:

        engine.dispose()


if __name__ == "__main__":

    raise SystemExit(main())
