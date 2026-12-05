"""
Lekcja 14 - Zadanie 20
Multi-tenant Database

Implementacja wielodostepnej bazy danych
z automatyczna izolacja danych organizacji.

Technologie:
- Python
- SQLAlchemy ORM
- SQLite

Glowne mechanizmy:
- TenantMixin
- TenantQuery
- TenantSession
- Session scope
- Automatic tenant filtering
- Composite foreign keys
- Cross-tenant access protection
"""

from __future__ import annotations

import argparse
import json
import sqlite3

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

import sqlalchemy

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
    create_engine,
    event,
    func,
    inspect,
    select,
    text,
)

from sqlalchemy.engine import Engine

from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Query,
    Session,
    declared_attr,
    mapped_column,
    relationship,
    sessionmaker,
    with_loader_criteria,
)

from sqlalchemy.pool import StaticPool


# ============================================================
# 1. KONFIGURACJA
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "multi_tenant.db"

REPORT_PATH = BASE_DIR / "zadanie20_raport.md"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

MEMORY_DATABASE_URL = "sqlite:///:memory:"


# ============================================================
# 2. WYJATKI
# ============================================================

class TenantError(Exception):
    """Bazowy wyjatek systemu multi-tenant."""


class TenantScopeError(TenantError):
    """Brak lub nieprawidlowy kontekst organizacji."""


class TenantAccessError(TenantError):
    """Niedozwolony dostep do danych organizacji."""


class TenantIntegrityError(TenantError):
    """Naruszenie integralnosci danych organizacji."""


class TenantSwitchError(TenantError):
    """Niedozwolona zmiana organizacji w sesji."""


class UnsafeOperationError(TenantError):
    """Operacja mogaca ominac izolacje organizacji."""


# ============================================================
# 3. BAZOWA KLASA MODELI
# ============================================================

class Base(DeclarativeBase):
    """Bazowa klasa modeli SQLAlchemy."""


# ============================================================
# 4. KONFIGURACJA SILNIKA SQLITE
# ============================================================

def create_database_engine(
    database_url: str = DATABASE_URL,
    *,
    echo: bool = False,
) -> Engine:
    """Tworzy silnik SQLite z obsluga kluczy obcych."""

    options: dict[str, Any] = {
        "echo": echo,
    }

    if database_url == MEMORY_DATABASE_URL:
        options["poolclass"] = StaticPool
        options["connect_args"] = {
            "check_same_thread": False,
        }

    engine = create_engine(
        database_url,
        **options,
    )

    @event.listens_for(engine, "connect")
    def configure_sqlite(
        dbapi_connection: Any,
        connection_record: Any,
    ) -> None:
        """Wlacza kontrole kluczy obcych SQLite."""

        cursor = dbapi_connection.cursor()

        try:
            cursor.execute("PRAGMA foreign_keys = ON")
            cursor.execute("PRAGMA busy_timeout = 5000")
        finally:
            cursor.close()

    return engine


# ============================================================
# 5. TENANT MIXIN
# ============================================================

class TenantMixin:
    """
    Wspolna klasa modeli nalezacych do organizacji.

    Zapewnia:
    - obowiazkowy organization_id,
    - klucz obcy do tabeli organizations,
    - indeks wspierajacy filtrowanie,
    - ochrone przed usunieciem organizacji
      posiadajacej powiazane dane.

    Sama klasa nie zapewnia jeszcze izolacji zapytan.
    Mechanizmy izolacji zostana dodane w TenantSession.
    """

    @declared_attr
    def organization_id(cls) -> Mapped[int]:
        """Identyfikator organizacji wlasciciela rekordu."""

        return mapped_column(
            Integer,
            ForeignKey(
                "organizations.organization_id",
                ondelete="RESTRICT",
            ),
            nullable=False,
            index=True,
        )

    def belongs_to_organization(
        self,
        organization_id: int,
    ) -> bool:
        """Sprawdza przynaleznosc rekordu do organizacji."""

        if (
            type(organization_id) is not int
            or organization_id <= 0
        ):
            raise TenantScopeError(
                "Identyfikator organizacji musi byc "
                "dodatnia liczba calkowita."
            )

        return self.organization_id == organization_id

    def ensure_organization(
        self,
        organization_id: int,
    ) -> None:
        """Sprawdza uprawnienie do rekordu."""

        if not self.belongs_to_organization(
            organization_id
        ):
            raise TenantAccessError(
                "Rekord nie nalezy do aktualnej organizacji."
            )


# ============================================================
# 6. MODELE BAZY DANYCH
# ============================================================

class Organization(Base):
    """Organizacja korzystajaca z aplikacji."""

    __tablename__ = "organizations"

    __table_args__ = (
        CheckConstraint(
            "organization_id > 0",
            name="ck_organization_positive_id",
        ),
    )

    organization_id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        unique=True,
    )

    def __repr__(self) -> str:
        return (
            f"Organization("
            f"id={self.organization_id}, "
            f"name={self.name!r})"
        )


class User(TenantMixin, Base):
    """Uzytkownik nalezacy do organizacji."""

    __tablename__ = "users"

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "id",
            name="uq_users_organization_id",
        ),
        UniqueConstraint(
            "organization_id",
            "email",
            name="uq_users_organization_email",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    organization: Mapped[Organization] = relationship(
        Organization,
        viewonly=True,
    )

    def __repr__(self) -> str:
        return (
            f"User(id={self.id}, "
            f"organization_id={self.organization_id}, "
            f"name={self.name!r})"
        )


class Product(TenantMixin, Base):
    """Produkt nalezacy do organizacji."""

    __tablename__ = "products"

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "id",
            name="uq_products_organization_id",
        ),
        UniqueConstraint(
            "organization_id",
            "name",
            name="uq_products_organization_name",
        ),
        CheckConstraint(
            "price >= 0",
            name="ck_products_price",
        ),
        CheckConstraint(
            "stock >= 0",
            name="ck_products_stock",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    price: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
    )

    stock: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    organization: Mapped[Organization] = relationship(
        Organization,
        viewonly=True,
    )

    def __repr__(self) -> str:
        return (
            f"Product(id={self.id}, "
            f"organization_id={self.organization_id}, "
            f"name={self.name!r}, "
            f"price={self.price}, "
            f"stock={self.stock})"
        )


class Order(TenantMixin, Base):
    """Zamowienie nalezace do organizacji."""

    __tablename__ = "orders"

    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "user_id"],
            ["users.organization_id", "users.id"],
            name="fk_orders_organization_user",
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["organization_id", "product_id"],
            ["products.organization_id", "products.id"],
            name="fk_orders_organization_product",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "quantity > 0",
            name="ck_orders_quantity",
        ),
        Index(
            "ix_orders_organization_user",
            "organization_id",
            "user_id",
        ),
        Index(
            "ix_orders_organization_product",
            "organization_id",
            "product_id",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    user_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    product_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    quantity: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    organization: Mapped[Organization] = relationship(
        Organization,
        viewonly=True,
    )

    user: Mapped[User] = relationship(
        User,
        foreign_keys=lambda: [
            Order.organization_id,
            Order.user_id,
        ],
        viewonly=True,
    )

    product: Mapped[Product] = relationship(
        Product,
        foreign_keys=lambda: [
            Order.organization_id,
            Order.product_id,
        ],
        viewonly=True,
    )

    def __repr__(self) -> str:
        return (
            f"Order(id={self.id}, "
            f"organization_id={self.organization_id}, "
            f"user_id={self.user_id}, "
            f"product_id={self.product_id}, "
            f"quantity={self.quantity})"
        )


# ============================================================
# 7. INICJALIZACJA STRUKTURY BAZY
# ============================================================

def initialize_database(engine: Engine) -> None:
    """Tworzy brakujace tabele bez usuwania danych."""

    Base.metadata.create_all(engine)


# ============================================================
# 8. KONTEKST ORGANIZACJI
# ============================================================

_current_organization: ContextVar[int | None] = ContextVar(
    "current_organization",
    default=None,
)


def validate_organization_id(
    organization_id: int,
) -> int:
    """Sprawdza poprawnosc identyfikatora organizacji."""

    if (
        type(organization_id) is not int
        or organization_id <= 0
    ):
        raise TenantScopeError(
            "Identyfikator organizacji musi byc "
            "dodatnia liczba calkowita."
        )

    return organization_id


def set_organization(
    organization_id: int,
) -> None:
    """Ustawia aktualna organizacje w kontekscie wykonania."""

    organization_id = validate_organization_id(
        organization_id
    )

    _current_organization.set(organization_id)


def get_organization() -> int | None:
    """Zwraca aktualna organizacje lub None."""

    return _current_organization.get()


def require_organization() -> int:
    """Wymaga aktywnego kontekstu organizacji."""

    organization_id = get_organization()

    if organization_id is None:
        raise TenantScopeError(
            "Brak aktywnej organizacji. "
            "Najpierw ustaw set_organization(id)."
        )

    return validate_organization_id(
        organization_id
    )


def clear_organization() -> None:
    """Usuwa aktualny kontekst organizacji."""

    _current_organization.set(None)


@contextmanager
def organization_scope(
    organization_id: int,
) -> Iterator[int]:
    """
    Tymczasowo ustawia kontekst organizacji.

    Przywraca poprzedni kontekst po zakonczeniu
    bloku with, rowniez w przypadku wyjatku.
    """

    organization_id = validate_organization_id(
        organization_id
    )

    token = _current_organization.set(
        organization_id
    )

    try:
        yield organization_id

    finally:
        _current_organization.reset(token)


# ============================================================
# 9. TENANT QUERY
# ============================================================

def tenant_loader_options(
    organization_id: int,
) -> tuple[Any, ...]:
    """
    Tworzy kryteria filtrowania modeli ORM
    wedlug identyfikatora organizacji.
    """

    organization_id = validate_organization_id(
        organization_id
    )

    return (
        with_loader_criteria(
            TenantMixin,
            lambda model:
                model.organization_id == organization_id,
            include_aliases=True,
            propagate_to_loaders=True,
        ),
        with_loader_criteria(
            Organization,
            lambda model:
                model.organization_id == organization_id,
            include_aliases=True,
            propagate_to_loaders=True,
        ),
    )


class TenantQuery(Query):
    """
    Rozszerzenie klasy Query SQLAlchemy.

    Zapamietuje organizacje podczas tworzenia
    zapytania i udostepnia kryteria izolacji.

    Automatyczne egzekwowanie filtrowania
    zostanie zapewnione przez TenantSession.
    """

    def __init__(
        self,
        entities: Any,
        session: Session | None = None,
    ) -> None:

        self._tenant_organization_id = (
            require_organization()
        )

        super().__init__(
            entities,
            session=session,
        )

    @property
    def tenant_organization_id(self) -> int:
        """Organizacja przypisana do zapytania."""

        return self._tenant_organization_id

    def ensure_tenant_context(self) -> int:
        """
        Sprawdza zgodnosc aktualnego kontekstu
        z organizacja przypisana do zapytania.
        """

        current_id = require_organization()

        if current_id != self.tenant_organization_id:
            raise TenantSwitchError(
                "Nie mozna wykonac zapytania "
                "w kontekscie innej organizacji."
            )

        return current_id

    def for_current_organization(self) -> TenantQuery:
        """
        Zwraca zapytanie z kryteriami aktualnej
        organizacji.

        Metoda nie modyfikuje oryginalnego zapytania.
        """

        organization_id = (
            self.ensure_tenant_context()
        )

        return self.options(
            *tenant_loader_options(
                organization_id
            )
        )

    def update(self, *args: Any, **kwargs: Any) -> Any:
        """Blokuje zbiorcze aktualizacje Query."""

        raise UnsafeOperationError(
            "Bulk UPDATE jest niedozwolony "
            "w TenantQuery."
        )

    def delete(self, *args: Any, **kwargs: Any) -> Any:
        """Blokuje zbiorcze usuwanie Query."""

        raise UnsafeOperationError(
            "Bulk DELETE jest niedozwolony "
            "w TenantQuery."
        )


# ============================================================
# 10. TENANT SESSION
# ============================================================

class TenantSession(Session):
    """
    Sesja SQLAlchemy przypisana do jednej organizacji.

    Organizacja jest ustalana podczas tworzenia sesji
    i nie moze zostac zmieniona w trakcie jej zycia.
    """

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:

        self._tenant_organization_id = (
            require_organization()
        )

        kwargs["query_cls"] = TenantQuery
        kwargs["close_resets_only"] = False

        super().__init__(*args, **kwargs)

    @property
    def organization_id(self) -> int:
        """Identyfikator organizacji przypisanej do sesji."""

        return self._tenant_organization_id

    def ensure_tenant_context(self) -> int:
        """Sprawdza zgodnosc kontekstu z organizacja sesji."""

        current_id = require_organization()

        if current_id != self.organization_id:
            raise TenantSwitchError(
                "Sesja nalezy do innej organizacji. "
                "Utworz nowa sesje."
            )

        return current_id

    def query(
        self,
        *entities: Any,
        **kwargs: Any,
    ) -> TenantQuery:
        """Tworzy zapytanie po sprawdzeniu kontekstu."""

        self.ensure_tenant_context()

        return super().query(
            *entities,
            **kwargs,
        )

    def execute(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Sprawdza kontekst przed wykonaniem zapytania."""

        self.ensure_tenant_context()

        return super().execute(
            *args,
            **kwargs,
        )

    def scalars(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Sprawdza kontekst przed odczytem wynikow."""

        self.ensure_tenant_context()

        return super().scalars(
            *args,
            **kwargs,
        )

    def scalar(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Sprawdza kontekst przed odczytem wartosci."""

        self.ensure_tenant_context()

        return super().scalar(
            *args,
            **kwargs,
        )

    def get(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Sprawdza kontekst przed pobraniem rekordu."""

        self.ensure_tenant_context()

        return super().get(
            *args,
            **kwargs,
        )

    def add(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Sprawdza kontekst przed dodaniem obiektu."""

        self.ensure_tenant_context()

        super().add(*args, **kwargs)

    def add_all(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Sprawdza kontekst przed dodaniem obiektow."""

        self.ensure_tenant_context()

        super().add_all(*args, **kwargs)

    def delete(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Sprawdza kontekst przed usunieciem obiektu."""

        self.ensure_tenant_context()

        super().delete(*args, **kwargs)

    def flush(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Sprawdza kontekst przed synchronizacja z baza."""

        self.ensure_tenant_context()

        super().flush(*args, **kwargs)

    def commit(self) -> None:
        """Zatwierdza transakcje po kontroli kontekstu."""

        self.ensure_tenant_context()

        super().commit()


# ============================================================
# 11. FABRYKA SESJI
# ============================================================

def create_session_factory(
    engine: Engine,
) -> sessionmaker[TenantSession]:
    """Tworzy fabryke sesji organizacji."""

    return sessionmaker(
        bind=engine,
        class_=TenantSession,
        query_cls=TenantQuery,
        autoflush=True,
        expire_on_commit=True,
        close_resets_only=False,
    )


# ============================================================
# 12. ZARZADZANIE SESJA I TRANSAKCJA
# ============================================================

@contextmanager
def tenant_session_scope(
    session_factory: sessionmaker[TenantSession],
    organization_id: int,
) -> Iterator[TenantSession]:
    """
    Tworzy sesje dla wskazanej organizacji.

    Zapewnia:
    - ustawienie kontekstu organizacji,
    - utworzenie nowej sesji,
    - commit po poprawnym wykonaniu operacji,
    - rollback w przypadku bledu,
    - zamkniecie sesji,
    - przywrocenie poprzedniego kontekstu.
    """

    with organization_scope(organization_id):

        session = session_factory()

        try:
            yield session

            session.commit()

        except BaseException:

            session.rollback()

            raise

        finally:

            session.close()


# ============================================================
# 13. AUTOMATYCZNE FILTROWANIE ZAPYTAN
# ============================================================

@event.listens_for(TenantSession, "do_orm_execute")
def apply_tenant_filter(execute_state: Any) -> None:
    """
    Automatycznie ogranicza zapytania ORM
    do aktualnej organizacji.

    Blokuje:
    - zapytania bez poprawnego kontekstu,
    - bezposrednie zapytania SQL,
    - zapytania Core bez mapowania ORM,
    - zbiorcze operacje INSERT, UPDATE i DELETE,
    - zapytania ORM wykorzystujace from_statement().
    """

    session = execute_state.session

    organization_id = (
        session.ensure_tenant_context()
    )

    if not execute_state.is_orm_statement:
        raise UnsafeOperationError(
            "Dozwolone sa wylacznie zapytania ORM."
        )

    if (
        execute_state.is_insert
        or execute_state.is_update
        or execute_state.is_delete
    ):
        raise UnsafeOperationError(
            "Zbiorcze operacje DML sa niedozwolone."
        )

    if execute_state.is_from_statement:
        raise UnsafeOperationError(
            "Zapytania from_statement() "
            "sa niedozwolone."
        )

    if not execute_state.is_select:
        raise UnsafeOperationError(
            "Niedozwolony typ zapytania."
        )

    execute_state.statement = (
        execute_state.statement.options(
            *tenant_loader_options(
                organization_id
            )
        )
    )


# ============================================================
# 14. OCHRONA OPERACJI ZAPISU
# ============================================================

def validate_tenant_write(
    instance: Any,
    organization_id: int,
    operation: str,
) -> None:
    """
    Sprawdza uprawnienia do modyfikacji rekordu.

    Nowe rekordy bez organization_id otrzymuja
    identyfikator aktualnej organizacji.
    """

    organization_id = validate_organization_id(
        organization_id
    )

    if operation not in ("INSERT", "UPDATE", "DELETE"):
        raise UnsafeOperationError(
            "Nieznana operacja zapisu."
        )

    if isinstance(instance, Organization):

        raise TenantAccessError(
            "Zarzadzanie organizacjami wymaga "
            "sesji administracyjnej."
        )

    if not isinstance(instance, TenantMixin):

        raise UnsafeOperationError(
            "Model nie jest objety ochrona tenant."
        )

    state = inspect(instance)

    if operation == "INSERT":

        if instance.organization_id is None:

            instance.organization_id = organization_id

        else:

            validate_organization_id(
                instance.organization_id
            )

        instance.ensure_organization(
            organization_id
        )

        return

    history = state.attrs.organization_id.history

    if history.has_changes():

        raise TenantIntegrityError(
            "Zmiana organization_id istniejacego "
            "rekordu jest niedozwolona."
        )

    instance.ensure_organization(
        organization_id
    )

    # Ochrona klucza glownego istniejacego rekordu.

    if "id" in state.attrs:

        if state.attrs.id.history.has_changes():

            raise TenantIntegrityError(
                "Zmiana klucza glownego "
                "jest niedozwolona."
            )


@event.listens_for(TenantSession, "before_flush")
def protect_tenant_writes(
    session: TenantSession,
    flush_context: Any,
    instances: Any,
) -> None:
    """
    Kontroluje operacje INSERT, UPDATE i DELETE
    przed zapisaniem zmian do bazy danych.
    """

    organization_id = (
        session.ensure_tenant_context()
    )

    for instance in list(session.new):

        validate_tenant_write(
            instance,
            organization_id,
            "INSERT",
        )

    for instance in list(session.dirty):

        if instance in session.deleted:
            continue

        if not session.is_modified(
            instance,
            include_collections=True,
        ):
            continue

        validate_tenant_write(
            instance,
            organization_id,
            "UPDATE",
        )

    for instance in list(session.deleted):

        validate_tenant_write(
            instance,
            organization_id,
            "DELETE",
        )


# ============================================================
# 15. OCHRONA OBIEKTOW I IDENTITY MAP
# ============================================================

def validate_tenant_instance(
    instance: Any,
    organization_id: int,
    *,
    allow_unassigned: bool = False,
) -> None:
    """
    Sprawdza przynaleznosc obiektu do organizacji.
    """

    organization_id = validate_organization_id(
        organization_id
    )

    if not isinstance(
        instance,
        (TenantMixin, Organization),
    ):
        raise UnsafeOperationError(
            "Model nie jest objety ochrona tenant."
        )

    state = inspect(instance)

    # Nie ufamy obiektom odlaczonym od innej sesji.

    if state.detached:

        raise TenantAccessError(
            "Dolaczanie odlaczonych obiektow "
            "jest niedozwolone."
        )

    owner_id = instance.organization_id

    if (
        owner_id is None
        and allow_unassigned
        and isinstance(instance, TenantMixin)
        and (state.transient or state.pending)
    ):
        return

    validate_organization_id(owner_id)

    if owner_id != organization_id:

        raise TenantAccessError(
            "Obiekt nalezy do innej organizacji."
        )


@event.listens_for(TenantSession, "before_attach")
def protect_tenant_attach(
    session: TenantSession,
    instance: Any,
) -> None:
    """
    Kontroluje obiekt przed dolaczeniem do sesji.
    """

    organization_id = (
        session.ensure_tenant_context()
    )

    validate_tenant_instance(
        instance,
        organization_id,
        allow_unassigned=True,
    )


@event.listens_for(
    TenantSession,
    "loaded_as_persistent",
)
def protect_loaded_instance(
    session: TenantSession,
    instance: Any,
) -> None:
    """
    Sprawdza obiekt zaladowany z bazy danych.
    """

    organization_id = (
        session.ensure_tenant_context()
    )

    validate_tenant_instance(
        instance,
        organization_id,
    )


def validate_identity_map(
    session: TenantSession,
) -> int:
    """
    Sprawdza wszystkie obiekty w Identity Map.
    """

    organization_id = (
        session.ensure_tenant_context()
    )

    instances = list(
        session.identity_map.values()
    )

    for instance in instances:

        validate_tenant_instance(
            instance,
            organization_id,
        )

    return len(instances)


# ============================================================
# 16. OCHRONA RELACJI ORM
# ============================================================

def validate_tenant_relationships(
    instance: Any,
    organization_id: int,
) -> None:
    """
    Kontroluje zaladowane relacje obiektu.

    Nie wymusza dodatkowych zapytan lazy loading.
    """

    from sqlalchemy.orm.attributes import NO_VALUE

    state = inspect(instance)

    for relation in state.mapper.relationships:

        value = state.attrs[
            relation.key
        ].loaded_value

        if value is NO_VALUE or value is None:
            continue

        related_objects = (
            value if relation.uselist else [value]
        )

        for related in related_objects:

            validate_tenant_instance(
                related,
                organization_id,
            )


@event.listens_for(TenantSession, "before_flush")
def protect_tenant_relationships(
    session: TenantSession,
    flush_context: Any,
    instances: Any,
) -> None:
    """
    Sprawdza zaladowane relacje przed zapisem.
    """

    organization_id = (
        session.ensure_tenant_context()
    )

    objects = (
        list(session.new)
        + list(session.dirty)
        + list(session.deleted)
    )

    for instance in objects:

        validate_tenant_relationships(
            instance,
            organization_id,
        )


# ============================================================
# 17. DODATKOWA KONTROLA TRANSAKCJI
# ============================================================

@event.listens_for(TenantSession, "before_commit")
def protect_tenant_commit(
    session: TenantSession,
) -> None:
    """
    Sprawdza kontekst oraz obiekty przed commit.
    """

    session.ensure_tenant_context()

    validate_identity_map(session)


# ============================================================
# 18. BLOKADA NIEBEZPIECZNYCH METOD SESJI
# ============================================================

def reject_unsafe_session_operation(
    self: TenantSession,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """
    Blokuje metody mogace ominac standardowa
    kontrole obiektow ORM.
    """

    self.ensure_tenant_context()

    raise UnsafeOperationError(
        "Operacja niedozwolona w TenantSession."
    )


TenantSession.merge = (
    reject_unsafe_session_operation
)

TenantSession.bulk_save_objects = (
    reject_unsafe_session_operation
)

TenantSession.bulk_insert_mappings = (
    reject_unsafe_session_operation
)

TenantSession.bulk_update_mappings = (
    reject_unsafe_session_operation
)

TenantSession.enable_relationship_loading = (
    reject_unsafe_session_operation
)

TenantSession.connection = (
    reject_unsafe_session_operation
)


# ============================================================
# 19. DANE DEMONSTRACYJNE
# ============================================================

DEMO_ORGANIZATIONS = {
    1: "Alpha",
    2: "Beta",
    3: "Gamma",
}


def seed_demo_data(engine: Engine) -> None:
    """
    Tworzy dane demonstracyjne trzech organizacji.

    Organizacje tworzone sa przez administratora.
    Pozostale dane przez chronione sesje tenant.
    """

    with Session(engine) as admin:

        for model in (
            Organization,
            User,
            Product,
            Order,
        ):

            if admin.query(model).count() != 0:

                raise TenantIntegrityError(
                    "Baza demonstracyjna musi byc pusta."
                )

        for oid, name in DEMO_ORGANIZATIONS.items():

            admin.add(
                Organization(
                    organization_id=oid,
                    name=name,
                )
            )

        admin.commit()

    factory = create_session_factory(engine)

    for oid, name in DEMO_ORGANIZATIONS.items():

        with tenant_session_scope(
            factory, oid
        ) as session:

            users = [

                User(
                    id=oid * 100 + number,
                    name=f"{name} User {number}",
                    email=f"user{number}@example.com",
                )

                for number in range(1, 4)
            ]

            products = [

                Product(
                    id=oid * 100 + number,
                    name=f"Product {number}",
                    price=Decimal(
                        oid * number * 25
                    ),
                    stock=number * 10,
                )

                for number in range(1, 5)
            ]

            session.add_all(users)
            session.add_all(products)

            session.flush()

            for number in range(1, 6):

                user = users[
                    (number - 1) % len(users)
                ]

                product = products[
                    (number - 1) % len(products)
                ]

                session.add(
                    Order(
                        id=oid * 100 + number,
                        user_id=user.id,
                        product_id=product.id,
                        quantity=number,
                    )
                )

            session.flush()


# ============================================================
# 20. PODSUMOWANIE ORGANIZACJI
# ============================================================

def get_organization_summary(
    session: TenantSession,
) -> dict[str, Any]:
    """
    Zwraca podsumowanie aktualnej organizacji.

    Zapytania nie zawieraja recznego filtrowania
    po organization_id.
    """

    organization_id = (
        session.ensure_tenant_context()
    )

    organization = (
        session.query(Organization).one()
    )

    users = (
        session.query(User)
        .order_by(User.id)
        .all()
    )

    products = (
        session.query(Product)
        .order_by(Product.id)
        .all()
    )

    orders = (
        session.query(Order)
        .order_by(Order.id)
        .all()
    )

    total_value = sum(
        (
            order.product.price * order.quantity
            for order in orders
        ),
        Decimal("0.00"),
    )

    validate_identity_map(session)

    return {
        "organization_id": organization_id,
        "organization_name": organization.name,
        "user_count": len(users),
        "product_count": len(products),
        "order_count": len(orders),
        "total_order_value": total_value,
        "users": [
            {
                "id": user.id,
                "organization_id":
                    user.organization_id,
                "name": user.name,
                "email": user.email,
            }
            for user in users
        ],
        "products": [
            {
                "id": product.id,
                "organization_id":
                    product.organization_id,
                "name": product.name,
                "price": product.price,
                "stock": product.stock,
            }
            for product in products
        ],
        "orders": [
            {
                "id": order.id,
                "organization_id":
                    order.organization_id,
                "user_id": order.user_id,
                "user": order.user.name,
                "product_id": order.product_id,
                "product": order.product.name,
                "quantity": order.quantity,
                "value":
                    order.product.price
                    * order.quantity,
            }
            for order in orders
        ],
    }


# ============================================================
# 21. PREZENTACJA DANYCH DEMONSTRACYJNYCH
# ============================================================

def print_organization_summary(
    summary: dict[str, Any],
) -> None:

    print("\n" + "=" * 75)

    print(
        f"ORGANIZACJA: "
        f"{summary['organization_name']} "
        f"(ID: {summary['organization_id']})"
    )

    print("=" * 75)

    print("\nUZYTKOWNICY")

    for user in summary["users"]:

        print(
            f"  ID: {user['id']} | "
            f"{user['name']} | "
            f"{user['email']}"
        )

    print("\nPRODUKTY")

    for product in summary["products"]:

        print(
            f"  ID: {product['id']} | "
            f"{product['name']} | "
            f"Cena: {product['price']:.2f} PLN | "
            f"Stan: {product['stock']}"
        )

    print("\nZAMOWIENIA")

    for order in summary["orders"]:

        print(
            f"  ID: {order['id']} | "
            f"{order['user']} | "
            f"{order['product']} | "
            f"Ilosc: {order['quantity']} | "
            f"Wartosc: {order['value']:.2f} PLN"
        )

    print("\nPODSUMOWANIE")

    print(
        f"  Uzytkownicy: "
        f"{summary['user_count']}"
    )

    print(
        f"  Produkty: "
        f"{summary['product_count']}"
    )

    print(
        f"  Zamowienia: "
        f"{summary['order_count']}"
    )

    print(
        f"  Wartosc zamowien: "
        f"{summary['total_order_value']:.2f} PLN"
    )


def run_demo(
    engine: Engine,
) -> list[dict[str, Any]]:
    """
    Prezentuje dane trzech niezaleznych organizacji.
    """

    factory = create_session_factory(engine)

    summaries = []

    print("\n" + "=" * 75)
    print("ZADANIE 20 - MULTI-TENANT DATABASE")
    print("=" * 75)

    for oid in DEMO_ORGANIZATIONS:

        with tenant_session_scope(
            factory, oid
        ) as session:

            summary = get_organization_summary(
                session
            )

            summaries.append(summary)

            print_organization_summary(summary)

    print("\n" + "=" * 75)
    print("PODSUMOWANIE WSZYSTKICH ORGANIZACJI")
    print("=" * 75)

    for summary in summaries:

        print(
            f"{summary['organization_name']:10} | "
            f"Users: {summary['user_count']} | "
            f"Products: {summary['product_count']} | "
            f"Orders: {summary['order_count']} | "
            f"{summary['total_order_value']:.2f} PLN"
        )

    total_value = sum(
        (
            summary["total_order_value"]
            for summary in summaries
        ),
        Decimal("0.00"),
    )

    print("-" * 75)

    print(
        f"Laczna wartosc zamowien: "
        f"{total_value:.2f} PLN"
    )

    return summaries



# ============================================================
# 22. ROZSZERZONA OCHRONA STRUKTURY ZAPYTAN
# ============================================================

from sqlalchemy.sql import visitors
from sqlalchemy.sql.elements import (
    ColumnClause,
    TextClause,
)
from sqlalchemy.sql.schema import Table
from sqlalchemy.sql.selectable import Alias
from sqlalchemy.sql.functions import count as SQLCount


def validate_statement_structure(
    statement: Any,
    *,
    relationship_load: bool = False,
    column_load: bool = False,
) -> None:
    """
    Kontroluje strukture zapytan ORM.

    Dopuszcza COUNT(*) oraz wybrane elementy
    generowane przez mechanizmy ladowania ORM.

    Nie stanowi niezaleznej granicy bezpieczenstwa
    dla niezaufanego kodu Python.
    """

    elements = list(
        visitors.iterate(statement)
    )

    allowed_count_stars = set()

    for element in elements:

        if isinstance(element, SQLCount):

            for argument in element.clauses:

                if (
                    isinstance(argument, ColumnClause)
                    and argument.is_literal
                    and argument.name == "*"
                    and argument.table is None
                ):

                    allowed_count_stars.add(
                        id(argument)
                    )

    for element in elements:

        if isinstance(element, TextClause):

            raise UnsafeOperationError(
                "Tekstowe fragmenty SQL "
                "sa niedozwolone."
            )

        if not isinstance(element, ColumnClause):
            continue

        if element.is_literal:

            if id(element) in allowed_count_stars:
                continue

            raise UnsafeOperationError(
                "Literalne fragmenty SQL "
                "sa niedozwolone."
            )

        table = getattr(element, "table", None)

        annotations = getattr(
            element, "_annotations", {}
        )

        if not isinstance(table, (Table, Alias)):
            continue

        if any(
            key in annotations
            for key in (
                "parententity",
                "parentmapper",
                "proxy_owner",
            )
        ):
            continue

        # Wewnetrzne zapytania ladowania ORM.
        # Dopuszczamy jedynie kolumny znanych modeli.

        if relationship_load or column_load:

            known_tables = (
                Organization.__table__,
                User.__table__,
                Product.__table__,
                Order.__table__,
            )

            original_table = table

            while isinstance(original_table, Alias):

                original_table = (
                    original_table.element
                )

            if any(
                original_table is known_table
                for known_table in known_tables
            ):
                continue

        raise UnsafeOperationError(
            "Bezposrednie kolumny Core "
            "sa niedozwolone."
        )


@event.listens_for(
    TenantSession,
    "do_orm_execute",
)
def protect_statement_structure(
    execute_state: Any,
) -> None:

    execute_state.session.ensure_tenant_context()

    validate_statement_structure(
        execute_state.statement,
        relationship_load=(
            execute_state.is_relationship_load
        ),
        column_load=(
            execute_state.is_column_load
        ),
    )


# ============================================================
# 23. KONTROLOWANE POBIERANIE REKORDOW
# ============================================================

def protected_tenant_get(
    self: TenantSession,
    entity: Any,
    ident: Any,
    *,
    options: Any = None,
    populate_existing: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Pobiera rekord przez kontrolowane zapytanie ORM.

    Obsluguje cztery modele demonstracyjne
    oraz pojedyncze klucze glowne.
    """

    organization_id = (
        self.ensure_tenant_context()
    )

    if entity not in (
        Organization,
        User,
        Product,
        Order,
    ):

        raise UnsafeOperationError(
            "Niedozwolony model."
        )

    if kwargs:

        raise UnsafeOperationError(
            "Dodatkowe opcje get() "
            "sa niedozwolone."
        )

    primary_key = (
        entity.organization_id
        if entity is Organization
        else entity.id
    )

    if isinstance(ident, (tuple, list)):

        if len(ident) != 1:

            raise UnsafeOperationError(
                "Niepoprawny klucz glowny."
            )

        ident = ident[0]

    elif isinstance(ident, dict):

        if set(ident) != {primary_key.key}:

            raise UnsafeOperationError(
                "Niepoprawny klucz glowny."
            )

        ident = ident[primary_key.key]

    if type(ident) is not int:

        raise UnsafeOperationError(
            "Klucz glowny musi byc liczba calkowita."
        )

    statement = select(entity).where(
        primary_key == ident,
        entity.organization_id == organization_id,
    )

    if options:

        statement = statement.options(*options)

    if populate_existing:

        statement = statement.execution_options(
            populate_existing=True
        )

    instance = (
        self.scalars(statement)
        .unique()
        .one_or_none()
    )

    if instance is not None:

        validate_tenant_instance(
            instance,
            organization_id,
        )

    return instance


TenantSession.get = protected_tenant_get


# ============================================================
# 24. OCHRONA ZRODEL FROM
# ============================================================

from sqlalchemy.sql.selectable import Select, Join


def validate_from_source_base(source: Any) -> None:
    """
    Sprawdza jawne zrodla danych w klauzuli FROM.

    Bezposrednie tabele i aliasy Core bez adnotacji
    ORM sa niedozwolone.
    """

    annotations = getattr(
        source,
        "_annotations",
        {},
    )

    if any(
        key in annotations
        for key in (
            "parententity",
            "parentmapper",
            "proxy_owner",
        )
    ):
        return

    if isinstance(source, Join):

        validate_from_source(source.left)
        validate_from_source(source.right)

        return

    if isinstance(source, (Table, Alias)):

        raise UnsafeOperationError(
            "Bezposrednie zrodla FROM Core "
            "sa niedozwolone."
        )


def validate_from_structure(
    statement: Any,
) -> None:
    """
    Kontroluje jawne zrodla FROM we wszystkich
    zapytaniach SELECT, rowniez podzapytaniach.
    """

    for element in visitors.iterate(statement):

        if not isinstance(element, Select):
            continue

        for source in element._from_obj:

            validate_from_source(source)

        for join_definition in element._setup_joins:

            target = join_definition[0]

            validate_from_source(target)


@event.listens_for(
    TenantSession,
    "do_orm_execute",
)
def protect_from_structure(
    execute_state: Any,
) -> None:
    """
    Dodatkowa kontrola struktury FROM
    przed wykonaniem zapytania.
    """

    execute_state.session.ensure_tenant_context()

    validate_from_structure(
        execute_state.statement
    )



# ============================================================
# 25. OBSLUGA WEWNETRZNYCH ALIASOW ORM
# ============================================================

from sqlalchemy.sql.selectable import Subquery


def validate_from_source(source: Any) -> None:
    """
    Rozroznia alias podzapytania ORM
    od bezposredniego aliasu tabeli Core.
    """

    if isinstance(source, Alias):

        inner = source.element

        if isinstance(inner, Subquery):

            statement = inner.element

            plugin = getattr(
                statement,
                "_propagate_attrs",
                {},
            )

            if (
                isinstance(statement, Select)
                and plugin.get(
                    "compile_state_plugin"
                ) == "orm"
            ):

                # Sprawdzamy takze zawartosc podzapytania.
                validate_statement_structure(statement)
                validate_from_structure(statement)

                return

    # Pozostale zrodla podlegaja dotychczasowej ochronie.
    validate_from_source_base(source)


# ============================================================
# 26. INTERFEJS WIERSZA POLECEN
# ============================================================


def build_argument_parser() -> argparse.ArgumentParser:
    """Tworzy parser argumentow aplikacji."""

    parser = argparse.ArgumentParser(
        description=(
            "Zadanie 20 - Multi-tenant Database. "
            "Demonstracja izolacji danych organizacji."
        )
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--demo",
        action="store_true",
        help="Uruchamia demonstracje w pamieci RAM."
    )

    modes.add_argument(
        "--persistent",
        action="store_true",
        help="Tworzy demonstracyjna baze SQLite na dysku."
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Glowny punkt wejscia aplikacji."""

    parser = build_argument_parser()
    args = parser.parse_args(argv)

    if args.persistent:
        if DATABASE_PATH.exists():
            print(
                "BLAD: Plik bazy danych juz istnieje."
            )
            print(
                "Istniejaca baza nie zostanie nadpisana."
            )
            print(f"Plik: {DATABASE_PATH}")

            return 1

        database_url = DATABASE_URL
        database_mode = "SQLite - baza na dysku"

    else:
        database_url = MEMORY_DATABASE_URL
        database_mode = "SQLite - baza w pamieci RAM"

    print("=" * 70)
    print("LEARNIT - DATA SCIENTIST")
    print("LEKCJA 14 - ZADANIE 20")
    print("MULTI-TENANT DATABASE")
    print("=" * 70)

    print(f"Tryb pracy: {database_mode}")
    print(f"SQLAlchemy: {sqlalchemy.__version__}")
    print(f"SQLite: {sqlite3.sqlite_version}")

    engine = None

    try:
        engine = create_database_engine(
            database_url
        )

        initialize_database(engine)

        seed_demo_data(engine)

        summaries = run_demo(engine)

        with engine.connect() as connection:

            integrity = connection.execute(
                text("PRAGMA integrity_check")
            ).scalar_one()

            foreign_key_errors = connection.execute(
                text("PRAGMA foreign_key_check")
            ).all()

        isolation_ok = (
            len(summaries) == 3
            and {
                summary["organization_id"]
                for summary in summaries
            } == {1, 2, 3}
            and all(
                summary["user_count"] == 3
                and summary["product_count"] == 4
                and summary["order_count"] == 5
                and all(
                    record["organization_id"]
                    == summary["organization_id"]
                    for category in (
                        "users",
                        "products",
                        "orders"
                    )
                    for record in summary[category]
                )
                for summary in summaries
            )
        )

        integrity_ok = (
            integrity == "ok"
            and not foreign_key_errors
        )

        print()
        print("=" * 70)
        print("KONCOWA WERYFIKACJA")
        print("=" * 70)

        print(
            "Liczba organizacji:",
            len(summaries)
        )

        print(
            "Izolacja danych:",
            "PASS" if isolation_ok else "FAIL"
        )

        print(
            "Integralnosc SQLite:",
            "PASS" if integrity == "ok" else "FAIL"
        )

        print(
            "Klucze obce:",
            "PASS" if not foreign_key_errors else "FAIL"
        )

        if args.persistent:
            print(f"Baza danych: {DATABASE_PATH}")
        else:
            print("Baza danych: tylko w pamieci RAM")

        success = isolation_ok and integrity_ok

        print(
            "STATUS KONCOWY:",
            "PASS" if success else "FAIL"
        )

        print("=" * 70)

        return 0 if success else 1

    except Exception as error:

        print()
        print("BLAD APLIKACJI:")
        print(type(error).__name__)
        print(str(error))
        print("STATUS KONCOWY: FAIL")

        return 1

    finally:

        clear_organization()

        if engine is not None:
            engine.dispose()


# ============================================================
# 27. PUNKT WEJSCIA APLIKACJI
# ============================================================


if __name__ == "__main__":
    raise SystemExit(main())

