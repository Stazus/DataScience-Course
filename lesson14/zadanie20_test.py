"""
Lekcja 14 - Zadanie 20
Multi-tenant Database

Testy jednostkowe i integracyjne.

Zakres:
- konfiguracja bazy danych,
- modele i ograniczenia integralnosci,
- kontekst organizacji,
- automatyczne filtrowanie ORM,
- izolacja danych organizacji,
- ochrona operacji zapisu,
- relacje ORM,
- Identity Map,
- blokowanie niedozwolonych zapytan,
- demonstracja trzech organizacji.

Wszystkie testy korzystaja z bazy SQLite
w pamieci operacyjnej.
"""

from __future__ import annotations

import asyncio
import unittest

from contextvars import Context
from decimal import Decimal
from pathlib import Path

from sqlalchemy import (
    select,
    func,
    text,
    or_,
    true,
    union_all,
    literal_column,
    insert,
    update,
    delete,
    inspect,
)

from sqlalchemy.exc import (
    IntegrityError,
    InvalidRequestError,
)

from sqlalchemy.orm import (
    Session,
    Query,
    aliased,
    joinedload,
    selectinload,
)

import zadanie20 as z


# ============================================================
# 1. KLASA BAZOWA TESTOW
# ============================================================

class MultiTenantTestCase(unittest.TestCase):
    """
    Wspolna konfiguracja testow.

    Kazdy test otrzymuje niezalezna baze danych
    z trzema organizacjami demonstracyjnymi.
    """

    @staticmethod
    def snapshot_file(path: Path) -> bytes | None:
        """
        Zapisuje zawartosc pliku lub informacje
        o jego nieistnieniu.
        """

        if not path.exists():
            return None

        return path.read_bytes()

    def setUp(self) -> None:

        z.clear_organization()

        self.database_before = self.snapshot_file(
            z.DATABASE_PATH
        )

        self.report_before = self.snapshot_file(
            z.REPORT_PATH
        )

        self.engine = z.create_database_engine(
            z.MEMORY_DATABASE_URL
        )

        self.addCleanup(z.clear_organization)
        self.addCleanup(self.engine.dispose)

        z.initialize_database(self.engine)

        z.seed_demo_data(self.engine)

        self.factory = z.create_session_factory(
            self.engine
        )

    def assertTenantRows(
        self,
        rows,
        organization_id,
        expected_count=None,
    ) -> None:
        """
        Sprawdza liczbe rekordow i ich przynaleznosc
        do wskazanej organizacji.
        """

        if expected_count is not None:

            self.assertEqual(
                len(rows),
                expected_count,
            )

        for row in rows:

            self.assertEqual(
                row.organization_id,
                organization_id,
            )


# ============================================================
# 2. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(MultiTenantTestCase):

    def test_database_url(self):

        self.assertEqual(
            z.MEMORY_DATABASE_URL,
            "sqlite:///:memory:",
        )

    def test_database_filename(self):

        self.assertEqual(
            z.DATABASE_PATH.name,
            "multi_tenant.db",
        )

    def test_report_filename(self):

        self.assertEqual(
            z.REPORT_PATH.name,
            "zadanie20_raport.md",
        )

    def test_database_tables(self):

        tables = set(
            inspect(self.engine).get_table_names()
        )

        self.assertEqual(
            tables,
            {
                "organizations",
                "users",
                "products",
                "orders",
            },
        )

    def test_foreign_keys_enabled(self):

        with self.engine.connect() as connection:

            result = connection.execute(
                text("PRAGMA foreign_keys")
            ).scalar_one()

        self.assertEqual(result, 1)

    def test_tenant_query_class(self):

        self.assertTrue(
            issubclass(z.TenantQuery, Query)
        )

    def test_tenant_session_class(self):

        self.assertTrue(
            issubclass(z.TenantSession, Session)
        )

    def test_initial_context(self):

        self.assertIsNone(
            z.get_organization()
        )

    def test_seeded_data(self):

        with Session(self.engine) as admin:

            for model, expected in (
                (z.Organization, 3),
                (z.User, 9),
                (z.Product, 12),
                (z.Order, 15),
            ):

                with self.subTest(
                    model=model.__name__
                ):

                    self.assertEqual(
                        admin.query(model).count(),
                        expected,
                    )

    def test_database_integrity(self):

        with self.engine.connect() as connection:

            self.assertEqual(
                connection.execute(
                    text("PRAGMA integrity_check")
                ).scalar_one(),
                "ok",
            )

    def test_foreign_key_integrity(self):

        with self.engine.connect() as connection:

            self.assertEqual(
                connection.execute(
                    text("PRAGMA foreign_key_check")
                ).all(),
                [],
            )

    def test_physical_database_unchanged(self):
        """
        Testy w pamieci nie tworza ani nie zmieniaja
        fizycznej bazy danych.
        """

        self.assertEqual(
            self.snapshot_file(z.DATABASE_PATH),
            self.database_before,
        )

    def test_report_unchanged(self):
        """
        Testy w pamieci nie tworza ani nie zmieniaja
        raportu Markdown.
        """

        self.assertEqual(
            self.snapshot_file(z.REPORT_PATH),
            self.report_before,
        )


# ============================================================
# 3. TESTY MODELI I INTEGRALNOSCI
# ============================================================

class TestModels(MultiTenantTestCase):

    def test_all_tables_have_organization_id(self):

        for table in z.Base.metadata.tables.values():

            with self.subTest(table=table.name):

                self.assertIn(
                    "organization_id",
                    table.columns,
                )

    def test_tenant_mixin_inheritance(self):

        for model in (
            z.User,
            z.Product,
            z.Order,
        ):

            with self.subTest(model=model.__name__):

                self.assertTrue(
                    issubclass(model, z.TenantMixin)
                )

    def test_organization_primary_key(self):

        self.assertTrue(
            z.Organization.__table__
            .c.organization_id.primary_key
        )

    def test_organization_id_not_nullable(self):

        for model in (
            z.User,
            z.Product,
            z.Order,
        ):

            with self.subTest(model=model.__name__):

                self.assertFalse(
                    model.__table__
                    .c.organization_id.nullable
                )

    def test_organization_id_indexed(self):

        for model in (
            z.User,
            z.Product,
            z.Order,
        ):

            with self.subTest(model=model.__name__):

                self.assertTrue(
                    model.__table__
                    .c.organization_id.index
                )

    def test_membership(self):

        user = z.User(
            organization_id=1,
            name="Test User",
            email="test@example.com",
        )

        self.assertTrue(
            user.belongs_to_organization(1)
        )

        self.assertFalse(
            user.belongs_to_organization(2)
        )

    def test_membership_access_error(self):

        user = z.User(
            organization_id=1,
            name="Test User",
            email="test@example.com",
        )

        with self.assertRaises(
            z.TenantAccessError
        ):

            user.ensure_organization(2)

    def test_invalid_membership_id(self):

        user = z.User(
            organization_id=1,
            name="Test User",
            email="test@example.com",
        )

        for invalid_id in (
            None,
            0,
            -1,
            True,
            "1",
            1.5,
        ):

            with self.subTest(value=invalid_id):

                with self.assertRaises(
                    z.TenantScopeError
                ):

                    user.belongs_to_organization(
                        invalid_id
                    )

    def test_composite_foreign_keys(self):

        foreign_keys = inspect(
            self.engine
        ).get_foreign_keys("orders")

        columns = {
            tuple(key["constrained_columns"])
            for key in foreign_keys
        }

        self.assertIn(
            ("organization_id", "user_id"),
            columns,
        )

        self.assertIn(
            ("organization_id", "product_id"),
            columns,
        )

    def test_cross_tenant_user_rejected(self):

        with Session(self.engine) as admin:

            admin.add(
                z.Order(
                    organization_id=1,
                    user_id=201,
                    product_id=101,
                    quantity=1,
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_cross_tenant_product_rejected(self):

        with Session(self.engine) as admin:

            admin.add(
                z.Order(
                    organization_id=1,
                    user_id=101,
                    product_id=201,
                    quantity=1,
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_nonexistent_organization_rejected(self):

        with Session(self.engine) as admin:

            admin.add(
                z.User(
                    organization_id=999,
                    name="Invalid User",
                    email="invalid@example.com",
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_duplicate_email_same_tenant(self):

        with Session(self.engine) as admin:

            admin.add(
                z.User(
                    organization_id=1,
                    name="Duplicate User",
                    email="user1@example.com",
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_same_email_different_tenants(self):

        with Session(self.engine) as admin:

            users = admin.scalars(
                select(z.User).where(
                    z.User.email
                    == "user1@example.com"
                )
            ).all()

            self.assertEqual(len(users), 3)

            self.assertEqual(
                {
                    user.organization_id
                    for user in users
                },
                {1, 2, 3},
            )

    def test_duplicate_product_same_tenant(self):

        with Session(self.engine) as admin:

            admin.add(
                z.Product(
                    organization_id=1,
                    name="Product 1",
                    price=Decimal("10.00"),
                    stock=10,
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_same_product_name_different_tenants(self):

        with Session(self.engine) as admin:

            products = admin.scalars(
                select(z.Product).where(
                    z.Product.name == "Product 1"
                )
            ).all()

            self.assertEqual(len(products), 3)

            self.assertEqual(
                {
                    product.organization_id
                    for product in products
                },
                {1, 2, 3},
            )

    def test_negative_price_rejected(self):

        with Session(self.engine) as admin:

            admin.add(
                z.Product(
                    organization_id=1,
                    name="Invalid Price",
                    price=Decimal("-1.00"),
                    stock=10,
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_negative_stock_rejected(self):

        with Session(self.engine) as admin:

            admin.add(
                z.Product(
                    organization_id=1,
                    name="Invalid Stock",
                    price=Decimal("10.00"),
                    stock=-1,
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_zero_quantity_rejected(self):

        with Session(self.engine) as admin:

            admin.add(
                z.Order(
                    organization_id=1,
                    user_id=101,
                    product_id=101,
                    quantity=0,
                )
            )

            with self.assertRaises(IntegrityError):

                admin.flush()

            admin.rollback()

    def test_order_relationship_integrity(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    orders = session.scalars(
                        select(z.Order)
                    ).all()

                    self.assertTenantRows(
                        orders, oid, 5
                    )

                    for order in orders:

                        self.assertEqual(
                            order.user.organization_id,
                            oid,
                        )

                        self.assertEqual(
                            order.product.organization_id,
                            oid,
                        )

                        self.assertEqual(
                            order.organization.organization_id,
                            oid,
                        )

                        self.assertIsNotNone(
                            order.created_at
                        )


# ============================================================
# 4. TESTY KONTEKSTU ORGANIZACJI
# ============================================================

class TestOrganizationContext(unittest.TestCase):
    """
    Testy mechanizmu ContextVar.

    Nie wymagaja polaczenia z baza danych.
    """

    def setUp(self):

        z.clear_organization()

        self.addCleanup(
            z.clear_organization
        )

    def test_initial_context_is_empty(self):

        self.assertIsNone(
            z.get_organization()
        )

    def test_set_organization(self):

        z.set_organization(1)

        self.assertEqual(
            z.get_organization(),
            1,
        )

    def test_set_multiple_organizations(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                z.set_organization(oid)

                self.assertEqual(
                    z.get_organization(),
                    oid,
                )

    def test_require_organization(self):

        z.set_organization(2)

        self.assertEqual(
            z.require_organization(),
            2,
        )

    def test_require_without_context(self):

        with self.assertRaises(
            z.TenantScopeError
        ):

            z.require_organization()

    def test_clear_organization(self):

        z.set_organization(1)

        z.clear_organization()

        self.assertIsNone(
            z.get_organization()
        )

    def test_validate_positive_ids(self):

        for oid in (1, 2, 3, 100, 999):

            with self.subTest(organization=oid):

                self.assertEqual(
                    z.validate_organization_id(oid),
                    oid,
                )

    def test_validate_invalid_ids(self):

        invalid_ids = (
            None,
            0,
            -1,
            -100,
            True,
            False,
            "1",
            "",
            1.0,
            [],
            {},
        )

        for value in invalid_ids:

            with self.subTest(value=value):

                with self.assertRaises(
                    z.TenantScopeError
                ):

                    z.validate_organization_id(
                        value
                    )

    def test_invalid_set_preserves_context(self):

        z.set_organization(2)

        with self.assertRaises(
            z.TenantScopeError
        ):

            z.set_organization(-1)

        self.assertEqual(
            z.get_organization(),
            2,
        )

    def test_organization_scope(self):

        with z.organization_scope(1) as oid:

            self.assertEqual(oid, 1)

            self.assertEqual(
                z.get_organization(),
                1,
            )

    def test_scope_restores_empty_context(self):

        with z.organization_scope(1):

            self.assertEqual(
                z.get_organization(),
                1,
            )

        self.assertIsNone(
            z.get_organization()
        )

    def test_scope_restores_previous_context(self):

        z.set_organization(1)

        with z.organization_scope(2):

            self.assertEqual(
                z.get_organization(),
                2,
            )

        self.assertEqual(
            z.get_organization(),
            1,
        )

    def test_nested_scopes(self):

        with z.organization_scope(1):

            self.assertEqual(
                z.get_organization(), 1
            )

            with z.organization_scope(2):

                self.assertEqual(
                    z.get_organization(), 2
                )

                with z.organization_scope(3):

                    self.assertEqual(
                        z.get_organization(), 3
                    )

                self.assertEqual(
                    z.get_organization(), 2
                )

            self.assertEqual(
                z.get_organization(), 1
            )

        self.assertIsNone(
            z.get_organization()
        )

    def test_scope_restored_after_exception(self):

        z.set_organization(1)

        with self.assertRaises(RuntimeError):

            with z.organization_scope(2):

                self.assertEqual(
                    z.get_organization(),
                    2,
                )

                raise RuntimeError(
                    "Test exception"
                )

        self.assertEqual(
            z.get_organization(),
            1,
        )

    def test_nested_scope_exception(self):

        with z.organization_scope(1):

            with self.assertRaises(RuntimeError):

                with z.organization_scope(2):

                    raise RuntimeError(
                        "Nested exception"
                    )

            self.assertEqual(
                z.get_organization(),
                1,
            )

        self.assertIsNone(
            z.get_organization()
        )

    def test_invalid_scope_preserves_context(self):

        z.set_organization(1)

        with self.assertRaises(
            z.TenantScopeError
        ):

            with z.organization_scope(0):

                self.fail(
                    "Invalid scope was accepted"
                )

        self.assertEqual(
            z.get_organization(),
            1,
        )

    def test_independent_contexts(self):

        z.set_organization(1)

        context_a = Context()
        context_b = Context()

        context_a.run(
            z.set_organization, 2
        )

        context_b.run(
            z.set_organization, 3
        )

        self.assertEqual(
            context_a.run(z.get_organization),
            2,
        )

        self.assertEqual(
            context_b.run(z.get_organization),
            3,
        )

        self.assertEqual(
            z.get_organization(),
            1,
        )

    def test_context_isolation_between_threads(self):

        from concurrent.futures import (
            ThreadPoolExecutor,
        )

        from threading import Barrier

        z.set_organization(1)

        barrier = Barrier(2)

        def worker(oid):

            with z.organization_scope(oid):

                barrier.wait(timeout=5)

                return z.get_organization()

        with ThreadPoolExecutor(
            max_workers=2
        ) as executor:

            future_a = executor.submit(
                worker, 2
            )

            future_b = executor.submit(
                worker, 3
            )

            self.assertEqual(
                future_a.result(timeout=10),
                2,
            )

            self.assertEqual(
                future_b.result(timeout=10),
                3,
            )

        self.assertEqual(
            z.get_organization(),
            1,
        )

    def test_async_context_isolation(self):

        async def worker(oid):

            with z.organization_scope(oid):

                await asyncio.sleep(0)

                first = z.get_organization()

                await asyncio.sleep(0)

                second = z.get_organization()

                return first, second

        async def main():

            return await asyncio.gather(
                worker(1),
                worker(2),
                worker(3),
            )

        result = asyncio.run(main())

        self.assertEqual(
            result,
            [
                (1, 1),
                (2, 2),
                (3, 3),
            ],
        )

        self.assertIsNone(
            z.get_organization()
        )

    def test_async_parent_context_preserved(self):

        z.set_organization(1)

        async def worker():

            with z.organization_scope(2):

                await asyncio.sleep(0)

                return z.get_organization()

        result = asyncio.run(worker())

        self.assertEqual(result, 2)

        self.assertEqual(
            z.get_organization(),
            1,
        )


# ============================================================
# 5. TESTY SESJI I AUTOMATYCZNEGO FILTROWANIA
# ============================================================

class TestTenantSession(MultiTenantTestCase):
    """
    Testy chronionych sesji SQLAlchemy
    oraz automatycznej izolacji danych.
    """

    def test_session_requires_context(self):

        z.clear_organization()

        factory = z.create_session_factory(
            self.engine
        )

        with self.assertRaises(
            z.TenantScopeError
        ):

            factory()

    def test_session_type(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            self.assertIsInstance(
                session,
                z.TenantSession,
            )

    def test_session_organization_id(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    factory, oid
                ) as session:

                    self.assertEqual(
                        session.organization_id,
                        oid,
                    )

    def test_query_type(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            query = session.query(z.User)

            self.assertIsInstance(
                query,
                z.TenantQuery,
            )

    def test_query_organization_id(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 2
        ) as session:

            query = session.query(z.User)

            self.assertEqual(
                query.tenant_organization_id,
                2,
            )

    def test_query_explicit_tenant_filter(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            users = (
                session.query(z.User)
                .for_current_organization()
                .all()
            )

            self.assertEqual(len(users), 3)

            self.assertTrue(
                all(
                    user.organization_id == 1
                    for user in users
                )
            )

    def test_automatic_organization_filter(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    factory, oid
                ) as session:

                    organizations = (
                        session.query(z.Organization)
                        .all()
                    )

                    self.assertEqual(
                        len(organizations), 1
                    )

                    self.assertEqual(
                        organizations[0].organization_id,
                        oid,
                    )

    def test_automatic_user_filter(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    factory, oid
                ) as session:

                    users = (
                        session.query(z.User).all()
                    )

                    self.assertEqual(len(users), 3)

                    self.assertTrue(
                        all(
                            user.organization_id == oid
                            for user in users
                        )
                    )

    def test_automatic_product_filter(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    factory, oid
                ) as session:

                    products = (
                        session.query(z.Product).all()
                    )

                    self.assertEqual(
                        len(products), 4
                    )

                    self.assertTrue(
                        all(
                            product.organization_id == oid
                            for product in products
                        )
                    )

    def test_automatic_order_filter(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    factory, oid
                ) as session:

                    orders = (
                        session.query(z.Order).all()
                    )

                    self.assertEqual(len(orders), 5)

                    self.assertTrue(
                        all(
                            order.organization_id == oid
                            for order in orders
                        )
                    )

    def test_select_automatic_filter(self):

        from sqlalchemy import select

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                factory, oid
            ) as session:

                for model, expected in (
                    (z.User, 3),
                    (z.Product, 4),
                    (z.Order, 5),
                ):

                    with self.subTest(
                        organization=oid,
                        model=model.__name__,
                    ):

                        records = session.scalars(
                            select(model)
                        ).all()

                        self.assertEqual(
                            len(records),
                            expected,
                        )

                        self.assertTrue(
                            all(
                                record.organization_id == oid
                                for record in records
                            )
                        )

    def test_execute_automatic_filter(self):

        from sqlalchemy import select

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            users = session.execute(
                select(z.User)
            ).scalars().all()

            self.assertEqual(len(users), 3)

            self.assertTrue(
                all(
                    user.organization_id == 1
                    for user in users
                )
            )

    def test_scalar_automatic_filter(self):

        from sqlalchemy import select, func

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 2
        ) as session:

            count = session.scalar(
                select(
                    func.count(z.User.id)
                )
            )

            self.assertEqual(count, 3)

    def test_query_count_isolation(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                factory, oid
            ) as session:

                self.assertEqual(
                    session.query(z.Organization).count(),
                    1,
                )

                self.assertEqual(
                    session.query(z.User).count(),
                    3,
                )

                self.assertEqual(
                    session.query(z.Product).count(),
                    4,
                )

                self.assertEqual(
                    session.query(z.Order).count(),
                    5,
                )

    def test_get_own_records(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                factory, oid
            ) as session:

                for model in (
                    z.User,
                    z.Product,
                    z.Order,
                ):

                    with self.subTest(
                        organization=oid,
                        model=model.__name__,
                    ):

                        record = session.get(
                            model,
                            oid * 100 + 1,
                        )

                        self.assertIsNotNone(record)

                        self.assertEqual(
                            record.organization_id,
                            oid,
                        )

    def test_get_foreign_records(self):

        factory = z.create_session_factory(
            self.engine
        )

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                factory, oid
            ) as session:

                for foreign_id in (1, 2, 3):

                    if foreign_id == oid:
                        continue

                    for model in (
                        z.User,
                        z.Product,
                        z.Order,
                    ):

                        with self.subTest(
                            organization=oid,
                            foreign=foreign_id,
                            model=model.__name__,
                        ):

                            self.assertIsNone(
                                session.get(
                                    model,
                                    foreign_id * 100 + 1,
                                )
                            )

    def test_get_foreign_organization(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            self.assertIsNone(
                session.get(z.Organization, 2)
            )

            self.assertIsNone(
                session.get(z.Organization, 3)
            )

    def test_get_nonexistent_record(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            self.assertIsNone(
                session.get(z.User, 999999)
            )

    def test_explicit_foreign_filter(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            for model in (
                z.User,
                z.Product,
                z.Order,
            ):

                records = (
                    session.query(model)
                    .filter(
                        model.organization_id == 2
                    )
                    .all()
                )

                self.assertEqual(records, [])

    def test_session_rejects_context_switch(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            with z.organization_scope(2):

                with self.assertRaises(
                    z.TenantSwitchError
                ):

                    session.query(z.User).all()

            self.assertEqual(
                session.query(z.User).count(),
                3,
            )

    def test_session_rejects_missing_context(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            z.clear_organization()

            try:

                with self.assertRaises(
                    z.TenantScopeError
                ):

                    session.query(z.User).all()

            finally:

                z.set_organization(1)

    def test_query_rejects_context_switch(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session:

            query = session.query(z.User)

            with z.organization_scope(2):

                with self.assertRaises(
                    z.TenantSwitchError
                ):

                    query.ensure_tenant_context()

                with self.assertRaises(
                    z.TenantSwitchError
                ):

                    query.all()

    def test_independent_sessions(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.tenant_session_scope(
            factory, 1
        ) as session_a:

            with z.tenant_session_scope(
                factory, 2
            ) as session_b:

                self.assertIsNot(
                    session_a,
                    session_b,
                )

                self.assertEqual(
                    session_b.organization_id,
                    2,
                )

                self.assertIsNotNone(
                    session_b.get(z.User, 201)
                )

                self.assertIsNone(
                    session_b.get(z.User, 101)
                )

                with self.assertRaises(
                    z.TenantSwitchError
                ):

                    session_a.get(z.User, 101)

            self.assertIsNotNone(
                session_a.get(z.User, 101)
            )

            self.assertIsNone(
                session_a.get(z.User, 201)
            )

    def test_session_scope_restores_context(self):

        factory = z.create_session_factory(
            self.engine
        )

        with z.organization_scope(3):

            with z.tenant_session_scope(
                factory, 1
            ) as session:

                self.assertEqual(
                    session.organization_id,
                    1,
                )

                self.assertEqual(
                    z.get_organization(),
                    1,
                )

            self.assertEqual(
                z.get_organization(),
                3,
            )

        self.assertIsNone(
            z.get_organization()
        )

    def test_closed_session_cannot_be_reused(self):

        from sqlalchemy.exc import InvalidRequestError

        factory = z.create_session_factory(
            self.engine
        )

        with z.organization_scope(1):

            session = factory()

            try:

                self.assertEqual(
                    session.query(z.User).count(),
                    3,
                )

            finally:

                session.close()

            with self.assertRaises(
                InvalidRequestError
            ):

                session.query(z.User).all()


# ============================================================
# 6. TESTY OCHRONY OPERACJI ZAPISU
# ============================================================

class TestTenantWrites(MultiTenantTestCase):
    """
    Testy bezpiecznych operacji INSERT,
    UPDATE, DELETE oraz transakcji.
    """

    def setUp(self):

        super().setUp()

        self.factory = z.create_session_factory(
            self.engine
        )

    def test_insert_user_auto_organization(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    user = z.User(
                        name="New User",
                        email="new@example.com",
                    )

                    session.add(user)
                    session.flush()

                    self.assertEqual(
                        user.organization_id,
                        oid,
                    )

                    self.assertIsNotNone(user.id)

    def test_insert_product_auto_organization(self):

        from decimal import Decimal

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                product = z.Product(
                    name="New Product",
                    price=Decimal("125.50"),
                    stock=10,
                )

                session.add(product)
                session.flush()

                self.assertEqual(
                    product.organization_id,
                    oid,
                )

    def test_insert_order_auto_organization(self):

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                order = z.Order(
                    user_id=oid * 100 + 1,
                    product_id=oid * 100 + 1,
                    quantity=2,
                )

                session.add(order)
                session.flush()

                self.assertEqual(
                    order.organization_id,
                    oid,
                )

    def test_insert_explicit_own_organization(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            user = z.User(
                organization_id=1,
                name="Own User",
                email="own@example.com",
            )

            session.add(user)
            session.flush()

            self.assertEqual(
                user.organization_id,
                1,
            )

    def test_insert_foreign_user_rejected(self):

        with self.assertRaises(
            z.TenantAccessError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                session.add(
                    z.User(
                        organization_id=2,
                        name="Foreign User",
                        email="foreign@example.com",
                    )
                )

                session.flush()

    def test_insert_foreign_product_rejected(self):

        from decimal import Decimal

        with self.assertRaises(
            z.TenantAccessError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                session.add(
                    z.Product(
                        organization_id=2,
                        name="Foreign Product",
                        price=Decimal("100.00"),
                        stock=10,
                    )
                )

                session.flush()

    def test_insert_foreign_order_rejected(self):

        with self.assertRaises(
            z.TenantAccessError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                session.add(
                    z.Order(
                        organization_id=2,
                        user_id=201,
                        product_id=201,
                        quantity=1,
                    )
                )

                session.flush()

    def test_insert_cross_tenant_user_reference(self):

        from sqlalchemy.exc import IntegrityError

        with self.assertRaises(IntegrityError):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                session.add(
                    z.Order(
                        user_id=201,
                        product_id=101,
                        quantity=1,
                    )
                )

                session.flush()

    def test_insert_cross_tenant_product_reference(self):

        from sqlalchemy.exc import IntegrityError

        with self.assertRaises(IntegrityError):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                session.add(
                    z.Order(
                        user_id=101,
                        product_id=201,
                        quantity=1,
                    )
                )

                session.flush()

    def test_update_own_user(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            user = session.get(z.User, 101)

            user.name = "Updated User"

            session.flush()

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            self.assertEqual(
                session.get(z.User, 101).name,
                "Updated User",
            )

    def test_update_own_product(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            product = session.get(
                z.Product, 101
            )

            product.stock = 999

            session.flush()

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            self.assertEqual(
                session.get(z.Product, 101).stock,
                999,
            )

    def test_update_own_order(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            order = session.get(z.Order, 101)

            order.quantity = 15

            session.flush()

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            self.assertEqual(
                session.get(z.Order, 101).quantity,
                15,
            )

    def test_change_user_organization_rejected(self):

        with self.assertRaises(
            z.TenantIntegrityError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                user = session.get(z.User, 101)

                user.organization_id = 2

                session.flush()

    def test_change_product_organization_rejected(self):

        with self.assertRaises(
            z.TenantIntegrityError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                product = session.get(
                    z.Product, 101
                )

                product.organization_id = 2

                session.flush()

    def test_change_order_organization_rejected(self):

        with self.assertRaises(
            z.TenantIntegrityError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                order = session.get(z.Order, 101)

                order.organization_id = 2

                session.flush()

    def test_change_primary_key_rejected(self):

        for model in (
            z.User,
            z.Product,
            z.Order,
        ):

            with self.subTest(
                model=model.__name__
            ):

                with self.assertRaises(
                    z.TenantIntegrityError
                ):

                    with z.tenant_session_scope(
                        self.factory, 1
                    ) as session:

                        record = session.get(
                            model, 101
                        )

                        record.id = 9999

                        session.flush()

    def test_update_organization_rejected(self):

        with self.assertRaises(
            z.TenantAccessError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                organization = session.get(
                    z.Organization, 1
                )

                organization.name = "Changed"

                session.flush()

    def test_delete_own_order(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            order = session.get(z.Order, 101)

            session.delete(order)
            session.flush()

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            self.assertIsNone(
                session.get(z.Order, 101)
            )

            self.assertEqual(
                session.query(z.Order).count(),
                4,
            )

    def test_delete_organization_rejected(self):

        with self.assertRaises(
            z.TenantAccessError
        ):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                organization = session.get(
                    z.Organization, 1
                )

                session.delete(organization)
                session.flush()

    def test_bulk_query_update_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.query(z.User).update(
                    {"name": "Bulk Update"}
                )

    def test_bulk_query_delete_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.query(z.Order).delete()

    def test_bulk_orm_dml_rejected(self):

        from sqlalchemy import (
            insert,
            update,
            delete,
        )

        statements = (
            insert(z.User).values(
                organization_id=1,
                name="Bulk User",
                email="bulk@example.com",
            ),
            update(z.User).values(
                name="Bulk Update"
            ),
            delete(z.Order),
        )

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            for statement in statements:

                with self.subTest(
                    statement=type(statement).__name__
                ):

                    with self.assertRaises(
                        z.UnsafeOperationError
                    ):

                        session.execute(statement)

    def test_automatic_commit(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            session.add(
                z.User(
                    name="Committed User",
                    email="commit@example.com",
                )
            )

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            self.assertEqual(
                session.query(z.User).count(),
                4,
            )

            user = (
                session.query(z.User)
                .filter_by(
                    email="commit@example.com"
                )
                .one()
            )

            self.assertEqual(
                user.organization_id,
                1,
            )

    def test_automatic_rollback(self):

        with self.assertRaises(RuntimeError):

            with z.tenant_session_scope(
                self.factory, 1
            ) as session:

                session.add(
                    z.User(
                        name="Rollback User",
                        email="rollback@example.com",
                    )
                )

                session.flush()

                raise RuntimeError(
                    "Test rollback"
                )

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            self.assertEqual(
                session.query(z.User).count(),
                3,
            )

            self.assertIsNone(
                session.query(z.User)
                .filter_by(
                    email="rollback@example.com"
                )
                .one_or_none()
            )

    def test_writes_do_not_affect_other_tenants(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            session.get(
                z.User, 101
            ).name = "Modified Alpha"

            session.get(
                z.Product, 101
            ).stock = 999

            session.delete(
                session.get(z.Order, 101)
            )

            session.add(
                z.User(
                    name="New Alpha User",
                    email="alpha@example.com",
                )
            )

        for oid in (2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    self.assertEqual(
                        session.query(z.User).count(),
                        3,
                    )

                    self.assertEqual(
                        session.query(z.Product).count(),
                        4,
                    )

                    self.assertEqual(
                        session.query(z.Order).count(),
                        5,
                    )

                    self.assertEqual(
                        session.get(
                            z.Product,
                            oid * 100 + 1,
                        ).stock,
                        10,
                    )

                    self.assertEqual(
                        session.get(
                            z.User,
                            oid * 100 + 1,
                        ).name,
                        f"{z.DEMO_ORGANIZATIONS[oid]} User 1",
                    )


# ============================================================
# 7. TESTY RELACJI ORM I IDENTITY MAP
# ============================================================

class TestTenantRelationships(MultiTenantTestCase):
    """
    Testy relacji ORM, Identity Map
    oraz ochrony obiektow sesji.
    """

    def setUp(self):

        super().setUp()

        self.factory = z.create_session_factory(
            self.engine
        )

    def test_lazy_user_relationship(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    orders = session.query(z.Order).all()

                    self.assertEqual(len(orders), 5)

                    for order in orders:

                        self.assertEqual(
                            order.user.organization_id,
                            oid,
                        )

    def test_lazy_product_relationship(self):

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                for order in session.query(z.Order).all():

                    self.assertEqual(
                        order.product.organization_id,
                        oid,
                    )

    def test_lazy_organization_relationship(self):

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                for model in (
                    z.User,
                    z.Product,
                    z.Order,
                ):

                    for record in session.query(model).all():

                        self.assertEqual(
                            record.organization.organization_id,
                            oid,
                        )

    def test_joinedload_user(self):

        from sqlalchemy import select
        from sqlalchemy.orm import joinedload

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                statement = select(z.Order).options(
                    joinedload(z.Order.user)
                )

                orders = session.scalars(statement).all()

                self.assertEqual(len(orders), 5)

                for order in orders:

                    self.assertEqual(
                        order.user.organization_id,
                        oid,
                    )

    def test_joinedload_product(self):

        from sqlalchemy import select
        from sqlalchemy.orm import joinedload

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                orders = session.scalars(
                    select(z.Order).options(
                        joinedload(z.Order.product)
                    )
                ).all()

                self.assertEqual(len(orders), 5)

                for order in orders:

                    self.assertEqual(
                        order.product.organization_id,
                        oid,
                    )

    def test_joinedload_multiple_relationships(self):

        from sqlalchemy import select
        from sqlalchemy.orm import joinedload

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                statement = select(z.Order).options(
                    joinedload(z.Order.user),
                    joinedload(z.Order.product),
                    joinedload(z.Order.organization),
                )

                orders = session.scalars(statement).all()

                self.assertEqual(len(orders), 5)

                for order in orders:

                    self.assertEqual(
                        order.user.organization_id,
                        oid,
                    )

                    self.assertEqual(
                        order.product.organization_id,
                        oid,
                    )

                    self.assertEqual(
                        order.organization.organization_id,
                        oid,
                    )

    def test_selectinload_user(self):

        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                orders = session.scalars(
                    select(z.Order).options(
                        selectinload(z.Order.user)
                    )
                ).all()

                self.assertEqual(len(orders), 5)

                for order in orders:

                    self.assertEqual(
                        order.user.organization_id,
                        oid,
                    )

    def test_selectinload_product(self):

        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                orders = session.scalars(
                    select(z.Order).options(
                        selectinload(z.Order.product)
                    )
                ).all()

                self.assertEqual(len(orders), 5)

                for order in orders:

                    self.assertEqual(
                        order.product.organization_id,
                        oid,
                    )

    def test_selectinload_multiple_relationships(self):

        from sqlalchemy import select
        from sqlalchemy.orm import selectinload

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                statement = select(z.Order).options(
                    selectinload(z.Order.user),
                    selectinload(z.Order.product),
                    selectinload(z.Order.organization),
                )

                orders = session.scalars(statement).all()

                self.assertEqual(len(orders), 5)

                for order in orders:

                    self.assertEqual(
                        order.user.organization_id,
                        oid,
                    )

                    self.assertEqual(
                        order.product.organization_id,
                        oid,
                    )

                    self.assertEqual(
                        order.organization.organization_id,
                        oid,
                    )

    def test_identity_map_same_instance(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            for model in (
                z.User,
                z.Product,
                z.Order,
            ):

                first = session.get(model, 101)
                second = session.get(model, 101)

                self.assertIsNotNone(first)

                self.assertIs(first, second)

    def test_identity_map_query_and_get(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            first = session.get(z.User, 101)

            second = (
                session.query(z.User)
                .filter_by(id=101)
                .one()
            )

            self.assertIs(first, second)

    def test_identity_map_only_own_records(self):

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                users = session.query(z.User).all()
                products = session.query(z.Product).all()
                orders = session.query(z.Order).all()
                organizations = session.query(
                    z.Organization
                ).all()

                self.assertEqual(
                    len(users)
                    + len(products)
                    + len(orders)
                    + len(organizations),
                    13,
                )

                self.assertEqual(
                    z.validate_identity_map(session),
                    13,
                )

                for record in session.identity_map.values():

                    self.assertEqual(
                        record.organization_id,
                        oid,
                    )

    def test_identity_map_rejects_context_switch(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            user = session.get(z.User, 101)

            with z.organization_scope(2):

                with self.assertRaises(
                    z.TenantSwitchError
                ):

                    session.get(z.User, 101)

                with self.assertRaises(
                    z.TenantSwitchError
                ):

                    z.validate_identity_map(session)

            self.assertIs(
                session.get(z.User, 101),
                user,
            )

    def test_identity_map_independent_sessions(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session1:

            user1 = session1.get(z.User, 101)

            with z.tenant_session_scope(
                self.factory, 2
            ) as session2:

                user2 = session2.get(z.User, 201)

                self.assertIsNot(user1, user2)

                self.assertIsNot(
                    session1.identity_map,
                    session2.identity_map,
                )

                self.assertEqual(
                    user2.organization_id,
                    2,
                )

            self.assertEqual(
                user1.organization_id,
                1,
            )

    def test_foreign_transient_object_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            foreign_user = z.User(
                organization_id=2,
                name="Foreign",
                email="foreign@example.com",
            )

            with self.assertRaises(
                z.TenantAccessError
            ):

                session.add(foreign_user)

    def test_detached_own_object_rejected(self):

        from sqlalchemy.orm import Session

        with Session(self.engine) as admin:

            user = admin.get(z.User, 101)

            admin.expunge(user)

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.TenantAccessError
            ):

                session.add(user)

    def test_detached_foreign_object_rejected(self):

        from sqlalchemy.orm import Session

        with Session(self.engine) as admin:

            user = admin.get(z.User, 201)

            admin.expunge(user)

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.TenantAccessError
            ):

                session.add(user)

    def test_foreign_user_relationship_rejected(self):

        from sqlalchemy.orm import Session

        with self.assertRaises(z.TenantAccessError):

            with Session(self.engine) as admin:

                foreign_user = admin.get(z.User, 201)

                with z.tenant_session_scope(
                    self.factory, 1
                ) as session:

                    order = session.get(z.Order, 101)

                    order.user = foreign_user
                    order.quantity = 2

                    session.flush()

    def test_foreign_product_relationship_rejected(self):

        from sqlalchemy.orm import Session

        with self.assertRaises(z.TenantAccessError):

            with Session(self.engine) as admin:

                foreign_product = admin.get(
                    z.Product, 201
                )

                with z.tenant_session_scope(
                    self.factory, 1
                ) as session:

                    order = session.get(z.Order, 101)

                    order.product = foreign_product
                    order.quantity = 2

                    session.flush()

    def test_merge_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.merge(
                    z.User(
                        id=101,
                        organization_id=1,
                        name="Merged",
                        email="merged@example.com",
                    )
                )

    def test_bulk_save_objects_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.bulk_save_objects([])

    def test_bulk_insert_mappings_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.bulk_insert_mappings(
                    z.User, []
                )

    def test_bulk_update_mappings_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.bulk_update_mappings(
                    z.User, []
                )

    def test_enable_relationship_loading_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            user = session.get(z.User, 101)

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.enable_relationship_loading(user)

    def test_direct_connection_rejected(self):

        with z.tenant_session_scope(
            self.factory, 1
        ) as session:

            with self.assertRaises(
                z.UnsafeOperationError
            ):

                session.connection()


# ============================================================
# 8. TESTY BEZPIECZENSTWA I IZOLACJI
# ============================================================

class TestTenantSecurity(MultiTenantTestCase):
    """
    Testy prob obejscia automatycznej izolacji
    danych poszczegolnych organizacji.
    """

    def setUp(self):
        super().setUp()

        self.factory = z.create_session_factory(
            self.engine
        )

    def assert_isolated(self, model, expected, builder):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    rows = session.scalars(
                        builder(model, oid)
                    ).all()

                    self.assertEqual(
                        len(rows),
                        expected,
                    )

                    self.assertTrue(
                        all(
                            row.organization_id == oid
                            for row in rows
                        )
                    )

    def assert_blocked(self, builder):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    with self.assertRaises(
                        z.UnsafeOperationError
                    ):

                        session.execute(
                            builder()
                        ).all()

    def test_or_true_user(self):

        from sqlalchemy import select, or_, true

        self.assert_isolated(
            z.User,
            3,
            lambda model, oid: select(model).where(
                or_(
                    model.organization_id != oid,
                    true(),
                )
            ),
        )

    def test_or_true_product(self):

        from sqlalchemy import select, or_, true

        self.assert_isolated(
            z.Product,
            4,
            lambda model, oid: select(model).where(
                or_(
                    model.organization_id != oid,
                    true(),
                )
            ),
        )

    def test_or_true_order(self):

        from sqlalchemy import select, or_, true

        self.assert_isolated(
            z.Order,
            5,
            lambda model, oid: select(model).where(
                or_(
                    model.organization_id != oid,
                    true(),
                )
            ),
        )

    def test_in_all_organizations(self):

        from sqlalchemy import select

        for model, expected in (
            (z.User, 3),
            (z.Product, 4),
            (z.Order, 5),
        ):

            self.assert_isolated(
                model,
                expected,
                lambda model, oid: select(model).where(
                    model.organization_id.in_(
                        (1, 2, 3)
                    )
                ),
            )

    def test_not_foreign_organizations(self):

        from sqlalchemy import select

        for model, expected in (
            (z.User, 3),
            (z.Product, 4),
            (z.Order, 5),
        ):

            self.assert_isolated(
                model,
                expected,
                lambda model, oid: select(model).where(
                    ~model.organization_id.in_(
                        [
                            value
                            for value in (1, 2, 3)
                            if value != oid
                        ]
                    )
                ),
            )

    def test_alias_user(self):

        from sqlalchemy import select
        from sqlalchemy.orm import aliased

        self.assert_isolated(
            z.User,
            3,
            lambda model, oid: select(
                aliased(model)
            ),
        )

    def test_alias_product(self):

        from sqlalchemy import select
        from sqlalchemy.orm import aliased

        self.assert_isolated(
            z.Product,
            4,
            lambda model, oid: select(
                aliased(model)
            ),
        )

    def test_alias_order(self):

        from sqlalchemy import select
        from sqlalchemy.orm import aliased

        self.assert_isolated(
            z.Order,
            5,
            lambda model, oid: select(
                aliased(model)
            ),
        )

    def test_alias_organization(self):

        from sqlalchemy import select
        from sqlalchemy.orm import aliased

        self.assert_isolated(
            z.Organization,
            1,
            lambda model, oid: select(
                aliased(model)
            ),
        )

    def test_aggregate_count(self):

        from sqlalchemy import select, func

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                for model, expected in (
                    (z.User, 3),
                    (z.Product, 4),
                    (z.Order, 5),
                ):

                    self.assertEqual(
                        session.scalar(
                            select(
                                func.count(model.id)
                            )
                        ),
                        expected,
                    )

    def test_aggregate_sum_stock(self):

        from sqlalchemy import select, func

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                self.assertEqual(
                    session.scalar(
                        select(
                            func.sum(z.Product.stock)
                        )
                    ),
                    100,
                )

    def test_aggregate_sum_quantity(self):

        from sqlalchemy import select, func

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                self.assertEqual(
                    session.scalar(
                        select(
                            func.sum(z.Order.quantity)
                        )
                    ),
                    15,
                )

    def test_orm_subquery(self):

        from sqlalchemy import select, func
        from sqlalchemy.orm import aliased

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                subquery = select(
                    z.User
                ).subquery()

                user_alias = aliased(
                    z.User,
                    subquery,
                )

                self.assertEqual(
                    session.scalar(
                        select(
                            func.count(user_alias.id)
                        )
                    ),
                    3,
                )

    def test_orm_scalar_subquery(self):

        from sqlalchemy import select, func

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                subquery = select(
                    func.count(z.User.id)
                ).scalar_subquery()

                rows = session.execute(
                    select(
                        z.Product.id,
                        subquery,
                    )
                ).all()

                self.assertEqual(len(rows), 4)

                for product_id, user_count in rows:

                    self.assertEqual(
                        product_id // 100,
                        oid,
                    )

                    self.assertEqual(
                        user_count,
                        3,
                    )

    def test_union_all_isolation(self):

        from sqlalchemy import select, union_all
        from sqlalchemy.orm import aliased

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                statement = union_all(
                    select(z.User),
                    select(z.User),
                ).subquery()

                user_alias = aliased(
                    z.User,
                    statement,
                )

                rows = session.scalars(
                    select(user_alias)
                ).all()

                self.assertEqual(len(rows), 6)

                self.assertTrue(
                    all(
                        user.organization_id == oid
                        for user in rows
                    )
                )

    def test_raw_sql_rejected(self):

        from sqlalchemy import text

        self.assert_blocked(
            lambda: text(
                "SELECT * FROM users"
            )
        )

    def test_core_select_rejected(self):

        from sqlalchemy import select

        self.assert_blocked(
            lambda: select(
                z.User.__table__
            )
        )

    def test_mixed_orm_core_columns_rejected(self):

        from sqlalchemy import select

        self.assert_blocked(
            lambda: select(
                z.User.id,
                z.Product.__table__.c.price,
            )
        )

    def test_mixed_orm_core_subquery_rejected(self):

        from sqlalchemy import select, func

        def build():

            core_users = z.User.__table__.alias(
                "core_users"
            )

            subquery = select(
                func.count(core_users.c.id)
            ).scalar_subquery()

            return select(
                z.Product.id,
                subquery,
            )

        self.assert_blocked(build)

    def test_literal_sql_rejected(self):

        from sqlalchemy import select, literal_column

        self.assert_blocked(
            lambda: select(
                z.User.id,
                literal_column(
                    "(SELECT COUNT(*) FROM users)"
                ),
            )
        )

    def test_text_filter_rejected(self):

        from sqlalchemy import select, text

        self.assert_blocked(
            lambda: select(z.User).where(
                text("1 = 1")
            )
        )

    def test_from_statement_rejected(self):

        from sqlalchemy import select, text

        self.assert_blocked(
            lambda: select(z.User).from_statement(
                text("SELECT * FROM users")
            )
        )

    def test_get_foreign_records_after_own_read(self):

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                for model in (
                    z.User,
                    z.Product,
                    z.Order,
                ):

                    own = session.get(
                        model,
                        oid * 100 + 1,
                    )

                    self.assertIsNotNone(own)

                    for foreign_oid in (1, 2, 3):

                        if foreign_oid == oid:
                            continue

                        self.assertIsNone(
                            session.get(
                                model,
                                foreign_oid * 100 + 1,
                            )
                        )

    def test_core_count_without_columns(self):

        from sqlalchemy import select, func

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                subquery = select(
                    func.count()
                ).select_from(
                    z.Product.__table__
                ).scalar_subquery()

                statement = select(
                    z.User.id,
                    subquery,
                )

                try:

                    rows = session.execute(
                        statement
                    ).all()

                except z.UnsafeOperationError:

                    continue

                self.assertEqual(len(rows), 3)

                for user_id, product_count in rows:

                    self.assertEqual(
                        user_id // 100,
                        oid,
                    )

                    self.assertEqual(
                        product_count,
                        4,
                    )

    def test_integrity_after_blocked_queries(self):

        from sqlalchemy import select, func, text
        from sqlalchemy.orm import Session

        self.assert_blocked(
            lambda: text(
                "SELECT * FROM users"
            )
        )

        with Session(self.engine) as admin:

            for model, expected in (
                (z.Organization, 3),
                (z.User, 9),
                (z.Product, 12),
                (z.Order, 15),
            ):

                self.assertEqual(
                    admin.scalar(
                        select(
                            func.count(
                                model.organization_id
                            )
                        )
                    ),
                    expected,
                )

            self.assertEqual(
                admin.execute(
                    text("PRAGMA integrity_check")
                ).scalar(),
                "ok",
            )

            self.assertEqual(
                admin.execute(
                    text("PRAGMA foreign_key_check")
                ).all(),
                [],
            )


# ============================================================
# 9. TESTY DANYCH DEMONSTRACYJNYCH
# ============================================================

class TestDemoData(MultiTenantTestCase):

    def test_demo_organizations(self):

        self.assertEqual(
            z.DEMO_ORGANIZATIONS,
            {1: "Alpha", 2: "Beta", 3: "Gamma"},
        )

    def test_demo_total_records(self):

        with Session(self.engine) as admin:

            self.assertEqual(
                admin.query(z.Organization).count(), 3
            )

            self.assertEqual(
                admin.query(z.User).count(), 9
            )

            self.assertEqual(
                admin.query(z.Product).count(), 12
            )

            self.assertEqual(
                admin.query(z.Order).count(), 15
            )

    def test_demo_users_per_organization(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    rows = session.query(z.User).all()

                    self.assertTenantRows(rows, oid, 3)

    def test_demo_products_per_organization(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    rows = session.query(z.Product).all()

                    self.assertTenantRows(rows, oid, 4)

    def test_demo_orders_per_organization(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    rows = session.query(z.Order).all()

                    self.assertTenantRows(rows, oid, 5)

    def test_demo_summary_counts(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    summary = z.get_organization_summary(
                        session
                    )

                    self.assertEqual(
                        summary["organization_id"], oid
                    )

                    self.assertEqual(
                        summary["organization_name"],
                        z.DEMO_ORGANIZATIONS[oid],
                    )

                    self.assertEqual(
                        summary["user_count"], 3
                    )

                    self.assertEqual(
                        summary["product_count"], 4
                    )

                    self.assertEqual(
                        summary["order_count"], 5
                    )

    def test_demo_summary_isolation(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    summary = z.get_organization_summary(
                        session
                    )

                    for category in (
                        "users",
                        "products",
                        "orders",
                    ):

                        for record in summary[category]:

                            self.assertEqual(
                                record["organization_id"],
                                oid,
                            )

    def test_demo_order_values(self):

        expected = {
            1: Decimal("875.00"),
            2: Decimal("1750.00"),
            3: Decimal("2625.00"),
        }

        for oid, value in expected.items():

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    summary = z.get_organization_summary(
                        session
                    )

                    self.assertEqual(
                        summary["total_order_value"],
                        value,
                    )

    def test_demo_total_order_value(self):

        total = Decimal("0.00")

        for oid in (1, 2, 3):

            with z.tenant_session_scope(
                self.factory, oid
            ) as session:

                summary = z.get_organization_summary(
                    session
                )

                total += summary["total_order_value"]

        self.assertEqual(
            total,
            Decimal("5250.00"),
        )

    def test_demo_relationship_integrity(self):

        for oid in (1, 2, 3):

            with self.subTest(organization=oid):

                with z.tenant_session_scope(
                    self.factory, oid
                ) as session:

                    orders = session.query(z.Order).all()

                    for order in orders:

                        self.assertEqual(
                            order.organization_id, oid
                        )

                        self.assertEqual(
                            order.user.organization_id, oid
                        )

                        self.assertEqual(
                            order.product.organization_id,
                            oid,
                        )

    def test_demo_reseed_rejected(self):

        with self.assertRaises(z.TenantIntegrityError):

            z.seed_demo_data(self.engine)

        with Session(self.engine) as admin:

            self.assertEqual(
                admin.query(z.Organization).count(), 3
            )

            self.assertEqual(
                admin.query(z.User).count(), 9
            )

            self.assertEqual(
                admin.query(z.Product).count(), 12
            )

            self.assertEqual(
                admin.query(z.Order).count(), 15
            )

    def test_run_demo(self):

        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()

        with redirect_stdout(output):

            summaries = z.run_demo(self.engine)

        self.assertEqual(len(summaries), 3)

        self.assertEqual(
            [item["organization_id"] for item in summaries],
            [1, 2, 3],
        )

        self.assertEqual(
            sum(
                (
                    item["total_order_value"]
                    for item in summaries
                ),
                Decimal("0.00"),
            ),
            Decimal("5250.00"),
        )

        for name in ("Alpha", "Beta", "Gamma"):

            self.assertIn(name, output.getvalue())

        self.assertIsNone(z.get_organization())

