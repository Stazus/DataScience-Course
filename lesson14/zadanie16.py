"""
Lekcja 14 - Zadanie 16
Image Annotation Database

System oznaczania obrazow z wykorzystaniem
SQLAlchemy ORM oraz pola JSON.
"""

from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker


# ==================================================
# 1. KONFIGURACJA
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH = BASE_DIR / "image_annotation.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

RANDOM_SEED = 42

IMAGE_COUNT = 100
LABEL_COUNT = 10
USER_COUNT = 5
ANNOTATION_COUNT = 500


# ==================================================
# 2. KONFIGURACJA SQLALCHEMY
# ==================================================

engine = create_engine(
    DATABASE_URL,
    echo=False
)

Base = declarative_base()

SessionLocal = sessionmaker(bind=engine)


# ==================================================
# 3. INTEGRALNOSC REFERENCYJNA
# ==================================================

@event.listens_for(engine, "connect")
def enable_foreign_keys(dbapi_connection, connection_record):

    cursor = dbapi_connection.cursor()

    cursor.execute("PRAGMA foreign_keys = ON")

    cursor.close()


# ==================================================
# 4. SPRAWDZENIE POLACZENIA
# ==================================================

def check_connection():

    """Sprawdza konfiguracje i integralnosc bazy."""

    with engine.connect() as connection:

        sqlite_version = connection.exec_driver_sql(
            "SELECT sqlite_version()"
        ).scalar()

        foreign_keys = connection.exec_driver_sql(
            "PRAGMA foreign_keys"
        ).scalar()

        integrity = connection.exec_driver_sql(
            "PRAGMA integrity_check"
        ).scalar()

    return {
        "sqlite_version": sqlite_version,
        "foreign_keys": foreign_keys,
        "integrity": integrity
    }


# ==================================================
# 5. PROGRAM GLOWNY
# ==================================================



# ==================================================
# MODEL USER
# ==================================================

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime
)


def utc_now():

    """Zwraca aktualny czas UTC bez informacji o strefie."""

    return datetime.now(timezone.utc).replace(tzinfo=None)


from sqlalchemy.orm import relationship


class User(Base):

    """Uzytkownik systemu oznaczania obrazow."""

    __tablename__ = "users"

    annotations = relationship(
        "Annotation",
        back_populates="user",
        passive_deletes="all"
    )


    id = Column(
        Integer,
        primary_key=True
    )

    username = Column(
        String(50),
        nullable=False,
        unique=True
    )

    email = Column(
        String(150),
        nullable=False,
        unique=True
    )

    created_at = Column(
        DateTime,
        nullable=False,
        default=utc_now
    )

    def __repr__(self):

        return (
            f"User(id={self.id}, "
            f"username={self.username!r}, "
            f"email={self.email!r})"
        )




# ==================================================
# MODEL IMAGE
# ==================================================

from sqlalchemy import CheckConstraint


class Image(Base):

    """Obraz przeznaczony do oznaczania obiektow."""

    __tablename__ = "images"

    annotations = relationship(
        "Annotation",
        back_populates="image",
        passive_deletes="all"
    )


    __table_args__ = (
        CheckConstraint(
            "typeof(width) = 'integer' AND width > 0",
            name="ck_image_width_positive"
        ),
        CheckConstraint(
            "typeof(height) = 'integer' AND height > 0",
            name="ck_image_height_positive"
        ),
    )

    id = Column(
        Integer,
        primary_key=True
    )

    filename = Column(
        String(255),
        nullable=False,
        unique=True
    )

    width = Column(
        Integer,
        nullable=False
    )

    height = Column(
        Integer,
        nullable=False
    )

    created_at = Column(
        DateTime,
        nullable=False,
        default=utc_now
    )

    @property
    def area(self):

        """Zwraca powierzchnie obrazu w pikselach."""

        return self.width * self.height

    @property
    def resolution(self):

        """Zwraca rozdzielczosc obrazu."""

        return f"{self.width}x{self.height}"

    def __repr__(self):

        return (
            f"Image(id={self.id}, "
            f"filename={self.filename!r}, "
            f"resolution={self.resolution!r})"
        )




# ==================================================
# MODEL LABEL
# ==================================================

class Label(Base):

    """Kategoria obiektu oznaczanego na obrazie."""

    __tablename__ = "labels"

    annotations = relationship(
        "Annotation",
        back_populates="label",
        passive_deletes="all"
    )


    __table_args__ = (
        CheckConstraint(
            "length(trim(name)) BETWEEN 1 AND 50",
            name="ck_label_name_length"
        ),
        CheckConstraint(
            "description IS NULL OR length(description) <= 255",
            name="ck_label_description_length"
        ),
    )

    id = Column(
        Integer,
        primary_key=True
    )

    name = Column(
        String(50),
        nullable=False,
        unique=True
    )

    description = Column(
        String(255),
        nullable=True
    )

    def __repr__(self):

        return (
            f"Label(id={self.id}, "
            f"name={self.name!r}, "
            f"description={self.description!r})"
        )




# ==================================================
# MODEL ANNOTATION
# ==================================================

from sqlalchemy import ForeignKey, JSON, Index
from sqlalchemy.ext.mutable import MutableDict


class Annotation(Base):

    """Adnotacja obiektu znajdujacego sie na obrazie."""

    __tablename__ = "annotations"

    user = relationship(
        "User",
        back_populates="annotations"
    )

    image = relationship(
        "Image",
        back_populates="annotations"
    )

    label = relationship(
        "Label",
        back_populates="annotations"
    )


    __table_args__ = (
        CheckConstraint(
            "json_valid(bbox) = 1",
            name="ck_annotation_bbox_json"
        ),
        CheckConstraint(
            "json_type(bbox) = 'object'",
            name="ck_annotation_bbox_object"
        ),
        Index(
            "ix_annotations_image_id",
            "image_id"
        ),
        Index(
            "ix_annotations_user_id",
            "user_id"
        ),
        Index(
            "ix_annotations_label_id",
            "label_id"
        ),
    )

    id = Column(
        Integer,
        primary_key=True
    )

    image_id = Column(
        Integer,
        ForeignKey("images.id"),
        nullable=False
    )

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    label_id = Column(
        Integer,
        ForeignKey("labels.id"),
        nullable=False
    )

    bbox = Column(
        MutableDict.as_mutable(JSON(none_as_null=True)),
        nullable=False
    )

    created_at = Column(
        DateTime,
        nullable=False,
        default=utc_now
    )

    @property
    def bbox_area(self):

        """Zwraca powierzchnie Bounding Box."""

        return self.bbox["width"] * self.bbox["height"]

    @property
    def bbox_right(self):

        """Zwraca polozenie prawej krawedzi."""

        return self.bbox["x"] + self.bbox["width"]

    @property
    def bbox_bottom(self):

        """Zwraca polozenie dolnej krawedzi."""

        return self.bbox["y"] + self.bbox["height"]

    @property
    def bbox_center(self):

        """Zwraca wspolrzedne srodka Bounding Box."""

        return (
            self.bbox["x"] + self.bbox["width"] / 2,
            self.bbox["y"] + self.bbox["height"] / 2
        )

    def __repr__(self):

        return (
            f"Annotation(id={self.id}, "
            f"image_id={self.image_id}, "
            f"user_id={self.user_id}, "
            f"label_id={self.label_id}, "
            f"bbox={self.bbox!r})"
        )




# ==================================================
# WALIDACJA BOUNDING BOX
# ==================================================

BBOX_KEYS = {"x", "y", "width", "height"}


def validate_bbox(bbox, image_width=None, image_height=None):

    """Sprawdza strukture, typy i granice Bounding Box."""

    if not isinstance(bbox, dict):

        raise ValueError("BBox musi byc slownikiem.")

    if set(bbox) != BBOX_KEYS:

        raise ValueError(
            "BBox musi zawierac dokladnie: "
            "x, y, width, height."
        )

    for key in BBOX_KEYS:

        if type(bbox[key]) is not int:

            raise ValueError(
                f"BBox {key} musi byc liczba calkowita."
            )

    if bbox["x"] < 0 or bbox["y"] < 0:

        raise ValueError(
            "Wspolrzedne x i y nie moga byc ujemne."
        )

    if bbox["width"] <= 0 or bbox["height"] <= 0:

        raise ValueError(
            "Szerokosc i wysokosc musza byc dodatnie."
        )

    if image_width is not None:

        if bbox["x"] + bbox["width"] > image_width:

            raise ValueError(
                "BBox przekracza prawa krawedz obrazu."
            )

    if image_height is not None:

        if bbox["y"] + bbox["height"] > image_height:

            raise ValueError(
                "BBox przekracza dolna krawedz obrazu."
            )

    return True


# ==================================================
# TRIGGERY SQLITE
# ==================================================

BBOX_TRIGGER_BODY = """
    SELECT CASE
        WHEN NEW.bbox IS NULL
            THEN RAISE(ABORT, 'BBox cannot be NULL')

        WHEN json_valid(NEW.bbox) != 1
            THEN RAISE(ABORT, 'Invalid JSON')

        WHEN json_type(NEW.bbox) != 'object'
            THEN RAISE(ABORT, 'BBox must be an object')

        WHEN (
            SELECT COUNT(*)
            FROM json_each(NEW.bbox)
        ) != 4
            THEN RAISE(ABORT, 'BBox requires four keys')

        WHEN json_type(NEW.bbox, '$.x') IS NOT 'integer'
            THEN RAISE(ABORT, 'Invalid bbox x')

        WHEN json_type(NEW.bbox, '$.y') IS NOT 'integer'
            THEN RAISE(ABORT, 'Invalid bbox y')

        WHEN json_type(NEW.bbox, '$.width') IS NOT 'integer'
            THEN RAISE(ABORT, 'Invalid bbox width')

        WHEN json_type(NEW.bbox, '$.height') IS NOT 'integer'
            THEN RAISE(ABORT, 'Invalid bbox height')

        WHEN json_extract(NEW.bbox, '$.x') < 0
            THEN RAISE(ABORT, 'Negative bbox x')

        WHEN json_extract(NEW.bbox, '$.y') < 0
            THEN RAISE(ABORT, 'Negative bbox y')

        WHEN json_extract(NEW.bbox, '$.width') <= 0
            THEN RAISE(ABORT, 'Nonpositive bbox width')

        WHEN json_extract(NEW.bbox, '$.height') <= 0
            THEN RAISE(ABORT, 'Nonpositive bbox height')

        WHEN json_extract(NEW.bbox, '$.x')
             + json_extract(NEW.bbox, '$.width')
             > (
                 SELECT width FROM images
                 WHERE id = NEW.image_id
             )
            THEN RAISE(ABORT, 'BBox exceeds image width')

        WHEN json_extract(NEW.bbox, '$.y')
             + json_extract(NEW.bbox, '$.height')
             > (
                 SELECT height FROM images
                 WHERE id = NEW.image_id
             )
            THEN RAISE(ABORT, 'BBox exceeds image height')
    END;
"""


def install_bbox_triggers(connection):

    """Instaluje zabezpieczenia Bounding Box w SQLite."""

    for operation in ("INSERT", "UPDATE"):

        trigger_name = (
            f"trg_annotations_bbox_{operation.lower()}"
        )

        connection.exec_driver_sql(
            f"""
            CREATE TRIGGER IF NOT EXISTS {trigger_name}
            BEFORE {operation} ON annotations
            FOR EACH ROW
            BEGIN
                {BBOX_TRIGGER_BODY}
            END
            """
        )

    connection.exec_driver_sql(
        """
        CREATE TRIGGER IF NOT EXISTS trg_images_resize
        BEFORE UPDATE OF width, height ON images
        FOR EACH ROW
        WHEN EXISTS (
            SELECT 1
            FROM annotations
            WHERE image_id = OLD.id
              AND (
                  json_extract(bbox, '$.x')
                  + json_extract(bbox, '$.width')
                  > NEW.width
                  OR
                  json_extract(bbox, '$.y')
                  + json_extract(bbox, '$.height')
                  > NEW.height
              )
        )
        BEGIN
            SELECT RAISE(
                ABORT,
                'Image resize would invalidate annotations'
            );
        END
        """
    )


@event.listens_for(Base.metadata, "after_create")
def create_bbox_triggers(target, connection, **kwargs):

    """Instaluje triggery podczas tworzenia schematu."""

    if connection.dialect.name == "sqlite":

        install_bbox_triggers(connection)


def initialize_database():

    """Tworzy schemat i instaluje zabezpieczenia."""

    Base.metadata.create_all(engine)

    with engine.begin() as connection:

        install_bbox_triggers(connection)




# ==================================================
# GENEROWANIE DANYCH PODSTAWOWYCH
# ==================================================

import random

from sqlalchemy import select, func


LABEL_DEFINITIONS = (
    ("cat", "Kot"),
    ("dog", "Pies"),
    ("car", "Samochod osobowy"),
    ("person", "Czlowiek"),
    ("bicycle", "Rower"),
    ("bird", "Ptak"),
    ("bus", "Autobus"),
    ("truck", "Samochod ciezarowy"),
    ("chair", "Krzeslo"),
    ("tree", "Drzewo"),
)


IMAGE_RESOLUTIONS = (
    (640, 640),
    (640, 480),
    (800, 600),
    (1024, 768),
    (1280, 720),
    (1920, 1080),
    (2560, 1080),
    (3840, 2160),
)


def build_reference_data():

    """Przygotowuje powtarzalny zestaw danych."""

    rng = random.Random(RANDOM_SEED)

    users = [
        {
            "username": f"annotator_{number:02d}",
            "email": f"annotator{number:02d}@example.com"
        }
        for number in range(1, USER_COUNT + 1)
    ]

    labels = [
        {
            "name": name,
            "description": description
        }
        for name, description in LABEL_DEFINITIONS
    ]

    images = []

    for number in range(1, IMAGE_COUNT + 1):

        width, height = rng.choice(IMAGE_RESOLUTIONS)

        images.append(
            {
                "filename": f"image_{number:03d}.jpg",
                "width": width,
                "height": height
            }
        )

    return {
        "users": users,
        "labels": labels,
        "images": images
    }


def get_record_counts(session):

    """Zwraca liczbe rekordow we wszystkich tabelach."""

    return {
        model.__tablename__: session.scalar(
            select(func.count()).select_from(model)
        )
        for model in (
            User,
            Image,
            Label,
            Annotation
        )
    }


def verify_reference_data(session, expected):

    """Sprawdza zgodnosc zapisanych danych z generatorem."""

    definitions = (
        (User, "users", "username"),
        (Label, "labels", "name"),
        (Image, "images", "filename")
    )

    for model, table, key in definitions:

        rows = session.scalars(
            select(model)
        ).all()

        actual = {
            getattr(row, key): {
                field: getattr(row, field)
                for field in expected[table][0]
            }
            for row in rows
        }

        expected_rows = {
            row[key]: row
            for row in expected[table]
        }

        if actual != expected_rows:

            raise RuntimeError(
                f"Niezgodne dane w tabeli {table}."
            )

    return True


def generate_reference_data():

    """Generuje uzytkownikow, etykiety i obrazy."""

    expected = build_reference_data()

    expected_counts = {
        "users": USER_COUNT,
        "labels": LABEL_COUNT,
        "images": IMAGE_COUNT
    }

    with SessionLocal.begin() as session:

        counts = get_record_counts(session)

        current = {
            table: counts[table]
            for table in expected_counts
        }

        if current == expected_counts:

            verify_reference_data(session, expected)

            return {
                "status": "already_exists",
                "counts": counts
            }

        if any(counts.values()):

            raise RuntimeError(
                "Baza zawiera niepelny lub nieoczekiwany "
                "zestaw danych. Nie dokonano zmian."
            )

        session.add_all(
            User(**values)
            for values in expected["users"]
        )

        session.add_all(
            Label(**values)
            for values in expected["labels"]
        )

        session.add_all(
            Image(**values)
            for values in expected["images"]
        )

        session.flush()

        verify_reference_data(session, expected)

        counts = get_record_counts(session)

        for table, count in expected_counts.items():

            if counts[table] != count:

                raise RuntimeError(
                    f"Niepoprawna liczba rekordow: {table}"
                )

        return {
            "status": "created",
            "counts": counts
        }


def print_reference_data_summary():

    """Wyswietla podsumowanie danych podstawowych."""

    with SessionLocal() as session:

        counts = get_record_counts(session)

        print("=" * 70)
        print("DANE PODSTAWOWE - IMAGE ANNOTATION DATABASE")
        print("=" * 70)

        for table, count in counts.items():

            print(f"{table:<20} {count:>5}")

        print("-" * 70)
        print(f"{'Lacznie':<20} {sum(counts.values()):>5}")

        print("\nUZYTKOWNICY")
        print("-" * 70)

        users = session.scalars(
            select(User).order_by(User.id)
        ).all()

        for user in users:

            print(
                f"{user.id:>3} "
                f"{user.username:<20} "
                f"{user.email}"
            )

        print("\nETYKIETY")
        print("-" * 70)

        labels = session.scalars(
            select(Label).order_by(Label.id)
        ).all()

        for label in labels:

            print(
                f"{label.id:>3} "
                f"{label.name:<15} "
                f"{label.description}"
            )

        print("\nPIERWSZE 10 OBRAZOW")
        print("-" * 70)

        images = session.scalars(
            select(Image)
            .order_by(Image.id)
            .limit(10)
        ).all()

        for image in images:

            print(
                f"{image.id:>3} "
                f"{image.filename:<20} "
                f"{image.width}x{image.height}"
            )

        print("\nROZKLAD ROZDZIELCZOSCI")
        print("-" * 70)

        resolutions = session.execute(
            select(
                Image.width,
                Image.height,
                func.count(Image.id)
            )
            .group_by(Image.width, Image.height)
            .order_by(Image.width, Image.height)
        ).all()

        for width, height, count in resolutions:

            resolution = f"{width}x{height}"

            print(f"{resolution:<20} {count:>5}")




# ==================================================
# GENEROWANIE ADNOTACJI
# ==================================================

from collections import Counter


def generate_random_bbox(rng, image_width, image_height):

    """Generuje poprawny Bounding Box dla obrazu."""

    width = rng.randint(
        1,
        max(1, image_width // 2)
    )

    height = rng.randint(
        1,
        max(1, image_height // 2)
    )

    x = rng.randint(0, image_width - width)

    y = rng.randint(0, image_height - height)

    bbox = {
        "x": x,
        "y": y,
        "width": width,
        "height": height
    }

    validate_bbox(
        bbox,
        image_width,
        image_height
    )

    return bbox


def build_annotation_data(session):

    """Przygotowuje powtarzalny dataset adnotacji."""

    rng = random.Random(RANDOM_SEED)

    images = session.scalars(
        select(Image).order_by(Image.filename)
    ).all()

    users = session.scalars(
        select(User).order_by(User.username)
    ).all()

    labels = session.scalars(
        select(Label).order_by(Label.name)
    ).all()

    if (
        len(images) != IMAGE_COUNT
        or len(users) != USER_COUNT
        or len(labels) != LABEL_COUNT
    ):

        raise RuntimeError(
            "Niepoprawne dane podstawowe."
        )

    if ANNOTATION_COUNT < max(
        len(images),
        len(users),
        len(labels)
    ):

        raise RuntimeError(
            "Za malo adnotacji dla pelnego pokrycia."
        )

    # Kazdy obraz otrzyma co najmniej jedna adnotacje.

    image_assignments = list(images)

    image_assignments.extend(
        rng.choice(images)
        for _ in range(
            ANNOTATION_COUNT - len(images)
        )
    )

    # Kazdy uzytkownik otrzyma co najmniej jedna adnotacje.

    user_assignments = list(users)

    user_assignments.extend(
        rng.choice(users)
        for _ in range(
            ANNOTATION_COUNT - len(users)
        )
    )

    # Kazda etykieta zostanie wykorzystana.

    label_assignments = list(labels)

    label_assignments.extend(
        rng.choice(labels)
        for _ in range(
            ANNOTATION_COUNT - len(labels)
        )
    )

    rng.shuffle(image_assignments)
    rng.shuffle(user_assignments)
    rng.shuffle(label_assignments)

    annotations = []

    for image, user, label in zip(
        image_assignments,
        user_assignments,
        label_assignments
    ):

        bbox = generate_random_bbox(
            rng,
            image.width,
            image.height
        )

        annotations.append(
            {
                "image_id": image.id,
                "user_id": user.id,
                "label_id": label.id,
                "bbox": bbox
            }
        )

    return annotations


def annotation_signature(values):

    """Tworzy porownywalna reprezentacje adnotacji."""

    bbox = values["bbox"]

    return (
        values["image_id"],
        values["user_id"],
        values["label_id"],
        bbox["x"],
        bbox["y"],
        bbox["width"],
        bbox["height"]
    )


def verify_annotation_data(session, expected):

    """Sprawdza zgodnosc adnotacji z generatorem."""

    annotations = session.scalars(
        select(Annotation)
    ).all()

    actual = []

    for annotation in annotations:

        validate_bbox(
            annotation.bbox,
            annotation.image.width,
            annotation.image.height
        )

        actual.append(
            {
                "image_id": annotation.image_id,
                "user_id": annotation.user_id,
                "label_id": annotation.label_id,
                "bbox": annotation.bbox
            }
        )

    actual_signatures = Counter(
        annotation_signature(values)
        for values in actual
    )

    expected_signatures = Counter(
        annotation_signature(values)
        for values in expected
    )

    if actual_signatures != expected_signatures:

        raise RuntimeError(
            "Adnotacje niezgodne z generatorem."
        )

    return True


def generate_annotations():

    """Generuje i zapisuje 500 adnotacji."""

    with SessionLocal.begin() as session:

        verify_reference_data(
            session,
            build_reference_data()
        )

        expected = build_annotation_data(session)

        counts = get_record_counts(session)

        if counts["annotations"] == ANNOTATION_COUNT:

            verify_annotation_data(
                session,
                expected
            )

            return {
                "status": "already_exists",
                "counts": counts
            }

        if counts["annotations"] != 0:

            raise RuntimeError(
                "Tabela annotations zawiera niepelny "
                "lub nieoczekiwany dataset. "
                "Nie dokonano zmian."
            )

        session.add_all(
            Annotation(**values)
            for values in expected
        )

        session.flush()

        verify_annotation_data(
            session,
            expected
        )

        counts = get_record_counts(session)

        if counts["annotations"] != ANNOTATION_COUNT:

            raise RuntimeError(
                "Niepoprawna liczba adnotacji."
            )

        return {
            "status": "created",
            "counts": counts
        }


def print_annotation_summary():

    """Wyswietla podsumowanie wygenerowanych adnotacji."""

    with SessionLocal() as session:

        counts = get_record_counts(session)

        print("=" * 70)
        print("IMAGE ANNOTATION DATABASE - PELNY DATASET")
        print("=" * 70)

        for table, count in counts.items():

            print(f"{table:<20} {count:>5}")

        print("-" * 70)

        print(
            f"{'Lacznie':<20} "
            f"{sum(counts.values()):>5}"
        )

        print("\nPIERWSZE 10 ADNOTACJI")
        print("-" * 70)

        annotations = session.scalars(
            select(Annotation)
            .order_by(Annotation.id)
            .limit(10)
        ).all()

        for annotation in annotations:

            print(
                f"\nAdnotacja ID: {annotation.id}"
            )

            print(
                f"Obraz:       "
                f"{annotation.image.filename}"
            )

            print(
                f"Rozdzielczosc: "
                f"{annotation.image.width}x"
                f"{annotation.image.height}"
            )

            print(
                f"Uzytkownik:  "
                f"{annotation.user.username}"
            )

            print(
                f"Etykieta:    "
                f"{annotation.label.name}"
            )

            print(f"BBox:        {annotation.bbox}")

            print(
                f"Powierzchnia: "
                f"{annotation.bbox_area:,} pikseli"
            )

        print("\nPOKRYCIE DATASETU")
        print("-" * 70)

        for column, name in (
            (Annotation.image_id, "Obrazy"),
            (Annotation.user_id, "Uzytkownicy"),
            (Annotation.label_id, "Etykiety")
        ):

            count = session.scalar(
                select(func.count(column.distinct()))
            )

            print(f"{name:<20} {count:>5}")




# ==================================================
# WYMAGANE ZAPYTANIA ORM
# ==================================================

from sqlalchemy.orm import joinedload


def count_image_annotations(session, image_id):

    """Zwraca liczbe adnotacji obrazu wedlug ID."""

    image = session.get(Image, image_id)

    if image is None:

        raise ValueError(
            f"Obraz o ID {image_id} nie istnieje."
        )

    return session.scalar(
        select(func.count(Annotation.id))
        .where(Annotation.image_id == image_id)
    )


def count_image_annotations_by_filename(
    session,
    filename
):

    """Zwraca liczbe adnotacji wedlug nazwy pliku."""

    image_id = session.scalar(
        select(Image.id)
        .where(Image.filename == filename)
    )

    if image_id is None:

        raise ValueError(
            f"Obraz {filename!r} nie istnieje."
        )

    return count_image_annotations(
        session,
        image_id
    )


def get_images_by_label(session, label_name):

    """Zwraca unikalne obrazy z wybrana etykieta."""

    if not isinstance(label_name, str):

        raise ValueError(
            "Nazwa etykiety musi byc tekstem."
        )

    label_name = label_name.strip().lower()

    if not label_name:

        raise ValueError(
            "Nazwa etykiety nie moze byc pusta."
        )

    statement = (
        select(Image)
        .join(Image.annotations)
        .join(Annotation.label)
        .where(Label.name == label_name)
        .distinct()
        .order_by(Image.filename)
    )

    return session.scalars(statement).all()


def get_image_annotations(session, image_id):

    """Zwraca szczegoly wszystkich adnotacji obrazu."""

    if session.get(Image, image_id) is None:

        raise ValueError(
            f"Obraz o ID {image_id} nie istnieje."
        )

    statement = (
        select(Annotation)
        .options(
            joinedload(Annotation.image),
            joinedload(Annotation.user),
            joinedload(Annotation.label)
        )
        .where(Annotation.image_id == image_id)
        .order_by(Annotation.id)
    )

    return session.scalars(statement).all()


def print_required_queries():

    """Prezentuje zapytania wymagane w zadaniu."""

    with SessionLocal() as session:

        print("=" * 70)
        print("WYMAGANE ZAPYTANIA ORM")
        print("=" * 70)

        print("\nZAPYTANIE 1")
        print("Ile adnotacji ma obraz X?")
        print("-" * 70)

        for image_id in (1, 10, 27, 50, 100):

            image = session.get(Image, image_id)

            count = count_image_annotations(
                session,
                image_id
            )

            print(
                f"ID: {image.id:>3} | "
                f"{image.filename:<20} | "
                f"Adnotacje: {count:>3}"
            )

        print("\nWYSZUKIWANIE WEDLUG NAZWY")
        print("-" * 70)

        filename = "image_027.jpg"

        count = count_image_annotations_by_filename(
            session,
            filename
        )

        print(f"Obraz: {filename}")
        print(f"Liczba adnotacji: {count}")

        print("\nSZCZEGOLY ADNOTACJI OBRAZU")
        print("-" * 70)

        annotations = get_image_annotations(
            session,
            27
        )

        for annotation in annotations:

            print(
                f"ID: {annotation.id:>3} | "
                f"Etykieta: {annotation.label.name:<10} | "
                f"User: {annotation.user.username}"
            )

            print(f"BBox: {annotation.bbox}")

        print("\nZAPYTANIE 2")
        print("Ktore obrazy maja etykiete 'cat'?")
        print("-" * 70)

        images = get_images_by_label(
            session,
            "cat"
        )

        for image in images:

            print(
                f"ID: {image.id:>3} | "
                f"{image.filename:<20} | "
                f"{image.resolution}"
            )

        print("-" * 70)
        print(f"Liczba unikalnych obrazow: {len(images)}")

        cat_count = session.scalar(
            select(func.count(Annotation.id))
            .join(Annotation.label)
            .where(Label.name == "cat")
        )

        print(f"Liczba adnotacji cat: {cat_count}")

        print("\nPOZOSTALE PRZYKLADOWE ETYKIETY")
        print("-" * 70)

        for label_name in (
            "dog",
            "car",
            "person",
            "tree"
        ):

            images = get_images_by_label(
                session,
                label_name
            )

            print(
                f"{label_name:<15} "
                f"{len(images):>3} obrazow"
            )




# ==================================================
# STATYSTYKI ADNOTACJI
# ==================================================

from statistics import mean, median
from sqlalchemy import Float, cast


def get_user_ranking(session):

    """Ranking uzytkownikow wedlug liczby adnotacji."""

    count = func.count(Annotation.id)

    statement = (
        select(
            User.id,
            User.username,
            count.label("annotation_count"),
            func.count(
                Annotation.image_id.distinct()
            ).label("image_count"),
            func.count(
                Annotation.label_id.distinct()
            ).label("label_count")
        )
        .outerjoin(User.annotations)
        .group_by(User.id, User.username)
        .order_by(count.desc(), User.username)
    )

    return [
        dict(row)
        for row in session.execute(statement).mappings()
    ]


def get_label_ranking(session):

    """Ranking etykiet i liczba unikalnych obrazow."""

    count = func.count(Annotation.id)

    statement = (
        select(
            Label.id,
            Label.name,
            count.label("annotation_count"),
            func.count(
                Annotation.image_id.distinct()
            ).label("image_count"),
            func.count(
                Annotation.user_id.distinct()
            ).label("user_count")
        )
        .outerjoin(Label.annotations)
        .group_by(Label.id, Label.name)
        .order_by(count.desc(), Label.name)
    )

    return [
        dict(row)
        for row in session.execute(statement).mappings()
    ]


def get_image_ranking(session, limit=10):

    """Ranking obrazow wedlug liczby adnotacji."""

    if limit is not None:

        if type(limit) is not int or limit <= 0:

            raise ValueError(
                "Limit musi byc dodatnia liczba calkowita."
            )

    count = func.count(Annotation.id)

    statement = (
        select(
            Image.id,
            Image.filename,
            count.label("annotation_count"),
            func.count(
                Annotation.label_id.distinct()
            ).label("label_count"),
            func.count(
                Annotation.user_id.distinct()
            ).label("user_count")
        )
        .outerjoin(Image.annotations)
        .group_by(Image.id, Image.filename)
        .order_by(count.desc(), Image.filename)
    )

    if limit is not None:

        statement = statement.limit(limit)

    return [
        dict(row)
        for row in session.execute(statement).mappings()
    ]


def get_annotation_distribution(session):

    """Rozklad liczby adnotacji przypadajacych na obraz."""

    subquery = (
        select(
            Image.id,
            func.count(Annotation.id).label(
                "annotation_count"
            )
        )
        .outerjoin(Image.annotations)
        .group_by(Image.id)
        .subquery()
    )

    statement = (
        select(
            subquery.c.annotation_count,
            func.count().label("image_count")
        )
        .group_by(subquery.c.annotation_count)
        .order_by(subquery.c.annotation_count)
    )

    return {
        row.annotation_count: row.image_count
        for row in session.execute(statement)
    }


def get_bbox_statistics(session):

    """Analiza powierzchni Bounding Box."""

    width = func.json_extract(
        Annotation.bbox,
        "$.width"
    )

    height = func.json_extract(
        Annotation.bbox,
        "$.height"
    )

    area = width * height

    relative_area = (
        cast(area, Float)
        / (Image.width * Image.height)
        * 100
    )

    statement = (
        select(
            func.count(Annotation.id).label("count"),
            func.min(area).label("min_area"),
            func.max(area).label("max_area"),
            func.avg(area).label("mean_area"),
            func.sum(area).label("total_area"),
            func.min(relative_area).label(
                "min_relative_area"
            ),
            func.max(relative_area).label(
                "max_relative_area"
            ),
            func.avg(relative_area).label(
                "mean_relative_area"
            )
        )
        .select_from(Annotation)
        .join(Annotation.image)
    )

    result = dict(
        session.execute(statement).mappings().one()
    )

    areas = session.scalars(
        select(area)
        .select_from(Annotation)
    ).all()

    result["median_area"] = (
        median(areas) if areas else None
    )

    return result


def get_user_label_matrix(session):

    """Macierz liczby adnotacji uzytkownik-etykieta."""

    usernames = session.scalars(
        select(User.username)
        .order_by(User.username)
    ).all()

    labels = session.scalars(
        select(Label.name)
        .order_by(Label.name)
    ).all()

    matrix = {
        username: {
            label: 0
            for label in labels
        }
        for username in usernames
    }

    statement = (
        select(
            User.username,
            Label.name,
            func.count(Annotation.id)
        )
        .select_from(Annotation)
        .join(Annotation.user)
        .join(Annotation.label)
        .group_by(User.username, Label.name)
    )

    for username, label, count in session.execute(
        statement
    ):

        matrix[username][label] = count

    return matrix


def get_annotation_statistics(session):

    """Zwraca komplet statystyk datasetu."""

    counts = get_record_counts(session)

    users = get_user_ranking(session)

    labels = get_label_ranking(session)

    images = get_image_ranking(
        session,
        limit=None
    )

    total = counts["annotations"]

    image_counts = [
        row["annotation_count"]
        for row in images
    ]

    label_counts = [
        row["annotation_count"]
        for row in labels
    ]

    minimum_label = min(
        label_counts,
        default=0
    )

    maximum_label = max(
        label_counts,
        default=0
    )

    return {
        "counts": counts,
        "user_ranking": users,
        "label_ranking": labels,
        "top_images": images[:10],
        "distribution": get_annotation_distribution(
            session
        ),
        "bbox": get_bbox_statistics(session),
        "user_label_matrix": get_user_label_matrix(
            session
        ),
        "mean_per_image": (
            total / counts["images"]
            if counts["images"] else 0
        ),
        "mean_per_user": (
            total / counts["users"]
            if counts["users"] else 0
        ),
        "mean_per_label": (
            total / counts["labels"]
            if counts["labels"] else 0
        ),
        "min_per_image": min(
            image_counts,
            default=0
        ),
        "max_per_image": max(
            image_counts,
            default=0
        ),
        "median_per_image": (
            median(image_counts)
            if image_counts else None
        ),
        "min_per_label": minimum_label,
        "max_per_label": maximum_label,
        "class_imbalance_ratio": (
            maximum_label / minimum_label
            if minimum_label else None
        )
    }


def print_annotation_statistics():

    """Wyswietla rozbudowane statystyki datasetu."""

    with SessionLocal() as session:

        stats = get_annotation_statistics(session)

        total = stats["counts"]["annotations"]

        print("=" * 80)
        print("STATYSTYKI IMAGE ANNOTATION DATABASE")
        print("=" * 80)

        print("\nRANKING UZYTKOWNIKOW")
        print("-" * 80)

        for position, row in enumerate(
            stats["user_ranking"],
            start=1
        ):

            share = (
                row["annotation_count"] / total * 100
                if total else 0
            )

            print(
                f"{position:>2}. "
                f"{row['username']:<20} "
                f"Adnotacje: {row['annotation_count']:>3} | "
                f"Obrazy: {row['image_count']:>3} | "
                f"Etykiety: {row['label_count']:>2} | "
                f"{share:>6.2f}%"
            )

        print("\nRANKING ETYKIET")
        print("-" * 80)

        for position, row in enumerate(
            stats["label_ranking"],
            start=1
        ):

            share = (
                row["annotation_count"] / total * 100
                if total else 0
            )

            print(
                f"{position:>2}. "
                f"{row['name']:<12} "
                f"Adnotacje: {row['annotation_count']:>3} | "
                f"Obrazy: {row['image_count']:>3} | "
                f"Uzytkownicy: {row['user_count']:>2} | "
                f"{share:>6.2f}%"
            )

        print("\nTOP 10 OBRAZOW")
        print("-" * 80)

        for position, row in enumerate(
            stats["top_images"],
            start=1
        ):

            print(
                f"{position:>2}. "
                f"{row['filename']:<20} "
                f"Adnotacje: {row['annotation_count']:>3} | "
                f"Etykiety: {row['label_count']:>2} | "
                f"Uzytkownicy: {row['user_count']:>2}"
            )

        print("\nROZKLAD ADNOTACJI NA OBRAZ")
        print("-" * 80)

        for count, images in stats["distribution"].items():

            print(
                f"{count:>2} adnotacji | "
                f"{images:>3} obrazow | "
                f"{'#' * images}"
            )

        print("\nSTATYSTYKI OGOLNE")
        print("-" * 80)

        for key in (
            "mean_per_image",
            "mean_per_user",
            "mean_per_label",
            "min_per_image",
            "max_per_image",
            "median_per_image",
            "min_per_label",
            "max_per_label",
            "class_imbalance_ratio"
        ):

            value = stats[key]

            formatted = (
                f"{value:.4f}"
                if isinstance(value, float)
                else str(value)
            )

            print(f"{key:<30} {formatted}")

        print("\nSTATYSTYKI BOUNDING BOX")
        print("-" * 80)

        for key, value in stats["bbox"].items():

            formatted = (
                f"{value:,.4f}"
                if isinstance(value, float)
                else str(value)
            )

            suffix = (
                "%"
                if "relative" in key
                else ""
            )

            print(
                f"{key:<30} {formatted}{suffix}"
            )

        print("\nMACIERZ UZYTKOWNIK - ETYKIETA")
        print("-" * 100)

        matrix = stats["user_label_matrix"]

        labels = sorted(
            row["name"]
            for row in stats["label_ranking"]
        )

        print(
            f"{'User':<16}"
            + "".join(
                f"{label:>8}"
                for label in labels
            )
            + f"{'SUMA':>8}"
        )

        for username, values in matrix.items():

            print(
                f"{username:<16}"
                + "".join(
                    f"{values[label]:>8}"
                    for label in labels
                )
                + f"{sum(values.values()):>8}"
            )

        print("-" * 100)

        print(
            f"{'SUMA':<16}"
            + "".join(
                f"{sum(v[label] for v in matrix.values()):>8}"
                for label in labels
            )
            + f"{total:>8}"
        )




# ==================================================
# RAPORT I SCHEMAT BAZY DANYCH
# ==================================================

from sqlalchemy import inspect


REPORT_PATH = BASE_DIR / "zadanie16_raport.md"


def markdown_table(headers, rows):

    """Tworzy tabele w formacie Markdown."""

    def escape_cell(value):

        if value is None:

            return "-"

        return (
            str(value)
            .replace("|", r"\|")
            .replace("\n", " ")
        )

    lines = [
        "| " + " | ".join(
            escape_cell(value) for value in headers
        ) + " |",

        "| " + " | ".join(
            "---" for _ in headers
        ) + " |"
    ]

    for row in rows:

        lines.append(
            "| " + " | ".join(
                escape_cell(value) for value in row
            ) + " |"
        )

    return "\n".join(lines)


def get_database_schema():

    """Odczytuje rzeczywisty schemat bazy SQLite."""

    inspector = inspect(engine)

    schema = {}

    for table in inspector.get_table_names():

        schema[table] = {
            "columns": inspector.get_columns(table),
            "primary_key": inspector.get_pk_constraint(table),
            "foreign_keys": inspector.get_foreign_keys(table),
            "unique_constraints": inspector.get_unique_constraints(table),
            "check_constraints": inspector.get_check_constraints(table),
            "indexes": inspector.get_indexes(table)
        }

    with engine.connect() as connection:

        triggers = [
            dict(row)
            for row in connection.exec_driver_sql(
                """
                SELECT name, tbl_name, sql
                FROM sqlite_master
                WHERE type = 'trigger'
                ORDER BY name
                """
            ).mappings()
        ]

    return {
        "tables": schema,
        "triggers": triggers
    }


def generate_report(output_path=None):

    """Generuje raport Markdown na podstawie bazy."""

    output_path = (
        Path(output_path)
        if output_path is not None
        else REPORT_PATH
    )

    schema = get_database_schema()

    with SessionLocal() as session:

        stats = get_annotation_statistics(session)

        counts = stats["counts"]

        cat_images = get_images_by_label(
            session,
            "cat"
        )

        cat_count = session.scalar(
            select(func.count(Annotation.id))
            .join(Annotation.label)
            .where(Label.name == "cat")
        )

        image_27_count = count_image_annotations_by_filename(
            session,
            "image_027.jpg"
        )

        lines = [
            "# Lekcja 14 - Zadanie 16",
            "",
            "## Image Annotation Database",
            "",
            "System oznaczania obrazow wykorzystujacy "
            "Python, SQLAlchemy ORM, SQLite i JSON.",
            "",
            "## 1. Cel projektu",
            "",
            "Przechowywanie obrazow, uzytkownikow, "
            "etykiet oraz adnotacji Bounding Box.",
            "",
            "Dataset jest syntetyczny. Nie zawiera "
            "rzeczywistych plikow graficznych.",
            "",
            "## 2. Dataset",
            "",
            markdown_table(
                ["Tabela", "Liczba rekordow"],
                [
                    *counts.items(),
                    ("RAZEM", sum(counts.values()))
                ]
            ),
            "",
            f"Random seed: {RANDOM_SEED}",
            "",
            "## 3. Schemat ERD",
            "",
            "```mermaid",
            "erDiagram",
            "    IMAGES ||--o{ ANNOTATIONS : contains",
            "    USERS ||--o{ ANNOTATIONS : creates",
            "    LABELS ||--o{ ANNOTATIONS : classifies",
            "",
            "    IMAGES {",
            "        int id PK",
            "        string filename UK",
            "        int width",
            "        int height",
            "        datetime created_at",
            "    }",
            "",
            "    USERS {",
            "        int id PK",
            "        string username UK",
            "        string email UK",
            "        datetime created_at",
            "    }",
            "",
            "    LABELS {",
            "        int id PK",
            "        string name UK",
            "        string description",
            "    }",
            "",
            "    ANNOTATIONS {",
            "        int id PK",
            "        int image_id FK",
            "        int user_id FK",
            "        int label_id FK",
            "        json bbox",
            "        datetime created_at",
            "    }",
            "```",
            "",
            "## 4. Rzeczywista struktura bazy",
            ""
        ]

        for table, definition in schema["tables"].items():

            primary_keys = set(
                definition["primary_key"][
                    "constrained_columns"
                ]
            )

            foreign_keys = {
                column
                for fk in definition["foreign_keys"]
                for column in fk["constrained_columns"]
            }

            lines.extend([
                f"### Tabela `{table}`",
                "",
                markdown_table(
                    [
                        "Kolumna",
                        "Typ",
                        "Nullable",
                        "Klucz"
                    ],
                    [
                        (
                            column["name"],
                            column["type"],
                            column["nullable"],
                            "PK" if column["name"] in primary_keys
                            else "FK" if column["name"] in foreign_keys
                            else "-"
                        )
                        for column in definition["columns"]
                    ]
                ),
                "",
                "**Klucze obce:**",
                ""
            ])

            for fk in definition["foreign_keys"]:

                lines.append(
                    "- "
                    + ", ".join(fk["constrained_columns"])
                    + " -> "
                    + fk["referred_table"]
                    + "("
                    + ", ".join(fk["referred_columns"])
                    + ")"
                )

            if not definition["foreign_keys"]:

                lines.append("- Brak")

            lines.extend([
                "",
                "**Ograniczenia UNIQUE:**",
                ""
            ])

            for constraint in definition["unique_constraints"]:

                lines.append(
                    "- "
                    + ", ".join(constraint["column_names"])
                )

            if not definition["unique_constraints"]:

                lines.append("- Brak")

            lines.extend([
                "",
                "**Ograniczenia CHECK:**",
                ""
            ])

            for constraint in definition["check_constraints"]:

                lines.append(
                    f"- `{constraint['name']}`: "
                    f"`{constraint['sqltext']}`"
                )

            if not definition["check_constraints"]:

                lines.append("- Brak")

            lines.extend([
                "",
                "**Indeksy:**",
                ""
            ])

            for index in definition["indexes"]:

                lines.append(
                    f"- `{index['name']}`: "
                    + ", ".join(index["column_names"])
                )

            if not definition["indexes"]:

                lines.append("- Brak jawnych indeksow")

            lines.append("")

        lines.extend([
            "## 5. Bounding Box i walidacja",
            "",
            "Przykladowa struktura JSON:",
            "",
            "```json",
            '{',
            '    "x": 120,',
            '    "y": 80,',
            '    "width": 200,',
            '    "height": 150',
            '}',
            "```",
            "",
            "- Wszystkie cztery wartosci sa liczbami calkowitymi.",
            "- x oraz y nie moga byc ujemne.",
            "- width oraz height musza byc dodatnie.",
            "- Bounding Box musi miescic sie w obrazie.",
            "- MutableDict wykrywa zmiany wewnatrz JSON.",
            "- Triggery SQLite chronia integralnosc danych.",
            "",
            "### Triggery SQLite",
            "",
            markdown_table(
                ["Trigger", "Tabela"],
                [
                    (row["name"], row["tbl_name"])
                    for row in schema["triggers"]
                ]
            ),
            "",
            "## 6. Wymagane zapytania ORM",
            "",
            "### Ile adnotacji ma obraz X?",
            "",
            f"Obraz `image_027.jpg`: **{image_27_count} adnotacje**.",
            "",
            "### Ktore obrazy maja etykiete cat?",
            "",
            f"- Liczba unikalnych obrazow: **{len(cat_images)}**",
            f"- Liczba adnotacji cat: **{cat_count}**",
            "",
            markdown_table(
                ["ID", "Nazwa pliku", "Rozdzielczosc"],
                [
                    (image.id, image.filename, image.resolution)
                    for image in cat_images
                ]
            ),
            "",
            "## 7. Ranking uzytkownikow",
            "",
            markdown_table(
                ["Uzytkownik", "Adnotacje", "Obrazy", "Etykiety"],
                [
                    (
                        row["username"],
                        row["annotation_count"],
                        row["image_count"],
                        row["label_count"]
                    )
                    for row in stats["user_ranking"]
                ]
            ),
            "",
            "## 8. Ranking etykiet",
            "",
            markdown_table(
                ["Etykieta", "Adnotacje", "Obrazy", "Uzytkownicy"],
                [
                    (
                        row["name"],
                        row["annotation_count"],
                        row["image_count"],
                        row["user_count"]
                    )
                    for row in stats["label_ranking"]
                ]
            ),
            "",
            "## 9. TOP 10 obrazow",
            "",
            markdown_table(
                ["Obraz", "Adnotacje", "Etykiety", "Uzytkownicy"],
                [
                    (
                        row["filename"],
                        row["annotation_count"],
                        row["label_count"],
                        row["user_count"]
                    )
                    for row in stats["top_images"]
                ]
            ),
            "",
            "## 10. Rozklad adnotacji",
            "",
            markdown_table(
                ["Adnotacje na obraz", "Liczba obrazow"],
                stats["distribution"].items()
            ),
            "",
            "## 11. Statystyki ogolne",
            "",
            markdown_table(
                ["Parametr", "Wartosc"],
                [
                    (key, stats[key])
                    for key in (
                        "mean_per_image",
                        "mean_per_user",
                        "mean_per_label",
                        "min_per_image",
                        "max_per_image",
                        "median_per_image",
                        "min_per_label",
                        "max_per_label",
                        "class_imbalance_ratio"
                    )
                ]
            ),
            "",
            "## 12. Statystyki Bounding Box",
            "",
            markdown_table(
                ["Parametr", "Wartosc"],
                [
                    (
                        key,
                        f"{value:.4f}"
                        + ("%" if "relative" in key else "")
                        if isinstance(value, float)
                        else value
                    )
                    for key, value in stats["bbox"].items()
                ]
            ),
            "",
            "## 13. Macierz uzytkownik-etykieta",
            ""
        ])

        matrix = stats["user_label_matrix"]

        labels = sorted(
            row["name"]
            for row in stats["label_ranking"]
        )

        matrix_rows = [
            [
                username,
                *[values[label] for label in labels],
                sum(values.values())
            ]
            for username, values in matrix.items()
        ]

        matrix_rows.append([
            "SUMA",
            *[
                sum(row[label] for row in matrix.values())
                for label in labels
            ],
            counts["annotations"]
        ])

        lines.extend([
            markdown_table(
                ["Uzytkownik", *labels, "SUMA"],
                matrix_rows
            ),
            "",
            "## 14. Balans klas",
            "",
            f"- Najmniej liczna klasa: {stats['min_per_label']}",
            f"- Najliczniejsza klasa: {stats['max_per_label']}",
            f"- Imbalance Ratio: {stats['class_imbalance_ratio']}",
            "",
            "Wskaznik jest stosunkiem liczebnosci "
            "najwiekszej klasy do najmniejszej.",
            "",
            "## 15. Integralnosc bazy",
            ""
        ])

    connection_status = check_connection()

    with engine.connect() as connection:

        violations = connection.exec_driver_sql(
            "PRAGMA foreign_key_check"
        ).all()

    lines.extend([
        f"- SQLite: {connection_status['sqlite_version']}",
        f"- Foreign keys: {connection_status['foreign_keys']}",
        f"- Integrity check: {connection_status['integrity']}",
        f"- Naruszenia kluczy obcych: {len(violations)}",
        f"- Liczba tabel: {len(schema['tables'])}",
        f"- Liczba triggerow: {len(schema['triggers'])}",
        f"- Rozmiar bazy: {DATABASE_PATH.stat().st_size} B",
        "",
        "## 16. Ograniczenia projektu",
        "",
        "- Dataset syntetyczny, bez rzeczywistych obrazow.",
        "- Triggery i funkcje JSON sa specyficzne dla SQLite.",
        "- Mediana powierzchni jest obliczana w Pythonie.",
        "- Suma powierzchni bbox moze obejmowac nakladanie.",
        "- Balans liczebnosci nie gwarantuje jakosci datasetu.",
        "- Raport zaklada istnienie wygenerowanego datasetu.",
        "",
        "## 17. Wnioski",
        "",
        "Zrealizowano model relacyjny z polem JSON, "
        "generowanie danych, wymagane zapytania ORM, "
        "statystyki adnotacji oraz kontrole integralnosci.",
        "",
        "Projekt stanowi podstawe systemu zarzadzania "
        "adnotacjami dla Computer Vision.",
        ""
    ])

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return output_path



# ==================================================
# PROGRAM GLOWNY
# ==================================================

def main():

    """Uruchamia kompletny proces Image Annotation Database."""

    print("=" * 70)
    print("IMAGE ANNOTATION DATABASE")
    print("=" * 70)

    print(f"Baza danych: {DATABASE_PATH}")

    try:

        # 1. Inicjalizacja bazy

        print("\n1. INICJALIZACJA BAZY")
        print("-" * 70)

        initialize_database()

        result = check_connection()

        print(f"SQLite: {result['sqlite_version']}")
        print(f"Foreign keys: {result['foreign_keys']}")
        print(f"Integralnosc: {result['integrity']}")

        if result["foreign_keys"] != 1:
            raise RuntimeError("Klucze obce nie sa wlaczone.")

        if result["integrity"] != "ok":
            raise RuntimeError("Niepoprawna integralnosc bazy.")

        # 2. Dane referencyjne

        print("\n2. GENEROWANIE DANYCH REFERENCYJNYCH")
        print("-" * 70)

        generate_reference_data()

        print_reference_data_summary()

        # 3. Adnotacje

        print("\n3. GENEROWANIE ADNOTACJI")
        print("-" * 70)

        generate_annotations()

        print_annotation_summary()

        # 4. Wymagane zapytania

        print("\n4. WYMAGANE ZAPYTANIA ORM")
        print("-" * 70)

        print_required_queries()

        # 5. Statystyki

        print("\n5. STATYSTYKI ADNOTACJI")
        print("-" * 70)

        print_annotation_statistics()

        # 6. Raport

        print("\n6. GENEROWANIE RAPORTU")
        print("-" * 70)

        report_path = generate_report()

        print(f"Raport: {report_path}")
        print(f"Rozmiar raportu: {report_path.stat().st_size} B")

        # 7. Kontrola koncowa

        print("\n7. KONTROLA KONCOWA")
        print("-" * 70)

        expected = {
            "users": USER_COUNT,
            "images": IMAGE_COUNT,
            "labels": LABEL_COUNT,
            "annotations": ANNOTATION_COUNT
        }

        with SessionLocal() as session:

            counts = get_record_counts(session)

        for table, count in counts.items():

            print(f"{table:<20}: {count}")

        if counts != expected:
            raise RuntimeError("Niepoprawna liczebnosc datasetu.")

        with engine.connect() as connection:

            violations = connection.exec_driver_sql(
                "PRAGMA foreign_key_check"
            ).all()

        if violations:
            raise RuntimeError("Naruszenia kluczy obcych.")

        result = check_connection()

        if result["integrity"] != "ok":
            raise RuntimeError("Niepoprawna integralnosc bazy.")

        print(f"\nLacznie rekordow: {sum(counts.values())}")
        print(f"Naruszenia kluczy obcych: {len(violations)}")
        print(f"Integralnosc bazy: {result['integrity']}")

        print("\n" + "=" * 70)
        print("IMAGE ANNOTATION DATABASE - SUCCESS")
        print("=" * 70)

    finally:

        engine.dispose()


if __name__ == "__main__":

    main()
