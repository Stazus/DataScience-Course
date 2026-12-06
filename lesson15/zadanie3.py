"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS
Zadanie 3 - Iloczyn skalarny i kat

Cel zadania:
    - utworzenie dwoch wektorow,
    - obliczenie iloczynu skalarnego,
    - obliczenie norm euklidesowych,
    - obliczenie cosinusa kata,
    - obliczenie kata w radianach,
    - konwersja radianow na stopnie.

Wymagania:
    Python 3.12+
    NumPy

Uruchomienie:
    python zadanie3.py

Testy:
    python -m unittest -v zadanie3_test
"""

from __future__ import annotations

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 3
TASK_TITLE = "Iloczyn skalarny i kat"

VECTOR_A = (1, 2, 3)
VECTOR_B = (4, 5, 6)

TABLE_WIDTH = 70
DECIMAL_PLACES = 6

RELATIVE_TOLERANCE = 1e-10
ABSOLUTE_TOLERANCE = 1e-12


# ============================================================
# 2. WARTOSCI REFERENCYJNE
# ============================================================

EXPECTED_DOT_PRODUCT = 32.0

EXPECTED_NORM_A = 3.7416573867739413
EXPECTED_NORM_B = 8.774964387392123

EXPECTED_COSINE = 0.9746318461970762

EXPECTED_ANGLE_RADIANS = 0.2257261285527342
EXPECTED_ANGLE_DEGREES = 12.933154491899135


# ============================================================
# 3. NAGLOWEK PROGRAMU
# ============================================================

def print_header() -> None:
    """Wyswietla naglowek programu."""

    print("=" * TABLE_WIDTH)
    print("LEARNIT - DATA SCIENTIST")
    print(f"LEKCJA {LESSON_NUMBER} - ZADANIE {TASK_NUMBER}")
    print(TASK_TITLE.upper())
    print("=" * TABLE_WIDTH)

    print(f"NumPy: {np.__version__}")
    print(f"Wektor a: {list(VECTOR_A)}")
    print(f"Wektor b: {list(VECTOR_B)}")

    print()


# ============================================================
# 4. TWORZENIE WEKTOROW
# ============================================================

def create_vectors() -> tuple[np.ndarray, np.ndarray]:
    """Tworzy dwa niezalezne wektory zadania."""

    a = np.array(VECTOR_A, dtype=np.float64)
    b = np.array(VECTOR_B, dtype=np.float64)

    return a, b


# ============================================================
# 5. WALIDACJA POJEDYNCZEGO WEKTORA
# ============================================================

def validate_vector(vector: np.ndarray) -> None:
    """Sprawdza poprawnosc pojedynczego wektora."""

    if not isinstance(vector, np.ndarray):
        raise TypeError(
            "Wektor musi byc tablica NumPy."
        )

    if vector.ndim != 1:
        raise ValueError(
            "Wektor musi byc jednowymiarowy."
        )

    if vector.size == 0:
        raise ValueError(
            "Wektor nie moze byc pusty."
        )

    if vector.dtype.kind not in "iuf":
        raise TypeError(
            "Wektor musi zawierac liczby rzeczywiste."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Wektor musi zawierac skonczone wartosci."
        )


# ============================================================
# 6. WALIDACJA PARY WEKTOROW
# ============================================================

def validate_vector_pair(
    a: np.ndarray,
    b: np.ndarray
) -> None:
    """Sprawdza poprawnosc i zgodnosc dwoch wektorow."""

    validate_vector(a)
    validate_vector(b)

    if a.shape != b.shape:
        raise ValueError(
            "Wektory musza miec identyczne wymiary."
        )


# ============================================================
# 7. PRZYGOTOWANIE DANYCH DO OBLICZEN
# ============================================================

def to_float64(vector: np.ndarray) -> np.ndarray:
    """Tworzy niezalezna kopie wektora typu float64."""

    validate_vector(vector)

    with np.errstate(over="ignore", invalid="ignore"):
        result = vector.astype(np.float64, copy=True)

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Wartosci przekraczaja zakres typu float64."
        )

    return result


# ============================================================
# 8. ILOCZYN SKALARNY
# ============================================================

def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """Oblicza iloczyn skalarny za pomoca np.dot()."""

    validate_vector_pair(a, b)

    x = to_float64(a)
    y = to_float64(b)

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.dot(x, y))

    if not np.isfinite(result):
        raise ValueError(
            "Iloczyn skalarny przekracza zakres float64."
        )

    return result


def dot_product_operator(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Oblicza iloczyn skalarny za pomoca operatora @."""

    validate_vector_pair(a, b)

    x = to_float64(a)
    y = to_float64(b)

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(x @ y)

    if not np.isfinite(result):
        raise ValueError(
            "Iloczyn skalarny przekracza zakres float64."
        )

    return result


def dot_product_vectorized(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Oblicza iloczyn skalarny jako sume iloczynow."""

    validate_vector_pair(a, b)

    x = to_float64(a)
    y = to_float64(b)

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.sum(x * y))

    if not np.isfinite(result):
        raise ValueError(
            "Iloczyn skalarny przekracza zakres float64."
        )

    return result


# ============================================================
# 9. NORMY EUKLIDESOWE WEKTOROW
# ============================================================

def vector_norm(vector: np.ndarray) -> float:
    """Oblicza norme L2 za pomoca np.linalg.norm()."""

    x = to_float64(vector)

    scale = float(np.max(np.abs(x)))

    if scale == 0.0:
        return 0.0

    scaled = x / scale

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(scale * np.linalg.norm(scaled))

    if not np.isfinite(result):
        raise ValueError(
            "Norma wektora przekracza zakres float64."
        )

    return result


def vector_norm_manual(vector: np.ndarray) -> float:
    """Oblicza norme L2 jako pierwiastek sumy kwadratow."""

    x = to_float64(vector)

    scale = float(np.max(np.abs(x)))

    if scale == 0.0:
        return 0.0

    scaled = x / scale

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(
            scale * np.sqrt(np.sum(scaled ** 2))
        )

    if not np.isfinite(result):
        raise ValueError(
            "Norma wektora przekracza zakres float64."
        )

    return result


def vector_norm_dot(vector: np.ndarray) -> float:
    """Oblicza norme L2 za pomoca iloczynu skalarnego."""

    x = to_float64(vector)

    scale = float(np.max(np.abs(x)))

    if scale == 0.0:
        return 0.0

    scaled = x / scale

    with np.errstate(over="ignore", invalid="ignore"):
        result = float(
            scale * np.sqrt(np.dot(scaled, scaled))
        )

    if not np.isfinite(result):
        raise ValueError(
            "Norma wektora przekracza zakres float64."
        )

    return result


# ============================================================
# 10. WEKTORY JEDNOSTKOWE
# ============================================================

def unit_vector(vector: np.ndarray) -> np.ndarray:
    """Tworzy wektor jednostkowy o normie L2 rownej 1."""

    x = to_float64(vector)

    scale = float(np.max(np.abs(x)))

    if scale == 0.0:
        raise ValueError(
            "Wektor zerowy nie ma okreslonego kierunku."
        )

    scaled = x / scale

    norm = vector_norm(scaled)

    return scaled / norm


# ============================================================
# 11. COSINUS KATA
# ============================================================

def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Oblicza cosinus kata pomiedzy wektorami."""

    validate_vector_pair(a, b)

    unit_a = unit_vector(a)
    unit_b = unit_vector(b)

    cosine = dot_product(unit_a, unit_b)

    return float(np.clip(cosine, -1.0, 1.0))


# ============================================================
# 12. KAT W RADIANACH I STOPNIACH
# ============================================================

def angle_radians(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Oblicza kat pomiedzy wektorami w radianach."""

    cosine = cosine_similarity(a, b)

    return float(np.arccos(cosine))


def angle_degrees(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Oblicza kat pomiedzy wektorami w stopniach."""

    radians = angle_radians(a, b)

    return float(np.degrees(radians))


# ============================================================
# 13. KLASYFIKACJA KATA
# ============================================================

def classify_angle(degrees: float) -> str:
    """Klasyfikuje kat na podstawie wartosci w stopniach."""

    if isinstance(degrees, (bool, np.bool_)):
        raise TypeError("Kat musi byc liczba rzeczywista.")

    if not isinstance(
        degrees,
        (int, float, np.integer, np.floating)
    ):
        raise TypeError("Kat musi byc liczba rzeczywista.")

    if not np.isfinite(degrees):
        raise ValueError("Kat musi byc liczba skonczona.")

    if not 0 <= degrees <= 180:
        raise ValueError("Kat musi nalezec do [0, 180].")

    tolerance = 1e-5

    if np.isclose(degrees, 0, rtol=0, atol=tolerance):
        return "zerowy"

    if np.isclose(degrees, 90, rtol=0, atol=tolerance):
        return "prosty"

    if np.isclose(degrees, 180, rtol=0, atol=tolerance):
        return "polpelny"

    if degrees < 90:
        return "ostry"

    return "rozwarty"


# ============================================================
# 14. PREZENTACJA WYNIKOW
# ============================================================

def print_results(
    a: np.ndarray,
    b: np.ndarray
) -> str:
    """Wyswietla tabele wynikow obliczen."""

    validate_vector_pair(a, b)

    dot = dot_product(a, b)
    dot_operator = dot_product_operator(a, b)
    dot_vectorized = dot_product_vectorized(a, b)

    norm_a = vector_norm(a)
    norm_b = vector_norm(b)

    cosine = cosine_similarity(a, b)
    radians = angle_radians(a, b)
    degrees = angle_degrees(a, b)

    classification = classify_angle(degrees)

    rows = [
        ("Iloczyn skalarny np.dot()", dot),
        ("Iloczyn skalarny @", dot_operator),
        ("Iloczyn skalarny np.sum()", dot_vectorized),
        ("Norma wektora a", norm_a),
        ("Norma wektora b", norm_b),
        ("Cosinus kata", cosine),
        ("Kat w radianach", radians),
        ("Kat w stopniach", degrees),
    ]

    lines = [
        "=" * TABLE_WIDTH,
        "WYNIKI OBLICZEN",
        "=" * TABLE_WIDTH,
        f"Wektor a: {a}",
        f"Wektor b: {b}",
        "",
        f"{'Parametr':<45}{'Wynik':>25}",
        "-" * TABLE_WIDTH,
    ]

    for name, value in rows:
        lines.append(
            f"{name:<45}"
            f"{value:>25.{DECIMAL_PLACES}f}"
        )

    lines.extend([
        "-" * TABLE_WIDTH,
        f"{'Rodzaj kata':<45}{classification:>25}",
        "=" * TABLE_WIDTH,
    ])

    result = "\n".join(lines)

    print(result)

    return result


# ============================================================
# 15. GLOWNA FUNKCJA PROGRAMU
# ============================================================

def main() -> int:
    """Uruchamia kompletne zadanie i weryfikuje wyniki."""

    print_header()

    a, b = create_vectors()

    print_results(a, b)

    checks = [
        (
            "Iloczyn skalarny np.dot()",
            dot_product(a, b),
            EXPECTED_DOT_PRODUCT
        ),
        (
            "Iloczyn skalarny @",
            dot_product_operator(a, b),
            EXPECTED_DOT_PRODUCT
        ),
        (
            "Iloczyn skalarny np.sum()",
            dot_product_vectorized(a, b),
            EXPECTED_DOT_PRODUCT
        ),
        (
            "Norma wektora a",
            vector_norm(a),
            EXPECTED_NORM_A
        ),
        (
            "Norma wektora b",
            vector_norm(b),
            EXPECTED_NORM_B
        ),
        (
            "Cosinus kata",
            cosine_similarity(a, b),
            EXPECTED_COSINE
        ),
        (
            "Kat w radianach",
            angle_radians(a, b),
            EXPECTED_ANGLE_RADIANS
        ),
        (
            "Kat w stopniach",
            angle_degrees(a, b),
            EXPECTED_ANGLE_DEGREES
        ),
    ]

    print()
    print("=" * TABLE_WIDTH)
    print("WERYFIKACJA POPRAWNOSCI WYNIKOW")
    print("=" * TABLE_WIDTH)

    passed = 0

    for name, actual, expected in checks:

        success = bool(
            np.isclose(
                actual,
                expected,
                rtol=RELATIVE_TOLERANCE,
                atol=ABSOLUTE_TOLERANCE
            )
        )

        status = "PASS" if success else "FAIL"

        print(f"{name:<55}{status:>15}")

        passed += int(success)

    classification_ok = (
        classify_angle(angle_degrees(a, b)) == "ostry"
    )

    status = "PASS" if classification_ok else "FAIL"

    print(f"{'Klasyfikacja kata':<55}{status:>15}")

    passed += int(classification_ok)

    total = len(checks) + 1

    print("-" * TABLE_WIDTH)
    print(f"Kontrole zakonczone pomyslnie: {passed}/{total}")

    if passed == total:
        print("STATUS KONCOWY: PASS")
        print("ZADANIE 3 - ZAKONCZONE POMYSLNIE")
        print("=" * TABLE_WIDTH)
        return 0

    print("STATUS KONCOWY: FAIL")
    print("=" * TABLE_WIDTH)

    return 1


# ============================================================
# 16. PUNKT WEJSCIA PROGRAMU
# ============================================================

if __name__ == "__main__":
    raise SystemExit(main())
