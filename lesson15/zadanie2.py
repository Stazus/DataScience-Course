"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS

Zadanie 2 - Normalizacja Min-Max wektorow

Cele:
    1. Generowanie syntetycznego datasetu kwiatow.
    2. Wybor cechy petal_length.
    3. Obliczanie minimum i maksimum wektora.
    4. Normalizacja Min-Max do przedzialu [0, 1].
    5. Porownanie wartosci przed i po normalizacji.
    6. Weryfikacja poprawnosci normalizacji.

Wzor:
    x_normalized = (x - x_min) / (x_max - x_min)
"""

from __future__ import annotations

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 2

TASK_TITLE = "Normalizacja Min-Max wektorow"

RANDOM_SEED = 42

FEATURE_INDEX = 2
FEATURE_NAME = "petal_length"

N_PREVIEW = 10

TABLE_WIDTH = 70
DECIMAL_PLACES = 6


# ============================================================
# 2. INFORMACJE O PROGRAMIE
# ============================================================

def print_header() -> None:
    """Wyswietla naglowek programu."""

    print("=" * TABLE_WIDTH)
    print("LEARNIT - DATA SCIENTIST")
    print(f"LEKCJA {LESSON_NUMBER} - ZADANIE {TASK_NUMBER}")
    print(TASK_TITLE.upper())
    print("=" * TABLE_WIDTH)
    print(f"NumPy: {np.__version__}")
    print(f"Seed: {RANDOM_SEED}")
    print(f"Cecha: {FEATURE_NAME}")
    print(f"Indeks cechy: {FEATURE_INDEX}")
    print()


# ============================================================
# 3. GENEROWANIE SYNTETYCZNEGO DATASETU KWIATOW
# ============================================================

def make_synthetic_flowers(
    seed: int = 42
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Generuje syntetyczny dataset kwiatow (150 x 4).

    Implementacja zgodna z sekcja 5 materialow kursu.

    Parametry:
        seed: ziarno generatora liczb losowych.

    Zwraca:
        X: macierz cech o ksztalcie (150, 4).
        y: wektor etykiet o ksztalcie (150,).
        feature_names: nazwy czterech cech.
        target_names: nazwy trzech gatunkow.
    """

    rng = np.random.default_rng(seed)

    n_per_class = 50

    centers = np.array([
        [5.0, 3.4, 1.5, 0.2],
        [5.9, 2.8, 4.3, 1.3],
        [6.6, 3.0, 5.6, 2.0],
    ])

    stds = np.array([
        0.35, 0.35, 0.45, 0.25
    ])

    X_list, y_list = [], []

    for i, center in enumerate(centers):

        X_list.append(
            rng.normal(
                loc=center,
                scale=stds,
                size=(n_per_class, 4)
            )
        )

        y_list.append(
            np.full(n_per_class, i)
        )

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    feature_names = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ]

    target_names = ["A", "B", "C"]

    return X, y, feature_names, target_names


# ============================================================
# 4. WALIDACJA WEKTORA
# ============================================================

def validate_vector(vector: np.ndarray) -> None:
    """Sprawdza poprawnosc jednowymiarowego wektora."""

    if not isinstance(vector, np.ndarray):
        raise TypeError("Wektor musi byc tablica NumPy.")

    if vector.ndim != 1:
        raise ValueError("Wektor musi byc jednowymiarowy.")

    if vector.size == 0:
        raise ValueError("Wektor nie moze byc pusty.")

    if vector.dtype.kind not in "iuf":
        raise TypeError(
            "Wektor musi zawierac liczby rzeczywiste."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Wektor musi zawierac skonczone wartosci."
        )


# ============================================================
# 5. WYBOR CECHY PETAL_LENGTH
# ============================================================

def extract_petal_length(
    X: np.ndarray
) -> np.ndarray:
    """Wyodrebnia ceche petal_length z macierzy X."""

    if not isinstance(X, np.ndarray):
        raise TypeError("X musi byc tablica NumPy.")

    if X.ndim != 2:
        raise ValueError("X musi byc macierza dwuwymiarowa.")

    if X.shape[1] <= FEATURE_INDEX:
        raise ValueError(
            "Macierz X nie zawiera cechy petal_length."
        )

    x = X[:, 2].copy()

    validate_vector(x)

    return x


# ============================================================
# 6. OBLICZANIE MINIMUM I MAKSIMUM
# ============================================================

def calculate_min_max(
    vector: np.ndarray
) -> tuple[float, float]:
    """Oblicza minimum i maksimum wektora."""

    validate_vector(vector)

    x_min = float(np.min(vector))
    x_max = float(np.max(vector))

    return x_min, x_max


# ============================================================
# 7. NORMALIZACJA MIN-MAX
# ============================================================

def min_max_normalize(
    vector: np.ndarray
) -> np.ndarray:
    """
    Normalizuje wektor do przedzialu [0, 1].

    Wzor:
        (x - x_min) / (x_max - x_min)

    Dla wektora stalego zwraca wektor zerowy.
    Nie modyfikuje danych wejsciowych.
    """

    validate_vector(vector)

    x = vector.astype(np.float64, copy=True)

    x_min, x_max = calculate_min_max(x)

    x_range = x_max - x_min

    if x_range == 0:
        return np.zeros_like(x)

    if not np.isfinite(x_range):
        raise ValueError(
            "Rozstep przekracza zakres typu float64."
        )

    normalized = (x - x_min) / x_range

    return normalized


# ============================================================
# 8. TABELA POROWNAWCZA
# ============================================================

def print_comparison_table(
    original: np.ndarray,
    normalized: np.ndarray,
    n: int = N_PREVIEW
) -> str:
    """Wyswietla wartosci przed i po normalizacji."""

    validate_vector(original)
    validate_vector(normalized)

    if original.shape != normalized.shape:
        raise ValueError(
            "Wektory musza miec identyczny ksztalt."
        )

    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n musi byc liczba calkowita.")

    if n <= 0:
        raise ValueError("n musi byc dodatnie.")

    limit = min(n, original.size)

    lines = [
        "=" * TABLE_WIDTH,
        "POROWNANIE WARTOSCI PRZED I PO NORMALIZACJI",
        "=" * TABLE_WIDTH,
        (
            f"{'Indeks':>10}"
            f"{'Przed normalizacja':>30}"
            f"{'Po normalizacji':>30}"
        ),
        "-" * TABLE_WIDTH
    ]

    for index in range(limit):

        lines.append(
            f"{index:>10}"
            f"{original[index]:>30.{DECIMAL_PLACES}f}"
            f"{normalized[index]:>30.{DECIMAL_PLACES}f}"
        )

    lines.extend([
        "-" * TABLE_WIDTH,
        f"Wyswietlono {limit} z {original.size} obserwacji.",
        "=" * TABLE_WIDTH
    ])

    result = "\n".join(lines)

    print(result)

    return result


# ============================================================
# 9. TABELA STATYSTYK
# ============================================================

def print_statistics_table(
    original: np.ndarray,
    normalized: np.ndarray
) -> str:
    """Porownuje statystyki obu wektorow."""

    validate_vector(original)
    validate_vector(normalized)

    if original.shape != normalized.shape:
        raise ValueError(
            "Wektory musza miec identyczny ksztalt."
        )

    statistics = [
        ("Minimum", np.min),
        ("Maksimum", np.max),
        ("Rozstep", np.ptp),
        ("Srednia", np.mean),
        ("Mediana", np.median),
        ("Odch. standardowe", np.std)
    ]

    lines = [
        "=" * TABLE_WIDTH,
        "POROWNANIE STATYSTYK",
        "=" * TABLE_WIDTH,
        (
            f"{'Parametr':<24}"
            f"{'Przed':>23}"
            f"{'Po':>23}"
        ),
        "-" * TABLE_WIDTH
    ]

    for name, function in statistics:

        before = function(original)
        after = function(normalized)

        lines.append(
            f"{name:<24}"
            f"{before:>23.{DECIMAL_PLACES}f}"
            f"{after:>23.{DECIMAL_PLACES}f}"
        )

    lines.append(
        f"{'Liczba obserwacji':<24}"
        f"{original.size:>23}"
        f"{normalized.size:>23}"
    )

    lines.append("=" * TABLE_WIDTH)

    result = "\n".join(lines)

    print(result)

    return result


# ============================================================
# 10. WERYFIKACJA NORMALIZACJI
# ============================================================

def verify_normalization(
    original: np.ndarray,
    normalized: np.ndarray
) -> dict[str, bool]:
    """Sprawdza poprawnosc wynikow normalizacji."""

    validate_vector(original)
    validate_vector(normalized)

    if original.shape != normalized.shape:
        raise ValueError(
            "Wektory musza miec identyczny ksztalt."
        )

    expected = min_max_normalize(original)

    is_constant = bool(
        np.all(original == original[0])
    )

    expected_max = 0.0 if is_constant else 1.0

    return {
        "Zachowanie ksztaltu": bool(
            original.shape == normalized.shape
        ),

        "Zachowanie liczby obserwacji": bool(
            original.size == normalized.size
        ),

        "Minimum wynosi 0": bool(
            normalized.min() == 0.0
        ),

        "Poprawne maksimum": bool(
            normalized.max() == expected_max
        ),

        "Wszystkie wartosci w [0, 1]": bool(
            np.all(
                (normalized >= 0)
                & (normalized <= 1)
            )
        ),

        "Zgodnosc ze wzorem Min-Max": bool(
            np.allclose(
                normalized,
                expected,
                rtol=1e-10,
                atol=1e-12
            )
        ),

        "Zachowanie kolejnosci wartosci": bool(
            np.all(
                np.diff(
                    normalized[
                        np.argsort(original)
                    ]
                ) >= 0
            )
        ),

        "Wartosci skonczone": bool(
            np.all(np.isfinite(normalized))
        )
    }


# ============================================================
# 11. GLOWNA FUNKCJA PROGRAMU
# ============================================================

def main() -> int:
    """Uruchamia kompletne rozwiazanie zadania 2."""

    print_header()

    # --------------------------------------------------------
    # Generowanie syntetycznego datasetu
    # --------------------------------------------------------

    X, y, feature_names, target_names = (
        make_synthetic_flowers(seed=RANDOM_SEED)
    )

    print("=" * TABLE_WIDTH)
    print("INFORMACJE O DATASECIE")
    print("=" * TABLE_WIDTH)

    print(f"Ksztalt macierzy X: {X.shape}")
    print(f"Ksztalt wektora y: {y.shape}")
    print(f"Liczba obserwacji: {X.shape[0]}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Liczba gatunkow: {len(target_names)}")
    print(f"Cechy: {', '.join(feature_names)}")
    print(f"Gatunki: {', '.join(target_names)}")

    print()

    for index, name in enumerate(target_names):
        count = np.count_nonzero(y == index)

        print(
            f"Gatunek {name}: "
            f"{count} obserwacji"
        )

    print()

    # --------------------------------------------------------
    # Wybor cechy petal_length
    # --------------------------------------------------------

    x = extract_petal_length(X)

    x_original = x.copy()

    x_min, x_max = calculate_min_max(x)

    print("=" * TABLE_WIDTH)
    print("ANALIZA WYBRANEJ CECHY")
    print("=" * TABLE_WIDTH)

    print(f"Nazwa cechy: {feature_names[FEATURE_INDEX]}")
    print(f"Indeks kolumny: {FEATURE_INDEX}")
    print(f"Ksztalt wektora: {x.shape}")
    print(f"Typ danych: {x.dtype}")
    print(f"Minimum: {x_min:.6f}")
    print(f"Maksimum: {x_max:.6f}")
    print(f"Rozstep: {x_max - x_min:.6f}")

    print()

    # --------------------------------------------------------
    # Normalizacja Min-Max
    # --------------------------------------------------------

    normalized = min_max_normalize(x)

    print("=" * TABLE_WIDTH)
    print("NORMALIZACJA MIN-MAX")
    print("=" * TABLE_WIDTH)

    print("Wzor:")
    print("x_normalized = (x - x_min) / (x_max - x_min)")

    print()
    print("Przyklad dla pierwszej obserwacji:")

    print(
        f"({x[0]:.6f} - {x_min:.6f})"
        f" / ({x_max:.6f} - {x_min:.6f})"
        f" = {normalized[0]:.6f}"
    )

    print()

    # --------------------------------------------------------
    # Prezentacja wynikow
    # --------------------------------------------------------

    print_comparison_table(
        x,
        normalized,
        n=N_PREVIEW
    )

    print()

    print_statistics_table(x, normalized)

    print()

    # --------------------------------------------------------
    # Wartosci skrajne
    # --------------------------------------------------------

    min_index = int(np.argmin(x))
    max_index = int(np.argmax(x))

    print("=" * TABLE_WIDTH)
    print("TRANSFORMACJA WARTOSCI SKRAJNYCH")
    print("=" * TABLE_WIDTH)

    print(
        f"Minimum, indeks {min_index}: "
        f"{x[min_index]:.6f} -> "
        f"{normalized[min_index]:.6f}"
    )

    print(
        f"Maksimum, indeks {max_index}: "
        f"{x[max_index]:.6f} -> "
        f"{normalized[max_index]:.6f}"
    )

    print()

    # --------------------------------------------------------
    # Weryfikacja poprawnosci
    # --------------------------------------------------------

    checks = verify_normalization(x, normalized)

    checks["Brak zmiany danych wejsciowych"] = bool(
        np.array_equal(x, x_original)
    )

    checks["Niezalezna tablica wynikowa"] = bool(
        not np.shares_memory(x, normalized)
    )

    print("=" * TABLE_WIDTH)
    print("WERYFIKACJA NORMALIZACJI")
    print("=" * TABLE_WIDTH)

    for name, status in checks.items():
        print(f"{name}: {'PASS' if status else 'FAIL'}")

    passed = sum(checks.values())
    total = len(checks)

    success = all(checks.values())

    print("=" * TABLE_WIDTH)
    print(f"Kontrole zakonczone pomyslnie: {passed}/{total}")
    print(f"STATUS KONCOWY: {'PASS' if success else 'FAIL'}")
    print("=" * TABLE_WIDTH)

    print()

    # --------------------------------------------------------
    # Podsumowanie
    # --------------------------------------------------------

    print("PODSUMOWANIE ZADANIA")
    print("-" * TABLE_WIDTH)

    if success:
        print("Normalizacja Min-Max wykonana poprawnie.")
        print(f"Przetworzono {normalized.size} obserwacji.")
        print("Wszystkie wartosci naleza do przedzialu [0, 1].")
        print(f"Minimum: {normalized.min():.6f}")
        print(f"Maksimum: {normalized.max():.6f}")
    else:
        print("Weryfikacja wykryla niepoprawne wyniki.")

    print("=" * TABLE_WIDTH)

    return 0 if success else 1


# ============================================================
# 12. URUCHOMIENIE PROGRAMU
# ============================================================

if __name__ == "__main__":
    raise SystemExit(main())
