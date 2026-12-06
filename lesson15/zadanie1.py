"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS

Zadanie 1 - Tworzenie i rysowanie wektorow 2D

Cele:
    1. Tworzenie wektorow za pomoca NumPy.
    2. Dodawanie i odejmowanie wektorow.
    3. Obliczanie normy L2.
    4. Wizualizacja wektorow na siatce ASCII.
    5. Prezentacja wynikow w tabeli.
"""

from __future__ import annotations

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 1

TASK_TITLE = "Tworzenie i rysowanie wektorow 2D"

TABLE_WIDTH = 70
DECIMAL_PLACES = 4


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
    print()


# ============================================================
# 3. TWORZENIE WEKTOROW
# ============================================================

def create_vectors() -> tuple[np.ndarray, np.ndarray]:
    """Tworzy dwa wektory dwuwymiarowe."""

    v1 = np.array([3, 4])
    v2 = np.array([1, 2])

    return v1, v2


# ============================================================
# 4. OPERACJE NA WEKTORACH
# ============================================================

def calculate_vector_operations(
    v1: np.ndarray,
    v2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Oblicza sume i roznice dwoch wektorow 2D."""

    if not isinstance(v1, np.ndarray):
        raise TypeError("v1 musi byc tablica NumPy.")

    if not isinstance(v2, np.ndarray):
        raise TypeError("v2 musi byc tablica NumPy.")

    if v1.shape != (2,) or v2.shape != (2,):
        raise ValueError("Oba wektory musza miec ksztalt (2,).")

    suma = v1 + v2
    roznica = v1 - v2

    return suma, roznica


# ============================================================
# 5. OBLICZANIE NORMY L2
# ============================================================

def calculate_l2_norm(vector: np.ndarray) -> float:
    """Oblicza norme euklidesowa wektora 2D."""

    if not isinstance(vector, np.ndarray):
        raise TypeError("Wektor musi byc tablica NumPy.")

    if vector.shape != (2,):
        raise ValueError("Wektor musi miec ksztalt (2,).")

    if vector.dtype.kind not in "iuf":
        raise TypeError("Wektor musi zawierac liczby rzeczywiste.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Wektor musi zawierac skonczone wartosci.")

    return float(np.linalg.norm(vector))


def calculate_vector_norms(
    v1: np.ndarray,
    v2: np.ndarray,
    suma: np.ndarray,
    roznica: np.ndarray
) -> dict[str, float]:
    """Oblicza normy L2 wszystkich czterech wektorow."""

    return {
        "v1": calculate_l2_norm(v1),
        "v2": calculate_l2_norm(v2),
        "suma": calculate_l2_norm(suma),
        "roznica": calculate_l2_norm(roznica)
    }


# ============================================================
# 6. WIZUALIZACJA WEKTOROW ASCII
# ============================================================

VECTOR_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_GRID_SPAN = 40


def narysuj_wektory_2d(
    *vectors: np.ndarray,
    labels: list[str] | None = None
) -> str:
    """Rysuje wektory 2D na wspolnej siatce ASCII."""

    if not vectors:
        raise ValueError("Podaj co najmniej jeden wektor.")

    if len(vectors) > len(VECTOR_SYMBOLS):
        raise ValueError("Maksymalnie 26 wektorow.")

    if labels is None:
        labels = [
            f"v{i + 1}"
            for i in range(len(vectors))
        ]

    if len(labels) != len(vectors):
        raise ValueError(
            "Liczba etykiet musi odpowiadac liczbie wektorow."
        )

    # Walidacja wektorow.

    for vector in vectors:

        calculate_l2_norm(vector)

        if not np.all(vector == np.rint(vector)):
            raise ValueError(
                "Siatka ASCII wymaga calkowitych wspolrzednych."
            )

    # Wyznaczenie granic ukladu wspolrzednych.

    x_values = [0] + [int(v[0]) for v in vectors]
    y_values = [0] + [int(v[1]) for v in vectors]

    x_min = min(x_values) - 1
    x_max = max(x_values) + 1

    y_min = min(y_values) - 1
    y_max = max(y_values) + 1

    width = x_max - x_min + 1
    height = y_max - y_min + 1

    if width > MAX_GRID_SPAN or height > MAX_GRID_SPAN:
        raise ValueError("Przekroczono maksymalny rozmiar siatki.")

    # Utworzenie pustej siatki.

    grid = np.full(
        (height, width),
        ".",
        dtype="<U1"
    )

    origin_row = y_max
    origin_col = -x_min

    # Rysowanie osi X i Y.

    grid[origin_row, :] = "-"
    grid[:, origin_col] = "|"

    # Slowniki punktow i koncow wektorow.

    paths = {}
    endpoints = {}

    for index, vector in enumerate(vectors):

        symbol = VECTOR_SYMBOLS[index]

        x = int(vector[0])
        y = int(vector[1])

        steps = max(abs(x), abs(y), 1)

        xs = np.rint(
            np.linspace(0, x, steps + 1)
        ).astype(int)

        ys = np.rint(
            np.linspace(0, y, steps + 1)
        ).astype(int)

        for px, py in zip(xs, ys):

            point = (int(px), int(py))

            if point == (0, 0):
                continue

            paths.setdefault(point, set()).add(symbol)

        endpoints.setdefault((x, y), set()).add(symbol)

    # Rysowanie odcinkow wektorow.

    for (x, y), symbols in paths.items():

        row = y_max - y
        col = x - x_min

        grid[row, col] = (
            next(iter(symbols)).lower()
            if len(symbols) == 1
            else "*"
        )

    # Oznaczenie koncow wektorow.

    for (x, y), symbols in endpoints.items():

        if (x, y) == (0, 0):
            continue

        row = y_max - y
        col = x - x_min

        grid[row, col] = (
            next(iter(symbols))
            if len(symbols) == 1
            else "*"
        )

    # Oznaczenie poczatku ukladu.

    grid[origin_row, origin_col] = "O"

    # Przygotowanie tekstowej reprezentacji.

    lines = [
        "WIZUALIZACJA WEKTOROW 2D - ASCII",
        "",
        " Y"
    ]

    for row_index, row in enumerate(grid):

        y = y_max - row_index

        cells = "".join(
            f"{cell:>3}"
            for cell in row
        )

        lines.append(f"{y:>3} {cells}")

    x_axis = "".join(
        f"{x:>3}"
        for x in range(x_min, x_max + 1)
    )

    lines.append("    " + x_axis + "  X")

    # Legenda.

    lines.extend(["", "LEGENDA:"])

    for index, (vector, label) in enumerate(
        zip(vectors, labels)
    ):

        symbol = VECTOR_SYMBOLS[index]

        x = int(vector[0])
        y = int(vector[1])

        lines.append(
            f"{symbol} - {label}: [{x}, {y}]"
        )

    lines.extend([
        "",
        "O - poczatek ukladu wspolrzednych",
        "* - nakladajace sie wektory",
        "Male litery - przebieg wektorow",
        "Wielkie litery - konce wektorow"
    ])

    result = "\n".join(lines)

    print(result)

    return result


# ============================================================
# 7. TABELA WYNIKOW
# ============================================================

def print_results_table(
    v1: np.ndarray,
    v2: np.ndarray,
    suma: np.ndarray,
    roznica: np.ndarray
) -> str:
    """Wyswietla tabele wspolrzednych i norm L2."""

    vectors = [
        ("v1", v1),
        ("v2", v2),
        ("Suma", suma),
        ("Roznica", roznica)
    ]

    separator = "-" * TABLE_WIDTH

    lines = [
        "=" * TABLE_WIDTH,
        "PODSUMOWANIE OPERACJI NA WEKTORACH 2D",
        "=" * TABLE_WIDTH,
        (
            f"{'Wektor':<16}"
            f"{'X':>16}"
            f"{'Y':>16}"
            f"{'Norma L2':>22}"
        ),
        separator
    ]

    for name, vector in vectors:

        norm = calculate_l2_norm(vector)

        x = vector[0]
        y = vector[1]

        lines.append(
            f"{name:<16}"
            f"{x:>16g}"
            f"{y:>16g}"
            f"{norm:>22.{DECIMAL_PLACES}f}"
        )

    lines.append(separator)

    result = "\n".join(lines)

    print(result)

    return result


# ============================================================
# 8. GLOWNA FUNKCJA PROGRAMU
# ============================================================

def main() -> None:
    """Uruchamia kompletne zadanie dotyczace wektorow 2D."""

    print_header()

    # 1. Tworzenie wektorow.

    v1, v2 = create_vectors()

    print("1. WEKTORY WEJSCIOWE")
    print("-" * TABLE_WIDTH)

    print(f"v1 = {v1}")
    print(f"v2 = {v2}")
    print()

    # 2. Operacje na wektorach.

    suma, roznica = calculate_vector_operations(
        v1, v2
    )

    print("2. OPERACJE NA WEKTORACH")
    print("-" * TABLE_WIDTH)

    print(f"v1 + v2 = {suma}")
    print(f"v1 - v2 = {roznica}")
    print()

    # 3. Obliczanie norm L2.

    norms = calculate_vector_norms(
        v1, v2, suma, roznica
    )

    print("3. NORMY L2")
    print("-" * TABLE_WIDTH)

    for name, value in norms.items():
        print(
            f"{name:<12}: "
            f"{value:.{DECIMAL_PLACES}f}"
        )

    print()

    # 4. Wizualizacja ASCII.

    print("4. WIZUALIZACJA WEKTOROW")
    print("-" * TABLE_WIDTH)

    narysuj_wektory_2d(
        v1,
        v2,
        suma,
        roznica,
        labels=["v1", "v2", "suma", "roznica"]
    )

    print()

    # 5. Tabela wynikow.

    print("5. TABELA WYNIKOW")
    print()

    print_results_table(
        v1, v2, suma, roznica
    )

    print()
    print("=" * TABLE_WIDTH)
    print("ZADANIE 1 - ZAKONCZONE POMYSLNIE")
    print("=" * TABLE_WIDTH)


# ============================================================
# 9. URUCHOMIENIE PROGRAMU
# ============================================================

if __name__ == "__main__":
    main()
