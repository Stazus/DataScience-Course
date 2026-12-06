"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS
Zadanie 4 - Transpozycja i reshape

Cel zadania:
    - utworzenie macierzy 3x4 z liczbami od 1 do 12,
    - wykonanie transpozycji macierzy,
    - przeksztalcenie macierzy do ksztaltu 2x6,
    - przeksztalcenie macierzy do ksztaltu 6x2,
    - wyswietlenie wszystkich czterech macierzy,
    - sprawdzenie wymiarow i zachowania elementow.

Wykorzystywana biblioteka:
    NumPy.

Operacje:
    np.arange()
    ndarray.reshape()
    ndarray.T
    ndarray.shape
    ndarray.size
    np.array_equal()
    np.shares_memory()
"""

from __future__ import annotations

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 4
TASK_TITLE = "Transpozycja i reshape"

TABLE_WIDTH = 70

START_VALUE = 1
STOP_VALUE = 13

ORIGINAL_SHAPE = (3, 4)
TRANSPOSED_SHAPE = (4, 3)
RESHAPE_2X6 = (2, 6)
RESHAPE_6X2 = (6, 2)

EXPECTED_SIZE = 12
EXPECTED_SUM = 78

MATRIX_DTYPE = np.int64

EXPECTED_VALUES = tuple(range(START_VALUE, STOP_VALUE))

EXPECTED_ORIGINAL = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
)

EXPECTED_TRANSPOSED = (
    (1, 5, 9),
    (2, 6, 10),
    (3, 7, 11),
    (4, 8, 12),
)

EXPECTED_RESHAPE_2X6 = (
    (1, 2, 3, 4, 5, 6),
    (7, 8, 9, 10, 11, 12),
)

EXPECTED_RESHAPE_6X2 = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
)


# ============================================================
# 2. NAGLOWEK PROGRAMU
# ============================================================

def print_header() -> None:
    """Wyswietla informacje o lekcji i zadaniu."""

    print("=" * TABLE_WIDTH)
    print("LEARNIT - DATA SCIENTIST")
    print(f"LEKCJA {LESSON_NUMBER} - ZADANIE {TASK_NUMBER}")
    print(TASK_TITLE.upper())
    print("=" * TABLE_WIDTH)

    print(f"NumPy: {np.__version__}")
    print(f"Zakres wartosci: {START_VALUE}-{STOP_VALUE - 1}")
    print(f"Ksztalt oryginalny: {ORIGINAL_SHAPE}")
    print(f"Liczba elementow: {EXPECTED_SIZE}")

    print()


# ============================================================
# 3. TWORZENIE MACIERZY
# ============================================================

def create_matrix() -> np.ndarray:
    """Tworzy macierz 3x4 z liczbami od 1 do 12."""

    matrix = np.arange(
        START_VALUE,
        STOP_VALUE,
        dtype=MATRIX_DTYPE
    ).reshape(ORIGINAL_SHAPE)

    return matrix


# ============================================================
# 4. WALIDACJA MACIERZY
# ============================================================

def validate_matrix(matrix: np.ndarray) -> None:
    """Sprawdza poprawnosc dwuwymiarowej macierzy numerycznej."""

    if not isinstance(matrix, np.ndarray):
        raise TypeError(
            "Macierz musi byc tablica NumPy."
        )

    if matrix.ndim != 2:
        raise ValueError(
            "Macierz musi byc dwuwymiarowa."
        )

    if matrix.size == 0:
        raise ValueError(
            "Macierz nie moze byc pusta."
        )

    if matrix.dtype.kind not in "iuf":
        raise TypeError(
            "Macierz musi zawierac liczby rzeczywiste."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Macierz musi zawierac skonczone wartosci."
        )


# ============================================================
# 5. WALIDACJA KSZTALTU
# ============================================================

def validate_shape(
    shape: tuple[int, int],
    size: int
) -> None:
    """Sprawdza docelowy ksztalt i liczbe elementow."""

    if not isinstance(shape, tuple):
        raise TypeError(
            "Ksztalt musi byc krotka."
        )

    if len(shape) != 2:
        raise ValueError(
            "Ksztalt musi zawierac dwa wymiary."
        )

    for dimension in shape:

        if isinstance(dimension, (bool, np.bool_)):
            raise TypeError(
                "Wymiary musza byc liczbami calkowitymi."
            )

        if not isinstance(dimension, (int, np.integer)):
            raise TypeError(
                "Wymiary musza byc liczbami calkowitymi."
            )

        if dimension <= 0:
            raise ValueError(
                "Wymiary musza byc dodatnie."
            )

    if isinstance(size, (bool, np.bool_)):
        raise TypeError(
            "Liczba elementow musi byc liczba calkowita."
        )

    if not isinstance(size, (int, np.integer)):
        raise TypeError(
            "Liczba elementow musi byc liczba calkowita."
        )

    if size <= 0:
        raise ValueError(
            "Liczba elementow musi byc dodatnia."
        )

    rows, columns = map(int, shape)

    if rows * columns != int(size):
        raise ValueError(
            "Nowy ksztalt musi zachowac liczbe elementow."
        )


# ============================================================
# 6. INFORMACJE O MACIERZY
# ============================================================

def matrix_info(matrix: np.ndarray) -> dict:
    """Zwraca informacje o strukturze macierzy."""

    validate_matrix(matrix)

    return {
        "shape": matrix.shape,
        "ndim": matrix.ndim,
        "size": matrix.size,
        "dtype": str(matrix.dtype),
        "rows": matrix.shape[0],
        "columns": matrix.shape[1],
        "itemsize": matrix.itemsize,
        "nbytes": matrix.nbytes,
        "strides": matrix.strides,
        "c_contiguous": bool(
            matrix.flags.c_contiguous
        ),
        "f_contiguous": bool(
            matrix.flags.f_contiguous
        ),
        "writeable": bool(
            matrix.flags.writeable
        ),
    }


# ============================================================
# 7. TRANSPOZYCJA MACIERZY
# ============================================================

def transpose_matrix(matrix: np.ndarray) -> np.ndarray:
    """Wykonuje transpozycje za pomoca atrybutu T."""

    validate_matrix(matrix)

    return matrix.T


def transpose_numpy(matrix: np.ndarray) -> np.ndarray:
    """Wykonuje transpozycje za pomoca np.transpose()."""

    validate_matrix(matrix)

    return np.transpose(matrix)


def transpose_manual(matrix: np.ndarray) -> np.ndarray:
    """Wykonuje transpozycje przez zamiane indeksow."""

    validate_matrix(matrix)

    rows, columns = matrix.shape

    result = np.empty(
        (columns, rows),
        dtype=matrix.dtype
    )

    for i in range(rows):
        for j in range(columns):
            result[j, i] = matrix[i, j]

    return result


# ============================================================
# 8. ZMIANA KSZTALTU MACIERZY - RESHAPE
# ============================================================

def reshape_matrix(
    matrix: np.ndarray,
    shape: tuple[int, int]
) -> np.ndarray:
    """Zmienia ksztalt za pomoca ndarray.reshape()."""

    validate_matrix(matrix)
    validate_shape(shape, matrix.size)

    return matrix.reshape(shape, order="C")


def reshape_numpy(
    matrix: np.ndarray,
    shape: tuple[int, int]
) -> np.ndarray:
    """Zmienia ksztalt za pomoca np.reshape()."""

    validate_matrix(matrix)
    validate_shape(shape, matrix.size)

    return np.reshape(matrix, shape, order="C")


def reshape_manual(
    matrix: np.ndarray,
    shape: tuple[int, int]
) -> np.ndarray:
    """Zmienia ksztalt przez reczne przeliczenie indeksow."""

    validate_matrix(matrix)
    validate_shape(shape, matrix.size)

    old_columns = matrix.shape[1]
    new_columns = int(shape[1])

    result = np.empty(
        shape,
        dtype=matrix.dtype
    )

    for index in range(matrix.size):

        old_row, old_column = divmod(
            index,
            old_columns
        )

        new_row, new_column = divmod(
            index,
            new_columns
        )

        result[new_row, new_column] = (
            matrix[old_row, old_column]
        )

    return result


def create_reshaped_matrices(
    matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Tworzy macierze 2x6 oraz 6x2."""

    return (
        reshape_matrix(matrix, RESHAPE_2X6),
        reshape_matrix(matrix, RESHAPE_6X2),
    )


# ============================================================
# 9. TWORZENIE I WERYFIKACJA WSZYSTKICH MACIERZY
# ============================================================

def create_all_matrices() -> dict[str, np.ndarray]:
    """Tworzy wszystkie cztery macierze wymagane w zadaniu."""

    original = create_matrix()

    transposed = transpose_matrix(original)

    reshaped_2x6, reshaped_6x2 = (
        create_reshaped_matrices(original)
    )

    return {
        "original": original,
        "transposed": transposed,
        "reshape_2x6": reshaped_2x6,
        "reshape_6x2": reshaped_6x2,
    }


def have_same_elements(
    first: np.ndarray,
    second: np.ndarray
) -> bool:
    """Porownuje elementy wraz z liczba ich wystapien."""

    validate_matrix(first)
    validate_matrix(second)

    if first.size != second.size:
        return False

    return bool(
        np.array_equal(
            np.sort(first.ravel()),
            np.sort(second.ravel())
        )
    )


def verify_results(
    matrices: dict[str, np.ndarray]
) -> dict[str, bool]:
    """Sprawdza poprawnosc wszystkich wynikow zadania."""

    original = matrices["original"]
    transposed = matrices["transposed"]
    r2x6 = matrices["reshape_2x6"]
    r6x2 = matrices["reshape_6x2"]

    checks = {
        "Oryginalny ksztalt 3x4":
            original.shape == (3, 4),

        "Transpozycja 4x3":
            transposed.shape == (4, 3),

        "Reshape 2x6":
            r2x6.shape == (2, 6),

        "Reshape 6x2":
            r6x2.shape == (6, 2),

        "Oryginalne wartosci":
            np.array_equal(
                original,
                EXPECTED_ORIGINAL
            ),

        "Poprawne wartosci transpozycji":
            np.array_equal(
                transposed,
                np.asarray(EXPECTED_ORIGINAL).T
            ),

        "Poprawne wartosci reshape 2x6":
            np.array_equal(
                r2x6,
                EXPECTED_RESHAPE_2X6
            ),

        "Poprawne wartosci reshape 6x2":
            np.array_equal(
                r6x2,
                EXPECTED_RESHAPE_6X2
            ),

        "Wszystkie macierze maja 12 elementow":
            all(m.size == 12 for m in matrices.values()),

        "Wszystkie macierze sa dwuwymiarowe":
            all(m.ndim == 2 for m in matrices.values()),

        "Wszystkie macierze zachowuja dtype":
            all(
                m.dtype == original.dtype
                for m in matrices.values()
            ),

        "Suma kazdej macierzy wynosi 78":
            all(m.sum() == 78 for m in matrices.values()),

        "Srednia kazdej macierzy wynosi 6.5":
            all(m.mean() == 6.5 for m in matrices.values()),

        "Zachowanie wszystkich elementow":
            all(
                have_same_elements(original, m)
                for m in matrices.values()
            ),

        "Podwojna transpozycja":
            np.array_equal(
                transposed.T,
                original
            ),

        "Reshape 2x6 zachowuje kolejnosc":
            np.array_equal(
                r2x6.ravel(),
                original.ravel()
            ),

        "Reshape 6x2 zachowuje kolejnosc":
            np.array_equal(
                r6x2.ravel(),
                original.ravel()
            ),

        "Powrot z 2x6 do 3x4":
            np.array_equal(
                r2x6.reshape(3, 4),
                original
            ),

        "Powrot z 6x2 do 3x4":
            np.array_equal(
                r6x2.reshape(3, 4),
                original
            ),

        "Zgodnosc trzech metod transpozycji":
            np.array_equal(
                transposed,
                transpose_numpy(original)
            )
            and np.array_equal(
                transposed,
                transpose_manual(original)
            ),

        "Zgodnosc trzech metod reshape 2x6":
            np.array_equal(
                r2x6,
                reshape_numpy(original, (2, 6))
            )
            and np.array_equal(
                r2x6,
                reshape_manual(original, (2, 6))
            ),

        "Zgodnosc trzech metod reshape 6x2":
            np.array_equal(
                r6x2,
                reshape_numpy(original, (6, 2))
            )
            and np.array_equal(
                r6x2,
                reshape_manual(original, (6, 2))
            ),
    }

    return {
        name: bool(success)
        for name, success in checks.items()
    }


# ============================================================
# 10. PREZENTACJA WYNIKOW
# ============================================================

def print_matrix(
    name: str,
    matrix: np.ndarray
) -> None:
    """Wyswietla macierz i jej podstawowe parametry."""

    info = matrix_info(matrix)

    print()
    print(name)
    print("-" * 75)

    print(matrix)

    print(f"Shape:              {info['shape']}")
    print(f"Liczba wymiarow:    {info['ndim']}")
    print(f"Liczba elementow:   {info['size']}")
    print(f"Typ danych:         {info['dtype']}")
    print(f"Suma elementow:     {matrix.sum()}")
    print(f"Srednia elementow:  {matrix.mean():.2f}")
    print(f"Rozmiar danych:     {info['nbytes']} B")
    print(f"Strides:            {info['strides']}")
    print(f"C-contiguous:       {info['c_contiguous']}")
    print(f"F-contiguous:       {info['f_contiguous']}")


def print_summary_table(
    matrices: dict[str, np.ndarray]
) -> None:
    """Wyswietla tabele porownawcza macierzy."""

    names = {
        "original": "Oryginalna",
        "transposed": "Transponowana",
        "reshape_2x6": "Reshape 2x6",
        "reshape_6x2": "Reshape 6x2",
    }

    print()
    print("=" * 80)
    print("TABELA POROWNAWCZA MACIERZY")
    print("=" * 80)

    print(
        f"{'Macierz':<20}"
        f"{'Shape':>12}"
        f"{'Size':>8}"
        f"{'Dtype':>12}"
        f"{'Suma':>10}"
        f"{'Bajty':>10}"
    )

    print("-" * 80)

    for key, matrix in matrices.items():

        print(
            f"{names.get(key, key):<20}"
            f"{str(matrix.shape):>12}"
            f"{matrix.size:>8}"
            f"{str(matrix.dtype):>12}"
            f"{matrix.sum():>10}"
            f"{matrix.nbytes:>10}"
        )

    print("=" * 80)


def print_verification(
    checks: dict[str, bool]
) -> bool:
    """Wyswietla raport i zwraca status kontroli."""

    print()
    print("=" * 80)
    print("WERYFIKACJA POPRAWNOSCI WYNIKOW")
    print("=" * 80)

    for name, success in checks.items():

        status = "PASS" if success else "FAIL"

        print(f"{name:<65}{status:>15}")

    total = len(checks)
    passed = sum(bool(value) for value in checks.values())

    success = total > 0 and passed == total

    print("-" * 80)
    print(f"Kontrole zakonczone pomyslnie: {passed}/{total}")

    if success:
        print("STATUS KONCOWY: PASS")
    else:
        print("STATUS KONCOWY: FAIL")

    print("=" * 80)

    return success


# ============================================================
# 11. FUNKCJA GLOWNA PROGRAMU
# ============================================================

def main() -> int:
    """Uruchamia kompletne rozwiazanie zadania 4."""

    print_header()

    matrices = create_all_matrices()

    names = {
        "original": "MACIERZ ORYGINALNA 3x4",
        "transposed": "MACIERZ TRANSPONOWANA 4x3",
        "reshape_2x6": "MACIERZ RESHAPE 2x6",
        "reshape_6x2": "MACIERZ RESHAPE 6x2",
    }

    for key, matrix in matrices.items():

        print_matrix(names[key], matrix)

    print_summary_table(matrices)

    checks = verify_results(matrices)

    success = print_verification(checks)

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
