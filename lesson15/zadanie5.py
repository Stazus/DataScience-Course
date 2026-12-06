"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce Data Science
Zadanie 5 - Macierz identycznosci i diagonalna

Cele:
- utworzenie macierzy identycznosci za pomoca np.eye(),
- utworzenie macierzy diagonalnej za pomoca np.diag(),
- mnozenie macierzy za pomoca operatora @,
- weryfikacja wlasciwosci A @ I = A oraz I @ A = A,
- analiza podstawowych wlasciwosci macierzy.

Wymagana biblioteka: NumPy.
"""

from __future__ import annotations

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 5

TASK_TITLE = "Macierz identycznosci i diagonalna"

TABLE_WIDTH = 75

MATRIX_SIZE = 5
MATRIX_SHAPE = (MATRIX_SIZE, MATRIX_SIZE)
MATRIX_DTYPE = np.int64

DIAGONAL_VALUES = (1, 2, 3, 4, 5)

EXPECTED_SIZE = 25
EXPECTED_NONZERO = 5
EXPECTED_ZEROS = 20

EXPECTED_IDENTITY_SUM = 5
EXPECTED_DIAGONAL_SUM = 15

EXPECTED_IDENTITY_TRACE = 5
EXPECTED_DIAGONAL_TRACE = 15

EXPECTED_IDENTITY_DETERMINANT = 1
EXPECTED_DIAGONAL_DETERMINANT = 120

EXPECTED_IDENTITY_RANK = 5
EXPECTED_DIAGONAL_RANK = 5

TEST_MATRIX_START = 1
TEST_MATRIX_STOP = 26

RTOL = 1e-9
ATOL = 1e-12


# ============================================================
# 2. MACIERZE WZORCOWE
# ============================================================

EXPECTED_IDENTITY = (
    (1, 0, 0, 0, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 1, 0, 0),
    (0, 0, 0, 1, 0),
    (0, 0, 0, 0, 1),
)

EXPECTED_DIAGONAL = (
    (1, 0, 0, 0, 0),
    (0, 2, 0, 0, 0),
    (0, 0, 3, 0, 0),
    (0, 0, 0, 4, 0),
    (0, 0, 0, 0, 5),
)

EXPECTED_TEST_MATRIX = (
    (1, 2, 3, 4, 5),
    (6, 7, 8, 9, 10),
    (11, 12, 13, 14, 15),
    (16, 17, 18, 19, 20),
    (21, 22, 23, 24, 25),
)


# ============================================================
# 3. NAGLOWEK PROGRAMU
# ============================================================

def print_header() -> None:
    """Wyswietla naglowek i konfiguracje programu."""

    print("=" * TABLE_WIDTH)
    print("LEARNIT - DATA SCIENTIST")
    print(f"LEKCJA {LESSON_NUMBER} - ZADANIE {TASK_NUMBER}")
    print(TASK_TITLE.upper())
    print("=" * TABLE_WIDTH)

    print(f"NumPy: {np.__version__}")
    print(f"Rozmiar macierzy: {MATRIX_SIZE}x{MATRIX_SIZE}")
    print(f"Ksztalt macierzy: {MATRIX_SHAPE}")
    print(f"Typ danych: {np.dtype(MATRIX_DTYPE)}")
    print(f"Liczba elementow: {EXPECTED_SIZE}")
    print(f"Wartosci diagonalne: {list(DIAGONAL_VALUES)}")
    print()


# ============================================================
# 4. WALIDACJA DANYCH
# ============================================================

def validate_size(size: int) -> None:
    """
    Sprawdza poprawnosc rozmiaru macierzy kwadratowej.

    Rozmiar musi byc dodatnia liczba calkowita.
    Wartosci logiczne nie sa akceptowane.
    """

    if isinstance(size, (bool, np.bool_)):
        raise TypeError(
            "Rozmiar musi byc liczba calkowita."
        )

    if not isinstance(size, (int, np.integer)):
        raise TypeError(
            "Rozmiar musi byc liczba calkowita."
        )

    if size <= 0:
        raise ValueError(
            "Rozmiar musi byc dodatni."
        )


def validate_matrix(matrix: np.ndarray) -> None:
    """
    Sprawdza, czy macierz jest niepusta,
    dwuwymiarowa tablica rzeczywistych liczb skonczonych.
    """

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


def validate_square_matrix(matrix: np.ndarray) -> None:
    """
    Sprawdza poprawnosc macierzy kwadratowej.
    """

    validate_matrix(matrix)

    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError(
            "Macierz musi byc kwadratowa."
        )


# ============================================================
# 5. MACIERZ IDENTYCZNOSCI
# ============================================================

def create_identity_matrix(
    size: int = MATRIX_SIZE
) -> np.ndarray:
    """
    Tworzy macierz identycznosci za pomoca np.eye().

    Jest to podstawowa metoda wymagana w zadaniu.
    """

    validate_size(size)

    return np.eye(
        int(size),
        dtype=MATRIX_DTYPE
    )


def create_identity_numpy(
    size: int = MATRIX_SIZE
) -> np.ndarray:
    """
    Tworzy macierz identycznosci
    za pomoca np.identity().
    """

    validate_size(size)

    return np.identity(
        int(size),
        dtype=MATRIX_DTYPE
    )


def create_identity_manual(
    size: int = MATRIX_SIZE
) -> np.ndarray:
    """
    Tworzy macierz identycznosci recznie.

    Najpierw tworzy macierz zerowa,
    a nastepnie wpisuje jedynki na diagonali.
    """

    validate_size(size)

    size = int(size)

    matrix = np.zeros(
        (size, size),
        dtype=MATRIX_DTYPE
    )

    for index in range(size):
        matrix[index, index] = 1

    return matrix


def is_identity_matrix(matrix: np.ndarray) -> bool:
    """
    Sprawdza, czy macierz jest macierza identycznosci.

    Porownanie jest dokladne, bez tolerancji numerycznej.
    Poprawna macierz prostokatna zwraca False.
    """

    validate_matrix(matrix)

    rows, columns = matrix.shape

    if rows != columns:
        return False

    expected = create_identity_matrix(rows)

    return bool(
        np.array_equal(matrix, expected)
    )


# ============================================================
# 6. MACIERZ DIAGONALNA
# ============================================================

def validate_diagonal_values(values) -> np.ndarray:
    """
    Sprawdza wartosci przeznaczone na glowna diagonale.

    Akceptuje liste, krotke lub jednowymiarowa tablice NumPy
    zawierajaca skonczone liczby rzeczywiste.
    """

    if not isinstance(values, (list, tuple, np.ndarray)):
        raise TypeError(
            "Wartosci musza byc lista, krotka lub tablica NumPy."
        )

    if isinstance(values, (list, tuple)):
        if any(
            isinstance(value, (bool, np.bool_))
            for value in values
        ):
            raise TypeError(
                "Wartosci logiczne sa niedozwolone."
            )

    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError(
            "Wartosci diagonalne musza byc jednowymiarowe."
        )

    if array.size == 0:
        raise ValueError(
            "Wartosci diagonalne nie moga byc puste."
        )

    if array.dtype.kind not in "iuf":
        raise TypeError(
            "Diagonala musi zawierac liczby rzeczywiste."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Diagonala musi zawierac skonczone wartosci."
        )

    return array


def create_diagonal_matrix(
    values=DIAGONAL_VALUES
) -> np.ndarray:
    """
    Tworzy macierz diagonalna za pomoca np.diag().

    Podstawowa metoda wymagana w zadaniu.
    """

    array = validate_diagonal_values(values)

    return np.diag(array)


def create_diagonal_numpy(
    values=DIAGONAL_VALUES
) -> np.ndarray:
    """
    Tworzy macierz diagonalna za pomoca np.fill_diagonal().
    """

    array = validate_diagonal_values(values)

    matrix = np.zeros(
        (array.size, array.size),
        dtype=array.dtype
    )

    np.fill_diagonal(matrix, array)

    return matrix


def create_diagonal_manual(
    values=DIAGONAL_VALUES
) -> np.ndarray:
    """
    Tworzy macierz diagonalna recznie.
    """

    array = validate_diagonal_values(values)

    matrix = np.zeros(
        (array.size, array.size),
        dtype=array.dtype
    )

    for index, value in enumerate(array):
        matrix[index, index] = value

    return matrix


def extract_diagonal(matrix: np.ndarray) -> np.ndarray:
    """
    Zwraca niezalezna kopie glownej diagonali.

    Obsluguje macierze kwadratowe i prostokatne.
    """

    validate_matrix(matrix)

    return np.diag(matrix).copy()


def is_diagonal_matrix(matrix: np.ndarray) -> bool:
    """
    Sprawdza, czy macierz jest diagonalna.

    Wszystkie elementy poza glowna diagonala
    musza byc dokladnie rowne zero.
    """

    validate_matrix(matrix)

    rows, columns = matrix.shape

    if rows != columns:
        return False

    mask = ~np.eye(rows, dtype=bool)

    return bool(
        np.all(matrix[mask] == 0)
    )


# ============================================================
# 7. MNOZENIE MACIERZY
# ============================================================

def create_test_matrix() -> np.ndarray:
    """
    Tworzy macierz testowa A o wymiarach 5x5.
    """

    return np.arange(
        1,
        MATRIX_SIZE ** 2 + 1,
        dtype=MATRIX_DTYPE
    ).reshape(MATRIX_SHAPE)


def validate_multiplication(
    first: np.ndarray,
    second: np.ndarray
) -> None:
    """
    Sprawdza poprawnosc macierzy i zgodnosc wymiarow.
    """

    validate_matrix(first)
    validate_matrix(second)

    if first.shape[1] != second.shape[0]:
        raise ValueError(
            "Niezgodne wymiary macierzy do mnozenia."
        )


def multiply_matrices(
    first: np.ndarray,
    second: np.ndarray
) -> np.ndarray:
    """
    Mnozy macierze za pomoca operatora @.
    """

    validate_multiplication(first, second)

    return first @ second


def multiply_numpy(
    first: np.ndarray,
    second: np.ndarray
) -> np.ndarray:
    """
    Mnozy macierze za pomoca np.matmul().
    """

    validate_multiplication(first, second)

    return np.matmul(first, second)


def multiply_manual(
    first: np.ndarray,
    second: np.ndarray
) -> np.ndarray:
    """
    Mnozy macierze recznie za pomoca trzech petli.
    """

    validate_multiplication(first, second)

    rows = first.shape[0]
    columns = second.shape[1]
    common = first.shape[1]

    dtype = np.result_type(first.dtype, second.dtype)

    left = first.astype(dtype, copy=False)
    right = second.astype(dtype, copy=False)

    result = np.zeros(
        (rows, columns),
        dtype=dtype
    )

    for i in range(rows):
        for j in range(columns):
            for k in range(common):
                result[i, j] += (
                    left[i, k] * right[k, j]
                )

    return result


def create_products(
    identity: np.ndarray,
    diagonal: np.ndarray,
    matrix: np.ndarray
) -> dict[str, np.ndarray]:
    """
    Tworzy zestaw iloczynow macierzy.
    """

    return {
        "A @ I": multiply_matrices(matrix, identity),
        "I @ A": multiply_matrices(identity, matrix),
        "D @ I": multiply_matrices(diagonal, identity),
        "I @ D": multiply_matrices(identity, diagonal),
        "I @ I": multiply_matrices(identity, identity),
        "A @ D": multiply_matrices(matrix, diagonal),
        "D @ A": multiply_matrices(diagonal, matrix),
        "D @ D": multiply_matrices(diagonal, diagonal)
    }


# ============================================================
# 8. ANALIZA WLASCIWOSCI MACIERZY
# ============================================================

def matrix_info(matrix: np.ndarray) -> dict:
    """
    Zwraca informacje o macierzy kwadratowej.
    """

    validate_square_matrix(matrix)

    rank = int(np.linalg.matrix_rank(matrix))
    nonzero = int(np.count_nonzero(matrix))

    return {
        "shape": matrix.shape,
        "ndim": matrix.ndim,
        "size": matrix.size,
        "dtype": str(matrix.dtype),
        "nbytes": matrix.nbytes,
        "nonzero": nonzero,
        "zeros": matrix.size - nonzero,
        "sum": matrix.sum().item(),
        "mean": float(matrix.mean()),
        "trace": np.trace(matrix).item(),
        "determinant": float(np.linalg.det(matrix)),
        "rank": rank,
        "symmetric": bool(
            np.array_equal(matrix, matrix.T)
        ),
        "diagonal": is_diagonal_matrix(matrix),
        "identity": is_identity_matrix(matrix),
        "invertible": rank == matrix.shape[0]
    }


# ============================================================
# 9. WERYFIKACJA WYNIKOW
# ============================================================

def verify_results(
    identity: np.ndarray,
    diagonal: np.ndarray,
    matrix: np.ndarray,
    products: dict[str, np.ndarray]
) -> dict[str, bool]:
    """
    Sprawdza wyniki zadania i wlasciwosci macierzy.
    """

    info_i = matrix_info(identity)
    info_d = matrix_info(diagonal)
    info_a = matrix_info(matrix)

    expected_products = {
        "A @ I": matrix,
        "I @ A": matrix,
        "D @ I": diagonal,
        "I @ D": diagonal,
        "I @ I": identity,
        "A @ D": matrix * np.arange(1, 6),
        "D @ A": matrix * np.arange(1, 6)[:, None],
        "D @ D": np.diag([1, 4, 9, 16, 25])
    }

    checks = {
        "Ksztalt macierzy I": identity.shape == (5, 5),
        "Ksztalt macierzy D": diagonal.shape == (5, 5),
        "Ksztalt macierzy A": matrix.shape == (5, 5),

        "Wartosci macierzy I": np.array_equal(
            identity, EXPECTED_IDENTITY
        ),
        "Wartosci macierzy D": np.array_equal(
            diagonal, EXPECTED_DIAGONAL
        ),
        "Wartosci macierzy A": np.array_equal(
            matrix, EXPECTED_TEST_MATRIX
        ),

        "Typ danych I": identity.dtype == np.int64,
        "Typ danych D": diagonal.dtype == np.int64,
        "Typ danych A": matrix.dtype == np.int64,

        "Identycznosc I": info_i["identity"],
        "Diagonalnosc I": info_i["diagonal"],
        "Diagonalnosc D": info_d["diagonal"],
        "Brak identycznosci D": not info_d["identity"],
        "Brak diagonalnosci A": not info_a["diagonal"],

        "Symetrycznosc I": info_i["symmetric"],
        "Symetrycznosc D": info_d["symmetric"],
        "Brak symetrycznosci A": not info_a["symmetric"],

        "Slad I": info_i["trace"] == 5,
        "Slad D": info_d["trace"] == 15,
        "Slad A": info_a["trace"] == 65,

        "Wyznacznik I": np.isclose(
            info_i["determinant"], 1
        ),
        "Wyznacznik D": np.isclose(
            info_d["determinant"], 120
        ),
        "Wyznacznik A": np.isclose(
            info_a["determinant"], 0
        ),

        "Rzad I": info_i["rank"] == 5,
        "Rzad D": info_d["rank"] == 5,
        "Rzad A": info_a["rank"] == 2,

        "Odwracalnosc I": info_i["invertible"],
        "Odwracalnosc D": info_d["invertible"],
        "Brak odwracalnosci A": not info_a["invertible"],

        "Kompletnosc iloczynow": (
            set(products) == set(expected_products)
        )
    }

    for name, expected in expected_products.items():

        checks[f"Iloczyn {name}"] = (
            name in products
            and np.array_equal(products[name], expected)
        )

    checks["Brak przemiennosci A i D"] = (
        "A @ D" in products
        and "D @ A" in products
        and not np.array_equal(
            products["A @ D"],
            products["D @ A"]
        )
    )

    checks["Diagonalnosc D @ D"] = (
        "D @ D" in products
        and is_diagonal_matrix(products["D @ D"])
    )

    return {
        name: bool(result)
        for name, result in checks.items()
    }


# ============================================================
# 10. PREZENTACJA WYNIKOW
# ============================================================

def print_matrix(
    name: str,
    matrix: np.ndarray
) -> None:
    """
    Wyswietla macierz i jej podstawowe parametry.
    """

    validate_matrix(matrix)

    print()
    print("-" * 75)
    print(name)
    print("-" * 75)
    print(matrix)
    print(f"Ksztalt: {matrix.shape}")
    print(f"Typ danych: {matrix.dtype}")
    print(f"Liczba elementow: {matrix.size}")


def print_properties_table(
    identity: np.ndarray,
    diagonal: np.ndarray,
    matrix: np.ndarray
) -> None:
    """
    Wyswietla tabele porownawcza macierzy I, D i A.
    """

    infos = (
        matrix_info(identity),
        matrix_info(diagonal),
        matrix_info(matrix)
    )

    rows = (
        ("Ksztalt", "shape"),
        ("Liczba wymiarow", "ndim"),
        ("Liczba elementow", "size"),
        ("Typ danych", "dtype"),
        ("Pamiec [B]", "nbytes"),
        ("Elementy niezerowe", "nonzero"),
        ("Elementy zerowe", "zeros"),
        ("Suma elementow", "sum"),
        ("Srednia", "mean"),
        ("Slad", "trace"),
        ("Wyznacznik", "determinant"),
        ("Rzad", "rank"),
        ("Symetryczna", "symmetric"),
        ("Diagonalna", "diagonal"),
        ("Identycznosci", "identity"),
        ("Odwracalna", "invertible")
    )

    print()
    print("=" * 75)
    print("POROWNANIE WLASCIWOSCI MACIERZY")
    print("=" * 75)

    print(
        f"{'Wlasciwosc':<30}"
        f"{'I':>15}"
        f"{'D':>15}"
        f"{'A':>15}"
    )

    print("-" * 75)

    for label, key in rows:

        values = []

        for info in infos:

            value = info[key]

            if isinstance(value, bool):
                formatted = "TAK" if value else "NIE"

            elif isinstance(value, float):

                if abs(value) < 1e-10:
                    value = 0.0

                formatted = f"{value:.6f}"

            else:
                formatted = str(value)

            values.append(formatted)

        print(
            f"{label:<30}"
            f"{values[0]:>15}"
            f"{values[1]:>15}"
            f"{values[2]:>15}"
        )

    print("-" * 75)


def print_products(
    products: dict[str, np.ndarray]
) -> None:
    """
    Wyswietla wszystkie obliczone iloczyny.
    """

    print()
    print("=" * 75)
    print("WYNIKI MNOZENIA MACIERZY")
    print("=" * 75)

    for name, matrix in products.items():
        print_matrix(name, matrix)


def print_verification(
    checks: dict[str, bool]
) -> bool:
    """
    Wyswietla raport weryfikacji i zwraca status.
    """

    print()
    print("=" * 75)
    print("WERYFIKACJA KONCOWA")
    print("=" * 75)

    for name, result in checks.items():

        status = "PASS" if result else "FAIL"

        print(f"{name:<60}{status:>10}")

    passed = sum(bool(result) for result in checks.values())
    total = len(checks)

    success = total > 0 and passed == total

    print("-" * 75)
    print(f"Zaliczone kontrole: {passed}/{total}")

    print(
        "STATUS KONCOWY: "
        + ("PASS" if success else "FAIL")
    )

    print("=" * 75)

    return success


def print_conclusions() -> None:
    """
    Wyswietla wnioski matematyczne.
    """

    print()
    print("=" * 75)
    print("WNIOSKI")
    print("=" * 75)

    conclusions = (
        "Macierz I jest elementem neutralnym mnozenia.",
        "A @ I = I @ A = A.",
        "D @ I = I @ D = D.",
        "Macierz I jest szczegolnym przypadkiem macierzy D.",
        "Macierze diagonalne maja zera poza glowna diagonala.",
        "A @ D skaluje kolumny macierzy A.",
        "D @ A skaluje wiersze macierzy A.",
        "Mnozenie macierzy nie jest ogolnie przemienne.",
        "Iloczyn macierzy diagonalnych jest diagonalny.",
        "Macierze diagonalne sa przydatne w skalowaniu cech."
    )

    for number, conclusion in enumerate(conclusions, 1):
        print(f"{number:>2}. {conclusion}")

    print("=" * 75)


# ============================================================
# 11. FUNKCJA GLOWNA
# ============================================================

def main() -> int:
    """
    Uruchamia kompletne rozwiazanie zadania 5.
    """

    print_header()

    identity = create_identity_matrix()
    diagonal = create_diagonal_matrix()
    matrix = create_test_matrix()

    products = create_products(
        identity, diagonal, matrix
    )

    print_matrix("MACIERZ IDENTYCZNOSCI I", identity)
    print_matrix("MACIERZ DIAGONALNA D", diagonal)
    print_matrix("MACIERZ TESTOWA A", matrix)

    print_properties_table(
        identity, diagonal, matrix
    )

    print_products(products)

    print_conclusions()

    checks = verify_results(
        identity, diagonal, matrix, products
    )

    success = print_verification(checks)

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
