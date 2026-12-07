"""
Lekcja 15 - Algebra liniowa w praktyce Data Science.

Zadanie 8 - Mnozenie macierzy i wektora.

Cele:
    1. Utworzenie losowej macierzy A o wymiarach (4, 3).
    2. Utworzenie losowego wektora w o wymiarach (3,).
    3. Obliczenie iloczynu y = A @ w.
    4. Sprawdzenie ksztaltu wektora wynikowego.
    5. Wyjasnienie reguly wymiarow.
    6. Porownanie roznych metod mnozenia.
    7. Walidacja danych i zgodnosci wymiarow.
    8. Analiza obliczen dla poszczegolnych wierszy.

Regula matematyczna:
    (m, k) @ (k,) -> (m,)

    Macierz A posiada m wierszy oraz k kolumn.
    Wektor w posiada k elementow.

    Kazdy element wektora wynikowego y jest
    iloczynem skalarnym odpowiedniego wiersza
    macierzy A oraz wektora w.

    y[i] = suma(A[i, j] * w[j])

    W naszym przypadku:
        (4, 3) @ (3,) -> (4,)

Zastosowania w Data Science:
    - regresja liniowa,
    - regresja logistyczna,
    - sieci neuronowe,
    - transformacje liniowe,
    - predykcja wielu obserwacji.

Biblioteki:
    NumPy.

Generator:
    np.random.default_rng(0)

Wszystkie obliczenia wykonywane sa w NumPy.
Wartosci referencyjne sluza do weryfikacji wynikow.
"""

import numpy as np


# ============================================================
# KONFIGURACJA ZADANIA
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 8

TASK_TITLE = "Mnozenie macierzy i wektora"

TABLE_WIDTH = 90
DECIMAL_PLACES = 6
REFERENCE_DECIMAL_PLACES = 12
BAR_WIDTH = 40


# ============================================================
# KONFIGURACJA GENERATORA
# ============================================================

RANDOM_SEED = 0

N_ROWS = 4
N_COLUMNS = 3

MATRIX_SHAPE = (N_ROWS, N_COLUMNS)
VECTOR_SHAPE = (N_COLUMNS,)
RESULT_SHAPE = (N_ROWS,)

DATA_DTYPE = np.float64


# ============================================================
# KONFIGURACJA NUMERYCZNA
# ============================================================

RTOL = 1e-9
ATOL = 1e-12

REFERENCE_ATOL = 2e-12

SUPPORTED_METHODS = ("operator", "numpy", "manual", "broadcasting")

DIMENSION_RULE = "(m, k) @ (k,) -> (m,)"


# ============================================================
# WARTOSCI REFERENCYJNE
# ============================================================

EXPECTED_MATRIX = (
    (
        0.125730221093,
        -0.132104863291,
        0.640422650443,
    ),
    (
        0.104900117153,
        -0.535669373161,
        0.361595054909,
    ),
    (
        1.304000045130,
        0.947080963129,
        -0.703735235807,
    ),
    (
        -1.265421471046,
        -0.623274462537,
        0.041325979347,
    ),
)

EXPECTED_VECTOR = (
    -2.325030774639,
    -0.218791663933,
    -1.245910947253,
)

EXPECTED_RESULT = (
    -1.061332781547,
    -0.577211244557,
    -2.362262220600,
    3.027022629741,
)

EXPECTED_PRODUCTS = (
    (
        -0.292326633344,
        0.028903442853,
        -0.797909591056,
    ),
    (
        -0.243896000644,
        0.117199993472,
        -0.450515237384,
    ),
    (
        -3.031840235058,
        -0.207213419802,
        0.876791434260,
    ),
    (
        2.942143863071,
        0.136367256745,
        -0.051488490075,
    ),
)


# ============================================================
# NAGLOWEK PROGRAMU
# ============================================================

def print_header() -> None:
    """Wyswietla naglowek i konfiguracje zadania."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER}"
    )

    print(TASK_TITLE.upper())

    print("=" * TABLE_WIDTH)

    print(f"NumPy: {np.__version__}")
    print(f"Seed generatora: {RANDOM_SEED}")

    print(f"Liczba wierszy macierzy: {N_ROWS}")
    print(f"Liczba kolumn macierzy: {N_COLUMNS}")

    print(f"Ksztalt macierzy A: {MATRIX_SHAPE}")
    print(f"Ksztalt wektora w: {VECTOR_SHAPE}")
    print(f"Ksztalt wyniku y: {RESULT_SHAPE}")

    print(f"Typ danych: {np.dtype(DATA_DTYPE)}")

    print(f"Regula wymiarow: {DIMENSION_RULE}")

    print(
        "Metody mnozenia: "
        + ", ".join(SUPPORTED_METHODS)
    )

    print(
        f"Dokladnosc prezentacji: "
        f"{DECIMAL_PLACES} miejsc"
    )

    print(
        f"Dokladnosc referencyjna: "
        f"{REFERENCE_DECIMAL_PLACES} miejsc"
    )

    print(f"RTOL: {RTOL}")
    print(f"ATOL: {ATOL}")
    print(f"REFERENCE_ATOL: {REFERENCE_ATOL}")

    print("=" * TABLE_WIDTH)



# ============================================================
# WALIDACJA PARAMETROW GENERATORA
# ============================================================

def validate_seed(seed: int) -> None:
    """
    Sprawdza poprawnosc ziarna generatora.

    Seed musi byc nieujemna liczba calkowita.
    Wartosci logiczne nie sa akceptowane.
    """

    if isinstance(seed, (bool, np.bool_)):
        raise TypeError(
            "Seed nie moze byc wartoscia logiczna."
        )

    if not isinstance(seed, (int, np.integer)):
        raise TypeError(
            "Seed musi byc liczba calkowita."
        )

    if seed < 0:
        raise ValueError(
            "Seed musi byc nieujemny."
        )


def validate_dimension(dimension: int) -> None:
    """
    Sprawdza poprawnosc pojedynczego wymiaru.

    Wymiar musi byc dodatnia liczba calkowita.
    """

    if isinstance(dimension, (bool, np.bool_)):
        raise TypeError(
            "Wymiar nie moze byc wartoscia logiczna."
        )

    if not isinstance(
        dimension, (int, np.integer)
    ):
        raise TypeError(
            "Wymiar musi byc liczba calkowita."
        )

    if dimension <= 0:
        raise ValueError(
            "Wymiar musi byc dodatni."
        )


def validate_matrix_shape(shape: tuple) -> None:
    """
    Sprawdza ksztalt dwuwymiarowej macierzy.

    Ksztalt musi byc krotka (m, k),
    gdzie m i k sa dodatnimi liczbami calkowitymi.
    """

    if not isinstance(shape, tuple):
        raise TypeError(
            "Ksztalt macierzy musi byc krotka."
        )

    if len(shape) != 2:
        raise ValueError(
            "Macierz musi miec dokladnie dwa wymiary."
        )

    for dimension in shape:
        validate_dimension(dimension)


# ============================================================
# GENEROWANIE MACIERZY I WEKTORA
# ============================================================

def generate_matrix(
    rng: np.random.Generator,
    shape: tuple = MATRIX_SHAPE,
) -> np.ndarray:
    """
    Generuje macierz z rozkladu normalnego N(0, 1).

    Funkcja korzysta z przekazanego generatora.
    Nie tworzy nowego generatora.
    """

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng musi byc generatorem NumPy."
        )

    validate_matrix_shape(shape)

    matrix = rng.standard_normal(
        tuple(int(dimension) for dimension in shape)
    )

    return matrix.astype(
        DATA_DTYPE,
        copy=False,
    )


def generate_vector(
    rng: np.random.Generator,
    size: int = N_COLUMNS,
) -> np.ndarray:
    """
    Generuje wektor z rozkladu normalnego N(0, 1).

    Generator zachowuje swoj aktualny stan.
    """

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng musi byc generatorem NumPy."
        )

    validate_dimension(size)

    vector = rng.standard_normal(int(size))

    return vector.astype(
        DATA_DTYPE,
        copy=False,
    )


def generate_data(
    seed: int = RANDOM_SEED,
    shape: tuple = MATRIX_SHAPE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generuje macierz A oraz zgodny wymiarowo wektor w.

    Parametry:
        seed:
            Ziarno generatora liczb pseudolosowych.

        shape:
            Ksztalt macierzy (m, k).

    Zwraca:
        A:
            Macierz o ksztalcie (m, k).

        w:
            Wektor o ksztalcie (k,).

    Macierz i wektor powstaja przy uzyciu
    tego samego generatora.

    Regula:
        (m, k) @ (k,) -> (m,)
    """

    validate_seed(seed)
    validate_matrix_shape(shape)

    rng = np.random.default_rng(int(seed))

    A = generate_matrix(rng, shape)

    w = generate_vector(rng, shape[1])

    return A, w



# ============================================================
# WALIDACJA MACIERZY I WEKTORA
# ============================================================

def validate_matrix(matrix: np.ndarray) -> None:
    """
    Sprawdza poprawnosc macierzy.

    Macierz musi:
        - byc obiektem np.ndarray,
        - posiadac dokladnie dwa wymiary,
        - posiadac niezerowa liczbe wierszy i kolumn,
        - zawierac rzeczywiste dane numeryczne,
        - zawierac wylacznie skonczone wartosci.
    """

    if not isinstance(matrix, np.ndarray):
        raise TypeError(
            "Macierz musi byc obiektem np.ndarray."
        )

    if matrix.ndim != 2:
        raise ValueError(
            "Macierz musi byc dwuwymiarowa."
        )

    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(
            "Macierz nie moze byc pusta."
        )

    if matrix.dtype.kind not in "iuf":
        raise TypeError(
            "Macierz musi zawierac rzeczywiste "
            "dane numeryczne."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Macierz zawiera NaN lub nieskonczonosc."
        )


def validate_vector(vector: np.ndarray) -> None:
    """
    Sprawdza poprawnosc wektora.

    Wektor musi:
        - byc obiektem np.ndarray,
        - posiadac dokladnie jeden wymiar,
        - zawierac co najmniej jeden element,
        - zawierac rzeczywiste dane numeryczne,
        - zawierac wylacznie skonczone wartosci.
    """

    if not isinstance(vector, np.ndarray):
        raise TypeError(
            "Wektor musi byc obiektem np.ndarray."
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
            "Wektor musi zawierac rzeczywiste "
            "dane numeryczne."
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Wektor zawiera NaN lub nieskonczonosc."
        )


def validate_compatibility(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> None:
    """
    Sprawdza zgodnosc wymiarow przed mnozeniem.

    Regula:
        (m, k) @ (k,) -> (m,)
    """

    validate_matrix(matrix)
    validate_vector(vector)

    if matrix.shape[1] != vector.shape[0]:
        raise ValueError(
            "Niezgodne wymiary: "
            f"{matrix.shape} @ {vector.shape}. "
            "Liczba kolumn macierzy musi byc rowna "
            "liczbie elementow wektora."
        )


# ============================================================
# KONWERSJA I PRZYGOTOWANIE DANYCH
# ============================================================

def to_float_matrix(
    matrix: np.ndarray,
) -> np.ndarray:
    """
    Zwraca niezalezna kopie macierzy typu float64.

    Oryginalna macierz pozostaje niezmieniona.
    """

    validate_matrix(matrix)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            result = matrix.astype(
                DATA_DTYPE,
                copy=True,
            )

    except FloatingPointError as exc:
        raise ValueError(
            "Nie mozna bezpiecznie przekonwertowac "
            "macierzy do float64."
        ) from exc

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Konwersja macierzy wygenerowala "
            "wartosci nieskonczone."
        )

    return result


def to_float_vector(
    vector: np.ndarray,
) -> np.ndarray:
    """
    Zwraca niezalezna kopie wektora typu float64.

    Oryginalny wektor pozostaje niezmieniony.
    """

    validate_vector(vector)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            result = vector.astype(
                DATA_DTYPE,
                copy=True,
            )

    except FloatingPointError as exc:
        raise ValueError(
            "Nie mozna bezpiecznie przekonwertowac "
            "wektora do float64."
        ) from exc

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Konwersja wektora wygenerowala "
            "wartosci nieskonczone."
        )

    return result


def prepare_inputs(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Przygotowuje dane do mnozenia macierz-wektor.

    Sprawdza:
        - poprawnosc macierzy,
        - poprawnosc wektora,
        - zgodnosc wymiarow,
        - mozliwosc konwersji do float64.

    Zwraca niezalezne kopie danych.
    """

    validate_compatibility(matrix, vector)

    prepared_matrix = to_float_matrix(matrix)
    prepared_vector = to_float_vector(vector)

    return prepared_matrix, prepared_vector



# ============================================================
# MNOZENIE MACIERZY PRZEZ WEKTOR
# ============================================================

def validate_result(
    result: np.ndarray,
    expected_rows: int,
) -> None:
    """
    Sprawdza poprawnosc wyniku mnozenia.
    """

    validate_dimension(expected_rows)

    if not isinstance(result, np.ndarray):
        raise TypeError(
            "Wynik musi byc obiektem np.ndarray."
        )

    if result.shape != (expected_rows,):
        raise ValueError(
            "Niepoprawny ksztalt wyniku."
        )

    if result.dtype != np.dtype(DATA_DTYPE):
        raise TypeError(
            "Wynik musi posiadac typ float64."
        )

    if not np.all(np.isfinite(result)):
        raise OverflowError(
            "Wynik zawiera NaN lub nieskonczonosc."
        )


def multiply_matrix_vector(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """
    Mnozenie macierzy przez wektor operatorem @.

    (m, k) @ (k,) -> (m,)
    """

    A, w = prepare_inputs(matrix, vector)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            result = A @ w

    except FloatingPointError as exc:
        raise OverflowError(
            "Przepelnienie podczas mnozenia @."
        ) from exc

    validate_result(result, A.shape[0])

    return result


def multiply_numpy(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """
    Mnozenie macierzy przez wektor za pomoca np.dot().
    """

    A, w = prepare_inputs(matrix, vector)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            result = np.dot(A, w)

    except FloatingPointError as exc:
        raise OverflowError(
            "Przepelnienie podczas np.dot()."
        ) from exc

    validate_result(result, A.shape[0])

    return result


def multiply_manual(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """
    Reczna implementacja mnozenia.

    Kazdy element wyniku jest suma iloczynow
    elementow odpowiedniego wiersza i wektora.
    """

    A, w = prepare_inputs(matrix, vector)

    rows, columns = A.shape

    result = np.zeros(
        rows,
        dtype=DATA_DTYPE,
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            for i in range(rows):
                total = np.float64(0.0)

                for j in range(columns):
                    total += A[i, j] * w[j]

                result[i] = total

    except FloatingPointError as exc:
        raise OverflowError(
            "Przepelnienie podczas recznego mnozenia."
        ) from exc

    validate_result(result, rows)

    return result


def calculate_elementwise_products(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """
    Oblicza iloczyny elementow macierzy i wektora
    z wykorzystaniem broadcastingu.

    (m, k) * (k,) -> (m, k)
    """

    A, w = prepare_inputs(matrix, vector)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            products = A * w

    except FloatingPointError as exc:
        raise OverflowError(
            "Przepelnienie podczas obliczania iloczynow."
        ) from exc

    if not np.all(np.isfinite(products)):
        raise OverflowError(
            "Iloczyny zawieraja wartosci nieskonczone."
        )

    return products


def multiply_broadcasting(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """
    Mnozenie przez broadcasting i sumowanie wierszy.
    """

    products = calculate_elementwise_products(
        matrix,
        vector,
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):
            result = np.sum(
                products,
                axis=1,
                dtype=DATA_DTYPE,
            )

    except FloatingPointError as exc:
        raise OverflowError(
            "Przepelnienie podczas sumowania wierszy."
        ) from exc

    validate_result(
        result,
        products.shape[0],
    )

    return result


def calculate_all_products(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Oblicza wynik czterema metodami.
    """

    return {
        "operator": multiply_matrix_vector(
            matrix, vector
        ),
        "numpy": multiply_numpy(
            matrix, vector
        ),
        "manual": multiply_manual(
            matrix, vector
        ),
        "broadcasting": multiply_broadcasting(
            matrix, vector
        ),
    }



# ============================================================
# ANALIZA WYNIKOW
# ============================================================

def analyze_multiplication(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> dict:
    """
    Analizuje mnozenie macierzy przez wektor.
    """

    A, w = prepare_inputs(matrix, vector)

    products = calculate_elementwise_products(A, w)
    results = calculate_all_products(A, w)

    result = results["operator"]

    errors = {}

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        for name, values in results.items():
            errors[name] = float(
                np.max(np.abs(values - result))
            )

        row_sums = np.sum(products, axis=1)

        # Skalowanie ogranicza ryzyko przepelnienia
        # podczas obliczania sredniej i normy.

        scale = float(np.max(np.abs(result)))

        if scale == 0.0:
            mean = 0.0
            norm = 0.0
        else:
            scaled = result / scale
            mean = float(np.mean(scaled)) * scale
            norm = float(
                np.linalg.norm(scaled)
            ) * scale

        if not np.isfinite(norm):
            raise OverflowError(
                "Norma wyniku przekracza zakres float64."
            )

    return {
        "matrix_shape": A.shape,
        "vector_shape": w.shape,
        "result_shape": result.shape,
        "matrix_dtype": str(A.dtype),
        "vector_dtype": str(w.dtype),
        "result_dtype": str(result.dtype),
        "products": products,
        "row_sums": row_sums,
        "results": results,
        "result": result,
        "errors": errors,
        "all_methods_agree": all(
            np.allclose(
                values,
                result,
                rtol=1e-9,
                atol=1e-12,
            )
            for values in results.values()
        ),
        "minimum": float(np.min(result)),
        "maximum": float(np.max(result)),
        "mean": mean,
        "norm_l2": norm,
        "positive_count": int(
            np.count_nonzero(result > 0)
        ),
        "negative_count": int(
            np.count_nonzero(result < 0)
        ),
        "zero_count": int(
            np.count_nonzero(result == 0)
        ),
        "multiplication_count": A.size,
        "addition_count": (
            A.shape[0] * (A.shape[1] - 1)
        ),
    }


# ============================================================
# PREZENTACJA WYNIKOW
# ============================================================

def print_input_data(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> None:
    """
    Wyswietla dane wejsciowe.
    """

    print()
    print("=" * 90)
    print("DANE WEJSCIOWE")
    print("=" * 90)

    print(f"Macierz A: {matrix.shape}")
    print(
        np.array2string(
            matrix,
            precision=6,
        )
    )

    print()
    print(f"Wektor w: {vector.shape}")
    print(
        np.array2string(
            vector,
            precision=6,
        )
    )


def print_calculation_table(
    matrix: np.ndarray,
    vector: np.ndarray,
    analysis: dict,
) -> None:
    """
    Wyswietla iloczyny i sumy dla kazdego wiersza.
    """

    products = analysis["products"]

    print()
    print("=" * 90)
    print("SZCZEGOLOWE OBLICZENIA")
    print("=" * 90)

    for i in range(matrix.shape[0]):

        print()
        print(f"Wiersz {i + 1}:")

        print(
            f"{'Kolumna':<10}"
            f"{'A[i,j]':>18}"
            f"{'w[j]':>18}"
            f"{'Iloczyn':>18}"
        )

        print("-" * 64)

        for j in range(matrix.shape[1]):
            print(
                f"{j + 1:<10}"
                f"{matrix[i, j]:>18.6f}"
                f"{vector[j]:>18.6f}"
                f"{products[i, j]:>18.6f}"
            )

        print("-" * 64)

        print(
            f"Suma iloczynow: "
            f"{analysis['row_sums'][i]:.6f}"
        )


def print_results_table(
    analysis: dict,
) -> None:
    """
    Porownuje wyniki czterech metod.
    """

    print()
    print("=" * 90)
    print("POROWNANIE METOD MNOZENIA")
    print("=" * 90)

    for name, values in analysis["results"].items():

        formatted = np.array2string(
            values,
            precision=6,
        )

        print(f"{name:<15}: {formatted}")

        print(
            "Maksymalna roznica wzgledem @: "
            f"{analysis['errors'][name]:.12e}"
        )

    print("-" * 90)

    status = (
        "PASS"
        if analysis["all_methods_agree"]
        else "FAIL"
    )

    print("Zgodnosc czterech metod:", status)


def print_analysis(
    analysis: dict,
) -> None:
    """
    Wyswietla wlasciwosci wyniku.
    """

    print()
    print("=" * 90)
    print("ANALIZA WLASCIWOSCI WYNIKU")
    print("=" * 90)

    properties = [
        ("Ksztalt macierzy", analysis["matrix_shape"]),
        ("Ksztalt wektora", analysis["vector_shape"]),
        ("Ksztalt wyniku", analysis["result_shape"]),
        ("Typ macierzy", analysis["matrix_dtype"]),
        ("Typ wektora", analysis["vector_dtype"]),
        ("Typ wyniku", analysis["result_dtype"]),
        ("Minimum", analysis["minimum"]),
        ("Maksimum", analysis["maximum"]),
        ("Srednia", analysis["mean"]),
        ("Norma L2", analysis["norm_l2"]),
        ("Wartosci dodatnie", analysis["positive_count"]),
        ("Wartosci ujemne", analysis["negative_count"]),
        ("Wartosci zerowe", analysis["zero_count"]),
        ("Liczba mnozen", analysis["multiplication_count"]),
        ("Liczba dodawan", analysis["addition_count"]),
    ]

    for name, value in properties:

        if isinstance(value, float):
            value = f"{value:.6f}"

        print(f"{name:<40}: {value}")


def print_ascii_visualization(
    result: np.ndarray,
    width: int = 30,
) -> None:
    """
    Wyswietla dodatnie i ujemne wartosci
    wzgledem wspolnej osi zera.
    """

    validate_vector(result)
    validate_dimension(width)

    result = to_float_vector(result)

    scale = float(np.max(np.abs(result)))

    print()
    print("=" * 90)
    print("WIZUALIZACJA ASCII WEKTORA WYNIKOWEGO")
    print("=" * 90)

    print(
        f"{'':>5}"
        f"{'Wartosci ujemne':>{width}}"
        "|"
        f"{'Wartosci dodatnie':<{width}}"
    )

    for i, value in enumerate(result):

        if scale == 0.0:
            length = 0
        else:
            length = int(
                round(abs(float(value)) / scale * width)
            )

        left = "#" * length if value < 0 else ""
        right = "#" * length if value > 0 else ""

        print(
            f"y{i + 1:<4}"
            f"{left:>{width}}"
            "|"
            f"{right:<{width}}"
            f" {value:>12.6f}"
        )

    print()
    print("Wspolna skala:", f"{scale:.6f}")


# ============================================================
# AUTOMATYCZNA WERYFIKACJA
# ============================================================

def verify_results(
    matrix: np.ndarray,
    vector: np.ndarray,
    analysis: dict,
) -> dict[str, bool]:
    """
    Weryfikuje wyniki dla danych zadania 8.
    """

    A, w = prepare_inputs(matrix, vector)

    result = analysis["result"]
    products = analysis["products"]
    results = analysis["results"]

    reference = A @ w

    checks = {
        "Ksztalt macierzy": A.shape == (4, 3),
        "Ksztalt wektora": w.shape == (3,),
        "Ksztalt wyniku": result.shape == (4,),
        "Typ macierzy": A.dtype == np.float64,
        "Typ wektora": w.dtype == np.float64,
        "Typ wyniku": result.dtype == np.float64,
        "Skonczona macierz": np.all(np.isfinite(A)),
        "Skonczony wektor": np.all(np.isfinite(w)),
        "Skonczony wynik": np.all(np.isfinite(result)),
        "Ksztalt iloczynow": products.shape == A.shape,
        "Typ iloczynow": products.dtype == np.float64,
        "Skonczone iloczyny": np.all(np.isfinite(products)),
        "Iloczyny elementowe": np.allclose(products, A * w),
        "Sumy wierszy": np.allclose(
            analysis["row_sums"],
            products.sum(axis=1),
        ),
        "Sumy zgodne z wynikiem": np.allclose(
            analysis["row_sums"], result
        ),
        "Zgodnosc z referencja": np.allclose(
            result, reference
        ),
        "Zgodnosc z oczekiwanym wynikiem": np.allclose(
            result,
            EXPECTED_RESULT,
            rtol=0,
            atol=REFERENCE_ATOL,
        ),
        "Cztery metody": len(results) == 4,
        "Nazwy metod": set(results) == {
            "operator", "numpy", "manual", "broadcasting"
        },
        "Zgodnosc operatora": np.allclose(
            results["operator"], reference
        ),
        "Zgodnosc np.dot": np.allclose(
            results["numpy"], reference
        ),
        "Zgodnosc metody recznej": np.allclose(
            results["manual"], reference
        ),
        "Zgodnosc broadcastingu": np.allclose(
            results["broadcasting"], reference
        ),
        "Zgodnosc wszystkich metod": (
            analysis["all_methods_agree"]
        ),
        "Minimum": np.isclose(
            analysis["minimum"], np.min(result)
        ),
        "Maksimum": np.isclose(
            analysis["maximum"], np.max(result)
        ),
        "Srednia": np.isclose(
            analysis["mean"], np.mean(result)
        ),
        "Norma L2": np.isclose(
            analysis["norm_l2"],
            np.linalg.norm(result),
        ),
        "Wartosci dodatnie": (
            analysis["positive_count"] == 1
        ),
        "Wartosci ujemne": (
            analysis["negative_count"] == 3
        ),
        "Wartosci zerowe": (
            analysis["zero_count"] == 0
        ),
        "Liczba elementow": (
            analysis["positive_count"]
            + analysis["negative_count"]
            + analysis["zero_count"]
            == result.size
        ),
        "Liczba mnozen": (
            analysis["multiplication_count"] == 12
        ),
        "Liczba dodawan": (
            analysis["addition_count"] == 8
        ),
        "Niezalezna pamiec wyniku i macierzy": (
            not np.shares_memory(result, matrix)
        ),
        "Niezalezna pamiec wyniku i wektora": (
            not np.shares_memory(result, vector)
        ),
        "Niezalezna pamiec iloczynow i macierzy": (
            not np.shares_memory(products, matrix)
        ),
        "Niezalezna pamiec iloczynow i wektora": (
            not np.shares_memory(products, vector)
        ),
        "Zerowy wektor": np.allclose(
            multiply_matrix_vector(A, np.zeros(3)),
            np.zeros(4),
        ),
        "Macierz identycznosci": np.allclose(
            multiply_matrix_vector(np.eye(3), w),
            w,
        ),
    }

    return {
        name: bool(status)
        for name, status in checks.items()
    }


def print_verification(
    checks: dict[str, bool],
) -> None:
    """
    Wyswietla raport automatycznej weryfikacji.
    """

    print()
    print("=" * 90)
    print("AUTOMATYCZNA WERYFIKACJA")
    print("=" * 90)

    for name, status in checks.items():
        print(
            f"{name:<75} "
            f"{'PASS' if status else 'FAIL'}"
        )

    print("-" * 90)

    passed = sum(checks.values())

    print(f"WYNIK: {passed}/{len(checks)}")

    print(
        "STATUS:",
        "PASS" if all(checks.values()) else "FAIL",
    )


def print_conclusions() -> None:
    """
    Podsumowuje zadanie i zastosowania w Data Science.
    """

    print()
    print("=" * 90)
    print("WNIOSKI I ZASTOSOWANIA")
    print("=" * 90)

    print("1. Macierz (4, 3) razy wektor (3,) daje wektor (4,).")
    print("2. Kazdy wynik jest iloczynem skalarnym wiersza i wektora.")
    print("3. Operator @ i np.dot realizuja mnozenie macierzowe.")
    print("4. Broadcasting wymaga dodatkowego sumowania wierszy.")
    print("5. Cztery metody sa zgodne w granicach tolerancji.")
    print("6. Obliczenia wykorzystuja typ float64.")
    print()
    print("Zastosowania w Data Science i Machine Learning:")
    print("- Regresja liniowa: y = X @ w + b.")
    print("- Sieci neuronowe: z = W @ x + b.")
    print("- PCA: projekcja danych na kierunek skladowej.")
    print("- Transformacje liniowe wektorow.")
    print("- Obliczanie wazonych kombinacji cech.")


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main() -> int:
    """
    Uruchamia kompletne zadanie 8.
    """

    print_header()

    A, w = generate_data()

    A_original = A.copy()
    w_original = w.copy()

    analysis = analyze_multiplication(A, w)

    print_input_data(A, w)
    print_calculation_table(A, w, analysis)
    print_results_table(analysis)
    print_analysis(analysis)

    print_ascii_visualization(
        analysis["result"]
    )

    checks = verify_results(A, w, analysis)

    checks["Oryginalna macierz bez zmian"] = bool(
        np.array_equal(A, A_original)
    )

    checks["Oryginalny wektor bez zmian"] = bool(
        np.array_equal(w, w_original)
    )

    print_verification(checks)
    print_conclusions()

    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
