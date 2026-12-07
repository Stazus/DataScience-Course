"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS
Zadanie 6 - Normy wektora

Cele:
- Obliczenie norm L1, L2 i Linf.
- Wykorzystanie np.linalg.norm().
- Reczne obliczenie norm wektora.
- Normalizacja do dlugosci jednostkowej.
- Weryfikacja normy znormalizowanego wektora.
- Analiza wlasciwosci wektora.
- Prezentacja i weryfikacja wynikow.

Biblioteka numeryczna: NumPy.
"""

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 6
TASK_TITLE = "Normy wektora"

TABLE_WIDTH = 75
DECIMAL_PLACES = 6
BAR_WIDTH = 40

VECTOR_VALUES = (3, -4, 12, 0, -5)
VECTOR_SIZE = 5
VECTOR_SHAPE = (5,)
VECTOR_DTYPE = np.float64

RTOL = 1e-9
ATOL = 1e-12


# ============================================================
# 2. OCZEKIWANE WYNIKI
# ============================================================

EXPECTED_L1 = 24.0
EXPECTED_L2 = float(np.sqrt(194.0))
EXPECTED_LINF = 12.0

EXPECTED_SUM = 6.0
EXPECTED_MEAN = 1.2
EXPECTED_SUM_OF_SQUARES = 194.0

EXPECTED_MIN = -5.0
EXPECTED_MAX = 12.0

EXPECTED_POSITIVE_COUNT = 2
EXPECTED_NEGATIVE_COUNT = 2
EXPECTED_ZERO_COUNT = 1
EXPECTED_NONZERO_COUNT = 4

EXPECTED_NORMALIZED = (
    3.0 / EXPECTED_L2,
    -4.0 / EXPECTED_L2,
    12.0 / EXPECTED_L2,
    0.0,
    -5.0 / EXPECTED_L2
)

EXPECTED_NORMALIZED_L1 = EXPECTED_L1 / EXPECTED_L2
EXPECTED_NORMALIZED_L2 = 1.0
EXPECTED_NORMALIZED_LINF = EXPECTED_LINF / EXPECTED_L2

SUPPORTED_ORDERS = (1, 2, np.inf)


# ============================================================
# 3. NAGLOWEK PROGRAMU
# ============================================================

def print_header() -> None:
    """Wyswietla informacje o lekcji i konfiguracji."""

    print("=" * TABLE_WIDTH)
    print("LEARNIT - DATA SCIENTIST")
    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER}"
    )
    print(TASK_TITLE.upper())
    print("=" * TABLE_WIDTH)

    print(f"NumPy: {np.__version__}")
    print(f"Wektor: {VECTOR_VALUES}")
    print(f"Ksztalt: {VECTOR_SHAPE}")
    print(f"Liczba elementow: {VECTOR_SIZE}")
    print(f"Typ danych: {np.dtype(VECTOR_DTYPE)}")
    print(f"Dokladnosc prezentacji: {DECIMAL_PLACES}")
    print(f"Obslugiwane normy: {SUPPORTED_ORDERS}")

    print("=" * TABLE_WIDTH)


# ============================================================
# 4. TWORZENIE I WALIDACJA WEKTOROW
# ============================================================

def validate_vector(vector: np.ndarray) -> None:
    """
    Sprawdza poprawnosc jednowymiarowego wektora.

    Wektor musi:
    - byc tablica NumPy,
    - miec jeden wymiar,
    - zawierac przynajmniej jeden element,
    - zawierac skonczone liczby rzeczywiste.
    """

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


def to_float_vector(vector: np.ndarray) -> np.ndarray:
    """
    Zwraca niezalezna kopie wektora w typie float64.

    Sprawdza rowniez, czy konwersja nie powoduje
    powstania nieskonczonych wartosci.
    """

    validate_vector(vector)

    try:
        with np.errstate(over="raise", invalid="raise"):
            result = vector.astype(
                VECTOR_DTYPE,
                copy=True
            )

    except FloatingPointError as error:
        raise ValueError(
            "Wartosci przekraczaja zakres float64."
        ) from error

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Konwersja do float64 nie jest mozliwa."
        )

    return result


def create_vector(values=VECTOR_VALUES) -> np.ndarray:
    """
    Tworzy jednowymiarowy wektor typu float64.

    Akceptuje liste, krotke lub tablice NumPy.
    Domyslnie tworzy wektor z tresci zadania.
    """

    if not isinstance(
        values,
        (list, tuple, np.ndarray)
    ):
        raise TypeError(
            "Dane musza byc lista, krotka lub tablica NumPy."
        )

    if isinstance(values, (list, tuple)):
        if any(
            isinstance(value, (bool, np.bool_))
            for value in values
        ):
            raise TypeError(
                "Wartosci logiczne sa niedozwolone."
            )

    vector = np.asarray(values)

    return to_float_vector(vector)


def validate_order(order) -> None:
    """
    Sprawdza rodzaj normy.

    Obslugiwane wartosci:
    - 1: norma L1,
    - 2: norma L2,
    - np.inf: norma Linf.
    """

    if isinstance(order, (bool, np.bool_)):
        raise TypeError(
            "Rodzaj normy nie moze byc wartoscia logiczna."
        )

    if not isinstance(
        order,
        (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            "Rodzaj normy musi byc liczba rzeczywista."
        )

    if order not in SUPPORTED_ORDERS:
        raise ValueError(
            "Obslugiwane normy: 1, 2 oraz np.inf."
        )


def is_zero_vector(vector: np.ndarray) -> bool:
    """
    Sprawdza, czy wszystkie elementy wektora sa zerami.

    Wykorzystuje dokladne porownanie z zerem,
    aby nie uznawac bardzo malych liczb za zero.
    """

    validate_vector(vector)

    return bool(np.all(vector == 0))


# ============================================================
# 5. OBLICZANIE NORM WEKTORA
# ============================================================

def vector_scale(vector: np.ndarray) -> float:
    """
    Zwraca najwieksza wartosc bezwzgledna
    elementow wektora.
    """

    values = to_float_vector(vector)

    return float(np.max(np.abs(values)))


def calculate_norm(
    vector: np.ndarray,
    order=2
) -> float:
    """
    Oblicza norme wektora za pomoca np.linalg.norm().

    Skalowanie ogranicza ryzyko przepelnienia
    i niedomiaru podczas obliczen posrednich.
    """

    validate_order(order)

    values = to_float_vector(vector)
    scale = vector_scale(values)

    if scale == 0.0:
        return 0.0

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore"
        ):
            scaled = values / scale

            result = float(
                np.linalg.norm(scaled, ord=order)
            ) * scale

    except FloatingPointError as error:
        raise OverflowError(
            "Nie mozna obliczyc normy w zakresie float64."
        ) from error

    if not np.isfinite(result):
        raise OverflowError(
            "Norma przekracza zakres float64."
        )

    return result


def norm_l1(vector: np.ndarray) -> float:
    """Oblicza norme L1."""

    return calculate_norm(vector, order=1)


def norm_l2(vector: np.ndarray) -> float:
    """Oblicza norme L2."""

    return calculate_norm(vector, order=2)


def norm_linf(vector: np.ndarray) -> float:
    """Oblicza norme maksimum Linf."""

    return calculate_norm(vector, order=np.inf)


def calculate_norm_manual(
    vector: np.ndarray,
    order=2
) -> float:
    """
    Oblicza norme wedlug wzoru matematycznego,
    bez korzystania z np.linalg.norm().

    L1: suma wartosci bezwzglednych.
    L2: pierwiastek z sumy kwadratow.
    Linf: maksimum wartosci bezwzglednych.
    """

    validate_order(order)

    values = to_float_vector(vector)
    scale = vector_scale(values)

    if scale == 0.0:
        return 0.0

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore"
        ):
            scaled = values / scale

            if order == 1:
                result = float(
                    np.sum(np.abs(scaled))
                ) * scale

            elif order == 2:
                result = float(
                    np.sqrt(np.sum(scaled ** 2))
                ) * scale

            else:
                result = float(
                    np.max(np.abs(scaled))
                ) * scale

    except FloatingPointError as error:
        raise OverflowError(
            "Nie mozna obliczyc normy w zakresie float64."
        ) from error

    if not np.isfinite(result):
        raise OverflowError(
            "Norma przekracza zakres float64."
        )

    return result


def calculate_all_norms(
    vector: np.ndarray
) -> dict[str, float]:
    """Oblicza trzy normy za pomoca NumPy."""

    return {
        "L1": norm_l1(vector),
        "L2": norm_l2(vector),
        "Linf": norm_linf(vector)
    }


def calculate_all_norms_manual(
    vector: np.ndarray
) -> dict[str, float]:
    """Oblicza trzy normy wedlug wzorow."""

    return {
        "L1": calculate_norm_manual(vector, order=1),
        "L2": calculate_norm_manual(vector, order=2),
        "Linf": calculate_norm_manual(
            vector, order=np.inf
        )
    }


# ============================================================
# 6. NORMALIZACJA WEKTORA
# ============================================================

def normalize_vector(
    vector: np.ndarray,
    order=2
) -> np.ndarray:
    """
    Normalizuje wektor wzgledem wybranej normy.

    Skalowanie pozwala uniknac koniecznosci
    obliczania potencjalnie zbyt duzej normy
    oryginalnego wektora.
    """

    validate_order(order)

    values = to_float_vector(vector)
    scale = vector_scale(values)

    if scale == 0.0:
        raise ValueError(
            "Nie mozna normalizowac wektora zerowego."
        )

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
        under="ignore"
    ):
        scaled = values / scale

        denominator = calculate_norm(
            scaled, order
        )

        result = scaled / denominator

    return result


def normalize_vector_manual(
    vector: np.ndarray,
    order=2
) -> np.ndarray:
    """
    Normalizuje wektor z wykorzystaniem
    recznej metody obliczania normy.
    """

    validate_order(order)

    values = to_float_vector(vector)
    scale = vector_scale(values)

    if scale == 0.0:
        raise ValueError(
            "Nie mozna normalizowac wektora zerowego."
        )

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
        under="ignore"
    ):
        scaled = values / scale

        denominator = calculate_norm_manual(
            scaled, order
        )

        result = scaled / denominator

    return result


def normalize_l1(
    vector: np.ndarray
) -> np.ndarray:
    """Normalizuje wektor wzgledem normy L1."""

    return normalize_vector(vector, order=1)


def normalize_l2(
    vector: np.ndarray
) -> np.ndarray:
    """Normalizuje wektor wzgledem normy L2."""

    return normalize_vector(vector, order=2)


def normalize_linf(
    vector: np.ndarray
) -> np.ndarray:
    """Normalizuje wektor wzgledem normy Linf."""

    return normalize_vector(vector, order=np.inf)


def is_unit_vector(
    vector: np.ndarray,
    order=2
) -> bool:
    """
    Sprawdza, czy norma wektora jest rowna 1
    z uwzglednieniem tolerancji numerycznej.
    """

    validate_order(order)

    values = to_float_vector(vector)

    try:
        norm = calculate_norm(values, order)

    except OverflowError:
        return False

    return bool(
        np.isclose(
            norm,
            1.0,
            rtol=RTOL,
            atol=ATOL
        )
    )


def calculate_all_normalizations(
    vector: np.ndarray
) -> dict[str, np.ndarray]:
    """Zwraca trzy niezalezne normalizacje."""

    return {
        "L1": normalize_l1(vector),
        "L2": normalize_l2(vector),
        "Linf": normalize_linf(vector)
    }


# ============================================================
# 7. ANALIZA WLASCIWOSCI WEKTORA
# ============================================================

def vector_info(vector: np.ndarray) -> dict:
    """Zwraca podstawowe informacje o wektorze."""

    validate_vector(vector)

    values = to_float_vector(vector)
    norms = calculate_all_norms(values)

    return {
        "shape": vector.shape,
        "ndim": vector.ndim,
        "size": vector.size,
        "dtype": str(vector.dtype),
        "nbytes": vector.nbytes,
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "positive": int(np.count_nonzero(values > 0)),
        "negative": int(np.count_nonzero(values < 0)),
        "zero": int(np.count_nonzero(values == 0)),
        "nonzero": int(np.count_nonzero(values)),
        "scale": vector_scale(values),
        "is_zero": is_zero_vector(values),
        "norm_l1": norms["L1"],
        "norm_l2": norms["L2"],
        "norm_linf": norms["Linf"],
        "is_unit_l1": is_unit_vector(values, 1),
        "is_unit_l2": is_unit_vector(values, 2),
        "is_unit_linf": is_unit_vector(values, np.inf)
    }


def verify_results(
    vector: np.ndarray,
    norms: dict,
    manual_norms: dict,
    normalizations: dict
) -> dict[str, bool]:
    """Weryfikuje wyniki zadania 6."""

    expected = np.array(
        [3, -4, 12, 0, -5],
        dtype=np.float64
    )

    expected_norms = {
        "L1": 24.0,
        "L2": float(np.sqrt(194.0)),
        "Linf": 12.0
    }

    orders = {
        "L1": 1,
        "L2": 2,
        "Linf": np.inf
    }

    checks = {
        "Poprawny wektor": np.array_equal(
            vector, expected
        ),
        "Poprawny ksztalt": vector.shape == (5,),
        "Jeden wymiar": vector.ndim == 1,
        "Pieć elementow": vector.size == 5,
        "Typ float64": vector.dtype == np.float64,
        "Skonczone wartosci": np.all(
            np.isfinite(vector)
        ),
        "Wektor niezerowy": not is_zero_vector(vector),
        "Poprawna skala": vector_scale(vector) == 12,
        "Kolejnosc norm": (
            norms["Linf"] <= norms["L2"] <= norms["L1"]
        ),
        "Dodatnie normy": all(
            value > 0 for value in norms.values()
        )
    }

    for name, order in orders.items():
        result = normalizations[name]
        target = expected_norms[name]

        checks.update({
            f"{name}: poprawna norma": np.isclose(
                norms[name], target,
                rtol=RTOL, atol=ATOL
            ),
            f"{name}: poprawna norma reczna": np.isclose(
                manual_norms[name], target,
                rtol=RTOL, atol=ATOL
            ),
            f"{name}: zgodnosc metod": np.isclose(
                norms[name], manual_norms[name],
                rtol=RTOL, atol=ATOL
            ),
            f"{name}: poprawna normalizacja": np.allclose(
                result, expected / target,
                rtol=RTOL, atol=ATOL
            ),
            f"{name}: norma jednostkowa": is_unit_vector(
                result, order
            ),
            f"{name}: zachowanie ksztaltu": (
                result.shape == vector.shape
            ),
            f"{name}: typ float64": (
                result.dtype == np.float64
            ),
            f"{name}: skonczone wartosci": np.all(
                np.isfinite(result)
            ),
            f"{name}: zachowanie znakow": np.array_equal(
                np.sign(result), np.sign(expected)
            ),
            f"{name}: zachowanie zer": np.array_equal(
                result == 0, expected == 0
            ),
            f"{name}: odtworzenie wektora": np.allclose(
                result * target, expected,
                rtol=RTOL, atol=ATOL
            ),
            f"{name}: niezaleznosc pamieci": (
                not np.shares_memory(result, vector)
            )
        })

    checks.update({
        "Niezalezne L1 i L2": not np.shares_memory(
            normalizations["L1"], normalizations["L2"]
        ),
        "Niezalezne L1 i Linf": not np.shares_memory(
            normalizations["L1"], normalizations["Linf"]
        ),
        "Niezalezne L2 i Linf": not np.shares_memory(
            normalizations["L2"], normalizations["Linf"]
        ),
        "Oryginal bez zmian": np.array_equal(
            vector, expected
        )
    })

    return {
        name: bool(result)
        for name, result in checks.items()
    }


# ============================================================
# 8. PREZENTACJA WYNIKOW
# ============================================================

def print_vector_info(vector: np.ndarray) -> None:
    """Wyswietla informacje o wektorze."""

    info = vector_info(vector)

    print("=" * TABLE_WIDTH)
    print("INFORMACJE O WEKTORZE")
    print("=" * TABLE_WIDTH)

    print(
        "Wektor:",
        np.array2string(
            vector,
            precision=DECIMAL_PLACES
        )
    )

    for name, value in info.items():
        if isinstance(value, float):
            value = f"{value:.{DECIMAL_PLACES}f}"

        print(f"{name:<30} {value}")


def print_norms_table(
    norms: dict,
    manual_norms: dict
) -> None:
    """Wyswietla porownanie norm."""

    print("=" * TABLE_WIDTH)
    print("POROWNANIE NORM")
    print("=" * TABLE_WIDTH)

    print(
        f"{'Norma':<10}"
        f"{'NumPy':>18}"
        f"{'Reczna':>18}"
        f"{'Roznica':>18}"
    )

    print("-" * TABLE_WIDTH)

    for name in ("L1", "L2", "Linf"):
        first = norms[name]
        second = manual_norms[name]

        print(
            f"{name:<10}"
            f"{first:>18.6f}"
            f"{second:>18.6f}"
            f"{abs(first - second):>18.6e}"
        )


def print_normalizations_table(
    vector: np.ndarray,
    normalizations: dict
) -> None:
    """Wyswietla wspolrzedne po normalizacji."""

    print("=" * TABLE_WIDTH)
    print("POROWNANIE NORMALIZACJI")
    print("=" * TABLE_WIDTH)

    print(
        f"{'Indeks':<8}"
        f"{'Oryginal':>14}"
        f"{'L1':>14}"
        f"{'L2':>14}"
        f"{'Linf':>14}"
    )

    print("-" * TABLE_WIDTH)

    for index, value in enumerate(vector):
        print(
            f"{index:<8}"
            f"{value:>14.6f}"
            f"{normalizations['L1'][index]:>14.6f}"
            f"{normalizations['L2'][index]:>14.6f}"
            f"{normalizations['Linf'][index]:>14.6f}"
        )

    print("-" * TABLE_WIDTH)

    for name, order in (
        ("L1", 1),
        ("L2", 2),
        ("Linf", np.inf)
    ):
        result = normalizations[name]
        norm = calculate_norm(result, order)

        print(
            f"Norma {name} po normalizacji: "
            f"{norm:.12f}"
        )


def print_ascii_visualization(
    vector: np.ndarray,
    title: str,
    width: int = 20
) -> None:
    """Wyswietla wspolrzedne jako slupki ASCII."""

    values = to_float_vector(vector)

    if (
        isinstance(width, bool)
        or not isinstance(width, (int, np.integer))
    ):
        raise TypeError(
            "Szerokosc musi byc liczba calkowita."
        )

    if not 1 <= width <= 24:
        raise ValueError(
            "Szerokosc musi nalezec do zakresu 1-24."
        )

    scale = vector_scale(values)

    print("=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)

    print(f"Skala wykresu: {scale:.6g}")
    print("Ujemne po lewej, dodatnie po prawej.")
    print("Kazdy wykres ma wlasna skale.")

    for index, value in enumerate(values):
        if scale == 0:
            length = 0
        else:
            length = int(
                round(abs(float(value)) / scale * width)
            )

        left = "#" * length if value < 0 else ""
        right = "#" * length if value > 0 else ""

        print(
            f"v[{index}] "
            f"{left:>{width}}|"
            f"{right:<{width}} "
            f"{value:>12.6g}"
        )


def print_verification(checks: dict[str, bool]) -> None:
    """Wyswietla wyniki kontroli."""

    print("=" * TABLE_WIDTH)
    print("WERYFIKACJA WYNIKOW")
    print("=" * TABLE_WIDTH)

    for name, result in checks.items():
        status = "PASS" if result else "FAIL"

        print(f"{name:<60} {status}")

    passed = sum(bool(result) for result in checks.values())

    print("-" * TABLE_WIDTH)
    print(f"Zaliczone kontrole: {passed}/{len(checks)}")

    status = "PASS" if all(checks.values()) else "FAIL"

    print(f"STATUS KONCOWY: {status}")


def print_conclusions() -> None:
    """Wyswietla wnioski i zastosowania w Data Science."""

    print("=" * TABLE_WIDTH)
    print("WNIOSKI I ZASTOSOWANIA W DATA SCIENCE")
    print("=" * TABLE_WIDTH)

    print("1. L1 - suma wartosci bezwzglednych.")
    print("2. L2 - dlugosc euklidesowa wektora.")
    print("3. Linf - najwieksza wartosc bezwzgledna.")
    print("4. Normalizacja L2 nadaje dlugosc jednostkowa.")
    print("5. Normalizacja zachowuje kierunek wektora.")
    print("6. Wektor zerowy nie podlega normalizacji.")
    print("7. Skalowanie poprawia stabilnosc numeryczna.")
    print("8. Normy sa stosowane w regularyzacji L1 i L2.")
    print("9. Normalizacja jest stosowana w analizie podobienstwa.")
    print("10. Normy pozwalaja mierzyc odleglosci i bledy.")

    print("=" * TABLE_WIDTH)


# ============================================================
# 9. FUNKCJA GLOWNA
# ============================================================

def main() -> int:
    """Uruchamia kompletne rozwiazanie zadania 6."""

    print_header()

    vector = create_vector()

    norms = calculate_all_norms(vector)
    manual_norms = calculate_all_norms_manual(vector)

    normalizations = calculate_all_normalizations(vector)

    print_vector_info(vector)

    print_norms_table(norms, manual_norms)

    print_normalizations_table(
        vector,
        normalizations
    )

    print_ascii_visualization(
        vector,
        "WEKTOR ORYGINALNY"
    )

    print_ascii_visualization(
        normalizations["L2"],
        "WEKTOR ZNORMALIZOWANY L2"
    )

    checks = verify_results(
        vector,
        norms,
        manual_norms,
        normalizations
    )

    print_verification(checks)
    print_conclusions()

    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
