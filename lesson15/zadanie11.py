"""
Lekcja 15 - Algebra liniowa w praktyce Data Science.

Zadanie 11 - Macierz kowariancji i korelacji.

Cele:
    1. Wygenerowanie syntetycznego datasetu kwiatow.
    2. Obliczenie macierzy kowariancji.
    3. Obliczenie macierzy korelacji Pearsona.
    4. Niezalezna weryfikacja matematyczna.
    5. Identyfikacja najsilniejszej korelacji.
    6. Interpretacja kierunku i sily zaleznosci.
    7. Prezentacja pierwszych 10 obserwacji pary cech.
    8. Weryfikacja poprawnosci wynikow.
"""

import numpy as np


# ============================================================
# 1. KONFIGURACJA ZADANIA
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 11
TASK_TITLE = "Macierz kowariancji i korelacji"
TASK_DIFFICULTY = "Sredni"

TABLE_WIDTH = 100
DECIMAL_PLACES = 6
REFERENCE_DECIMAL_PLACES = 12


# ============================================================
# 2. KONFIGURACJA DATASETU
# ============================================================

RANDOM_SEED = 42

N_CLASSES = 3
N_PER_CLASS = 50
N_FEATURES = 4

N_SAMPLES = N_CLASSES * N_PER_CLASS

DATA_DTYPE = np.float64

DATASET_SHAPE = (N_SAMPLES, N_FEATURES)
LABELS_SHAPE = (N_SAMPLES,)

FEATURE_NAMES = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)

TARGET_NAMES = (
    "A",
    "B",
    "C",
)

CLASS_CENTERS = (
    (5.0, 3.4, 1.5, 0.2),
    (5.9, 2.8, 4.3, 1.3),
    (6.6, 3.0, 5.6, 2.0),
)

FEATURE_STDS = (
    0.35,
    0.35,
    0.45,
    0.25,
)


# ============================================================
# 3. KONFIGURACJA KOWARIANCJI
# ============================================================

ROWVAR = False

COVARIANCE_DDOF = 1

COVARIANCE_MATRIX_SHAPE = (
    N_FEATURES,
    N_FEATURES,
)

COVARIANCE_FORMULA = (
    "sum((x - mean_x) * (y - mean_y)) / (n - 1)"
)


# ============================================================
# 4. KONFIGURACJA KORELACJI
# ============================================================

CORRELATION_METHOD = "Pearson"

CORRELATION_MATRIX_SHAPE = (
    N_FEATURES,
    N_FEATURES,
)

CORRELATION_FORMULA = (
    "cov(x, y) / (std_x * std_y)"
)

CORRELATION_MIN = -1.0
CORRELATION_MAX = 1.0

N_MATRIX_ELEMENTS = N_FEATURES ** 2

N_DIAGONAL_ELEMENTS = N_FEATURES

N_OFF_DIAGONAL_ELEMENTS = (
    N_MATRIX_ELEMENTS - N_DIAGONAL_ELEMENTS
)

N_UNIQUE_PAIRS = (
    N_FEATURES * (N_FEATURES - 1) // 2
)


# ============================================================
# 5. INTERPRETACJA SILY KORELACJI
# ============================================================

CORRELATION_STRENGTH_THRESHOLDS = (
    0.2,
    0.4,
    0.6,
    0.8,
)

CORRELATION_STRENGTH_LABELS = (
    "Bardzo slaba",
    "Slaba",
    "Umiarkowana",
    "Silna",
    "Bardzo silna",
)

PAIR_PREVIEW_SIZE = 10


# ============================================================
# 6. DOKLADNOSC NUMERYCZNA
# ============================================================

ATOL = 1e-10
RTOL = 1e-9

DIAGONAL_ATOL = 1e-12

FLOAT64_EPSILON = np.finfo(np.float64).eps


# ============================================================
# 7. PREZENTACJA NAGLOWKA
# ============================================================

def print_header() -> None:
    """Wyswietla podstawowe informacje o zadaniu."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER}"
    )

    print(TASK_TITLE.upper())

    print("=" * TABLE_WIDTH)

    print(f"Poziom trudnosci: {TASK_DIFFICULTY}")
    print(f"NumPy: {np.__version__}")
    print(f"Seed: {RANDOM_SEED}")
    print(f"Liczba obserwacji: {N_SAMPLES}")
    print(f"Liczba cech: {N_FEATURES}")
    print(f"Liczba klas: {N_CLASSES}")
    print(f"Ksztalt datasetu: {DATASET_SHAPE}")

    print(
        f"Macierz kowariancji: "
        f"{COVARIANCE_MATRIX_SHAPE}"
    )

    print(
        f"Macierz korelacji: "
        f"{CORRELATION_MATRIX_SHAPE}"
    )

    print(
        f"Metoda korelacji: "
        f"{CORRELATION_METHOD}"
    )

    print(f"Liczba unikalnych par: {N_UNIQUE_PAIRS}")

    print("=" * TABLE_WIDTH)


# ============================================================
# 8. WALIDACJA PARAMETROW GENERATORA
# ============================================================

def validate_seed(seed: int) -> int:
    """
    Sprawdza poprawnosc ziarna generatora losowego.

    Akceptuje nieujemne liczby calkowite Python i NumPy.
    Odrzuca wartosci logiczne, liczby zmiennoprzecinkowe
    oraz ujemne liczby calkowite.
    """

    if isinstance(seed, (bool, np.bool_)):
        raise TypeError(
            "Seed nie moze byc wartoscia logiczna."
        )

    if not isinstance(seed, (int, np.integer)):
        raise TypeError(
            "Seed musi byc liczba calkowita."
        )

    seed = int(seed)

    if seed < 0:
        raise ValueError(
            "Seed musi byc nieujemny."
        )

    return seed


def validate_sample_count(n_per_class: int) -> int:
    """
    Sprawdza liczbe obserwacji przypadajacych na klase.

    Liczba obserwacji musi byc dodatnia liczba calkowita.
    """

    if isinstance(n_per_class, (bool, np.bool_)):
        raise TypeError(
            "Liczba obserwacji nie moze byc "
            "wartoscia logiczna."
        )

    if not isinstance(n_per_class, (int, np.integer)):
        raise TypeError(
            "Liczba obserwacji musi byc "
            "liczba calkowita."
        )

    n_per_class = int(n_per_class)

    if n_per_class <= 0:
        raise ValueError(
            "Liczba obserwacji musi byc dodatnia."
        )

    return n_per_class


# ============================================================
# 9. GENERATOR SYNTETYCZNEGO DATASETU
# ============================================================

def make_synthetic_flowers(
    seed: int = RANDOM_SEED,
    n_per_class: int = N_PER_CLASS,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Generuje syntetyczny dataset trzech klas kwiatow.

    Parametry:
        seed:
            Ziarno generatora liczb pseudolosowych.

        n_per_class:
            Liczba obserwacji przypadajacych na klase.

    Zwraca:
        X:
            Macierz cech o ksztalcie
            (3 * n_per_class, 4).

        y:
            Wektor etykiet klas o ksztalcie
            (3 * n_per_class,).

        feature_names:
            Lista nazw czterech cech.

        target_names:
            Lista nazw trzech klas.

    Domyslna konfiguracja:
        150 obserwacji.
        4 cechy.
        3 klasy.
        50 obserwacji w kazdej klasie.
        Seed = 42.
    """

    seed = validate_seed(seed)

    n_per_class = validate_sample_count(
        n_per_class
    )

    rng = np.random.default_rng(seed)

    centers = np.asarray(
        CLASS_CENTERS,
        dtype=DATA_DTYPE,
    )

    stds = np.asarray(
        FEATURE_STDS,
        dtype=DATA_DTYPE,
    )

    X_parts = []
    y_parts = []

    for class_index, center in enumerate(centers):

        X_class = rng.normal(
            loc=center,
            scale=stds,
            size=(n_per_class, N_FEATURES),
        )

        y_class = np.full(
            n_per_class,
            class_index,
            dtype=np.int64,
        )

        X_parts.append(X_class)
        y_parts.append(y_class)

    X = np.vstack(X_parts).astype(
        DATA_DTYPE,
        copy=False,
    )

    y = np.concatenate(y_parts)

    feature_names = list(FEATURE_NAMES)

    target_names = list(TARGET_NAMES)

    return X, y, feature_names, target_names


# ============================================================
# 10. WALIDACJA WYGENEROWANEGO DATASETU
# ============================================================

def validate_generated_dataset(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    n_per_class: int = N_PER_CLASS,
) -> None:
    """
    Sprawdza strukture i poprawnosc datasetu.

    Weryfikuje:
        - typy danych,
        - wymiary macierzy,
        - skonczonosc wartosci,
        - nazwy cech i klas,
        - zakres etykiet,
        - liczebnosc i kolejnosc klas.

    Nie modyfikuje danych wejsciowych.
    """

    n_per_class = validate_sample_count(
        n_per_class
    )

    expected_samples = N_CLASSES * n_per_class

    expected_X_shape = (
        expected_samples,
        N_FEATURES,
    )

    expected_y_shape = (
        expected_samples,
    )

    if not isinstance(X, np.ndarray):
        raise TypeError(
            "X musi byc tablica NumPy."
        )

    if not isinstance(y, np.ndarray):
        raise TypeError(
            "y musi byc tablica NumPy."
        )

    if X.shape != expected_X_shape:
        raise ValueError(
            f"Niepoprawny ksztalt X: {X.shape}. "
            f"Oczekiwano: {expected_X_shape}."
        )

    if y.shape != expected_y_shape:
        raise ValueError(
            f"Niepoprawny ksztalt y: {y.shape}. "
            f"Oczekiwano: {expected_y_shape}."
        )

    if X.dtype != np.dtype(DATA_DTYPE):
        raise TypeError(
            "X musi miec typ float64."
        )

    if y.dtype != np.dtype(np.int64):
        raise TypeError(
            "y musi miec typ int64."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "Dataset zawiera NaN lub nieskonczonosc."
        )

    if not isinstance(feature_names, (list, tuple)):
        raise TypeError(
            "Nazwy cech musza byc lista lub krotka."
        )

    if not isinstance(target_names, (list, tuple)):
        raise TypeError(
            "Nazwy klas musza byc lista lub krotka."
        )

    if not all(
        isinstance(name, str)
        for name in feature_names
    ):
        raise TypeError(
            "Nazwy cech musza byc napisami."
        )

    if not all(
        isinstance(name, str)
        for name in target_names
    ):
        raise TypeError(
            "Nazwy klas musza byc napisami."
        )

    if tuple(feature_names) != FEATURE_NAMES:
        raise ValueError(
            "Niepoprawne nazwy lub kolejnosc cech."
        )

    if tuple(target_names) != TARGET_NAMES:
        raise ValueError(
            "Niepoprawne nazwy lub kolejnosc klas."
        )

    if np.any(y < 0) or np.any(y >= N_CLASSES):
        raise ValueError(
            "Etykiety poza dozwolonym zakresem."
        )

    expected_counts = np.full(
        N_CLASSES,
        n_per_class,
        dtype=np.int64,
    )

    actual_counts = np.bincount(
        y,
        minlength=N_CLASSES,
    )

    if not np.array_equal(
        actual_counts,
        expected_counts,
    ):
        raise ValueError(
            "Niepoprawna liczebnosc klas."
        )

    expected_labels = np.repeat(
        np.arange(N_CLASSES, dtype=np.int64),
        n_per_class,
    )

    if not np.array_equal(y, expected_labels):
        raise ValueError(
            "Niepoprawna kolejnosc etykiet."
        )


# ============================================================
# 11. GENEROWANIE DATASETU Z WALIDACJA
# ============================================================

def generate_dataset(
    seed: int = RANDOM_SEED,
    n_per_class: int = N_PER_CLASS,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Generuje i automatycznie waliduje dataset.

    Zwraca dane tylko wtedy, gdy wszystkie
    wymagania strukturalne zostana spelnione.
    """

    X, y, feature_names, target_names = (
        make_synthetic_flowers(
            seed=seed,
            n_per_class=n_per_class,
        )
    )

    validate_generated_dataset(
        X,
        y,
        feature_names,
        target_names,
        n_per_class=n_per_class,
    )

    return X, y, feature_names, target_names


# ============================================================
# 12. STATYSTYKI DATASETU
# ============================================================

def dataset_info(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    n_per_class: int = N_PER_CLASS,
) -> dict:
    """
    Oblicza podstawowe statystyki datasetu.

    Uwzglednia statystyki populacji i probki.
    Nie modyfikuje danych wejsciowych.
    """

    validate_generated_dataset(
        X,
        y,
        feature_names,
        target_names,
        n_per_class=n_per_class,
    )

    class_counts = np.bincount(
        y,
        minlength=N_CLASSES,
    )

    return {
        "shape": X.shape,
        "dtype": str(X.dtype),
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(target_names),
        "n_values": X.size,
        "feature_names": tuple(feature_names),
        "target_names": tuple(target_names),
        "class_counts": class_counts,
        "class_percentages":
            class_counts / X.shape[0] * 100.0,
        "means": np.mean(X, axis=0),
        "medians": np.median(X, axis=0),
        "minimums": np.min(X, axis=0),
        "maximums": np.max(X, axis=0),
        "ranges": np.ptp(X, axis=0),
        "population_variances":
            np.var(X, axis=0, ddof=0),
        "sample_variances":
            np.var(X, axis=0, ddof=1),
        "population_stds":
            np.std(X, axis=0, ddof=0),
        "sample_stds":
            np.std(X, axis=0, ddof=1),
        "n_negative_values":
            int(np.count_nonzero(X < 0)),
        "n_zero_values":
            int(np.count_nonzero(X == 0)),
        "n_positive_values":
            int(np.count_nonzero(X > 0)),
        "n_nan_values":
            int(np.count_nonzero(np.isnan(X))),
        "n_infinite_values":
            int(np.count_nonzero(np.isinf(X))),
        "all_finite":
            bool(np.all(np.isfinite(X))),
        "memory_bytes":
            X.nbytes + y.nbytes,
    }


# ============================================================
# 13. FORMATOWANIE INFORMACJI O DATASECIE
# ============================================================

def format_dataset_info(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    n_per_class: int = N_PER_CLASS,
) -> str:
    """Przygotowuje tekstowy raport statystyk datasetu."""

    info = dataset_info(
        X,
        y,
        feature_names,
        target_names,
        n_per_class=n_per_class,
    )

    separator = "=" * TABLE_WIDTH
    divider = "-" * TABLE_WIDTH

    lines = [
        separator,
        "INFORMACJE O DATASECIE",
        separator,
        f"Ksztalt: {info['shape']}",
        f"Typ danych: {info['dtype']}",
        f"Liczba obserwacji: {info['n_samples']}",
        f"Liczba cech: {info['n_features']}",
        f"Liczba klas: {info['n_classes']}",
        f"Liczba wartosci: {info['n_values']}",
        f"Pamiec X i y: {info['memory_bytes']} B",
        "",
        divider,
        "ROZKLAD KLAS",
        divider,
        f"{'Klasa':<15}{'Liczebnosc':>15}"
        f"{'Udzial [%]':>20}",
    ]

    for index, name in enumerate(target_names):
        lines.append(
            f"{name:<15}"
            f"{info['class_counts'][index]:>15d}"
            f"{info['class_percentages'][index]:>20.2f}"
        )

    lines.extend([
        "",
        divider,
        "STATYSTYKI OPISOWE CECH",
        divider,
        f"{'Cecha':<20}"
        f"{'Srednia':>14}"
        f"{'Mediana':>14}"
        f"{'Minimum':>14}"
        f"{'Maksimum':>14}"
        f"{'Rozstep':>14}",
    ])

    for index, name in enumerate(feature_names):
        lines.append(
            f"{name:<20}"
            f"{info['means'][index]:>14.6f}"
            f"{info['medians'][index]:>14.6f}"
            f"{info['minimums'][index]:>14.6f}"
            f"{info['maximums'][index]:>14.6f}"
            f"{info['ranges'][index]:>14.6f}"
        )

    lines.extend([
        "",
        divider,
        "WARIANCJE I ODCHYLENIA STANDARDOWE",
        divider,
        f"{'Cecha':<20}"
        f"{'Var populacji':>18}"
        f"{'Var probki':>18}"
        f"{'Std populacji':>18}"
        f"{'Std probki':>18}",
    ])

    for index, name in enumerate(feature_names):
        lines.append(
            f"{name:<20}"
            f"{info['population_variances'][index]:>18.6f}"
            f"{info['sample_variances'][index]:>18.6f}"
            f"{info['population_stds'][index]:>18.6f}"
            f"{info['sample_stds'][index]:>18.6f}"
        )

    lines.extend([
        "",
        "Populacja: ddof=0, mianownik n.",
        "Probka: ddof=1, mianownik n-1.",
        "",
        divider,
        "KONTROLA JAKOSCI DANYCH",
        divider,
        f"Wartosci ujemne: {info['n_negative_values']}",
        f"Wartosci zerowe: {info['n_zero_values']}",
        f"Wartosci dodatnie: {info['n_positive_values']}",
        f"NaN: {info['n_nan_values']}",
        f"Nieskonczonosci: {info['n_infinite_values']}",
        "Wszystkie wartosci skonczone: "
        + ("TAK" if info["all_finite"] else "NIE"),
        separator,
    ])

    return "\n".join(lines)


def print_dataset_info(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    n_per_class: int = N_PER_CLASS,
) -> None:
    """Wyswietla raport statystyk datasetu."""

    print(
        format_dataset_info(
            X,
            y,
            feature_names,
            target_names,
            n_per_class=n_per_class,
        )
    )


# ============================================================
# 14. WALIDACJA MACIERZY WEJSCIOWEJ
# ============================================================

def validate_matrix(X: np.ndarray) -> None:
    """
    Sprawdza poprawnosc macierzy danych.

    Wymagania:
        - tablica NumPy,
        - dwa wymiary,
        - minimum dwie obserwacje,
        - minimum dwie cechy,
        - rzeczywiste dane numeryczne,
        - wszystkie wartosci skonczone.

    Nie modyfikuje danych wejsciowych.
    """

    if not isinstance(X, np.ndarray):
        raise TypeError(
            "Macierz musi byc tablica NumPy."
        )

    if X.ndim != 2:
        raise ValueError(
            "Macierz musi byc dwuwymiarowa."
        )

    if X.shape[0] < 2:
        raise ValueError(
            "Wymagane sa minimum dwie obserwacje."
        )

    if X.shape[1] < 2:
        raise ValueError(
            "Wymagane sa minimum dwie cechy."
        )

    if X.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            "Macierz musi zawierac rzeczywiste "
            "wartosci numeryczne."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "Macierz zawiera NaN lub nieskonczonosc."
        )


def to_float_matrix(X: np.ndarray) -> np.ndarray:
    """
    Waliduje macierz i tworzy kopie typu float64.

    Kopia zabezpiecza oryginalne dane przed
    przypadkowa modyfikacja.
    """

    validate_matrix(X)

    try:
        with np.errstate(over="raise", invalid="raise"):
            result = X.astype(
                DATA_DTYPE,
                copy=True,
            )

    except FloatingPointError as error:
        raise ValueError(
            "Nie mozna bezpiecznie przekonwertowac "
            "macierzy do float64."
        ) from error

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Konwersja utworzyla nieskonczone wartosci."
        )

    return result


# ============================================================
# 15. MACIERZ KOWARIANCJI - NUMPY
# ============================================================

def calculate_covariance_matrix(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza macierz kowariancji probki.

    Wiersze reprezentuja obserwacje.
    Kolumny reprezentuja cechy.

    Wykorzystuje np.cov z rowvar=False.

    Domyslna normalizacja NumPy:
        mianownik n-1 (ddof=1).

    Dla datasetu 150x4 zwraca macierz 4x4.
    """

    matrix = to_float_matrix(X)

    try:
        with np.errstate(over="raise", invalid="raise"):
            covariance = np.cov(
                matrix,
                rowvar=False,
            )

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny podczas obliczania "
            "macierzy kowariancji."
        ) from error

    expected_shape = (
        matrix.shape[1],
        matrix.shape[1],
    )

    if covariance.shape != expected_shape:
        raise ValueError(
            "Niepoprawny ksztalt macierzy kowariancji."
        )

    if not np.all(np.isfinite(covariance)):
        raise ValueError(
            "Macierz kowariancji zawiera "
            "nieskonczone wartosci."
        )

    return covariance


# ============================================================
# 16. CENTROWANIE MACIERZY
# ============================================================

def center_matrix(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Centruje kolumny macierzy danych.

    Zwraca:
        centered - macierz wycentrowana,
        means - srednie poszczegolnych cech.

    Nie modyfikuje oryginalnej macierzy.
    """

    matrix = to_float_matrix(X)

    try:
        with np.errstate(over="raise", invalid="raise"):
            means = np.mean(matrix, axis=0)

            centered = matrix - means

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny podczas centrowania."
        ) from error

    if not np.all(np.isfinite(means)):
        raise ValueError(
            "Srednie zawieraja nieskonczone wartosci."
        )

    if not np.all(np.isfinite(centered)):
        raise ValueError(
            "Macierz wycentrowana zawiera "
            "nieskonczone wartosci."
        )

    return centered, means


# ============================================================
# 17. KOWARIANCJA - METODA MACIERZOWA
# ============================================================

def calculate_covariance_matrix_manual(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza kowariancje bez np.cov.

    Wzor:
        C = (Xc.T @ Xc) / (n - 1)

    Xc oznacza macierz wycentrowana.
    """

    centered, _ = center_matrix(X)

    n_samples = centered.shape[0]

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            covariance = (
                centered.T @ centered
            ) / (n_samples - 1)

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny podczas recznego "
            "obliczania kowariancji."
        ) from error

    if not np.all(np.isfinite(covariance)):
        raise ValueError(
            "Macierz kowariancji zawiera "
            "nieskonczone wartosci."
        )

    return covariance


# ============================================================
# 18. KOWARIANCJA - NIEZALEZNA REFERENCJA
# ============================================================

def calculate_covariance_matrix_reference(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza kowariancje za pomoca petli.

    Nie wykorzystuje:
        - np.cov,
        - np.corrcoef,
        - np.mean,
        - mnozenia macierzowego.

    Kazdy element macierzy jest obliczany
    niezaleznie wedlug definicji matematycznej.
    """

    from math import fsum

    matrix = to_float_matrix(X)

    n_samples, n_features = matrix.shape

    covariance = np.empty(
        (n_features, n_features),
        dtype=DATA_DTYPE,
    )

    try:
        means = [
            fsum(
                float(matrix[k, j])
                for k in range(n_samples)
            ) / n_samples
            for j in range(n_features)
        ]

        for i in range(n_features):
            for j in range(n_features):

                products = (
                    (
                        float(matrix[k, i])
                        - means[i]
                    )
                    *
                    (
                        float(matrix[k, j])
                        - means[j]
                    )
                    for k in range(n_samples)
                )

                covariance[i, j] = (
                    fsum(products)
                    / (n_samples - 1)
                )

    except (OverflowError, ValueError) as error:
        raise ValueError(
            "Blad numeryczny obliczen referencyjnych."
        ) from error

    if not np.all(np.isfinite(covariance)):
        raise ValueError(
            "Referencyjna macierz kowariancji "
            "zawiera nieskonczone wartosci."
        )

    return covariance


# ============================================================
# 19. WALIDACJA MACIERZY KOWARIANCJI
# ============================================================

def validate_covariance_matrix(
    covariance: np.ndarray,
    n_features: int | None = None,
) -> None:
    """
    Sprawdza podstawowe wlasciwosci matematyczne
    macierzy kowariancji.

    Uwzglednia tolerancje arytmetyki float64.
    """

    matrix = to_float_matrix(covariance)

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            "Macierz kowariancji musi byc kwadratowa."
        )

    if n_features is not None:

        if isinstance(n_features, (bool, np.bool_)):
            raise TypeError(
                "Liczba cech musi byc liczba calkowita."
            )

        if not isinstance(n_features, (int, np.integer)):
            raise TypeError(
                "Liczba cech musi byc liczba calkowita."
            )

        if n_features < 2:
            raise ValueError(
                "Wymagane sa minimum dwie cechy."
            )

        if matrix.shape != (n_features, n_features):
            raise ValueError(
                "Macierz ma niepoprawny ksztalt."
            )

    if not np.allclose(
        matrix,
        matrix.T,
        atol=ATOL,
        rtol=RTOL,
    ):
        raise ValueError(
            "Macierz kowariancji nie jest symetryczna."
        )

    diagonal = np.diag(matrix)

    if np.any(diagonal < -ATOL):
        raise ValueError(
            "Macierz zawiera ujemne wariancje."
        )

    safe_diagonal = np.maximum(diagonal, 0.0)

    stds = np.sqrt(safe_diagonal)

    limits = np.outer(stds, stds)

    if np.any(
        np.abs(matrix) > limits + ATOL + RTOL * limits
    ):
        raise ValueError(
            "Naruszenie nierownosci "
            "Cauchyego-Schwarza."
        )

    # Skalowanie ogranicza ryzyko przepelnienia
    # podczas obliczania wartosci wlasnych.

    scale = max(
        1.0,
        float(np.max(np.abs(matrix))),
    )

    normalized = matrix / scale

    symmetric = (
        normalized + normalized.T
    ) / 2.0

    try:
        eigenvalues = np.linalg.eigvalsh(symmetric)

    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Nie mozna obliczyc wartosci wlasnych."
        ) from error

    if not np.all(np.isfinite(eigenvalues)):
        raise ValueError(
            "Niepoprawne wartosci wlasne."
        )

    if np.any(
        eigenvalues < -(ATOL / scale + RTOL)
    ):
        raise ValueError(
            "Macierz nie jest dodatnio polokreslona."
        )


# ============================================================
# 20. POROWNANIE MACIERZY KOWARIANCJI
# ============================================================

def compare_covariance_matrices(
    first: np.ndarray,
    second: np.ndarray,
) -> dict:
    """
    Porownuje dwie poprawne macierze kowariancji.

    Zwraca informacje o zgodnosci numerycznej,
    bledach absolutnych i bledzie RMSE.
    """

    validate_covariance_matrix(first)
    validate_covariance_matrix(second)

    first = to_float_matrix(first)
    second = to_float_matrix(second)

    if first.shape != second.shape:
        raise ValueError(
            "Porownywane macierze maja rozne ksztalty."
        )

    try:
        with np.errstate(over="raise", invalid="raise"):
            errors = np.abs(first - second)

            max_error = float(np.max(errors))

            if max_error == 0.0:
                mean_error = 0.0
                rmse = 0.0

            else:
                scaled_errors = errors / max_error

                mean_error = float(
                    np.mean(scaled_errors) * max_error
                )

                rmse = float(
                    np.sqrt(
                        np.mean(scaled_errors ** 2)
                    ) * max_error
                )

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny porownania macierzy."
        ) from error

    return {
        "shape": first.shape,
        "element_count": first.size,
        "exact_match": bool(
            np.array_equal(first, second)
        ),
        "allclose": bool(
            np.allclose(
                first,
                second,
                atol=ATOL,
                rtol=RTOL,
            )
        ),
        "exact_elements": int(
            np.count_nonzero(first == second)
        ),
        "close_elements": int(
            np.count_nonzero(
                np.isclose(
                    first,
                    second,
                    atol=ATOL,
                    rtol=RTOL,
                )
            )
        ),
        "max_absolute_error": max_error,
        "mean_absolute_error": mean_error,
        "rmse": rmse,
        "absolute_errors": errors,
    }


# ============================================================
# 21. KOMPLEKSOWA WERYFIKACJA KOWARIANCJI
# ============================================================

def verify_covariance_matrices(
    X: np.ndarray,
) -> dict:
    """
    Oblicza i weryfikuje trzy macierze kowariancji.

    Sprawdza:
        - poprawnosc matematyczna,
        - zgodnosc wszystkich metod,
        - zgodnosc diagonali z wariancjami,
        - symetrie macierzy.
    """

    matrix = to_float_matrix(X)

    n_features = matrix.shape[1]

    numpy_cov = calculate_covariance_matrix(matrix)

    manual_cov = (
        calculate_covariance_matrix_manual(matrix)
    )

    reference_cov = (
        calculate_covariance_matrix_reference(matrix)
    )

    matrices = {
        "numpy": numpy_cov,
        "manual": manual_cov,
        "reference": reference_cov,
    }

    for covariance in matrices.values():
        validate_covariance_matrix(
            covariance,
            n_features=n_features,
        )

    comparisons = {
        "numpy_vs_manual":
            compare_covariance_matrices(
                numpy_cov,
                manual_cov,
            ),
        "numpy_vs_reference":
            compare_covariance_matrices(
                numpy_cov,
                reference_cov,
            ),
        "manual_vs_reference":
            compare_covariance_matrices(
                manual_cov,
                reference_cov,
            ),
    }

    try:
        with np.errstate(over="raise", invalid="raise"):
            sample_variances = np.var(
                matrix,
                axis=0,
                ddof=COVARIANCE_DDOF,
            )

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny obliczania wariancji."
        ) from error

    diagonal_checks = {
        name: bool(
            np.allclose(
                np.diag(covariance),
                sample_variances,
                atol=ATOL,
                rtol=RTOL,
            )
        )
        for name, covariance in matrices.items()
    }

    symmetry_checks = {
        name: bool(
            np.allclose(
                covariance,
                covariance.T,
                atol=ATOL,
                rtol=RTOL,
            )
        )
        for name, covariance in matrices.items()
    }

    max_error = max(
        result["max_absolute_error"]
        for result in comparisons.values()
    )

    all_passed = (
        all(
            result["allclose"]
            for result in comparisons.values()
        )
        and all(diagonal_checks.values())
        and all(symmetry_checks.values())
    )

    return {
        "matrices": matrices,
        "comparisons": comparisons,
        "sample_variances": sample_variances,
        "diagonal_checks": diagonal_checks,
        "symmetry_checks": symmetry_checks,
        "max_absolute_error": max_error,
        "all_passed": bool(all_passed),
    }


# ============================================================
# 22. FORMATOWANIE TABELI MACIERZY
# ============================================================

def format_matrix_table(
    matrix: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    title: str,
    decimals: int = DECIMAL_PLACES,
) -> str:
    """
    Formatuje kwadratowa macierz numeryczna.

    Nazwy cech wystepuja w naglowkach kolumn
    oraz w pierwszej kolumnie tabeli.

    Funkcja moze obslugiwac zarowno macierz
    kowariancji, jak i macierz korelacji.
    """

    matrix = to_float_matrix(matrix)

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            "Macierz musi byc kwadratowa."
        )

    if not isinstance(feature_names, (list, tuple)):
        raise TypeError(
            "Nazwy cech musza byc lista lub krotka."
        )

    if len(feature_names) != matrix.shape[0]:
        raise ValueError(
            "Liczba nazw nie odpowiada "
            "rozmiarowi macierzy."
        )

    for name in feature_names:

        if not isinstance(name, str):
            raise TypeError(
                "Nazwa cechy musi byc tekstem."
            )

        if not name.strip():
            raise ValueError(
                "Nazwa cechy nie moze byc pusta."
            )

        if not name.isprintable():
            raise ValueError(
                "Nazwa zawiera niedozwolone znaki."
            )

    if len(set(feature_names)) != len(feature_names):
        raise ValueError(
            "Nazwy cech musza byc unikalne."
        )

    if not isinstance(title, str):
        raise TypeError(
            "Tytul musi byc tekstem."
        )

    if not title.strip() or not title.isprintable():
        raise ValueError(
            "Niepoprawny tytul tabeli."
        )

    if isinstance(decimals, (bool, np.bool_)):
        raise TypeError(
            "Dokladnosc musi byc liczba calkowita."
        )

    if not isinstance(decimals, (int, np.integer)):
        raise TypeError(
            "Dokladnosc musi byc liczba calkowita."
        )

    if not 0 <= decimals <= 16:
        raise ValueError(
            "Dokladnosc musi nalezec do zakresu 0-16."
        )

    decimals = int(decimals)

    formatted = [
        [
            f"{value:.{decimals}f}"
            for value in row
        ]
        for row in matrix
    ]

    row_width = max(
        20,
        max(len(name) for name in feature_names) + 2,
    )

    column_width = max(
        19,
        max(len(name) for name in feature_names) + 2,
        max(
            len(value)
            for row in formatted
            for value in row
        ) + 2,
    )

    table_width = (
        row_width
        + len(feature_names) * column_width
    )

    lines = [
        title,
        "-" * table_width,
        f"{'Cecha':<{row_width}}"
        + "".join(
            f"{name:>{column_width}}"
            for name in feature_names
        ),
        "-" * table_width,
    ]

    for i, name in enumerate(feature_names):

        lines.append(
            f"{name:<{row_width}}"
            + "".join(
                f"{value:>{column_width}}"
                for value in formatted[i]
            )
        )

    lines.append("-" * table_width)

    return "\n".join(lines)


# ============================================================
# 23. RAPORT MACIERZY KOWARIANCJI
# ============================================================

def format_covariance_report(
    X: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> str:
    """
    Przygotowuje kompletny raport kowariancji.

    Glowna macierz jest obliczana za pomoca
    np.cov(X, rowvar=False).

    Dwie dodatkowe metody sluza do weryfikacji.
    """

    report = verify_covariance_matrices(X)

    covariance = report["matrices"]["numpy"]

    lines = [
        "=" * TABLE_WIDTH,
        "ANALIZA MACIERZY KOWARIANCJI",
        "=" * TABLE_WIDTH,
        f"Liczba obserwacji: {X.shape[0]}",
        f"Liczba cech: {X.shape[1]}",
        f"Ksztalt macierzy: {covariance.shape}",
        f"Metoda: np.cov(X, rowvar=False)",
        f"Normalizacja: n - {COVARIANCE_DDOF}",
        "",
        format_matrix_table(
            covariance,
            feature_names,
            "MACIERZ KOWARIANCJI",
        ),
        "",
        "WARIANCJE NA DIAGONALI",
        "-" * TABLE_WIDTH,
    ]

    for name, variance in zip(
        feature_names,
        np.diag(covariance),
    ):
        lines.append(
            f"{name:<20} "
            f"{variance:.{DECIMAL_PLACES}f}"
        )

    lines.extend([
        "",
        "WERYFIKACJA TRZECH METOD",
        "-" * TABLE_WIDTH,
    ])

    for name, result in report["comparisons"].items():

        lines.extend([
            name.upper(),
            (
                "Zgodne elementy: "
                f"{result['close_elements']}/"
                f"{result['element_count']}"
            ),
            (
                "Maksymalny blad: "
                f"{result['max_absolute_error']:.16e}"
            ),
            (
                "Sredni blad: "
                f"{result['mean_absolute_error']:.16e}"
            ),
            f"RMSE: {result['rmse']:.16e}",
            (
                "Status: "
                + ("PASS" if result["allclose"] else "FAIL")
            ),
            "",
        ])

    lines.extend([
        "WLASCIWOSCI MATEMATYCZNE",
        "-" * TABLE_WIDTH,
        (
            "Symetria: "
            + (
                "PASS"
                if all(report["symmetry_checks"].values())
                else "FAIL"
            )
        ),
        (
            "Zgodnosc diagonali z wariancjami: "
            + (
                "PASS"
                if all(report["diagonal_checks"].values())
                else "FAIL"
            )
        ),
        (
            "Dodatnia polokreslonosc: PASS"
        ),
        "",
        "INTERPRETACJA KOWARIANCJI",
        "-" * TABLE_WIDTH,
        "Dodatnia: tendencja do wspolnego wzrostu cech.",
        "Ujemna: tendencja do przeciwnych zmian cech.",
        "Bliska zeru: niewielka wspolzmiennosc w danej skali; sile zaleznosci ocenia korelacja.",
        "Diagonala: wariancje poszczegolnych cech.",
        "Kowariancja zalezy od skali pomiaru.",
        "Korelacja umozliwia porownanie sily zaleznosci.",
        "",
        (
            "STATUS KOWARIANCJI: "
            + ("PASS" if report["all_passed"] else "FAIL")
        ),
        "=" * TABLE_WIDTH,
    ])

    return "\n".join(lines)


def print_covariance_report(
    X: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> None:
    """Wyswietla raport kowariancji."""

    print(
        format_covariance_report(
            X,
            feature_names,
        )
    )


# ============================================================
# 24. ODCHYLENIA STANDARDOWE PROBKI
# ============================================================

def calculate_sample_standard_deviations(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza odchylenia standardowe poszczegolnych cech.

    Wykorzystuje ddof=1, zgodnie z kowariancja probki.
    """

    matrix = to_float_matrix(X)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            stds = np.std(
                matrix,
                axis=0,
                ddof=COVARIANCE_DDOF,
            )

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny obliczania "
            "odchylen standardowych."
        ) from error

    if not np.all(np.isfinite(stds)):
        raise ValueError(
            "Odchylenia standardowe zawieraja "
            "nieskonczone wartosci."
        )

    return stds


# ============================================================
# 25. WALIDACJA DANYCH DO KORELACJI
# ============================================================

def validate_correlation_input(
    X: np.ndarray,
) -> None:
    """
    Sprawdza dane wejsciowe korelacji Pearsona.

    Korelacja nie jest zdefiniowana dla cech
    o zerowym odchyleniu standardowym.
    """

    matrix = to_float_matrix(X)

    constant_columns = np.flatnonzero(
        np.all(matrix == matrix[0], axis=0)
    )

    if constant_columns.size:
        raise ValueError(
            "Korelacja niezdefiniowana dla "
            "stalych cech. Indeksy: "
            f"{constant_columns.tolist()}"
        )

    stds = calculate_sample_standard_deviations(
        matrix
    )

    invalid_columns = np.flatnonzero(
        stds <= 0.0
    )

    if invalid_columns.size:
        raise ValueError(
            "Zerowe odchylenie standardowe. "
            f"Indeksy: {invalid_columns.tolist()}"
        )


# ============================================================
# 26. MACIERZ KORELACJI - NUMPY
# ============================================================

def calculate_correlation_matrix(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza macierz korelacji Pearsona.

    Wiersze X oznaczaja obserwacje.
    Kolumny X oznaczaja cechy.

    Wynik:
        Kwadratowa macierz korelacji cech,
        o wartosciach z zakresu [-1, 1].
    """

    matrix = to_float_matrix(X)

    validate_correlation_input(matrix)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            correlation = np.corrcoef(
                matrix,
                rowvar=ROWVAR,
            )

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny obliczania korelacji."
        ) from error

    n_features = matrix.shape[1]

    if correlation.shape != (
        n_features,
        n_features,
    ):
        raise ValueError(
            "Niepoprawny ksztalt macierzy korelacji."
        )

    if not np.all(np.isfinite(correlation)):
        raise ValueError(
            "Macierz korelacji zawiera "
            "nieskonczone wartosci."
        )

    if np.any(
        np.abs(correlation) > CORRELATION_MAX + ATOL
    ):
        raise ValueError(
            "Korelacja poza dopuszczalnym zakresem."
        )

    if not np.allclose(
        np.diag(correlation),
        1.0,
        atol=DIAGONAL_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            "Niepoprawna diagonala macierzy korelacji."
        )

    return correlation


# ============================================================
# 27. MACIERZ KORELACJI - METODA KOWARIANCJI
# ============================================================

def calculate_correlation_matrix_manual(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza korelacje Pearsona na podstawie
    macierzy kowariancji i odchylen standardowych.

    Wzor:
        R[i, j] = C[i, j] / (s[i] * s[j])

    Nie wykorzystuje np.corrcoef().
    """

    matrix = to_float_matrix(X)

    validate_correlation_input(matrix)

    covariance = calculate_covariance_matrix_manual(
        matrix
    )

    stds = calculate_sample_standard_deviations(
        matrix
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            denominator = np.outer(stds, stds)

            if np.any(denominator <= 0):
                raise ValueError(
                    "Niepoprawny mianownik korelacji."
                )

            correlation = covariance / denominator

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny recznego "
            "obliczania korelacji."
        ) from error

    if not np.all(np.isfinite(correlation)):
        raise ValueError(
            "Macierz korelacji zawiera "
            "nieskonczone wartosci."
        )

    if np.any(np.abs(correlation) > 1.0 + ATOL):
        raise ValueError(
            "Korelacja poza dopuszczalnym zakresem."
        )

    return np.clip(
        correlation,
        CORRELATION_MIN,
        CORRELATION_MAX,
    )


# ============================================================
# 28. MACIERZ KORELACJI - METODA REFERENCYJNA
# ============================================================

def calculate_correlation_matrix_reference(
    X: np.ndarray,
) -> np.ndarray:
    """
    Oblicza korelacje bezposrednio ze wzoru Pearsona.

    Kazda para cech jest analizowana oddzielnie.

    Nie wykorzystuje:
        np.corrcoef(),
        np.cov(),
        gotowej macierzy kowariancji.
    """

    matrix = to_float_matrix(X)

    validate_correlation_input(matrix)

    n_samples, n_features = matrix.shape

    correlation = np.empty(
        (n_features, n_features),
        dtype=DATA_DTYPE,
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
        ):
            means = (
                np.sum(matrix, axis=0)
                / n_samples
            )

            for i in range(n_features):

                x = matrix[:, i] - means[i]

                norm_x = np.sqrt(
                    np.sum(x * x)
                )

                for j in range(i, n_features):

                    y = matrix[:, j] - means[j]

                    norm_y = np.sqrt(
                        np.sum(y * y)
                    )

                    if norm_x <= 0 or norm_y <= 0:
                        raise ValueError(
                            "Zerowa norma "
                            "wycentrowanej cechy."
                        )

                    normalized_x = x / norm_x

                    normalized_y = y / norm_y

                    value = np.sum(
                        normalized_x * normalized_y
                    )

                    correlation[i, j] = value
                    correlation[j, i] = value

    except FloatingPointError as error:
        raise ValueError(
            "Blad numeryczny referencyjnego "
            "obliczania korelacji."
        ) from error

    if not np.all(np.isfinite(correlation)):
        raise ValueError(
            "Macierz referencyjna zawiera "
            "nieskonczone wartosci."
        )

    if np.any(np.abs(correlation) > 1.0 + ATOL):
        raise ValueError(
            "Korelacja referencyjna poza zakresem."
        )

    return np.clip(
        correlation,
        CORRELATION_MIN,
        CORRELATION_MAX,
    )


# ============================================================
# 29. WALIDACJA MACIERZY KORELACJI
# ============================================================

def validate_correlation_matrix(
    correlation: np.ndarray,
    n_features: int | None = None,
) -> None:
    """
    Sprawdza wlasciwosci matematyczne
    macierzy korelacji Pearsona.
    """

    matrix = to_float_matrix(correlation)

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            "Macierz korelacji musi byc kwadratowa."
        )

    if n_features is not None:

        if isinstance(n_features, (bool, np.bool_)):
            raise TypeError(
                "Liczba cech musi byc liczba calkowita."
            )

        if not isinstance(n_features, (int, np.integer)):
            raise TypeError(
                "Liczba cech musi byc liczba calkowita."
            )

        if n_features < 2:
            raise ValueError(
                "Wymagane sa minimum dwie cechy."
            )

        if matrix.shape != (n_features, n_features):
            raise ValueError(
                "Niepoprawny ksztalt macierzy."
            )

    if np.any(matrix < CORRELATION_MIN - ATOL):
        raise ValueError(
            "Korelacja ponizej dolnej granicy."
        )

    if np.any(matrix > CORRELATION_MAX + ATOL):
        raise ValueError(
            "Korelacja powyzej gornej granicy."
        )

    if not np.allclose(
        matrix,
        matrix.T,
        atol=ATOL,
        rtol=RTOL,
    ):
        raise ValueError(
            "Macierz korelacji nie jest symetryczna."
        )

    if not np.allclose(
        np.diag(matrix),
        1.0,
        atol=DIAGONAL_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            "Diagonala musi zawierac jedynki."
        )

    symmetric = (
        matrix + matrix.T
    ) / 2.0

    try:
        eigenvalues = np.linalg.eigvalsh(
            symmetric
        )

    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Nie mozna obliczyc wartosci wlasnych."
        ) from error

    if not np.all(np.isfinite(eigenvalues)):
        raise ValueError(
            "Niepoprawne wartosci wlasne."
        )

    if np.any(eigenvalues < -ATOL):
        raise ValueError(
            "Macierz korelacji nie jest "
            "dodatnio polokreslona."
        )


# ============================================================
# 30. POROWNANIE MACIERZY KORELACJI
# ============================================================

def compare_correlation_matrices(
    first: np.ndarray,
    second: np.ndarray,
) -> dict:
    """
    Porownuje dwie poprawne macierze korelacji.

    Zwraca informacje o zgodnosci elementow,
    bledach absolutnych oraz RMSE.
    """

    validate_correlation_matrix(first)
    validate_correlation_matrix(second)

    first = to_float_matrix(first)
    second = to_float_matrix(second)

    if first.shape != second.shape:
        raise ValueError(
            "Porownywane macierze maja rozne ksztalty."
        )

    errors = np.abs(first - second)

    return {
        "shape": first.shape,
        "element_count": first.size,
        "exact_match": bool(
            np.array_equal(first, second)
        ),
        "allclose": bool(
            np.allclose(
                first,
                second,
                atol=ATOL,
                rtol=RTOL,
            )
        ),
        "exact_elements": int(
            np.count_nonzero(first == second)
        ),
        "close_elements": int(
            np.count_nonzero(
                np.isclose(
                    first,
                    second,
                    atol=ATOL,
                    rtol=RTOL,
                )
            )
        ),
        "max_absolute_error": float(
            np.max(errors)
        ),
        "mean_absolute_error": float(
            np.mean(errors)
        ),
        "rmse": float(
            np.sqrt(np.mean(errors ** 2))
        ),
        "absolute_errors": errors,
    }


# ============================================================
# 31. KOMPLEKSOWA WERYFIKACJA KORELACJI
# ============================================================

def verify_correlation_matrices(
    X: np.ndarray,
) -> dict:
    """
    Oblicza i weryfikuje trzy macierze korelacji.

    Sprawdza zgodnosc metod, symetrie,
    diagonale, zakres i wartosci wlasne.
    """

    matrix = to_float_matrix(X)

    validate_correlation_input(matrix)

    n_features = matrix.shape[1]

    matrices = {
        "numpy":
            calculate_correlation_matrix(matrix),
        "manual":
            calculate_correlation_matrix_manual(matrix),
        "reference":
            calculate_correlation_matrix_reference(matrix),
    }

    for correlation in matrices.values():
        validate_correlation_matrix(
            correlation,
            n_features=n_features,
        )

    comparisons = {
        "numpy_vs_manual":
            compare_correlation_matrices(
                matrices["numpy"],
                matrices["manual"],
            ),
        "numpy_vs_reference":
            compare_correlation_matrices(
                matrices["numpy"],
                matrices["reference"],
            ),
        "manual_vs_reference":
            compare_correlation_matrices(
                matrices["manual"],
                matrices["reference"],
            ),
    }

    diagonal_checks = {
        name: bool(
            np.allclose(
                np.diag(correlation),
                1.0,
                atol=DIAGONAL_ATOL,
                rtol=0.0,
            )
        )
        for name, correlation in matrices.items()
    }

    symmetry_checks = {
        name: bool(
            np.allclose(
                correlation,
                correlation.T,
                atol=ATOL,
                rtol=RTOL,
            )
        )
        for name, correlation in matrices.items()
    }

    range_checks = {
        name: bool(
            np.all(
                correlation >= CORRELATION_MIN - ATOL
            )
            and np.all(
                correlation <= CORRELATION_MAX + ATOL
            )
        )
        for name, correlation in matrices.items()
    }

    eigenvalues = {
        name: np.linalg.eigvalsh(
            (correlation + correlation.T) / 2.0
        )
        for name, correlation in matrices.items()
    }

    psd_checks = {
        name: bool(
            np.all(values >= -ATOL)
        )
        for name, values in eigenvalues.items()
    }

    max_error = max(
        result["max_absolute_error"]
        for result in comparisons.values()
    )

    all_passed = (
        all(
            result["allclose"]
            for result in comparisons.values()
        )
        and all(diagonal_checks.values())
        and all(symmetry_checks.values())
        and all(range_checks.values())
        and all(psd_checks.values())
    )

    return {
        "matrices": matrices,
        "comparisons": comparisons,
        "diagonal_checks": diagonal_checks,
        "symmetry_checks": symmetry_checks,
        "range_checks": range_checks,
        "eigenvalues": eigenvalues,
        "psd_checks": psd_checks,
        "max_absolute_error": max_error,
        "all_passed": bool(all_passed),
    }


# ============================================================
# 32. RAPORT MACIERZY KORELACJI
# ============================================================

def format_correlation_report(
    X: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> str:
    """
    Przygotowuje kompletny raport korelacji Pearsona.

    Raport zawiera:
        - macierz korelacji NumPy,
        - odchylenia standardowe,
        - porownanie trzech metod,
        - wlasciwosci matematyczne,
        - wartosci wlasne,
        - interpretacje wspolczynnikow.
    """

    report = verify_correlation_matrices(X)

    correlation = report["matrices"]["numpy"]

    stds = calculate_sample_standard_deviations(X)

    lines = [
        "=" * TABLE_WIDTH,
        "ANALIZA MACIERZY KORELACJI",
        "=" * TABLE_WIDTH,
        f"Liczba obserwacji: {X.shape[0]}",
        f"Liczba cech: {X.shape[1]}",
        f"Ksztalt macierzy: {correlation.shape}",
        f"Metoda: {CORRELATION_METHOD}",
        "Funkcja: np.corrcoef(X, rowvar=False)",
        "Zakres wspolczynnikow: [-1, 1]",
        "",
        format_matrix_table(
            correlation,
            feature_names,
            "MACIERZ KORELACJI PEARSONA",
        ),
        "",
        "ODCHYLENIA STANDARDOWE PROBKI",
        "-" * TABLE_WIDTH,
    ]

    for name, value in zip(feature_names, stds):
        lines.append(
            f"{name:<20} "
            f"{value:.{DECIMAL_PLACES}f}"
        )

    lines.extend([
        "",
        "WERYFIKACJA TRZECH METOD",
        "-" * TABLE_WIDTH,
    ])

    for name, result in report["comparisons"].items():

        lines.extend([
            name.upper(),
            (
                "Identyczne elementy: "
                f"{result['exact_elements']}/"
                f"{result['element_count']}"
            ),
            (
                "Zgodne elementy: "
                f"{result['close_elements']}/"
                f"{result['element_count']}"
            ),
            (
                "Maksymalny blad: "
                f"{result['max_absolute_error']:.16e}"
            ),
            (
                "Sredni blad: "
                f"{result['mean_absolute_error']:.16e}"
            ),
            f"RMSE: {result['rmse']:.16e}",
            (
                "Status: "
                + ("PASS" if result["allclose"] else "FAIL")
            ),
            "",
        ])

    lines.extend([
        "WLASCIWOSCI MATEMATYCZNE",
        "-" * TABLE_WIDTH,
    ])

    for label, key in [
        ("Symetria", "symmetry_checks"),
        ("Diagonala", "diagonal_checks"),
        ("Zakres wartosci", "range_checks"),
        ("Dodatnia polokreslonosc", "psd_checks"),
    ]:
        status = (
            "PASS"
            if all(report[key].values())
            else "FAIL"
        )

        lines.append(f"{label}: {status}")

    lines.extend([
        "",
        "WARTOSCI WLASNE MACIERZY KORELACJI",
        "-" * TABLE_WIDTH,
    ])

    for name, values in report["eigenvalues"].items():

        lines.append(name.upper())

        for index, value in enumerate(values, 1):

            lines.append(
                f"lambda_{index}: "
                f"{value:.{REFERENCE_DECIMAL_PLACES}f}"
            )

        lines.append(
            "Suma wartosci wlasnych: "
            f"{np.sum(values):.{REFERENCE_DECIMAL_PLACES}f}"
        )

        lines.append("")

    lines.extend([
        "INTERPRETACJA KORELACJI",
        "-" * TABLE_WIDTH,
        "+1: idealna dodatnia zaleznosc liniowa.",
        "-1: idealna ujemna zaleznosc liniowa.",
        " 0: brak korelacji liniowej.",
        "Dodatnia: cechy maja tendencje do wspolnego wzrostu.",
        "Ujemna: cechy maja tendencje do przeciwnych zmian.",
        "Korelacja jest bezwymiarowa.",
        "Korelacja nie oznacza przyczynowosci.",
        "Zerowa korelacja nie wyklucza zaleznosci nieliniowej.",
        "",
        (
            "Maksymalny blad wszystkich metod: "
            f"{report['max_absolute_error']:.16e}"
        ),
        "",
        (
            "STATUS KORELACJI: "
            + ("PASS" if report["all_passed"] else "FAIL")
        ),
        "=" * TABLE_WIDTH,
    ])

    return "\n".join(lines)


def print_correlation_report(
    X: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> None:
    """Wyswietla raport korelacji Pearsona."""

    print(
        format_correlation_report(
            X,
            feature_names,
        )
    )


# ============================================================
# 33. WALIDACJA NAZW CECH
# ============================================================

def validate_feature_names(
    feature_names: list[str] | tuple[str, ...],
    n_features: int,
) -> None:
    """Sprawdza liczbe, typ i unikalnosc nazw cech."""

    if isinstance(n_features, (bool, np.bool_)):
        raise TypeError(
            "Liczba cech musi byc liczba calkowita."
        )

    if not isinstance(n_features, (int, np.integer)):
        raise TypeError(
            "Liczba cech musi byc liczba calkowita."
        )

    if n_features < 2:
        raise ValueError(
            "Wymagane sa minimum dwie cechy."
        )

    if not isinstance(feature_names, (list, tuple)):
        raise TypeError(
            "Nazwy cech musza byc lista lub krotka."
        )

    if len(feature_names) != n_features:
        raise ValueError(
            "Niepoprawna liczba nazw cech."
        )

    if not all(
        isinstance(name, str)
        for name in feature_names
    ):
        raise TypeError(
            "Wszystkie nazwy cech musza byc tekstem."
        )

    if any(
        not name.strip()
        for name in feature_names
    ):
        raise ValueError(
            "Nazwa cechy nie moze byc pusta."
        )

    if len(set(feature_names)) != n_features:
        raise ValueError(
            "Nazwy cech musza byc unikalne."
        )


# ============================================================
# 34. NAJSILNIEJSZA KORELACJA - INDEKSY
# ============================================================

def find_strongest_correlation_indices(
    correlation: np.ndarray,
) -> tuple[int, int]:
    """
    Wyszukuje pare roznych cech o najwiekszej
    bezwzglednej wartosci korelacji.

    Diagonala jest jawnie wykluczana.

    W przypadku remisu wybierana jest pierwsza
    para zgodnie z kolejnoscia wierszy macierzy.
    """

    validate_correlation_matrix(correlation)

    matrix = to_float_matrix(correlation)

    n_features = matrix.shape[0]

    scores = np.abs(
        matrix - np.eye(n_features)
    )

    np.fill_diagonal(scores, -np.inf)

    flat_index = np.argmax(scores)

    i, j = np.unravel_index(
        flat_index,
        scores.shape,
    )

    return int(i), int(j)


# ============================================================
# 35. NAJSILNIEJSZA KORELACJA - INFORMACJE
# ============================================================

def find_strongest_correlation(
    correlation: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> dict:
    """
    Zwraca indeksy, nazwy oraz wspolczynnik
    najsilniej skorelowanej pary cech.
    """

    validate_correlation_matrix(correlation)

    validate_feature_names(
        feature_names,
        correlation.shape[0],
    )

    i, j = find_strongest_correlation_indices(
        correlation
    )

    value = float(correlation[i, j])

    return {
        "indices": (i, j),
        "feature_1": feature_names[i],
        "feature_2": feature_names[j],
        "correlation": value,
        "absolute_correlation": abs(value),
    }


# ============================================================
# 36. WALIDACJA WSPOLCZYNNIKA KORELACJI
# ============================================================

def validate_correlation_value(
    value: float,
) -> float:
    """
    Sprawdza typ, skonczonosc i zakres wspolczynnika.

    Dopuszcza minimalne odchylenia numeryczne
    od przedzialu [-1, 1] zgodnie z ATOL.
    """

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "Wspolczynnik musi byc liczba rzeczywista."
        )

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(
            "Wspolczynnik musi byc liczba rzeczywista."
        )

    if not np.isfinite(value):
        raise ValueError(
            "Wspolczynnik musi byc skonczony."
        )

    if (
        value < CORRELATION_MIN - ATOL
        or value > CORRELATION_MAX + ATOL
    ):
        raise ValueError(
            "Wspolczynnik poza zakresem [-1, 1]."
        )

    return float(
        np.clip(
            value,
            CORRELATION_MIN,
            CORRELATION_MAX,
        )
    )


# ============================================================
# 37. KLASYFIKACJA SILY KORELACJI
# ============================================================

def classify_correlation_strength(
    value: float,
) -> str:
    """
    Klasyfikuje sile na podstawie modulu korelacji.

    Przedzialy:
        [0.0, 0.2) - Bardzo slaba
        [0.2, 0.4) - Slaba
        [0.4, 0.6) - Umiarkowana
        [0.6, 0.8) - Silna
        [0.8, 1.0] - Bardzo silna
    """

    absolute_value = abs(
        validate_correlation_value(value)
    )

    for threshold, label in zip(
        CORRELATION_STRENGTH_THRESHOLDS,
        CORRELATION_STRENGTH_LABELS,
    ):
        if absolute_value < threshold:
            return label

    return CORRELATION_STRENGTH_LABELS[-1]


# ============================================================
# 38. KLASYFIKACJA KIERUNKU KORELACJI
# ============================================================

def classify_correlation_direction(
    value: float,
) -> str:
    """Okresla kierunek zaleznosci liniowej."""

    value = validate_correlation_value(value)

    if value > 0.0:
        return "Dodatnia"

    if value < 0.0:
        return "Ujemna"

    return "Zerowa"


# ============================================================
# 39. INTERPRETACJA KORELACJI
# ============================================================

def interpret_correlation(
    value: float,
) -> dict:
    """
    Zwraca sile, kierunek i interpretacje
    wspolczynnika korelacji Pearsona.
    """

    value = validate_correlation_value(value)

    strength = classify_correlation_strength(value)
    direction = classify_correlation_direction(value)

    if value == 0.0:

        description = (
            "Brak korelacji liniowej. "
            "Nie wyklucza to zaleznosci nieliniowej."
        )

    elif value == 1.0:

        description = (
            "Idealna dodatnia zaleznosc liniowa."
        )

    elif value == -1.0:

        description = (
            "Idealna ujemna zaleznosc liniowa."
        )

    elif value > 0.0:

        description = (
            f"{strength} dodatnia korelacja liniowa. "
            "Wraz ze wzrostem jednej cechy "
            "druga ma tendencje do wzrostu."
        )

    else:

        description = (
            f"{strength} ujemna korelacja liniowa. "
            "Wraz ze wzrostem jednej cechy "
            "druga ma tendencje do spadku."
        )

    return {
        "correlation": value,
        "absolute_correlation": abs(value),
        "strength": strength,
        "direction": direction,
        "description": description,
        "causality_warning": (
            "Korelacja nie oznacza przyczynowosci."
        ),
    }


# ============================================================
# 40. ANALIZA NAJSILNIEJSZEJ KORELACJI
# ============================================================

def analyze_strongest_correlation(
    correlation: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> dict:
    """
    Laczy wyszukiwanie najsilniejszej pary
    z automatyczna interpretacja korelacji.
    """

    pair = find_strongest_correlation(
        correlation,
        feature_names,
    )

    interpretation = interpret_correlation(
        pair["correlation"]
    )

    return {
        **pair,
        "strength": interpretation["strength"],
        "direction": interpretation["direction"],
        "description": interpretation["description"],
        "causality_warning": (
            interpretation["causality_warning"]
        ),
    }


# ============================================================
# 41. ANALIZA WSZYSTKICH UNIKALNYCH PAR CECH
# ============================================================

def analyze_correlation_pairs(
    correlation: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> list[dict]:
    """
    Analizuje wszystkie unikalne pary cech.

    Pomija diagonale oraz symetryczne duplikaty.
    Sortuje malejaco wedlug modulu korelacji.
    """

    matrix = to_float_matrix(correlation)

    validate_correlation_matrix(matrix)

    n_features = matrix.shape[0]

    validate_feature_names(
        feature_names,
        n_features,
    )

    pairs = []

    for i in range(n_features):

        for j in range(i + 1, n_features):

            interpretation = interpret_correlation(
                float(matrix[i, j])
            )

            pairs.append({
                "indices": (i, j),
                "feature_1": feature_names[i],
                "feature_2": feature_names[j],
                **interpretation,
            })

    pairs.sort(
        key=lambda pair: (
            -pair["absolute_correlation"],
            pair["indices"],
        )
    )

    for rank, pair in enumerate(pairs, start=1):
        pair["rank"] = rank

    return pairs


# ============================================================
# 42. PODSUMOWANIE WSZYSTKICH PAR KORELACJI
# ============================================================

def summarize_correlation_pairs(
    correlation: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> dict:
    """
    Oblicza statystyki kierunku i sily korelacji.
    """

    pairs = analyze_correlation_pairs(
        correlation,
        feature_names,
    )

    direction_counts = {
        "Dodatnia": 0,
        "Ujemna": 0,
        "Zerowa": 0,
    }

    strength_counts = {
        label: 0
        for label in CORRELATION_STRENGTH_LABELS
    }

    for pair in pairs:

        direction_counts[pair["direction"]] += 1

        strength_counts[pair["strength"]] += 1

    values = np.array(
        [pair["correlation"] for pair in pairs],
        dtype=DATA_DTYPE,
    )

    absolute_values = np.abs(values)

    return {
        "n_features": correlation.shape[0],
        "n_pairs": len(pairs),
        "pairs": pairs,
        "direction_counts": direction_counts,
        "strength_counts": strength_counts,
        "strongest_pair": pairs[0].copy(),
        "weakest_pair": pairs[-1].copy(),
        "mean_correlation": float(np.mean(values)),
        "mean_absolute_correlation": float(
            np.mean(absolute_values)
        ),
        "median_absolute_correlation": float(
            np.median(absolute_values)
        ),
        "min_correlation": float(np.min(values)),
        "max_correlation": float(np.max(values)),
    }


# ============================================================
# 43. FORMATOWANIE RANKINGU KORELACJI
# ============================================================

def format_correlation_ranking(
    correlation: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> str:
    """
    Przygotowuje tekstowy ranking wszystkich par.
    """

    summary = summarize_correlation_pairs(
        correlation,
        feature_names,
    )

    name_width = max(
        20,
        max(len(name) for name in feature_names) + 2,
    )

    header = (
        f"{'Lp.':>4} "
        f"{'Pierwsza cecha':<{name_width}}"
        f"{'Druga cecha':<{name_width}}"
        f"{'Korelacja':>12} "
        f"{'Sila':<18}"
        f"{'Kierunek':<10}"
    )

    separator = "-" * len(header)

    lines = [
        "=" * TABLE_WIDTH,
        "RANKING WSZYSTKICH PAR KORELACJI",
        "=" * TABLE_WIDTH,
        f"Liczba cech: {summary['n_features']}",
        f"Liczba unikalnych par: {summary['n_pairs']}",
        "Sortowanie: malejaco wedlug |r|.",
        "",
        separator,
        header,
        separator,
    ]

    for pair in summary["pairs"]:

        lines.append(
            f"{pair['rank']:>4} "
            f"{pair['feature_1']:<{name_width}}"
            f"{pair['feature_2']:<{name_width}}"
            f"{pair['correlation']:+12.6f} "
            f"{pair['strength']:<18}"
            f"{pair['direction']:<10}"
        )

    lines.extend([
        separator,
        "",
        "PODSUMOWANIE KIERUNKOW",
        "-" * TABLE_WIDTH,
    ])

    for direction, count in (
        summary["direction_counts"].items()
    ):
        lines.append(
            f"{direction:<20}: {count}"
        )

    lines.extend([
        "",
        "PODSUMOWANIE SILY KORELACJI",
        "-" * TABLE_WIDTH,
    ])

    for strength, count in (
        summary["strength_counts"].items()
    ):
        lines.append(
            f"{strength:<20}: {count}"
        )

    strongest = summary["strongest_pair"]
    weakest = summary["weakest_pair"]

    lines.extend([
        "",
        "STATYSTYKI KORELACJI",
        "-" * TABLE_WIDTH,
        (
            "Najsilniejsza para: "
            f"{strongest['feature_1']} / "
            f"{strongest['feature_2']}"
        ),
        (
            "Najsilniejsza korelacja: "
            f"{strongest['correlation']:+.6f}"
        ),
        (
            "Najslabsza para: "
            f"{weakest['feature_1']} / "
            f"{weakest['feature_2']}"
        ),
        (
            "Najslabsza korelacja: "
            f"{weakest['correlation']:+.6f}"
        ),
        (
            "Srednia korelacja: "
            f"{summary['mean_correlation']:+.6f}"
        ),
        (
            "Srednia wartosc |r|: "
            f"{summary['mean_absolute_correlation']:.6f}"
        ),
        (
            "Mediana wartosci |r|: "
            f"{summary['median_absolute_correlation']:.6f}"
        ),
        (
            "Minimalna korelacja: "
            f"{summary['min_correlation']:+.6f}"
        ),
        (
            "Maksymalna korelacja: "
            f"{summary['max_correlation']:+.6f}"
        ),
        "",
        "Korelacja nie oznacza przyczynowosci.",
        "=" * TABLE_WIDTH,
    ])

    return "\n".join(lines)


# ============================================================
# 44. WYSWIETLANIE RANKINGU KORELACJI
# ============================================================

def print_correlation_ranking(
    correlation: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
) -> None:
    """Wyswietla ranking wszystkich unikalnych par."""

    print(
        format_correlation_ranking(
            correlation,
            feature_names,
        )
    )


# ============================================================
# PODGLAD WARTOSCI NAJSILNIEJ SKORELOWANYCH CECH
# ============================================================

def validate_preview_size(
    preview_size: int,
    n_samples: int,
) -> int:
    """
    Sprawdza liczbe obserwacji przeznaczonych do wyswietlenia.
    """

    for name, value in (
        ("preview_size", preview_size),
        ("n_samples", n_samples),
    ):
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"{name} nie moze byc wartoscia logiczna."
            )

        if not isinstance(value, (int, np.integer)):
            raise TypeError(
                f"{name} musi byc liczba calkowita."
            )

        if value <= 0:
            raise ValueError(
                f"{name} musi byc dodatnia."
            )

    if preview_size > n_samples:
        raise ValueError(
            "Liczba wyswietlanych obserwacji "
            "przekracza rozmiar datasetu."
        )

    return int(preview_size)


def extract_correlation_pair_values(
    X: np.ndarray,
    indices: tuple[int, int],
    preview_size: int = PAIR_PREVIEW_SIZE,
) -> np.ndarray:
    """
    Pobiera pierwsze obserwacje wybranej pary cech.

    Zachowuje oryginalna kolejnosc wierszy.
    Zwraca niezalezna macierz o ksztalcie (preview_size, 2).
    """

    matrix = to_float_matrix(X)

    n_samples, n_features = matrix.shape

    preview_size = validate_preview_size(
        preview_size,
        n_samples,
    )

    if not isinstance(indices, tuple):
        raise TypeError(
            "Indeksy musza byc krotka."
        )

    if len(indices) != 2:
        raise ValueError(
            "Wymagane sa dokladnie dwa indeksy."
        )

    for index in indices:

        if isinstance(index, (bool, np.bool_)):
            raise TypeError(
                "Indeks nie moze byc wartoscia logiczna."
            )

        if not isinstance(index, (int, np.integer)):
            raise TypeError(
                "Indeks musi byc liczba calkowita."
            )

        if not 0 <= index < n_features:
            raise ValueError(
                "Indeks cechy poza zakresem."
            )

    i, j = map(int, indices)

    if i == j:
        raise ValueError(
            "Indeksy musza wskazywac rozne cechy."
        )

    values = matrix[:preview_size, [i, j]].copy()

    return values


def format_correlation_pair_preview(
    X: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    preview_size: int = PAIR_PREVIEW_SIZE,
) -> str:
    """
    Przygotowuje tabele pierwszych obserwacji
    najsilniej skorelowanej pary cech.
    """

    matrix = to_float_matrix(X)

    validate_feature_names(
        feature_names,
        matrix.shape[1],
    )

    correlation = calculate_correlation_matrix(matrix)

    analysis = analyze_strongest_correlation(
        correlation,
        feature_names,
    )

    indices = analysis["indices"]

    values = extract_correlation_pair_values(
        matrix,
        indices,
        preview_size,
    )

    first_name = analysis["feature_1"]
    second_name = analysis["feature_2"]

    width = max(
        22,
        len(first_name) + 2,
        len(second_name) + 2,
    )

    header = (
        f"{'Lp.':>6}"
        f"{first_name:>{width}}"
        f"{second_name:>{width}}"
    )

    separator = "-" * len(header)

    lines = [
        "=" * TABLE_WIDTH,
        "PODGLAD NAJSILNIEJ SKORELOWANYCH CECH",
        "=" * TABLE_WIDTH,
        f"Pierwsza cecha: {first_name}",
        f"Druga cecha: {second_name}",
        f"Indeksy cech: {indices}",
        (
            "Wspolczynnik korelacji: "
            f"{analysis['correlation']:+.6f}"
        ),
        f"Sila korelacji: {analysis['strength']}",
        f"Kierunek korelacji: {analysis['direction']}",
        f"Liczba obserwacji: {matrix.shape[0]}",
        f"Wyswietlane obserwacje: {len(values)}",
        "",
        f"PIERWSZE {len(values)} WARTOSCI PARY CECH",
        separator,
        header,
        separator,
    ]

    for number, (first, second) in enumerate(
        values,
        start=1,
    ):
        lines.append(
            f"{number:>6}"
            f"{first:>{width}.{DECIMAL_PLACES}f}"
            f"{second:>{width}.{DECIMAL_PLACES}f}"
        )

    lines.extend([
        separator,
        "",
        "Zachowano oryginalna kolejnosc obserwacji.",
        "Korelacje obliczono dla calego datasetu.",
        "Tabela stanowi przygotowanie do scatter plotu.",
        "Korelacja nie oznacza przyczynowosci.",
        "=" * TABLE_WIDTH,
    ])

    return "\n".join(lines)


def print_correlation_pair_preview(
    X: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    preview_size: int = PAIR_PREVIEW_SIZE,
) -> None:
    """
    Wyswietla podglad najsilniej skorelowanych cech.
    """

    print(
        format_correlation_pair_preview(
            X,
            feature_names,
            preview_size,
        )
    )


# ============================================================
# WERYFIKACJA WYMAGAN ZADANIA
# ============================================================

def verify_task_requirements(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    target_names: list[str] | tuple[str, ...],
) -> dict:
    """
    Weryfikuje realizacje wymagan zadania 11.
    """

    validate_generated_dataset(
        X,
        y,
        feature_names,
        target_names,
    )

    covariance_report = verify_covariance_matrices(X)

    correlation_report = verify_correlation_matrices(X)

    covariance = covariance_report["matrices"]["numpy"]

    correlation = correlation_report["matrices"]["numpy"]

    strongest = analyze_strongest_correlation(
        correlation,
        feature_names,
    )

    ranking = analyze_correlation_pairs(
        correlation,
        feature_names,
    )

    indices = strongest["indices"]

    preview = extract_correlation_pair_values(
        X,
        indices,
        PAIR_PREVIEW_SIZE,
    )

    reference_pairs = [
        (i, j)
        for i in range(X.shape[1])
        for j in range(i + 1, X.shape[1])
    ]

    reference_indices = max(
        reference_pairs,
        key=lambda pair: abs(float(correlation[pair])),
    )

    covariance_table = format_matrix_table(
        covariance,
        feature_names,
        "MACIERZ KOWARIANCJI",
    )

    correlation_table = format_matrix_table(
        correlation,
        feature_names,
        "MACIERZ KORELACJI PEARSONA",
    )

    checks = {
        "Dataset - 150 obserwacji":
            X.shape[0] == N_SAMPLES,

        "Dataset - cztery cechy":
            X.shape[1] == N_FEATURES,

        "Dataset - poprawne etykiety":
            y.shape == LABELS_SHAPE,

        "Dataset - poprawne nazwy cech":
            tuple(feature_names) == FEATURE_NAMES,

        "Dataset - poprawne nazwy klas":
            tuple(target_names) == TARGET_NAMES,

        "Dataset - skonczone wartosci":
            np.all(np.isfinite(X)),

        "Kowariancja - poprawny ksztalt":
            covariance.shape == COVARIANCE_MATRIX_SHAPE,

        "Kowariancja - zgodnosc z np.cov":
            np.allclose(
                covariance,
                np.cov(X, rowvar=False),
                atol=ATOL,
                rtol=RTOL,
            ),

        "Kowariancja - trzy zgodne metody":
            covariance_report["all_passed"],

        "Kowariancja - symetria":
            np.allclose(
                covariance,
                covariance.T,
                atol=ATOL,
                rtol=RTOL,
            ),

        "Kowariancja - poprawna diagonala":
            np.allclose(
                np.diag(covariance),
                np.var(X, axis=0, ddof=1),
                atol=ATOL,
                rtol=RTOL,
            ),

        "Kowariancja - tabela z nazwami":
            all(
                name in covariance_table
                for name in feature_names
            ),

        "Korelacja - poprawny ksztalt":
            correlation.shape == CORRELATION_MATRIX_SHAPE,

        "Korelacja - zgodnosc z np.corrcoef":
            np.allclose(
                correlation,
                np.corrcoef(X, rowvar=False),
                atol=ATOL,
                rtol=RTOL,
            ),

        "Korelacja - trzy zgodne metody":
            correlation_report["all_passed"],

        "Korelacja - symetria":
            np.allclose(
                correlation,
                correlation.T,
                atol=ATOL,
                rtol=RTOL,
            ),

        "Korelacja - diagonala":
            np.allclose(
                np.diag(correlation),
                1.0,
                atol=DIAGONAL_ATOL,
                rtol=0.0,
            ),

        "Korelacja - poprawny zakres":
            np.all(
                np.abs(correlation) <= 1.0 + ATOL
            ),

        "Korelacja - tabela z nazwami":
            all(
                name in correlation_table
                for name in feature_names
            ),

        "Najsilniejsza para - poza diagonala":
            indices[0] != indices[1],

        "Najsilniejsza para - zgodnosc referencyjna":
            indices == reference_indices,

        "Najsilniejsza para - poprawne nazwy":
            (
                strongest["feature_1"]
                == feature_names[indices[0]]
                and strongest["feature_2"]
                == feature_names[indices[1]]
            ),

        "Najsilniejsza para - poprawny wspolczynnik":
            np.isclose(
                strongest["correlation"],
                correlation[indices],
                atol=ATOL,
                rtol=RTOL,
            ),

        "Interpretacja - sila korelacji":
            strongest["strength"]
            == classify_correlation_strength(
                strongest["correlation"]
            ),

        "Interpretacja - kierunek korelacji":
            strongest["direction"]
            == classify_correlation_direction(
                strongest["correlation"]
            ),

        "Ranking - szesc unikalnych par":
            len(ranking) == N_UNIQUE_PAIRS,

        "Ranking - brak duplikatow":
            len({
                pair["indices"]
                for pair in ranking
            }) == N_UNIQUE_PAIRS,

        "Ranking - zgodnosc najsilniejszej pary":
            ranking[0]["indices"] == indices,

        "Podglad - dziesiec obserwacji":
            preview.shape == (PAIR_PREVIEW_SIZE, 2),

        "Podglad - zgodnosc z datasetem":
            np.array_equal(
                preview,
                X[:PAIR_PREVIEW_SIZE, list(indices)],
            ),

        "Podglad - niezalezna kopia":
            not np.shares_memory(preview, X),
    }

    checks = {
        name: bool(passed)
        for name, passed in checks.items()
    }

    passed = sum(checks.values())

    return {
        "checks": checks,
        "passed": passed,
        "failed": len(checks) - passed,
        "total": len(checks),
        "success_rate": 100.0 * passed / len(checks),
        "all_passed": all(checks.values()),
        "strongest": strongest,
        "covariance_max_error":
            covariance_report["max_absolute_error"],
        "correlation_max_error":
            correlation_report["max_absolute_error"],
    }


# ============================================================
# PODSUMOWANIE KONCOWE
# ============================================================

def print_final_summary(
    verification: dict,
) -> None:
    """
    Wyswietla podsumowanie realizacji zadania.
    """

    print()
    print("=" * TABLE_WIDTH)
    print("PODSUMOWANIE KONCOWE ZADANIA 11")
    print("=" * TABLE_WIDTH)

    strongest = verification["strongest"]

    print("Najsilniejsza para cech:")
    print(
        f"  {strongest['feature_1']} / "
        f"{strongest['feature_2']}"
    )

    print(
        "Wspolczynnik korelacji:",
        f"{strongest['correlation']:+.12f}",
    )

    print("Sila:", strongest["strength"])
    print("Kierunek:", strongest["direction"])

    print()
    print("Maksymalny blad kowariancji:")
    print(
        f"{verification['covariance_max_error']:.16e}"
    )

    print("Maksymalny blad korelacji:")
    print(
        f"{verification['correlation_max_error']:.16e}"
    )

    print()
    print("WERYFIKACJA WYMAGAN ZADANIA")
    print("-" * TABLE_WIDTH)

    for number, (name, passed) in enumerate(
        verification["checks"].items(),
        start=1,
    ):
        print(
            f"{number:02d}. {name:<65} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("-" * TABLE_WIDTH)

    print(
        f"WYNIK: {verification['passed']}/"
        f"{verification['total']}"
    )

    print(
        "Skutecznosc:",
        f"{verification['success_rate']:.2f}%",
    )

    print(
        "Nieudane kontrole:",
        verification["failed"],
    )

    print(
        "STATUS KONCOWY:",
        "PASS" if verification["all_passed"] else "FAIL",
    )

    print("=" * TABLE_WIDTH)


# ============================================================
# GLOWNA FUNKCJA PROGRAMU
# ============================================================

def main() -> int:
    """
    Uruchamia kompletna analize kowariancji i korelacji.

    Zwraca 0 w przypadku powodzenia albo 1,
    jezeli kontrola wymagan nie zostanie zaliczona.
    """

    print_header()

    X, y, feature_names, target_names = generate_dataset()

    print_dataset_info(
        X,
        y,
        feature_names,
        target_names,
    )

    print_covariance_report(
        X,
        feature_names,
    )

    print_correlation_report(
        X,
        feature_names,
    )

    correlation = calculate_correlation_matrix(X)

    print_correlation_ranking(
        correlation,
        feature_names,
    )

    print_correlation_pair_preview(
        X,
        feature_names,
    )

    verification = verify_task_requirements(
        X,
        y,
        feature_names,
        target_names,
    )

    print_final_summary(verification)

    return 0 if verification["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
