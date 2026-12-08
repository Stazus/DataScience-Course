"""
Lekcja 15 - Algebra liniowa w praktyce Data Science.

Zadanie 9 - Standaryzacja datasetu od zera.

Poziom trudnosci:
    Sredni.

Cel zadania:
    Implementacja standaryzacji Z-score dla wszystkich
    czterech cech syntetycznego datasetu kwiatow.

Wymagania:
    1. Wygenerowanie datasetu za pomoca funkcji
       make_synthetic_flowers(seed=42).

    2. Obliczenie sredniej kazdej kolumny:
       mean = np.mean(X, axis=0)

    3. Obliczenie odchylenia standardowego:
       std = np.std(X, axis=0, ddof=0)

    4. Standaryzacja danych:
       X_standardized = (X - mean) / std

    5. Weryfikacja srednich i odchylen standardowych
       po standaryzacji:
       mean ~= 0
       std ~= 1

    6. Odwrocenie transformacji:
       X_restored = X_standardized * std + mean

    7. Obliczenie maksymalnego bledu odwracalnosci:
       np.abs(X_restored - X).max()

Oczekiwane rezultaty:
    - Macierz wynikowa o ksztalcie (150, 4).
    - Srednie poszczegolnych cech bliskie zeru.
    - Odchylenia standardowe bliskie jednosci.
    - Maksymalny blad odwracalnosci bliski zeru.

Rozszerzenia edukacyjne:
    - Walidacja danych wejsciowych.
    - Obsluga cech o zerowej wariancji.
    - Kontrola dokladnosci numerycznej.
    - Analiza statystyk przed i po transformacji.
    - Analiza bledow odtworzenia danych.
    - Wizualizacja tekstowa ASCII.
    - Automatyczna weryfikacja wynikow.
    - Testy jednostkowe i integracyjne.

Zastosowania w Data Science i Machine Learning:
    - Przygotowanie danych do modelowania.
    - Klasyfikacja k-NN.
    - Grupowanie K-means.
    - Analiza glownych skladowych PCA.
    - Regularyzacja L1 i L2.
    - Gradient Descent.
    - Support Vector Machines.
    - Sieci neuronowe.

W rzeczywistych projektach Machine Learning parametry
standaryzacji nalezy obliczac na zbiorze treningowym,
a nastepnie stosowac je do zbioru walidacyjnego
i testowego.

Pozwala to uniknac wycieku danych (data leakage).

Biblioteki:
    NumPy.

Autor:
    Stanislaw Flak.
"""

import numpy as np


# ============================================================
# KONFIGURACJA ZADANIA
# ============================================================

LESSON_NUMBER = 15

TASK_NUMBER = 9

TASK_TITLE = "Standaryzacja datasetu od zera"

TASK_DIFFICULTY = "Sredni"


# ============================================================
# KONFIGURACJA PREZENTACJI
# ============================================================

TABLE_WIDTH = 100

DECIMAL_PLACES = 6

REFERENCE_DECIMAL_PLACES = 10

ERROR_DECIMAL_PLACES = 16

PREVIEW_ROWS = 5

BAR_WIDTH = 40


# ============================================================
# KONFIGURACJA DATASETU
# ============================================================

RANDOM_SEED = 42

N_CLASSES = 3

N_PER_CLASS = 50

N_FEATURES = 4

N_SAMPLES = N_CLASSES * N_PER_CLASS

DATASET_SHAPE = (N_SAMPLES, N_FEATURES)

LABELS_SHAPE = (N_SAMPLES,)

STATISTICS_SHAPE = (N_FEATURES,)

DATA_DTYPE = np.float64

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


# ============================================================
# KONFIGURACJA GENERATORA
# ============================================================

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
# KONFIGURACJA STANDARYZACJI
# ============================================================

STATISTICS_AXIS = 0

STD_DDOF = 0

TARGET_MEAN = 0.0

TARGET_STD = 1.0

TARGET_VARIANCE = 1.0

STANDARDIZATION_FORMULA = "(X - mean) / std"

INVERSE_FORMULA = "X_std * std + mean"

ERROR_FORMULA = "np.abs(X_restored - X).max()"

SUPPORTED_ZERO_STD_POLICIES = (
    "raise",
    "unit_scale",
)

DEFAULT_ZERO_STD_POLICY = "unit_scale"


# ============================================================
# TOLERANCJE NUMERYCZNE
# ============================================================

RTOL = 1e-9

ATOL = 1e-12

REFERENCE_ATOL = 1e-10

STANDARDIZATION_ATOL = 1e-12

RESTORATION_ATOL = 1e-14

FLOAT64_EPSILON = np.finfo(DATA_DTYPE).eps


# ============================================================
# WARTOSCI REFERENCYJNE - KROK 1
# ============================================================

EXPECTED_MEAN = (
    5.8201159758,
    3.0528740331,
    3.7968987681,
    1.1615170531,
)

EXPECTED_STD = (
    0.7518498614,
    0.4183219814,
    1.7274249220,
    0.7701822314,
)

EXPECTED_MEAN_AFTER = (
    0.0,
    0.0,
    0.0,
    0.0,
)

EXPECTED_STD_AFTER = (
    1.0,
    1.0,
    1.0,
    1.0,
)

EXPECTED_FIRST_ROWS = (
    (
        5.1066509779,
        3.0360055628,
        1.8377030381,
        0.4351411791,
    ),
    (
        4.3171376840,
        2.9442371726,
        1.5575281814,
        0.1209393519,
    ),
    (
        4.9941195949,
        3.1014346253,
        1.8957290887,
        0.3944479839,
    ),
    (
        5.0231107441,
        3.7945344224,
        1.7103792040,
        -0.0148231157,
    ),
    (
        5.1290627744,
        3.0643910897,
        1.8953026356,
        0.1875185223,
    ),
)

EXPECTED_STANDARDIZED_FIRST_ROWS = (
    (
        -0.9489461055,
        -0.0403241307,
        -1.1341712772,
        -0.9431220876,
    ),
    (
        -1.9990404587,
        -0.2596967535,
        -1.2963634820,
        -1.3510798596,
    ),
    (
        -1.0986187846,
        0.1160842471,
        -1.1005802077,
        -0.9959578888,
    ),
    (
        -1.0600590259,
        1.7729414716,
        -1.2078785813,
        -1.5273530351,
    ),
    (
        -0.9191372332,
        0.0275315598,
        -1.1008270799,
        -1.2646338633,
    ),
)

REFERENCE_MAX_RESTORATION_ERROR = (
    2.2204460492503131e-16
)

REFERENCE_MEAN_RESTORATION_ERROR = (
    1.4178473210317104e-17
)

REFERENCE_FEATURE_RESTORATION_ERRORS = (
    0.0,
    0.0,
    2.2204460492503131e-16,
    2.2204460492503131e-16,
)


# ============================================================
# PREZENTACJA NAGLOWKA PROGRAMU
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

    print(f"Poziom trudnosci: {TASK_DIFFICULTY}")

    print(f"Seed generatora: {RANDOM_SEED}")

    print(f"Liczba obserwacji: {N_SAMPLES}")

    print(f"Liczba cech: {N_FEATURES}")

    print(f"Liczba klas: {N_CLASSES}")

    print(f"Ksztalt datasetu: {DATASET_SHAPE}")

    print(f"Ksztalt etykiet: {LABELS_SHAPE}")

    print(f"Typ danych: {np.dtype(DATA_DTYPE)}")

    print(f"Os statystyk: {STATISTICS_AXIS}")

    print(f"DDOF: {STD_DDOF}")

    print(f"Docelowa srednia: {TARGET_MEAN}")

    print(f"Docelowe odchylenie: {TARGET_STD}")

    print(
        "Obsluga zerowego odchylenia: "
        f"{DEFAULT_ZERO_STD_POLICY}"
    )

    print(
        "Wzor standaryzacji: "
        f"{STANDARDIZATION_FORMULA}"
    )

    print(
        "Transformacja odwrotna: "
        f"{INVERSE_FORMULA}"
    )

    print(
        "Tolerancja standaryzacji: "
        f"{STANDARDIZATION_ATOL:.2e}"
    )

    print(
        "Tolerancja odwracalnosci: "
        f"{RESTORATION_ATOL:.2e}"
    )

    print(
        "Epsilon float64: "
        f"{FLOAT64_EPSILON:.16e}"
    )

    print("=" * TABLE_WIDTH)


# ============================================================
# WALIDACJA PARAMETROW GENERATORA
# ============================================================

def validate_seed(seed: int) -> None:
    """Sprawdza poprawnosc ziarna generatora."""

    if isinstance(seed, (bool, np.bool_)):
        raise TypeError("Seed nie moze byc wartoscia bool")

    if not isinstance(seed, (int, np.integer)):
        raise TypeError("Seed musi byc liczba calkowita")

    if seed < 0:
        raise ValueError("Seed nie moze byc ujemny")


def validate_sample_count(n_per_class: int) -> None:
    """Sprawdza liczbe obserwacji przypadajacych na klase."""

    if isinstance(n_per_class, (bool, np.bool_)):
        raise TypeError(
            "Liczba obserwacji nie moze byc wartoscia bool"
        )

    if not isinstance(n_per_class, (int, np.integer)):
        raise TypeError(
            "Liczba obserwacji musi byc liczba calkowita"
        )

    if n_per_class <= 0:
        raise ValueError(
            "Liczba obserwacji musi byc dodatnia"
        )


# ============================================================
# GENERATOR DATASETU SYNTETYCZNEGO
# ============================================================

def make_synthetic_flowers(
    seed: int = RANDOM_SEED,
    n_per_class: int = N_PER_CLASS,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Generuje syntetyczny dataset kwiatow.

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
            Wektor etykiet klas.

        feature_names:
            Lista nazw czterech cech.

        target_names:
            Lista nazw trzech klas.

    Domyslna konfiguracja jest zgodna z generatorem
    przedstawionym w materiale lekcji.
    """

    validate_seed(seed)

    validate_sample_count(n_per_class)

    rng = np.random.default_rng(int(seed))

    n_per_class = int(n_per_class)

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

    X = np.vstack(X_parts)

    y = np.concatenate(y_parts)

    feature_names = list(FEATURE_NAMES)

    target_names = list(TARGET_NAMES)

    return X, y, feature_names, target_names


# ============================================================
# WALIDACJA WYGENEROWANEGO DATASETU
# ============================================================

def validate_generated_dataset(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    n_per_class: int = N_PER_CLASS,
) -> None:
    """Sprawdza strukture i zawartosc datasetu kwiatow."""

    validate_sample_count(n_per_class)

    expected_samples = N_CLASSES * int(n_per_class)

    if not isinstance(X, np.ndarray):
        raise TypeError("X musi byc tablica NumPy")

    if not isinstance(y, np.ndarray):
        raise TypeError("y musi byc tablica NumPy")

    if X.shape != (expected_samples, N_FEATURES):
        raise ValueError("Nieprawidlowy ksztalt X")

    if y.shape != (expected_samples,):
        raise ValueError("Nieprawidlowy ksztalt y")

    if X.dtype != np.dtype(DATA_DTYPE):
        raise TypeError("X musi miec typ float64")

    if y.dtype.kind not in "iu":
        raise TypeError("Etykiety musza byc calkowite")

    if not np.isfinite(X).all():
        raise ValueError("X zawiera NaN lub nieskonczonosc")

    expected_labels = np.repeat(
        np.arange(N_CLASSES, dtype=np.int64),
        int(n_per_class),
    )

    if not np.array_equal(y, expected_labels):
        raise ValueError(
            "Nieprawidlowe etykiety lub kolejnosc klas"
        )

    if not isinstance(feature_names, list):
        raise TypeError("Nazwy cech musza tworzyc liste")

    if not isinstance(target_names, list):
        raise TypeError("Nazwy klas musza tworzyc liste")

    if feature_names != list(FEATURE_NAMES):
        raise ValueError("Nieprawidlowe nazwy cech")

    if target_names != list(TARGET_NAMES):
        raise ValueError("Nieprawidlowe nazwy klas")


def generate_dataset(
    seed: int = RANDOM_SEED,
    n_per_class: int = N_PER_CLASS,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Generuje dataset i automatycznie go weryfikuje."""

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
# INFORMACJE O DATASECIE
# ============================================================

def dataset_info(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    n_per_class: int = N_PER_CLASS,
) -> dict:
    """Zwraca podstawowe informacje o datasecie."""

    validate_generated_dataset(
        X,
        y,
        feature_names,
        target_names,
        n_per_class=n_per_class,
    )

    classes, counts = np.unique(
        y,
        return_counts=True,
    )

    class_counts = {
        target_names[int(label)]: int(count)
        for label, count in zip(classes, counts)
    }

    return {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(classes),
        "matrix_shape": X.shape,
        "labels_shape": y.shape,
        "matrix_dtype": str(X.dtype),
        "labels_dtype": str(y.dtype),
        "matrix_size": X.size,
        "matrix_nbytes": X.nbytes,
        "labels_nbytes": y.nbytes,
        "total_nbytes": X.nbytes + y.nbytes,
        "feature_names": tuple(feature_names),
        "target_names": tuple(target_names),
        "class_counts": class_counts,
        "balanced": bool(np.all(counts == counts[0])),
        "all_finite": bool(np.isfinite(X).all()),
    }


# ============================================================
# WALIDACJA DANYCH NUMERYCZNYCH
# ============================================================

def validate_matrix(X: np.ndarray) -> None:
    """Sprawdza poprawnosc macierzy danych."""

    if not isinstance(X, np.ndarray):
        raise TypeError("X musi byc tablica NumPy")

    if X.ndim != 2:
        raise ValueError("X musi byc macierza dwuwymiarowa")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X nie moze byc pusta")

    if X.dtype.kind not in "iuf":
        raise TypeError(
            "X musi zawierac rzeczywiste dane numeryczne"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "X zawiera NaN lub nieskonczonosc"
        )


def to_float_matrix(X: np.ndarray) -> np.ndarray:
    """Tworzy niezalezna kopie macierzy w formacie float64."""

    validate_matrix(X)

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            result = X.astype(
                DATA_DTYPE,
                copy=True,
            )

    except FloatingPointError as exc:

        raise ValueError(
            "Dane przekraczaja zakres float64"
        ) from exc

    if not np.isfinite(result).all():
        raise ValueError(
            "Konwersja utworzyla nieskonczone wartosci"
        )

    return result


def validate_ddof(
    ddof: int,
    n_samples: int,
) -> None:
    """Sprawdza liczbe stopni swobody."""

    validate_sample_count(n_samples)

    if isinstance(ddof, (bool, np.bool_)):
        raise TypeError("DDOF nie moze byc bool")

    if not isinstance(ddof, (int, np.integer)):
        raise TypeError("DDOF musi byc liczba calkowita")

    if ddof < 0:
        raise ValueError("DDOF nie moze byc ujemne")

    if ddof >= n_samples:
        raise ValueError(
            "DDOF musi byc mniejsze od liczby obserwacji"
        )


def validate_statistics(
    mean: np.ndarray,
    std: np.ndarray,
    n_features: int,
) -> None:
    """Sprawdza wektory srednich i odchylen."""

    validate_sample_count(n_features)

    for name, values in (
        ("mean", mean),
        ("std", std),
    ):

        if not isinstance(values, np.ndarray):
            raise TypeError(
                f"{name} musi byc tablica NumPy"
            )

        if values.shape != (n_features,):
            raise ValueError(
                f"Nieprawidlowy ksztalt {name}"
            )

        if values.dtype.kind not in "iuf":
            raise TypeError(
                f"Nieprawidlowy typ danych {name}"
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"{name} zawiera nieskonczone wartosci"
            )

    if np.any(std < 0):
        raise ValueError(
            "Odchylenie nie moze byc ujemne"
        )


# ============================================================
# STATYSTYKI POSZCZEGOLNYCH CECH
# ============================================================

def calculate_mean(X: np.ndarray) -> np.ndarray:
    """Oblicza srednia kazdej kolumny."""

    matrix = to_float_matrix(X)

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            result = np.mean(
                matrix,
                axis=0,
                dtype=DATA_DTYPE,
            )

    except FloatingPointError as exc:

        raise OverflowError(
            "Przepelnienie podczas obliczania sredniej"
        ) from exc

    if not np.isfinite(result).all():
        raise OverflowError("Nieskonczona srednia")

    return result


def calculate_variance(
    X: np.ndarray,
    ddof: int = 0,
) -> np.ndarray:
    """Oblicza wariancje kazdej kolumny."""

    matrix = to_float_matrix(X)

    validate_ddof(ddof, matrix.shape[0])

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            result = np.var(
                matrix,
                axis=0,
                ddof=int(ddof),
                dtype=DATA_DTYPE,
            )

    except FloatingPointError as exc:

        raise OverflowError(
            "Przepelnienie podczas obliczania wariancji"
        ) from exc

    if not np.isfinite(result).all():
        raise OverflowError("Nieskonczona wariancja")

    return result


def calculate_std(
    X: np.ndarray,
    ddof: int = 0,
) -> np.ndarray:
    """Oblicza odchylenie standardowe kazdej kolumny."""

    matrix = to_float_matrix(X)

    validate_ddof(ddof, matrix.shape[0])

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            result = np.std(
                matrix,
                axis=0,
                ddof=int(ddof),
                dtype=DATA_DTYPE,
            )

    except FloatingPointError as exc:

        raise OverflowError(
            "Przepelnienie podczas obliczania odchylenia"
        ) from exc

    if not np.isfinite(result).all():
        raise OverflowError(
            "Nieskonczone odchylenie standardowe"
        )

    return result


def calculate_statistics(
    X: np.ndarray,
    ddof: int = 0,
) -> dict:
    """Oblicza komplet statystyk poszczegolnych cech."""

    matrix = to_float_matrix(X)

    validate_ddof(ddof, matrix.shape[0])

    mean = calculate_mean(matrix)

    variance = calculate_variance(
        matrix,
        ddof=ddof,
    )

    std = calculate_std(
        matrix,
        ddof=ddof,
    )

    validate_statistics(
        mean,
        std,
        matrix.shape[1],
    )

    minimum = np.min(matrix, axis=0)

    maximum = np.max(matrix, axis=0)

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            value_range = maximum - minimum

    except FloatingPointError as exc:

        raise OverflowError(
            "Przepelnienie zakresu wartosci"
        ) from exc

    constant_mask = minimum == maximum

    zero_std_mask = std == 0

    return {
        "mean": mean,
        "variance": variance,
        "std": std,
        "minimum": minimum,
        "maximum": maximum,
        "range": value_range,
        "constant_mask": constant_mask,
        "zero_std_mask": zero_std_mask,
        "n_samples": matrix.shape[0],
        "n_features": matrix.shape[1],
        "ddof": int(ddof),
    }


# ============================================================
# STANDARYZACJA Z-SCORE
# ============================================================

def validate_zero_std_policy(policy: str) -> None:
    """Sprawdza polityke obslugi zerowego odchylenia."""

    if not isinstance(policy, str):
        raise TypeError("Polityka musi byc napisem")

    if policy not in ("unit_scale", "raise"):
        raise ValueError(
            "Dozwolone polityki: unit_scale, raise"
        )


def prepare_scale(
    std: np.ndarray,
    policy: str = "unit_scale",
) -> np.ndarray:
    """Przygotowuje bezpieczny wektor skalowania."""

    validate_zero_std_policy(policy)

    if not isinstance(std, np.ndarray):
        raise TypeError("std musi byc tablica NumPy")

    if std.ndim != 1 or std.size == 0:
        raise ValueError("std musi byc niepustym wektorem")

    validate_statistics(
        np.zeros(std.size, dtype=DATA_DTYPE),
        std,
        std.size,
    )

    scale = to_float_matrix(
        std.reshape(1, -1)
    ).ravel()

    zero_mask = scale == 0

    if zero_mask.any():

        if policy == "raise":
            raise ValueError(
                "Wykryto zerowe odchylenie standardowe"
            )

        scale[zero_mask] = 1.0

    return scale


def fit_standardizer(
    X: np.ndarray,
    ddof: int = 0,
    policy: str = "unit_scale",
) -> dict:
    """Oblicza parametry potrzebne do standaryzacji."""

    validate_zero_std_policy(policy)

    stats = calculate_statistics(
        X,
        ddof=ddof,
    )

    scale = prepare_scale(
        stats["std"],
        policy=policy,
    )

    return {
        "mean": stats["mean"].copy(),
        "std": stats["std"].copy(),
        "scale": scale,
        "zero_std_mask": stats["zero_std_mask"].copy(),
        "constant_mask": stats["constant_mask"].copy(),
        "n_features": stats["n_features"],
        "n_samples": stats["n_samples"],
        "ddof": stats["ddof"],
        "policy": policy,
    }


def validate_standardizer(
    params: dict,
    n_features: int,
) -> None:
    """Sprawdza parametry dopasowanego standardyzatora."""

    if not isinstance(params, dict):
        raise TypeError("Parametry musza byc slownikiem")

    required = {
        "mean",
        "std",
        "scale",
        "zero_std_mask",
        "constant_mask",
        "n_features",
        "n_samples",
        "ddof",
        "policy",
    }

    if not required.issubset(params):
        raise ValueError("Brak wymaganych parametrow")

    validate_sample_count(n_features)

    validate_sample_count(params["n_features"])

    if params["n_features"] != n_features:
        raise ValueError("Niezgodna liczba cech")

    validate_ddof(
        params["ddof"],
        params["n_samples"],
    )

    validate_zero_std_policy(params["policy"])

    validate_statistics(
        params["mean"],
        params["std"],
        n_features,
    )

    validate_statistics(
        params["mean"],
        params["scale"],
        n_features,
    )

    if np.any(params["scale"] <= 0):
        raise ValueError("Skala musi byc dodatnia")

    expected_scale = prepare_scale(
        params["std"],
        policy=params["policy"],
    )

    if not np.array_equal(
        params["scale"],
        expected_scale,
    ):
        raise ValueError("Niezgodna skala")

    for name in (
        "zero_std_mask",
        "constant_mask",
    ):

        mask = params[name]

        if not isinstance(mask, np.ndarray):
            raise TypeError("Maska musi byc tablica NumPy")

        if mask.dtype != np.dtype(bool):
            raise TypeError("Maska musi miec typ bool")

        if mask.shape != (n_features,):
            raise ValueError("Nieprawidlowy ksztalt maski")

    if not np.array_equal(
        params["zero_std_mask"],
        params["std"] == 0,
    ):
        raise ValueError("Niezgodna maska zerowego std")


def transform(
    X: np.ndarray,
    params: dict,
) -> np.ndarray:
    """Standaryzuje dane przy uzyciu zapisanych parametrow."""

    matrix = to_float_matrix(X)

    validate_standardizer(
        params,
        matrix.shape[1],
    )

    mean = to_float_matrix(
        params["mean"].reshape(1, -1)
    ).ravel()

    scale = to_float_matrix(
        params["scale"].reshape(1, -1)
    ).ravel()

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):

            result = (matrix - mean) / scale

    except FloatingPointError as exc:

        raise OverflowError(
            "Blad numeryczny podczas standaryzacji"
        ) from exc

    if not np.isfinite(result).all():
        raise OverflowError(
            "Nieskonczony wynik standaryzacji"
        )

    return result


def inverse_transform(
    X_std: np.ndarray,
    params: dict,
) -> np.ndarray:
    """Odtwarza dane w oryginalnej skali."""

    matrix = to_float_matrix(X_std)

    validate_standardizer(
        params,
        matrix.shape[1],
    )

    mean = to_float_matrix(
        params["mean"].reshape(1, -1)
    ).ravel()

    scale = to_float_matrix(
        params["scale"].reshape(1, -1)
    ).ravel()

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            result = matrix * scale + mean

    except FloatingPointError as exc:

        raise OverflowError(
            "Blad numeryczny transformacji odwrotnej"
        ) from exc

    if not np.isfinite(result).all():
        raise OverflowError(
            "Nieskonczone dane odtworzone"
        )

    return result


def fit_transform(
    X: np.ndarray,
    ddof: int = 0,
    policy: str = "unit_scale",
) -> tuple:
    """Dopasowuje standardyzator i przeksztalca dane."""

    params = fit_standardizer(
        X,
        ddof=ddof,
        policy=policy,
    )

    X_std = transform(
        X,
        params,
    )

    return X_std, params


def calculate_reconstruction_error(
    X: np.ndarray,
    X_restored: np.ndarray,
) -> dict:
    """Oblicza bledy transformacji odwrotnej."""

    original = to_float_matrix(X)

    restored = to_float_matrix(X_restored)

    if original.shape != restored.shape:
        raise ValueError("Niezgodne ksztalty macierzy")

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            absolute_errors = np.abs(
                restored - original
            )

            max_error = float(
                absolute_errors.max()
            )

            if max_error == 0:

                mean_error = 0.0

                rmse = 0.0

            else:

                scaled_errors = (
                    absolute_errors / max_error
                )

                mean_error = float(
                    scaled_errors.mean() * max_error
                )

                rmse = float(
                    np.sqrt(
                        np.mean(scaled_errors ** 2)
                    ) * max_error
                )

    except FloatingPointError as exc:

        raise OverflowError(
            "Przepelnienie podczas obliczania bledu"
        ) from exc

    return {
        "absolute_errors": absolute_errors,
        "max_error": max_error,
        "mean_error": mean_error,
        "rmse": rmse,
        "max_error_per_feature":
            absolute_errors.max(axis=0),
        "exact_match_count":
            int(np.count_nonzero(original == restored)),
        "total_values": original.size,
    }


def verify_standardization(
    X_std: np.ndarray,
    params: dict,
    atol: float = 1e-12,
) -> dict:
    """Sprawdza srednie i odchylenia po standaryzacji."""

    matrix = to_float_matrix(X_std)

    validate_standardizer(
        params,
        matrix.shape[1],
    )

    if isinstance(atol, (bool, np.bool_)):
        raise TypeError("Tolerancja nie moze byc bool")

    if not isinstance(
        atol,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("Nieprawidlowy typ tolerancji")

    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Nieprawidlowa tolerancja")

    if matrix.shape[0] != params["n_samples"]:
        raise ValueError(
            "Weryfikacja dotyczy zbioru dopasowania"
        )

    mean_after = calculate_mean(matrix)

    std_after = calculate_std(
        matrix,
        ddof=params["ddof"],
    )

    expected_std = np.where(
        params["zero_std_mask"],
        0.0,
        1.0,
    )

    mean_ok = np.isclose(
        mean_after,
        0.0,
        rtol=0,
        atol=atol,
    )

    std_ok = np.isclose(
        std_after,
        expected_std,
        rtol=0,
        atol=atol,
    )

    return {
        "mean": mean_after,
        "std": std_after,
        "expected_std": expected_std,
        "mean_ok": mean_ok,
        "std_ok": std_ok,
        "all_mean_ok": bool(mean_ok.all()),
        "all_std_ok": bool(std_ok.all()),
        "passed": bool(
            mean_ok.all() and std_ok.all()
        ),
    }


# ============================================================
# ANALIZA I PREZENTACJA WYNIKOW
# ============================================================

def analyze_standardization(
    X: np.ndarray,
    ddof: int = 0,
    policy: str = "unit_scale",
) -> dict:
    """Przeprowadza kompletna analize standaryzacji."""

    matrix = to_float_matrix(X)

    X_std, params = fit_transform(
        matrix,
        ddof=ddof,
        policy=policy,
    )

    X_restored = inverse_transform(
        X_std,
        params,
    )

    before = calculate_statistics(
        matrix,
        ddof=ddof,
    )

    after = calculate_statistics(
        X_std,
        ddof=ddof,
    )

    errors = calculate_reconstruction_error(
        matrix,
        X_restored,
    )

    verification = verify_standardization(
        X_std,
        params,
    )

    return {
        "original": matrix,
        "standardized": X_std,
        "restored": X_restored,
        "params": params,
        "before": before,
        "after": after,
        "errors": errors,
        "verification": verification,
    }


def print_dataset_summary(
    X: np.ndarray,
    y: np.ndarray,
    features,
    targets,
) -> None:
    """Wyswietla podstawowe informacje o datasecie."""

    print("\n" + "=" * 90)
    print("CHARAKTERYSTYKA DATASETU")
    print("=" * 90)

    print("Ksztalt X:", X.shape)
    print("Ksztalt y:", y.shape)
    print("Typ danych:", X.dtype)
    print("Liczba obserwacji:", X.shape[0])
    print("Liczba cech:", X.shape[1])
    print("Liczba wartosci:", X.size)

    print("\nCECHY:")

    for i, name in enumerate(features, start=1):
        print(f"{i}. {name}")

    print("\nKLASY:")

    for i, name in enumerate(targets):
        count = np.count_nonzero(y == i)
        print(f"{name}: {count} obserwacji")


def print_statistics_table(
    features,
    analysis: dict,
) -> None:
    """Porownuje statystyki przed i po standaryzacji."""

    before = analysis["before"]
    after = analysis["after"]

    print("\n" + "=" * 100)
    print("STATYSTYKI PRZED I PO STANDARYZACJI")
    print("=" * 100)

    for key, title in (
        ("mean", "SREDNIA"),
        ("std", "ODCHYLENIE STANDARDOWE"),
        ("variance", "WARIANCJA"),
    ):

        print(f"\n{title}")

        print(
            f"{'Cecha':<22}"
            f"{'Przed':>22}"
            f"{'Po':>22}"
        )

        print("-" * 66)

        for i, name in enumerate(features):

            print(
                f"{name:<22}"
                f"{before[key][i]:>22.10f}"
                f"{after[key][i]:>22.10f}"
            )


def print_observations(
    features,
    analysis: dict,
    count: int = 5,
) -> None:
    """Wyswietla obserwacje przed i po transformacji."""

    validate_sample_count(count)

    print("\n" + "=" * 90)
    print("POROWNANIE OBSERWACJI")
    print("=" * 90)

    for key, title in (
        ("original", "DANE ORYGINALNE"),
        ("standardized", "DANE STANDARYZOWANE"),
        ("restored", "DANE ODTWORZONE"),
    ):

        matrix = analysis[key]

        print(f"\n{title}")

        print(
            f"{'Indeks':>8}"
            + "".join(
                f"{name:>19}"
                for name in features
            )
        )

        print("-" * (8 + 19 * len(features)))

        for i, row in enumerate(matrix[:count]):

            print(
                f"{i:>8}"
                + "".join(
                    f"{value:>19.8f}"
                    for value in row
                )
            )


def print_reconstruction_report(
    features,
    analysis: dict,
) -> None:
    """Wyswietla dokladnosc transformacji odwrotnej."""

    errors = analysis["errors"]

    print("\n" + "=" * 90)
    print("DOKLADNOSC TRANSFORMACJI ODWROTNEJ")
    print("=" * 90)

    print(f"Max error: {errors['max_error']:.16e}")
    print(f"Mean error: {errors['mean_error']:.16e}")
    print(f"RMSE: {errors['rmse']:.16e}")

    print(
        "Dokladnie odtworzone wartosci:",
        errors["exact_match_count"],
        "/",
        errors["total_values"],
    )

    percentage = (
        100.0
        * errors["exact_match_count"]
        / errors["total_values"]
    )

    print(f"Dokladna zgodnosc: {percentage:.2f}%")

    print("\nMAKSYMALNY BLAD DLA POSZCZEGOLNYCH CECH")

    for name, error in zip(
        features,
        errors["max_error_per_feature"],
    ):

        print(f"{name:<22}: {error:.16e}")


def print_ascii_histograms(
    features,
    X_std: np.ndarray,
    bins: int = 10,
    width: int = 40,
) -> None:
    """Wyswietla histogramy ASCII cech standaryzowanych."""

    matrix = to_float_matrix(X_std)

    validate_sample_count(bins)
    validate_sample_count(width)

    if len(features) != matrix.shape[1]:
        raise ValueError("Niezgodna liczba nazw cech")

    print("\n" + "=" * 90)
    print("HISTOGRAMY ASCII - DANE STANDARYZOWANE")
    print("=" * 90)

    print("Skala pozioma: liczba obserwacji.")
    print("Kazda cecha ma niezalezna skale slupkow.")

    for i, name in enumerate(features):

        values = matrix[:, i]

        counts, edges = np.histogram(
            values,
            bins=bins,
        )

        maximum = int(counts.max())

        print(f"\nCECHA: {name}")
        print(f"Minimum: {values.min():.6f}")
        print(f"Maksimum: {values.max():.6f}")

        for j, count in enumerate(counts):

            bar_length = (
                round(int(count) / maximum * width)
                if maximum > 0
                else 0
            )

            if count > 0:
                bar_length = max(1, bar_length)

            bar = "#" * bar_length

            closing = "]" if j == bins - 1 else ")"

            print(
                f"[{edges[j]:>8.3f}, "
                f"{edges[j + 1]:>8.3f}{closing} "
                f"| {bar:<{width}} "
                f"{count:>4}"
            )

        print("Suma obserwacji:", int(counts.sum()))


def verify_results(
    X: np.ndarray,
    y: np.ndarray,
    analysis: dict,
) -> dict:
    """Weryfikuje wyniki zadania 9."""

    X_std = analysis["standardized"]
    restored = analysis["restored"]
    params = analysis["params"]
    before = analysis["before"]
    after = analysis["after"]
    errors = analysis["errors"]
    verification = analysis["verification"]

    mean_ref = np.mean(X, axis=0)
    std_ref = np.std(X, axis=0)

    expected_std = (X - mean_ref) / std_ref

    expected_restored = (
        expected_std * std_ref + mean_ref
    )

    checks = {
        "01. Ksztalt X":
            X.shape == (150, 4),

        "02. Ksztalt y":
            y.shape == (150,),

        "03. Typ X":
            X.dtype == np.float64,

        "04. Skonczone wartosci X":
            np.isfinite(X).all(),

        "05. Trzy klasy":
            np.array_equal(
                np.unique(y),
                np.array([0, 1, 2]),
            ),

        "06. Po 50 obserwacji w klasie":
            np.array_equal(
                np.bincount(y),
                np.array([50, 50, 50]),
            ),

        "07. Ksztalt mean":
            params["mean"].shape == (4,),

        "08. Ksztalt std":
            params["std"].shape == (4,),

        "09. Ksztalt scale":
            params["scale"].shape == (4,),

        "10. Srednie zgodne z NumPy":
            np.array_equal(
                params["mean"],
                mean_ref,
            ),

        "11. Odchylenia zgodne z NumPy":
            np.array_equal(
                params["std"],
                std_ref,
            ),

        "12. Wariancje zgodne z NumPy":
            np.array_equal(
                before["variance"],
                np.var(X, axis=0),
            ),

        "13. Skala zgodna ze std":
            np.array_equal(
                params["scale"],
                std_ref,
            ),

        "14. Dodatnia skala":
            np.all(params["scale"] > 0),

        "15. Brak zerowych odchylen":
            not params["zero_std_mask"].any(),

        "16. Brak kolumn stalych":
            not params["constant_mask"].any(),

        "17. DDOF rowne zero":
            params["ddof"] == 0,

        "18. Liczba obserwacji":
            params["n_samples"] == 150,

        "19. Liczba cech":
            params["n_features"] == 4,

        "20. Polityka unit_scale":
            params["policy"] == "unit_scale",

        "21. Ksztalt X_std":
            X_std.shape == X.shape,

        "22. Typ X_std":
            X_std.dtype == np.float64,

        "23. Skonczone wartosci X_std":
            np.isfinite(X_std).all(),

        "24. Zgodnosc wzoru standaryzacji":
            np.array_equal(
                X_std,
                expected_std,
            ),

        "25. Srednie po standaryzacji":
            np.allclose(
                after["mean"],
                0,
                rtol=0,
                atol=1e-12,
            ),

        "26. Odchylenia po standaryzacji":
            np.allclose(
                after["std"],
                1,
                rtol=0,
                atol=1e-12,
            ),

        "27. Wariancje po standaryzacji":
            np.allclose(
                after["variance"],
                1,
                rtol=0,
                atol=1e-12,
            ),

        "28. Weryfikacja srednich":
            verification["all_mean_ok"],

        "29. Weryfikacja odchylen":
            verification["all_std_ok"],

        "30. Weryfikacja standaryzacji":
            verification["passed"],

        "31. Ksztalt danych odtworzonych":
            restored.shape == X.shape,

        "32. Typ danych odtworzonych":
            restored.dtype == np.float64,

        "33. Skonczone dane odtworzone":
            np.isfinite(restored).all(),

        "34. Zgodnosc transformacji odwrotnej":
            np.array_equal(
                restored,
                expected_restored,
            ),

        "35. Odwracalnosc transformacji":
            np.allclose(
                restored,
                X,
                rtol=0,
                atol=1e-14,
            ),

        "36. Maksymalny blad":
            errors["max_error"] <= 1e-14,

        "37. Sredni blad":
            0 <= errors["mean_error"] <= errors["max_error"],

        "38. RMSE":
            0 <= errors["rmse"] <= errors["max_error"],

        "39. Ksztalt macierzy bledow":
            errors["absolute_errors"].shape == X.shape,

        "40. Zgodnosc macierzy bledow":
            np.array_equal(
                errors["absolute_errors"],
                np.abs(restored - X),
            ),

        "41. Liczba wszystkich wartosci":
            errors["total_values"] == 600,

        "42. Liczba identycznych wartosci":
            errors["exact_match_count"] ==
            np.count_nonzero(restored == X),

        "43. Bledy poszczegolnych cech":
            np.array_equal(
                errors["max_error_per_feature"],
                np.abs(restored - X).max(axis=0),
            ),

        "44. Niezalezna pamiec X_std":
            not np.shares_memory(X, X_std),

        "45. Niezalezna pamiec restored":
            not np.shares_memory(X, restored),

        "46. Niezaleznosc transformacji":
            not np.shares_memory(X_std, restored),

        "47. Niezalezna kopia oryginalu":
            not np.shares_memory(
                X,
                analysis["original"],
            ),

        "48. Zgodnosc kopii oryginalu":
            np.array_equal(
                X,
                analysis["original"],
            ),
    }

    return {
        name: bool(result)
        for name, result in checks.items()
    }


def print_verification(checks: dict) -> None:
    """Wyswietla raport automatycznej weryfikacji."""

    print("\n" + "=" * 90)
    print("AUTOMATYCZNA WERYFIKACJA")
    print("=" * 90)

    for name, result in checks.items():

        status = "PASS" if result else "FAIL"

        print(f"{name:<70} {status}")

    passed = sum(bool(v) for v in checks.values())

    print("-" * 90)
    print(f"WYNIK: {passed}/{len(checks)}")

    status = "PASS" if all(checks.values()) else "FAIL"

    print(f"STATUS: {status}")


def main() -> int:
    """Uruchamia kompletne zadanie 9."""

    print_header()

    X, y, features, targets = generate_dataset()

    X_before = X.copy()
    y_before = y.copy()

    analysis = analyze_standardization(X)

    print_dataset_summary(
        X,
        y,
        features,
        targets,
    )

    print_statistics_table(
        features,
        analysis,
    )

    print_observations(
        features,
        analysis,
        count=5,
    )

    print_reconstruction_report(
        features,
        analysis,
    )

    print_ascii_histograms(
        features,
        analysis["standardized"],
    )

    checks = verify_results(
        X,
        y,
        analysis,
    )

    checks["49. Oryginalny dataset bez zmian"] = bool(
        np.array_equal(X, X_before)
    )

    checks["50. Etykiety klas bez zmian"] = bool(
        np.array_equal(y, y_before)
    )

    print_verification(checks)

    print("\n" + "=" * 90)
    print("WNIOSKI I ZASTOSOWANIA")
    print("=" * 90)

    print("1. Standaryzacja: Z = (X - mean) / std.")
    print("2. Srednie cech po transformacji sa bliskie 0.")
    print("3. Odchylenia niestalych cech sa bliskie 1.")
    print("4. Transformacja odwrotna: X = Z * std + mean.")
    print("5. Kolumny stale wymagaja specjalnej obslugi.")
    print("6. Standaryzacja jest przydatna w k-NN i SVM.")
    print("7. Moze poprawiac uwarunkowanie problemow optymalizacji.")
    print("8. Jest czesto stosowana przed PCA.")
    print("9. Parametry nalezy dopasowac na zbiorze treningowym.")
    print("10. Wyniki zaleza od precyzji arytmetyki float64.")

    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
