"""
Lekcja 15 - Algebra liniowa w praktyce Data Science.

Zadanie 10 - Macierz odleglosci dla k-NN
(tekstowa heatmapa).

Cele zadania:
1. Wygenerowanie syntetycznego datasetu kwiatow.
2. Losowy wybor 10 obserwacji bez powtorzen.
3. Obliczenie macierzy odleglosci euklidesowych.
4. Weryfikacja wlasciwosci macierzy odleglosci.
5. Obliczenie kwantyli odleglosci.
6. Utworzenie tekstowej heatmapy.
7. Wyswietlenie macierzy oraz legendy.

Implementacja wykorzystuje NumPy bez sklearn,
scipy, matplotlib i seaborn.
"""

import numpy as np


# ============================================================
# KONFIGURACJA ZADANIA
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 10

TASK_TITLE = (
    "Macierz odleglosci dla k-NN "
    "(tekstowa heatmapa)"
)

TASK_DIFFICULTY = "Sredni"

TABLE_WIDTH = 100

DECIMAL_PLACES = 2
REFERENCE_DECIMAL_PLACES = 10


# ============================================================
# KONFIGURACJA DATASETU
# ============================================================

RANDOM_SEED = 42
SAMPLING_SEED = 42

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

TARGET_NAMES = ("A", "B", "C")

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
# KONFIGURACJA LOSOWANIA OBSERWACJI
# ============================================================

SAMPLE_SIZE = 10

SAMPLE_REPLACE = False

SAMPLE_SHAPE = (SAMPLE_SIZE, N_FEATURES)

SAMPLE_INDICES_SHAPE = (SAMPLE_SIZE,)

EXPECTED_SAMPLE_INDICES = (
    146, 109, 12, 93, 63,
    62, 103, 14, 30, 125,
)


# ============================================================
# KONFIGURACJA MACIERZY ODLEGLOSCI
# ============================================================

DISTANCE_MATRIX_SHAPE = (
    SAMPLE_SIZE,
    SAMPLE_SIZE,
)

N_DISTANCE_VALUES = SAMPLE_SIZE ** 2

N_DIAGONAL_VALUES = SAMPLE_SIZE

N_OFF_DIAGONAL_VALUES = (
    N_DISTANCE_VALUES - N_DIAGONAL_VALUES
)

N_UNIQUE_PAIRS = (
    SAMPLE_SIZE * (SAMPLE_SIZE - 1) // 2
)

DISTANCE_METRIC = "Euclidean (L2)"

DISTANCE_FORMULA = (
    "sqrt(sum((a - b) ** 2))"
)

SQUARED_DISTANCE_FORMULA = (
    "||a||^2 + ||b||^2 - 2 * a @ b"
)

ATOL = 1e-10
RTOL = 1e-9

DIAGONAL_ATOL = 1e-6

FLOAT64_EPSILON = np.finfo(np.float64).eps


# ============================================================
# KONFIGURACJA HEATMAPY
# ============================================================

HEATMAP_SYMBOLS = (
    "·",
    "░",
    "▒",
    "▓",
    "█",
)

N_HEATMAP_LEVELS = len(HEATMAP_SYMBOLS)

QUANTILE_PROBABILITIES = (
    0.2,
    0.4,
    0.6,
    0.8,
)

QUANTILE_METHOD = "linear"

QUANTILE_SOURCE = "upper_triangle_without_diagonal"

HEATMAP_LEVEL_NAMES = (
    "Bardzo mala odleglosc",
    "Mala odleglosc",
    "Srednia odleglosc",
    "Duza odleglosc",
    "Bardzo duza odleglosc",
)


# ============================================================
# NAGLOWEK PROGRAMU
# ============================================================

def print_header() -> None:
    """Wyswietla podstawowa konfiguracje zadania."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} "
        f"- ZADANIE {TASK_NUMBER}"
    )

    print(TASK_TITLE.upper())

    print("=" * TABLE_WIDTH)

    print(f"Poziom trudnosci: {TASK_DIFFICULTY}")
    print(f"NumPy: {np.__version__}")

    print(f"Seed datasetu: {RANDOM_SEED}")
    print(f"Seed losowania: {SAMPLING_SEED}")

    print(f"Liczba obserwacji: {N_SAMPLES}")
    print(f"Liczba cech: {N_FEATURES}")
    print(f"Liczba klas: {N_CLASSES}")

    print(f"Ksztalt datasetu: {DATASET_SHAPE}")

    print(f"Liczba losowanych obserwacji: {SAMPLE_SIZE}")
    print(f"Losowanie z powtorzeniami: {SAMPLE_REPLACE}")

    print(f"Ksztalt probki: {SAMPLE_SHAPE}")

    print(
        f"Ksztalt macierzy odleglosci: "
        f"{DISTANCE_MATRIX_SHAPE}"
    )

    print(f"Liczba odleglosci: {N_DISTANCE_VALUES}")
    print(f"Liczba unikalnych par: {N_UNIQUE_PAIRS}")

    print(f"Metryka: {DISTANCE_METRIC}")
    print(f"Wzor: {DISTANCE_FORMULA}")

    print(f"Tolerancja diagonali: {DIAGONAL_ATOL:.2e}")

    print(f"Liczba poziomow heatmapy: {N_HEATMAP_LEVELS}")

    print(f"Symbole heatmapy: {' '.join(HEATMAP_SYMBOLS)}")

    print(f"Kwantyle: {QUANTILE_PROBABILITIES}")
    print(f"Metoda kwantyli: {QUANTILE_METHOD}")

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


def validate_sample_count(count: int) -> None:
    """Sprawdza dodatnia liczbe obserwacji."""

    if isinstance(count, (bool, np.bool_)):
        raise TypeError(
            "Liczba obserwacji nie moze byc bool"
        )

    if not isinstance(count, (int, np.integer)):
        raise TypeError(
            "Liczba obserwacji musi byc calkowita"
        )

    if count <= 0:
        raise ValueError(
            "Liczba obserwacji musi byc dodatnia"
        )


# ============================================================
# GENERATOR SYNTETYCZNEGO DATASETU
# ============================================================

def make_synthetic_flowers(
    seed: int = RANDOM_SEED,
    n_per_class: int = N_PER_CLASS,
) -> tuple:
    """
    Generuje syntetyczny dataset kwiatow.

    Parametry
    ---------
    seed:
        Ziarno generatora liczb losowych.

    n_per_class:
        Liczba obserwacji przypadajacych na klase.

    Zwraca
    ------
    X:
        Macierz cech typu float64.

    y:
        Wektor etykiet klas typu int64.

    feature_names:
        Lista nazw cech.

    target_names:
        Lista nazw klas.

    Domyslny dataset zawiera 150 obserwacji,
    cztery cechy i trzy klasy.
    """

    validate_seed(seed)
    validate_sample_count(n_per_class)

    rng = np.random.default_rng(seed)

    centers = np.asarray(
        CLASS_CENTERS,
        dtype=DATA_DTYPE,
    )

    stds = np.asarray(
        FEATURE_STDS,
        dtype=DATA_DTYPE,
    )

    observations = []
    labels = []

    for class_index, center in enumerate(centers):

        class_data = rng.normal(
            loc=center,
            scale=stds,
            size=(n_per_class, N_FEATURES),
        )

        class_labels = np.full(
            n_per_class,
            class_index,
            dtype=np.int64,
        )

        observations.append(class_data)
        labels.append(class_labels)

    X = np.vstack(observations)

    y = np.concatenate(labels)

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
    """
    Sprawdza strukture i integralnosc
    wygenerowanego datasetu syntetycznego.
    """

    validate_sample_count(n_per_class)

    expected_samples = N_CLASSES * int(n_per_class)

    if not isinstance(X, np.ndarray):
        raise TypeError("X musi byc ndarray")

    if not isinstance(y, np.ndarray):
        raise TypeError("y musi byc ndarray")

    if X.shape != (expected_samples, N_FEATURES):
        raise ValueError("Niepoprawny ksztalt X")

    if y.shape != (expected_samples,):
        raise ValueError("Niepoprawny ksztalt y")

    if X.dtype != np.dtype(DATA_DTYPE):
        raise TypeError("X musi miec typ float64")

    if y.dtype != np.dtype(np.int64):
        raise TypeError("y musi miec typ int64")

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "X zawiera NaN lub nieskonczonosc"
        )

    if not isinstance(feature_names, list):
        raise TypeError(
            "Nazwy cech musza byc lista"
        )

    if not isinstance(target_names, list):
        raise TypeError(
            "Nazwy klas musza byc lista"
        )

    if feature_names != list(FEATURE_NAMES):
        raise ValueError("Niepoprawne nazwy cech")

    if target_names != list(TARGET_NAMES):
        raise ValueError("Niepoprawne nazwy klas")

    if not np.array_equal(
        np.unique(y),
        np.arange(N_CLASSES),
    ):
        raise ValueError("Niepoprawne etykiety klas")

    expected_labels = np.repeat(
        np.arange(N_CLASSES, dtype=np.int64),
        n_per_class,
    )

    if not np.array_equal(y, expected_labels):
        raise ValueError(
            "Niepoprawna liczebnosc "
            "lub kolejnosc klas"
        )


# ============================================================
# GENEROWANIE DATASETU Z WALIDACJA
# ============================================================

def generate_dataset(
    seed: int = RANDOM_SEED,
    n_per_class: int = N_PER_CLASS,
) -> tuple:
    """
    Generuje dataset i sprawdza jego poprawnosc.
    """

    X, y, features, targets = (
        make_synthetic_flowers(
            seed=seed,
            n_per_class=n_per_class,
        )
    )

    validate_generated_dataset(
        X,
        y,
        features,
        targets,
        n_per_class=n_per_class,
    )

    return X, y, features, targets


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
    """
    Zwraca informacje o poprawnym datasecie.
    """

    validate_generated_dataset(
        X,
        y,
        feature_names,
        target_names,
        n_per_class=n_per_class,
    )

    class_counts = {
        name: int(np.count_nonzero(y == i))
        for i, name in enumerate(target_names)
    }

    return {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(target_names),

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

        "balanced": (
            len(set(class_counts.values())) == 1
        ),

        "all_finite": bool(
            np.all(np.isfinite(X))
        ),
    }


# ============================================================
# WALIDACJA ROZMIARU PROBKI
# ============================================================

def validate_sampling_size(
    n_samples: int,
    sample_size: int,
) -> None:
    """
    Sprawdza rozmiar probki losowanej
    bez powtorzen.
    """

    validate_sample_count(n_samples)
    validate_sample_count(sample_size)

    if sample_size > n_samples:
        raise ValueError(
            "Rozmiar probki przekracza "
            "liczbe dostepnych obserwacji"
        )


# ============================================================
# LOSOWANIE INDEKSOW
# ============================================================

def sample_indices(
    n_samples: int = N_SAMPLES,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLING_SEED,
) -> np.ndarray:
    """
    Losuje unikalne indeksy obserwacji.

    Losowanie odbywa sie bez powtorzen.
    Kolejnosc wylosowanych indeksow
    pozostaje niezmieniona.
    """

    validate_seed(seed)

    validate_sampling_size(
        n_samples,
        sample_size,
    )

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        n_samples,
        size=sample_size,
        replace=False,
    )

    return indices.astype(
        np.int64,
        copy=False,
    )


# ============================================================
# WALIDACJA WYLOSOWANYCH INDEKSOW
# ============================================================

def validate_sample_indices(
    indices: np.ndarray,
    n_samples: int,
    sample_size: int,
) -> None:
    """
    Sprawdza typ, ksztalt, zakres
    i unikalnosc indeksow.
    """

    validate_sampling_size(
        n_samples,
        sample_size,
    )

    if not isinstance(indices, np.ndarray):
        raise TypeError(
            "Indeksy musza byc ndarray"
        )

    if indices.shape != (sample_size,):
        raise ValueError(
            "Niepoprawny ksztalt indeksow"
        )

    if indices.dtype.kind not in ("i", "u"):
        raise TypeError(
            "Indeksy musza byc calkowite"
        )

    if np.any(indices < 0):
        raise ValueError(
            "Indeksy nie moga byc ujemne"
        )

    if np.any(indices >= n_samples):
        raise ValueError(
            "Indeks poza zakresem datasetu"
        )

    if np.unique(indices).size != sample_size:
        raise ValueError(
            "Indeksy nie moga sie powtarzac"
        )


# ============================================================
# LOSOWANIE OBSERWACJI I ETYKIET
# ============================================================

def sample_observations(
    X: np.ndarray,
    y: np.ndarray,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLING_SEED,
) -> tuple:
    """
    Losuje obserwacje wraz z etykietami.

    Zwraca
    ------
    X_sample:
        Macierz wylosowanych obserwacji.

    y_sample:
        Etykiety wylosowanych obserwacji.

    indices:
        Indeksy w oryginalnym datasecie.

    Dane wejsciowe pozostaja bez zmian.
    """

    if not isinstance(X, np.ndarray):
        raise TypeError("X musi byc ndarray")

    if not isinstance(y, np.ndarray):
        raise TypeError("y musi byc ndarray")

    if X.ndim != 2:
        raise ValueError(
            "X musi byc macierza 2D"
        )

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(
            "X nie moze byc puste"
        )

    if X.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            "X musi zawierac liczby rzeczywiste"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "X zawiera NaN lub nieskonczonosc"
        )

    if y.ndim != 1:
        raise ValueError(
            "y musi byc wektorem 1D"
        )

    if y.shape[0] != X.shape[0]:
        raise ValueError(
            "Niezgodna liczba obserwacji i etykiet"
        )

    if y.dtype.kind not in ("i", "u"):
        raise TypeError(
            "Etykiety musza byc calkowite"
        )

    indices = sample_indices(
        n_samples=X.shape[0],
        sample_size=sample_size,
        seed=seed,
    )

    validate_sample_indices(
        indices,
        n_samples=X.shape[0],
        sample_size=sample_size,
    )

    X_sample = X[indices].copy()

    y_sample = y[indices].copy()

    return X_sample, y_sample, indices


# ============================================================
# WALIDACJA MACIERZY WEJSCIOWEJ
# ============================================================

def validate_distance_input(
    matrix: np.ndarray,
    name: str = "matrix",
) -> None:
    """
    Sprawdza macierz wejsciowa przeznaczona
    do obliczania odleglosci euklidesowych.
    """

    if not isinstance(matrix, np.ndarray):
        raise TypeError(
            f"{name} musi byc ndarray"
        )

    if matrix.ndim != 2:
        raise ValueError(
            f"{name} musi byc macierza 2D"
        )

    if matrix.shape[0] == 0:
        raise ValueError(
            f"{name} nie zawiera obserwacji"
        )

    if matrix.shape[1] == 0:
        raise ValueError(
            f"{name} nie zawiera cech"
        )

    if matrix.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"{name} musi zawierac liczby rzeczywiste"
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            f"{name} zawiera NaN lub nieskonczonosc"
        )


# ============================================================
# KONWERSJA DO FLOAT64
# ============================================================

def to_distance_matrix(
    data,
    name: str = "matrix",
) -> np.ndarray:
    """
    Konwertuje dane wejsciowe na niezalezna
    macierz NumPy typu float64.

    Oryginalne dane pozostaja bez zmian.
    """

    matrix = np.asarray(data)

    validate_distance_input(
        matrix,
        name=name,
    )

    with np.errstate(over="raise", invalid="raise"):
        result = matrix.astype(
            np.float64,
            copy=True,
        )

    validate_distance_input(
        result,
        name=name,
    )

    return result


# ============================================================
# PRZYGOTOWANIE PARY MACIERZY
# ============================================================

def prepare_distance_inputs(
    A,
    B,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Przygotowuje dwie macierze do obliczania
    odleglosci euklidesowych.

    Macierze moga miec rozna liczbe obserwacji,
    ale musza miec identyczna liczbe cech.
    """

    A_float = to_distance_matrix(
        A,
        name="A",
    )

    B_float = to_distance_matrix(
        B,
        name="B",
    )

    if A_float.shape[1] != B_float.shape[1]:
        raise ValueError(
            "Macierze A i B musza miec "
            "identyczna liczbe cech"
        )

    return A_float, B_float


# ============================================================
# MACIERZ ODLEGLOSCI EUKLIDESOWYCH
# ============================================================

def euclidean_distances_np(
    A,
    B,
) -> np.ndarray:
    """
    Oblicza pelna macierz odleglosci
    euklidesowych pomiedzy wierszami A i B.

    Wykorzystuje tozsamosc:

    ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a.T*b

    Parametry
    ---------
    A:
        Macierz o ksztalcie (m, d).

    B:
        Macierz o ksztalcie (n, d).

    Zwraca
    ------
    np.ndarray:
        Macierz odleglosci o ksztalcie (m, n)
        i typie float64.

    Uwagi
    -----
    Obliczenia wykorzystuja broadcasting
    oraz mnozenie macierzy.

    Niewielkie ujemne wartosci wynikajace
    z bledow zaokraglen sa ograniczane
    do zera przed pierwiastkowaniem.

    Oryginalne dane pozostaja bez zmian.
    """

    A, B = prepare_distance_inputs(A, B)

    with np.errstate(
        over="raise",
        invalid="raise",
    ):

        sq_a = (
            (A ** 2)
            .sum(axis=1)
            .reshape(-1, 1)
        )

        sq_b = (
            (B ** 2)
            .sum(axis=1)
            .reshape(1, -1)
        )

        sq_dist = (
            sq_a
            + sq_b
            - 2 * (A @ B.T)
        )

        distances = np.sqrt(
            np.clip(
                sq_dist,
                0,
                None,
            )
        )

    if not np.all(np.isfinite(distances)):
        raise FloatingPointError(
            "Macierz odleglosci zawiera "
            "wartosci nieskonczone lub NaN"
        )

    return distances


# ============================================================
# WALIDACJA MACIERZY ODLEGLOSCI
# ============================================================

def validate_distance_matrix(
    D: np.ndarray,
    expected_shape: tuple | None = None,
) -> None:
    """
    Sprawdza podstawowe wlasciwosci
    macierzy odleglosci.

    Obsluguje macierze kwadratowe
    oraz prostokatne.
    """

    validate_distance_input(
        D,
        name="D",
    )

    if expected_shape is not None:

        if D.shape != expected_shape:
            raise ValueError(
                "Niepoprawny ksztalt "
                "macierzy odleglosci"
            )

    if np.any(D < 0):
        raise ValueError(
            "Odleglosci nie moga byc ujemne"
        )


# ============================================================
# WALIDACJA MACIERZY ODLEGLOSCI WLASNYCH
# ============================================================

def validate_self_distance_matrix(
    D: np.ndarray,
    expected_size: int | None = None,
) -> None:
    """
    Sprawdza macierz odleglosci obliczona
    dla tego samego zbioru obserwacji.

    Weryfikuje:
    - kwadratowy ksztalt,
    - nieujemne i skonczone wartosci,
    - symetrie,
    - diagonale bliska zeru.

    Nie modyfikuje macierzy.
    """

    validate_distance_matrix(D)

    if D.shape[0] != D.shape[1]:
        raise ValueError(
            "Macierz musi byc kwadratowa"
        )

    if expected_size is not None:

        validate_sample_count(expected_size)

        if D.shape != (
            expected_size,
            expected_size,
        ):
            raise ValueError(
                "Niepoprawny rozmiar macierzy"
            )

    if not np.allclose(
        D,
        D.T,
        atol=ATOL,
        rtol=RTOL,
    ):
        raise ValueError(
            "Macierz odleglosci "
            "nie jest symetryczna"
        )

    if not np.allclose(
        np.diag(D),
        0.0,
        atol=DIAGONAL_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            "Diagonala macierzy "
            "nie jest bliska zeru"
        )


# ============================================================
# DIAGNOSTYKA MACIERZY ODLEGLOSCI
# ============================================================

def distance_matrix_diagnostics(
    D: np.ndarray,
) -> dict:
    """
    Zwraca diagnostyke poprawnej macierzy
    odleglosci dla tego samego zbioru.

    Nie zmienia danych wejsciowych.
    """

    validate_self_distance_matrix(D)

    n = D.shape[0]

    diagonal = np.diag(D)

    upper_indices = np.triu_indices(
        n,
        k=1,
    )

    unique_distances = D[upper_indices]

    result = {
        "shape": D.shape,
        "dtype": str(D.dtype),
        "n_values": D.size,
        "n_diagonal": n,
        "n_off_diagonal": n * (n - 1),
        "n_unique_pairs": n * (n - 1) // 2,
        "minimum": float(D.min()),
        "maximum": float(D.max()),
        "mean": float(D.mean()),
        "max_diagonal": float(
            np.abs(diagonal).max()
        ),
        "max_symmetry_error": float(
            np.abs(
                D.astype(np.float64)
                - D.T.astype(np.float64)
            ).max()
        ),
        "is_symmetric": bool(
            np.allclose(
                D,
                D.T,
                atol=ATOL,
                rtol=RTOL,
            )
        ),
        "is_diagonal_near_zero": bool(
            np.allclose(
                diagonal,
                0.0,
                atol=DIAGONAL_ATOL,
                rtol=0.0,
            )
        ),
        "is_nonnegative": bool(
            np.all(D >= 0)
        ),
        "is_finite": bool(
            np.all(np.isfinite(D))
        ),
        "memory_bytes": D.nbytes,
        "min_unique_distance": None,
        "max_unique_distance": None,
        "mean_unique_distance": None,
        "std_unique_distance": None,
    }

    if unique_distances.size > 0:

        result["min_unique_distance"] = float(
            unique_distances.min()
        )

        result["max_unique_distance"] = float(
            unique_distances.max()
        )

        result["mean_unique_distance"] = float(
            unique_distances.mean()
        )

        result["std_unique_distance"] = float(
            unique_distances.std()
        )

    return result


# ============================================================
# OBLICZANIE MACIERZY ODLEGLOSCI PROBKI
# ============================================================

def compute_sample_distance_matrix(
    X_sample,
) -> np.ndarray:
    """
    Oblicza macierz odleglosci euklidesowych
    dla dziesieciu wylosowanych obserwacji.

    Zwraca macierz 10x10 typu float64.
    Zachowuje rzeczywiste wartosci diagonali.
    """

    X_sample = to_distance_matrix(
        X_sample,
        name="X_sample",
    )

    if X_sample.shape != SAMPLE_SHAPE:
        raise ValueError(
            f"Oczekiwany ksztalt probki: "
            f"{SAMPLE_SHAPE}"
        )

    D = euclidean_distances_np(
        X_sample,
        X_sample,
    )

    validate_distance_matrix(
        D,
        expected_shape=DISTANCE_MATRIX_SHAPE,
    )

    validate_self_distance_matrix(
        D,
        expected_size=SAMPLE_SIZE,
    )

    return D


# ============================================================
# ZAOKRAGLANIE MACIERZY ODLEGLOSCI
# ============================================================

def round_distance_matrix(
    D: np.ndarray,
    decimals: int = DECIMAL_PLACES,
) -> np.ndarray:
    """
    Zwraca zaokraglona kopie macierzy.

    Zaokraglenie sluzy prezentacji wynikow.
    Oryginalna macierz zachowuje pelna precyzje.
    """

    validate_distance_matrix(D)

    if isinstance(decimals, (bool, np.bool_)):
        raise TypeError(
            "decimals musi byc liczba calkowita"
        )

    if not isinstance(
        decimals,
        (int, np.integer),
    ):
        raise TypeError(
            "decimals musi byc liczba calkowita"
        )

    if not 0 <= decimals <= 15:
        raise ValueError(
            "decimals musi nalezec do zakresu 0-15"
        )

    with np.errstate(
        over="raise",
        invalid="raise",
    ):
        rounded = np.round(
            D.astype(np.float64),
            decimals=int(decimals),
        )

    validate_distance_matrix(rounded)

    return rounded


# ============================================================
# WYSWIETLANIE MACIERZY ODLEGLOSCI
# ============================================================

def print_distance_matrix(
    D: np.ndarray,
    indices: np.ndarray,
) -> None:
    """
    Wyswietla macierz odleglosci oraz indeksy
    odpowiadajacych jej obserwacji.

    Nie modyfikuje oryginalnej macierzy.
    """

    validate_self_distance_matrix(
        D,
        expected_size=SAMPLE_SIZE,
    )

    if not isinstance(indices, np.ndarray):
        raise TypeError(
            "indices musi byc ndarray"
        )

    if indices.shape != SAMPLE_INDICES_SHAPE:
        raise ValueError(
            "Niepoprawny ksztalt indeksow"
        )

    if indices.dtype.kind not in ("i", "u"):
        raise TypeError(
            "Indeksy musza byc calkowite"
        )

    if np.any(indices < 0):
        raise ValueError(
            "Indeksy nie moga byc ujemne"
        )

    if np.any(indices >= N_SAMPLES):
        raise ValueError(
            "Indeks poza zakresem datasetu"
        )

    if np.unique(indices).size != SAMPLE_SIZE:
        raise ValueError(
            "Indeksy musza byc unikalne"
        )

    rounded = round_distance_matrix(D)

    print("\n" + "=" * TABLE_WIDTH)

    print("MACIERZ ODLEGLOSCI EUKLIDESOWYCH")

    print("=" * TABLE_WIDTH)

    print("Ksztalt:", D.shape)
    print("Typ danych:", D.dtype)
    print("Metryka:", DISTANCE_METRIC)
    print("Indeksy obserwacji:", indices)

    print("\nMACIERZ NUMPY (np.round(D, 2)):")

    with np.printoptions(
        precision=DECIMAL_PLACES,
        suppress=True,
        linewidth=TABLE_WIDTH,
    ):
        print(rounded)

    print("\nMACIERZ Z INDEKSAMI OBSERWACJI:")

    print("-" * TABLE_WIDTH)

    header = f"{'Indeks':>8} |"

    header += "".join(
        f"{int(index):>8}"
        for index in indices
    )

    print(header)

    print("-" * TABLE_WIDTH)

    for index, row in zip(indices, rounded):

        line = f"{int(index):>8} |"

        line += "".join(
            f"{value:>8.{DECIMAL_PLACES}f}"
            for value in row
        )

        print(line)

    print("-" * TABLE_WIDTH)

    print("\nDIAGONALA PRZED ZAOKRAGLENIEM:")

    with np.printoptions(
        precision=REFERENCE_DECIMAL_PLACES,
        suppress=False,
    ):
        print(np.diag(D))

    print("\nDIAGONALA PO ZAOKRAGLENIU:")

    print(np.diag(rounded))

    print(
        "\nMaksymalna wartosc diagonali:",
        f"{np.abs(np.diag(D)).max():.16e}",
    )

    print(
        "Tolerancja diagonali:",
        f"{DIAGONAL_ATOL:.1e}",
    )

    print(
        "STATUS DIAGONALI:",
        "PASS" if np.allclose(
            np.diag(D),
            0.0,
            atol=DIAGONAL_ATOL,
            rtol=0.0,
        ) else "FAIL",
    )


# ============================================================
# NIEZALEZNA METODA REFERENCYJNA
# ============================================================

def reference_euclidean_distances(
    A,
    B,
) -> np.ndarray:
    """
    Oblicza odleglosci metoda referencyjna.

    Wykorzystuje bezposrednie roznice
    wektorow, broadcasting i norme L2.

    Nie korzysta z euclidean_distances_np().
    """

    A = to_distance_matrix(A, name="A")
    B = to_distance_matrix(B, name="B")

    if A.shape[1] != B.shape[1]:
        raise ValueError(
            "Macierze musza miec "
            "taka sama liczbe cech"
        )

    with np.errstate(
        over="raise",
        invalid="raise",
    ):

        differences = (
            A[:, np.newaxis, :]
            - B[np.newaxis, :, :]
        )

        D = np.linalg.norm(
            differences,
            axis=2,
        )

    validate_distance_matrix(
        D,
        expected_shape=(
            A.shape[0],
            B.shape[0],
        ),
    )

    return D


# ============================================================
# POROWNANIE MACIERZY ODLEGLOSCI
# ============================================================

def compare_distance_matrices(
    D: np.ndarray,
    D_reference: np.ndarray,
) -> dict:
    """
    Porownuje dwie macierze odleglosci
    tego samego zbioru obserwacji.

    Stosuje osobna tolerancje diagonali
    oraz wartosci poza diagonala.
    """

    validate_self_distance_matrix(D)

    validate_self_distance_matrix(
        D_reference,
        expected_size=D.shape[0],
    )

    n = D.shape[0]

    errors = np.abs(
        D.astype(np.float64)
        - D_reference.astype(np.float64)
    )

    diagonal_mask = np.eye(
        n,
        dtype=bool,
    )

    off_diagonal_mask = ~diagonal_mask

    diagonal_errors = errors[diagonal_mask]

    off_diagonal_errors = errors[
        off_diagonal_mask
    ]

    diagonal_match = bool(
        np.allclose(
            D[diagonal_mask],
            D_reference[diagonal_mask],
            atol=DIAGONAL_ATOL,
            rtol=0.0,
        )
    )

    off_diagonal_match = bool(
        np.allclose(
            D[off_diagonal_mask],
            D_reference[off_diagonal_mask],
            atol=ATOL,
            rtol=RTOL,
        )
    )

    matches = np.isclose(
        D,
        D_reference,
        atol=ATOL,
        rtol=RTOL,
    )

    matches[diagonal_mask] = np.isclose(
        D[diagonal_mask],
        D_reference[diagonal_mask],
        atol=DIAGONAL_ATOL,
        rtol=0.0,
    )

    return {
        "shape": D.shape,
        "n_values": D.size,
        "exact_matches": int(
            np.count_nonzero(errors == 0)
        ),
        "matches_within_tolerance": int(
            np.count_nonzero(matches)
        ),
        "max_absolute_error": float(
            errors.max()
        ),
        "mean_absolute_error": float(
            errors.mean()
        ),
        "rmse": float(
            np.sqrt(np.mean(errors ** 2))
        ),
        "max_diagonal_error": float(
            diagonal_errors.max()
        ),
        "max_off_diagonal_error": (
            float(off_diagonal_errors.max())
            if off_diagonal_errors.size
            else 0.0
        ),
        "diagonal_match": diagonal_match,
        "off_diagonal_match": off_diagonal_match,
        "all_match": (
            diagonal_match
            and off_diagonal_match
        ),
    }


# ============================================================
# NIEROWNOSC TROJKATA
# ============================================================

def triangle_inequality_diagnostics(
    D: np.ndarray,
) -> dict:
    """
    Sprawdza nierownosc trojkata:

    D[i, j] <= D[i, k] + D[k, j]

    Uwzglednia wszystkie uporzadkowane
    kombinacje indeksow.

    Tolerancja uwzglednia bledy numeryczne
    wystepujace na diagonali.
    """

    validate_self_distance_matrix(D)

    D_float = D.astype(np.float64)

    n = D_float.shape[0]

    with np.errstate(
        over="raise",
        invalid="raise",
    ):

        direct = D_float[:, :, np.newaxis]

        indirect = (
            D_float[:, np.newaxis, :]
            + D_float.T[np.newaxis, :, :]
        )

        residuals = direct - indirect

        tolerance = (
            DIAGONAL_ATOL
            + RTOL * np.abs(indirect)
        )

        violations = residuals > tolerance

    i, j, k = np.ogrid[
        :n,
        :n,
        :n,
    ]

    distinct_mask = (
        (i != j)
        & (i != k)
        & (j != k)
    )

    n_violations = int(
        np.count_nonzero(violations)
    )

    distinct_violations = int(
        np.count_nonzero(
            violations & distinct_mask
        )
    )

    return {
        "n_observations": n,
        "n_combinations": n ** 3,
        "n_distinct_combinations": int(
            np.count_nonzero(distinct_mask)
        ),
        "n_violations": n_violations,
        "n_distinct_violations": (
            distinct_violations
        ),
        "n_passed": (
            n ** 3 - n_violations
        ),
        "max_positive_residual": float(
            max(0.0, residuals.max())
        ),
        "all_passed": n_violations == 0,
    }


# ============================================================
# EKSTRAKCJA UNIKALNYCH ODLEGLOSCI
# ============================================================

def upper_triangle_indices(
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zwraca indeksy gornego trojkata
    macierzy bez glownej diagonali.
    """

    if isinstance(n, (bool, np.bool_)):
        raise TypeError(
            "Rozmiar nie moze byc typu bool"
        )

    if not isinstance(n, (int, np.integer)):
        raise TypeError(
            "Rozmiar musi byc liczba calkowita"
        )

    if n <= 0:
        raise ValueError(
            "Rozmiar musi byc dodatni"
        )

    return np.triu_indices(
        int(n),
        k=1,
    )


def extract_unique_distances(
    D: np.ndarray,
) -> np.ndarray:
    """
    Pobiera odleglosci z gornego
    trojkata macierzy bez diagonali.

    Kazda nieuporzadkowana para
    obserwacji wystepuje jeden raz.

    Identyczne wartosci liczbowe
    nie sa usuwane.
    """

    validate_self_distance_matrix(D)

    rows, cols = upper_triangle_indices(
        D.shape[0]
    )

    distances = D[rows, cols].astype(
        np.float64,
        copy=True,
    )

    expected_count = (
        D.shape[0]
        * (D.shape[0] - 1)
        // 2
    )

    if distances.shape != (expected_count,):
        raise RuntimeError(
            "Niepoprawna liczba odleglosci"
        )

    return distances


def unique_distance_statistics(
    D: np.ndarray,
) -> dict:
    """
    Oblicza statystyki odleglosci
    unikalnych par obserwacji.

    Dla jednej obserwacji statystyki
    liczbowe maja wartosc None.
    """

    distances = extract_unique_distances(D)

    count = int(distances.size)

    if count == 0:

        return {
            "n_pairs": 0,
            "n_zero_distances": 0,
            "n_positive_distances": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "std": None,
            "variance": None,
            "range": None,
            "sum": 0.0,
        }

    with np.errstate(
        over="raise",
        invalid="raise",
    ):

        return {
            "n_pairs": count,

            "n_zero_distances": int(
                np.count_nonzero(distances == 0)
            ),

            "n_positive_distances": int(
                np.count_nonzero(distances > 0)
            ),

            "minimum": float(
                np.min(distances)
            ),

            "maximum": float(
                np.max(distances)
            ),

            "mean": float(
                np.mean(distances)
            ),

            "median": float(
                np.median(distances)
            ),

            "std": float(
                np.std(distances)
            ),

            "variance": float(
                np.var(distances)
            ),

            "range": float(
                np.ptp(distances)
            ),

            "sum": float(
                np.sum(distances)
            ),
        }


# ============================================================
# OBLICZANIE KWANTYLI ODLEGLOSCI
# ============================================================

def validate_quantile_distances(
    distances: np.ndarray,
) -> None:
    """
    Sprawdza dane wejsciowe
    wykorzystywane do obliczania kwantyli.
    """

    if not isinstance(distances, np.ndarray):
        raise TypeError(
            "Odleglosci musza byc ndarray"
        )

    if distances.ndim != 1:
        raise ValueError(
            "Odleglosci musza byc jednowymiarowe"
        )

    if distances.size == 0:
        raise ValueError(
            "Tablica odleglosci jest pusta"
        )

    if distances.dtype.kind not in "iuf":
        raise TypeError(
            "Odleglosci musza byc liczbami rzeczywistymi"
        )

    if not np.all(np.isfinite(distances)):
        raise ValueError(
            "Odleglosci musza byc skonczone"
        )

    if np.any(distances < 0):
        raise ValueError(
            "Odleglosci nie moga byc ujemne"
        )


def validate_quantile_thresholds(
    thresholds: np.ndarray,
) -> None:
    """
    Sprawdza cztery progi kwantylowe.

    Dopuszcza identyczne wartosci progow.
    """

    validate_quantile_distances(thresholds)

    expected_shape = (
        N_HEATMAP_LEVELS - 1,
    )

    if thresholds.shape != expected_shape:
        raise ValueError(
            f"Oczekiwany ksztalt progow: "
            f"{expected_shape}"
        )

    if np.any(
        thresholds[1:] < thresholds[:-1]
    ):
        raise ValueError(
            "Progi musza byc niemalejace"
        )


def calculate_distance_quantiles(
    distances: np.ndarray,
) -> np.ndarray:
    """
    Oblicza kwantyle 20%, 40%, 60% i 80%
    za pomoca funkcji NumPy.
    """

    validate_quantile_distances(distances)

    values = distances.astype(
        np.float64,
        copy=True,
    )

    thresholds = np.quantile(
        values,
        QUANTILE_PROBABILITIES,
        method=QUANTILE_METHOD,
    )

    validate_quantile_thresholds(
        thresholds
    )

    return thresholds


def reference_distance_quantiles(
    distances: np.ndarray,
) -> np.ndarray:
    """
    Niezalezna implementacja kwantyli
    wykorzystujaca interpolacje liniowa.

    Nie korzysta z np.quantile()
    ani np.percentile().
    """

    validate_quantile_distances(distances)

    sorted_distances = np.sort(
        distances.astype(
            np.float64,
            copy=True,
        )
    )

    n = sorted_distances.size

    thresholds = []

    for probability in QUANTILE_PROBABILITIES:

        position = (n - 1) * probability

        lower_index = int(
            np.floor(position)
        )

        upper_index = int(
            np.ceil(position)
        )

        fraction = position - lower_index

        lower_value = sorted_distances[
            lower_index
        ]

        upper_value = sorted_distances[
            upper_index
        ]

        value = (
            lower_value
            + fraction
            * (upper_value - lower_value)
        )

        thresholds.append(value)

    result = np.asarray(
        thresholds,
        dtype=np.float64,
    )

    validate_quantile_thresholds(result)

    return result


# ============================================================
# PRZYPISYWANIE POZIOMOW INTENSYWNOSCI
# ============================================================

def validate_distance_levels(
    levels: np.ndarray,
) -> None:
    """
    Sprawdza macierz poziomow intensywnosci.
    """

    if not isinstance(levels, np.ndarray):
        raise TypeError(
            "Poziomy musza byc ndarray"
        )

    if levels.ndim != 2:
        raise ValueError(
            "Poziomy musza tworzyc macierz 2D"
        )

    if levels.size == 0:
        raise ValueError(
            "Macierz poziomow jest pusta"
        )

    if levels.shape[0] != levels.shape[1]:
        raise ValueError(
            "Macierz poziomow musi byc kwadratowa"
        )

    if levels.dtype.kind not in "iu":
        raise TypeError(
            "Poziomy musza byc liczbami calkowitymi"
        )

    if np.any(levels < 0):
        raise ValueError(
            "Poziomy nie moga byc ujemne"
        )

    if np.any(levels >= N_HEATMAP_LEVELS):
        raise ValueError(
            "Poziomy musza nalezec do zakresu 0-4"
        )

    if not np.array_equal(levels, levels.T):
        raise ValueError(
            "Macierz poziomow musi byc symetryczna"
        )

    if np.any(np.diag(levels) != 0):
        raise ValueError(
            "Diagonala poziomow musi byc zerowa"
        )


def assign_distance_levels(
    D: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Przypisuje odleglosciom poziomy 0-4.

    Wykorzystuje wektorowa funkcje
    np.searchsorted().
    """

    validate_self_distance_matrix(D)
    validate_quantile_thresholds(thresholds)

    values = D.astype(
        np.float64,
        copy=True,
    )

    # Diagonala zostala wczesniej zweryfikowana.
    # Usuwamy wylacznie niewielkie bledy numeryczne.

    np.fill_diagonal(values, 0.0)

    # Usuwamy ewentualne minimalne roznice
    # pomiedzy symetrycznymi elementami.

    rows, cols = np.triu_indices(
        values.shape[0],
        k=1,
    )

    values[cols, rows] = values[rows, cols]

    levels = np.searchsorted(
        thresholds,
        values,
        side="left",
    ).astype(np.int64)

    validate_distance_levels(levels)

    return levels


def reference_distance_levels(
    D: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """
    Niezalezna implementacja poziomow.

    Nie korzysta z np.searchsorted()
    ani assign_distance_levels().
    """

    validate_self_distance_matrix(D)
    validate_quantile_thresholds(thresholds)

    n = D.shape[0]

    levels = np.zeros(
        (n, n),
        dtype=np.int64,
    )

    for i in range(n):

        for j in range(i + 1, n):

            distance = D[i, j]

            level = 0

            for threshold in thresholds:

                if distance > threshold:
                    level += 1
                else:
                    break

            levels[i, j] = level
            levels[j, i] = level

    validate_distance_levels(levels)

    return levels


def distance_level_statistics(
    levels: np.ndarray,
) -> dict:
    """
    Oblicza liczebnosci i udzialy
    procentowe poziomow intensywnosci.
    """

    validate_distance_levels(levels)

    n = levels.shape[0]

    rows, cols = np.triu_indices(n, k=1)

    unique_levels = levels[rows, cols]

    all_counts = np.bincount(
        levels.ravel().astype(np.int64),
        minlength=N_HEATMAP_LEVELS,
    )

    pair_counts = np.bincount(
        unique_levels.astype(np.int64),
        minlength=N_HEATMAP_LEVELS,
    )

    all_percentages = (
        all_counts / levels.size * 100.0
    )

    if unique_levels.size:

        pair_percentages = (
            pair_counts
            / unique_levels.size
            * 100.0
        )

    else:

        pair_percentages = np.zeros(
            N_HEATMAP_LEVELS,
            dtype=np.float64,
        )

    return {
        "n_values": int(levels.size),
        "n_pairs": int(unique_levels.size),
        "n_diagonal": int(n),
        "all_counts": all_counts,
        "pair_counts": pair_counts,
        "all_percentages": all_percentages,
        "pair_percentages": pair_percentages,
        "n_used_levels": int(
            np.count_nonzero(all_counts)
        ),
        "n_used_pair_levels": int(
            np.count_nonzero(pair_counts)
        ),
    }


# ============================================================
# GENEROWANIE TEKSTOWEJ HEATMAPY
# ============================================================

def validate_heatmap_symbols(
    heatmap: np.ndarray,
) -> None:
    """
    Sprawdza macierz symboli heatmapy.
    """

    if not isinstance(heatmap, np.ndarray):
        raise TypeError(
            "Heatmapa musi byc ndarray"
        )

    if heatmap.ndim != 2:
        raise ValueError(
            "Heatmapa musi byc macierza 2D"
        )

    if heatmap.size == 0:
        raise ValueError(
            "Heatmapa nie moze byc pusta"
        )

    if heatmap.shape[0] != heatmap.shape[1]:
        raise ValueError(
            "Heatmapa musi byc kwadratowa"
        )

    if heatmap.dtype.kind != "U":
        raise TypeError(
            "Heatmapa musi zawierac znaki Unicode"
        )

    if not np.all(
        np.isin(heatmap, HEATMAP_SYMBOLS)
    ):
        raise ValueError(
            "Heatmapa zawiera niedozwolone znaki"
        )

    if not np.array_equal(
        heatmap, heatmap.T
    ):
        raise ValueError(
            "Heatmapa musi byc symetryczna"
        )

    if not np.all(
        np.diag(heatmap) == HEATMAP_SYMBOLS[0]
    ):
        raise ValueError(
            "Niepoprawna diagonala heatmapy"
        )


def generate_heatmap_symbols(
    levels: np.ndarray,
) -> np.ndarray:
    """
    Zamienia poziomy 0-4 na znaki Unicode.

    Wykorzystuje indeksowanie tablic NumPy.
    """

    validate_distance_levels(levels)

    symbols = np.asarray(
        HEATMAP_SYMBOLS,
        dtype="<U1",
    )

    heatmap = symbols[levels]

    validate_heatmap_symbols(heatmap)

    return heatmap


def reference_heatmap_symbols(
    levels: np.ndarray,
) -> np.ndarray:
    """
    Niezalezna implementacja referencyjna.

    Wykorzystuje petle zamiast
    wektorowego indeksowania NumPy.
    """

    validate_distance_levels(levels)

    n = levels.shape[0]

    heatmap = np.empty(
        (n, n),
        dtype="<U1",
    )

    for i in range(n):

        for j in range(n):

            level = int(levels[i, j])

            heatmap[i, j] = (
                HEATMAP_SYMBOLS[level]
            )

    validate_heatmap_symbols(heatmap)

    return heatmap


def format_text_heatmap(
    heatmap: np.ndarray,
    indices: np.ndarray | None = None,
) -> str:
    """
    Formatuje heatmape jako wielowierszowy tekst.

    Opcjonalnie wyswietla oryginalne
    indeksy obserwacji.
    """

    validate_heatmap_symbols(heatmap)

    n = heatmap.shape[0]

    if indices is None:

        indices = np.arange(
            n,
            dtype=np.int64,
        )

    else:

        if not isinstance(indices, np.ndarray):
            raise TypeError(
                "Indeksy musza byc ndarray"
            )

        if indices.shape != (n,):
            raise ValueError(
                "Niepoprawny ksztalt indeksow"
            )

        if indices.dtype.kind not in "iu":
            raise TypeError(
                "Indeksy musza byc calkowite"
            )

        if np.any(indices < 0):
            raise ValueError(
                "Indeksy nie moga byc ujemne"
            )

        if np.unique(indices).size != n:
            raise ValueError(
                "Indeksy nie moga sie powtarzac"
            )

    width = max(
        3,
        max(
            len(str(int(index)))
            for index in indices
        ),
    )

    header = (
        " " * (width + 3)
        + " ".join(
            f"{int(index):>{width}d}"
            for index in indices
        )
    )

    separator = (
        " " * (width + 1)
        + "+"
        + "-" * (n * (width + 1) + 1)
    )

    lines = [
        header,
        separator,
    ]

    for i, index in enumerate(indices):

        row = " ".join(
            f"{symbol:>{width}}"
            for symbol in heatmap[i]
        )

        lines.append(
            f"{int(index):>{width}d} | {row}"
        )

    return "\n".join(lines)


def print_text_heatmap(
    heatmap: np.ndarray,
    indices: np.ndarray | None = None,
) -> None:
    """
    Wyswietla tekstowa heatmape w terminalu.
    """

    formatted = format_text_heatmap(
        heatmap,
        indices,
    )

    print(formatted)


# ============================================================
# KOMPLEKSOWA WERYFIKACJA HEATMAPY
# ============================================================

def heatmap_diagnostics(
    D: np.ndarray,
    thresholds: np.ndarray,
    levels: np.ndarray,
    heatmap: np.ndarray,
) -> dict:
    """
    Sprawdza zgodnosc odleglosci, kwantyli,
    poziomow oraz symboli heatmapy.
    """

    validate_self_distance_matrix(D)
    validate_quantile_thresholds(thresholds)
    validate_distance_levels(levels)
    validate_heatmap_symbols(heatmap)

    if D.shape != levels.shape:
        raise ValueError(
            "Niezgodny ksztalt macierzy poziomow"
        )

    if D.shape != heatmap.shape:
        raise ValueError(
            "Niezgodny ksztalt heatmapy"
        )

    unique_distances = extract_unique_distances(D)

    expected_thresholds = reference_distance_quantiles(
        unique_distances
    )

    expected_levels = reference_distance_levels(
        D,
        thresholds,
    )

    expected_heatmap = reference_heatmap_symbols(
        expected_levels
    )

    threshold_matches = np.isclose(
        thresholds,
        expected_thresholds,
        atol=ATOL,
        rtol=RTOL,
    )

    level_matches = (
        levels == expected_levels
    )

    symbol_matches = (
        heatmap == expected_heatmap
    )

    symbols = np.asarray(
        HEATMAP_SYMBOLS,
        dtype="<U1",
    )

    mapping_matches = (
        heatmap == symbols[levels]
    )

    n_elements = int(D.size)

    n_matching_levels = int(
        np.count_nonzero(level_matches)
    )

    n_matching_symbols = int(
        np.count_nonzero(symbol_matches)
    )

    n_matching_mappings = int(
        np.count_nonzero(mapping_matches)
    )

    symbol_counts = {
        symbol: int(
            np.count_nonzero(heatmap == symbol)
        )
        for symbol in HEATMAP_SYMBOLS
    }

    level_counts = {
        level: int(
            np.count_nonzero(levels == level)
        )
        for level in range(N_HEATMAP_LEVELS)
    }

    counts_match = all(
        symbol_counts[symbol] == level_counts[level]
        for level, symbol in enumerate(
            HEATMAP_SYMBOLS
        )
    )

    checks = {
        "thresholds_match":
            bool(np.all(threshold_matches)),

        "levels_match":
            bool(np.all(level_matches)),

        "symbols_match":
            bool(np.all(symbol_matches)),

        "mapping_matches":
            bool(np.all(mapping_matches)),

        "levels_symmetric":
            bool(np.array_equal(levels, levels.T)),

        "heatmap_symmetric":
            bool(np.array_equal(heatmap, heatmap.T)),

        "levels_diagonal_valid":
            bool(np.all(np.diag(levels) == 0)),

        "heatmap_diagonal_valid":
            bool(np.all(np.diag(heatmap) == HEATMAP_SYMBOLS[0])),

        "counts_match":
            counts_match,

        "total_count_valid":
            sum(symbol_counts.values()) == n_elements,
    }

    return {
        "shape": D.shape,
        "n_elements": n_elements,
        "n_unique_pairs": int(unique_distances.size),
        "n_matching_thresholds": int(
            np.count_nonzero(threshold_matches)
        ),
        "n_matching_levels": n_matching_levels,
        "n_matching_symbols": n_matching_symbols,
        "n_matching_mappings": n_matching_mappings,
        "level_accuracy": (
            100.0 * n_matching_levels / n_elements
        ),
        "symbol_accuracy": (
            100.0 * n_matching_symbols / n_elements
        ),
        "mapping_accuracy": (
            100.0 * n_matching_mappings / n_elements
        ),
        "symbol_counts": symbol_counts,
        "level_counts": level_counts,
        "checks": checks,
        "n_checks": len(checks),
        "n_passed": sum(checks.values()),
        "all_passed": all(checks.values()),
    }


def build_distance_heatmap(
    D: np.ndarray,
) -> dict:
    """
    Buduje kompletna heatmape odleglosci.

    Zwraca odleglosci unikalne, kwantyle,
    poziomy, symbole, statystyki i diagnostyke.
    """

    validate_self_distance_matrix(D)

    unique_distances = extract_unique_distances(D)

    thresholds = calculate_distance_quantiles(
        unique_distances
    )

    levels = assign_distance_levels(
        D,
        thresholds,
    )

    heatmap = generate_heatmap_symbols(
        levels
    )

    statistics = distance_level_statistics(
        levels
    )

    diagnostics = heatmap_diagnostics(
        D,
        thresholds,
        levels,
        heatmap,
    )

    if not diagnostics["all_passed"]:
        raise RuntimeError(
            "Weryfikacja heatmapy nie powiodla sie"
        )

    return {
        "unique_distances": unique_distances,
        "thresholds": thresholds,
        "levels": levels,
        "heatmap": heatmap,
        "statistics": statistics,
        "diagnostics": diagnostics,
    }


# ============================================================
# LEGENDA TEKSTOWEJ HEATMAPY
# ============================================================

def build_heatmap_legend(
    thresholds: np.ndarray,
) -> list[dict]:
    """
    Buduje dynamiczna legende heatmapy
    na podstawie czterech kwantyli.
    """

    validate_quantile_thresholds(thresholds)

    legend = []

    for level in range(N_HEATMAP_LEVELS):

        lower = (
            0.0
            if level == 0
            else float(thresholds[level - 1])
        )

        upper = (
            float(thresholds[level])
            if level < N_HEATMAP_LEVELS - 1
            else float("inf")
        )

        legend.append({
            "level": level,
            "symbol": HEATMAP_SYMBOLS[level],
            "description": HEATMAP_LEVEL_NAMES[level],
            "lower": lower,
            "upper": upper,
            "lower_inclusive": level == 0,
            "upper_inclusive": (
                level < N_HEATMAP_LEVELS - 1
            ),
        })

    return legend


def format_heatmap_legend(
    thresholds: np.ndarray,
) -> str:
    """
    Formatuje legende jako tabele tekstowa.

    Granice przedzialow sa wyswietlane
    z dokladnoscia do szesciu miejsc.
    """

    legend = build_heatmap_legend(thresholds)

    lines = [
        "LEGENDA HEATMAPY",
        "=" * TABLE_WIDTH,
        (
            f"{'Poziom':>6} "
            f"{'Symbol':>8} "
            f"{'Przedzial odleglosci':>30} "
            f"{'Interpretacja':<30}"
        ),
        "-" * TABLE_WIDTH,
    ]

    for item in legend:

        lower = item["lower"]
        upper = item["upper"]

        if item["level"] == 0:

            interval = (
                f"[{lower:.6f}, "
                f"{upper:.6f}]"
            )

        elif np.isinf(upper):

            interval = (
                f"({lower:.6f}, +inf)"
            )

        else:

            interval = (
                f"({lower:.6f}, "
                f"{upper:.6f}]"
            )

        lines.append(
            f"{item['level']:>6} "
            f"{item['symbol']:>8} "
            f"{interval:>30} "
            f"{item['description']:<30}"
        )

    lines.extend([
        "-" * TABLE_WIDTH,
        "Mniejsza odleglosc oznacza wieksze podobienstwo.",
        "Wieksza odleglosc oznacza mniejsze podobienstwo.",
        "Diagonala heatmapy zawsze zawiera symbol "
        + HEATMAP_SYMBOLS[0] + ".",
        "Kwantyle obliczono bez diagonali "
        "i bez powtarzania par.",
        "Granice wyswietlono w postaci zaokraglonej.",
    ])

    return "\n".join(lines)


def print_heatmap_legend(
    thresholds: np.ndarray,
) -> None:
    """
    Wyswietla dynamiczna legende heatmapy.
    """

    print(
        format_heatmap_legend(thresholds)
    )


# ============================================================
# PREZENTACJA WYLOSOWANYCH OBSERWACJI
# ============================================================

def validate_sample_presentation(
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    indices: np.ndarray,
) -> None:
    """
    Sprawdza dane przeznaczone do prezentacji.
    """

    validate_distance_input(
        X_sample,
        name="X_sample",
    )

    if X_sample.shape != SAMPLE_SHAPE:
        raise ValueError(
            "Niepoprawny ksztalt probki"
        )

    if not isinstance(y_sample, np.ndarray):
        raise TypeError(
            "Etykiety musza byc ndarray"
        )

    if y_sample.shape != (SAMPLE_SIZE,):
        raise ValueError(
            "Niepoprawny ksztalt etykiet"
        )

    if y_sample.dtype.kind not in ("i", "u"):
        raise TypeError(
            "Etykiety musza byc calkowite"
        )

    if np.any(y_sample < 0):
        raise ValueError(
            "Ujemna etykieta klasy"
        )

    if np.any(y_sample >= N_CLASSES):
        raise ValueError(
            "Niepoprawna etykieta klasy"
        )

    if not isinstance(indices, np.ndarray):
        raise TypeError(
            "Indeksy musza byc ndarray"
        )

    if indices.shape != SAMPLE_INDICES_SHAPE:
        raise ValueError(
            "Niepoprawny ksztalt indeksow"
        )

    if indices.dtype.kind not in ("i", "u"):
        raise TypeError(
            "Indeksy musza byc calkowite"
        )

    if np.any(indices < 0):
        raise ValueError(
            "Ujemny indeks"
        )

    if np.any(indices >= N_SAMPLES):
        raise ValueError(
            "Indeks poza datasetem"
        )

    if np.unique(indices).size != SAMPLE_SIZE:
        raise ValueError(
            "Powtarzajace sie indeksy"
        )


def sample_class_statistics(
    y_sample: np.ndarray,
) -> dict:
    """
    Oblicza liczebnosc i udzial procentowy
    poszczegolnych klas w probce.
    """

    if not isinstance(y_sample, np.ndarray):
        raise TypeError(
            "Etykiety musza byc ndarray"
        )

    if y_sample.shape != (SAMPLE_SIZE,):
        raise ValueError(
            "Niepoprawny ksztalt etykiet"
        )

    if y_sample.dtype.kind not in ("i", "u"):
        raise TypeError(
            "Etykiety musza byc calkowite"
        )

    if np.any(y_sample < 0):
        raise ValueError(
            "Ujemna etykieta"
        )

    if np.any(y_sample >= N_CLASSES):
        raise ValueError(
            "Niepoprawna etykieta klasy"
        )

    counts = {
        name: int(
            np.count_nonzero(y_sample == i)
        )
        for i, name in enumerate(TARGET_NAMES)
    }

    percentages = {
        name: 100.0 * count / SAMPLE_SIZE
        for name, count in counts.items()
    }

    return {
        "n_samples": SAMPLE_SIZE,
        "n_classes_present": sum(
            count > 0
            for count in counts.values()
        ),
        "class_counts": counts,
        "class_percentages": percentages,
        "all_classes_present": all(
            count > 0
            for count in counts.values()
        ),
    }


def format_sample_observations(
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    indices: np.ndarray,
) -> str:
    """
    Formatuje wylosowane obserwacje
    jako czytelna tabele tekstowa.
    """

    validate_sample_presentation(
        X_sample,
        y_sample,
        indices,
    )

    statistics = sample_class_statistics(
        y_sample
    )

    lines = [
        "WYLOSOWANE OBSERWACJE",
        "=" * TABLE_WIDTH,
        (
            f"{'Lp.':>4} "
            f"{'Indeks':>7} "
            f"{'Klasa':>6} "
            + " ".join(
                f"{name:>15}"
                for name in FEATURE_NAMES
            )
        ),
        "-" * TABLE_WIDTH,
    ]

    for i in range(SAMPLE_SIZE):

        class_name = TARGET_NAMES[
            int(y_sample[i])
        ]

        values = " ".join(
            f"{float(value):>15.4f}"
            for value in X_sample[i]
        )

        lines.append(
            f"{i + 1:>4} "
            f"{int(indices[i]):>7} "
            f"{class_name:>6} "
            f"{values}"
        )

    lines.extend([
        "-" * TABLE_WIDTH,
        f"Liczba obserwacji: {SAMPLE_SIZE}",
        f"Liczba cech: {N_FEATURES}",
        f"Seed losowania: {SAMPLING_SEED}",
        "Losowanie bez zwracania.",
        "",
        "ROZKLAD KLAS:",
    ])

    for name in TARGET_NAMES:

        count = statistics[
            "class_counts"
        ][name]

        percentage = statistics[
            "class_percentages"
        ][name]

        lines.append(
            f"Klasa {name}: "
            f"{count:>2} obserwacji "
            f"({percentage:.2f}%)"
        )

    lines.append(
        "Wszystkie klasy obecne: "
        + (
            "TAK"
            if statistics["all_classes_present"]
            else "NIE"
        )
    )

    return "\n".join(lines)


def print_sample_observations(
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    indices: np.ndarray,
) -> None:
    """
    Wyswietla wylosowane obserwacje.
    """

    print(
        format_sample_observations(
            X_sample,
            y_sample,
            indices,
        )
    )


# ============================================================
# ANALIZA ODLEGLOSCI I NAJBLIZSZYCH SASIADOW
# ============================================================

def rank_distance_pairs(
    D: np.ndarray,
    indices: np.ndarray,
    y_sample: np.ndarray,
) -> list[dict]:
    """
    Zwraca ranking unikalnych par obserwacji
    od najmniejszej do najwiekszej odleglosci.
    """

    validate_self_distance_matrix(
        D,
        expected_size=SAMPLE_SIZE,
    )

    validate_sample_presentation(
        np.zeros(SAMPLE_SHAPE),
        y_sample,
        indices,
    )

    rows, cols = upper_triangle_indices(
        SAMPLE_SIZE
    )

    pairs = []

    for i, j in zip(rows, cols):

        i = int(i)
        j = int(j)

        class_a = TARGET_NAMES[int(y_sample[i])]
        class_b = TARGET_NAMES[int(y_sample[j])]

        pairs.append({
            "position_a": i,
            "position_b": j,
            "index_a": int(indices[i]),
            "index_b": int(indices[j]),
            "class_a": class_a,
            "class_b": class_b,
            "distance": float(D[i, j]),
            "same_class": class_a == class_b,
        })

    pairs.sort(
        key=lambda pair: (
            pair["distance"],
            pair["position_a"],
            pair["position_b"],
        )
    )

    return pairs


def find_extreme_pairs(
    D: np.ndarray,
    indices: np.ndarray,
    y_sample: np.ndarray,
) -> dict:
    """
    Znajduje najblizsza i najdalsza pare.
    Diagonala nie uczestniczy w analizie.
    """

    pairs = rank_distance_pairs(
        D,
        indices,
        y_sample,
    )

    return {
        "nearest": pairs[0],
        "farthest": pairs[-1],
        "n_pairs": len(pairs),
        "distance_range": (
            pairs[-1]["distance"]
            - pairs[0]["distance"]
        ),
    }


def find_nearest_neighbors(
    D: np.ndarray,
    indices: np.ndarray,
    y_sample: np.ndarray,
    k: int = 3,
) -> dict:
    """
    Znajduje k najblizszych sasiadow
    dla kazdej obserwacji.

    Obserwacja nie moze byc swoim sasiadem.
    """

    validate_self_distance_matrix(
        D,
        expected_size=SAMPLE_SIZE,
    )

    validate_sample_presentation(
        np.zeros(SAMPLE_SHAPE),
        y_sample,
        indices,
    )

    if isinstance(k, (bool, np.bool_)):
        raise TypeError(
            "k nie moze byc bool"
        )

    if not isinstance(k, (int, np.integer)):
        raise TypeError(
            "k musi byc liczba calkowita"
        )

    if not 1 <= k < SAMPLE_SIZE:
        raise ValueError(
            "k musi nalezec do przedzialu 1-9"
        )

    neighbors = {}

    for i in range(SAMPLE_SIZE):

        candidates = [
            j for j in range(SAMPLE_SIZE)
            if j != i
        ]

        candidates.sort(
            key=lambda j: (
                float(D[i, j]),
                int(indices[j]),
            )
        )

        selected = candidates[:int(k)]

        neighbors[int(indices[i])] = [
            {
                "rank": rank,
                "position": j,
                "index": int(indices[j]),
                "class": TARGET_NAMES[int(y_sample[j])],
                "distance": float(D[i, j]),
                "same_class": bool(
                    y_sample[i] == y_sample[j]
                ),
            }
            for rank, j in enumerate(
                selected,
                start=1,
            )
        ]

    return neighbors


def class_distance_statistics(
    D: np.ndarray,
    indices: np.ndarray,
    y_sample: np.ndarray,
) -> dict:
    """
    Porownuje odleglosci wewnatrz klas
    oraz pomiedzy roznymi klasami.
    """

    pairs = rank_distance_pairs(
        D,
        indices,
        y_sample,
    )

    within = np.array([
        pair["distance"]
        for pair in pairs
        if pair["same_class"]
    ], dtype=np.float64)

    between = np.array([
        pair["distance"]
        for pair in pairs
        if not pair["same_class"]
    ], dtype=np.float64)

    def summarize(values):

        return {
            "count": int(values.size),
            "minimum": (
                float(values.min())
                if values.size else None
            ),
            "maximum": (
                float(values.max())
                if values.size else None
            ),
            "mean": (
                float(values.mean())
                if values.size else None
            ),
            "median": (
                float(np.median(values))
                if values.size else None
            ),
        }

    within_stats = summarize(within)
    between_stats = summarize(between)

    return {
        "within_class": within_stats,
        "between_classes": between_stats,
        "n_pairs": len(pairs),
        "within_mean_smaller": (
            within_stats["mean"] < between_stats["mean"]
            if within.size and between.size
            else None
        ),
    }


def print_distance_analysis(
    D: np.ndarray,
    indices: np.ndarray,
    y_sample: np.ndarray,
    k: int = 3,
) -> None:
    """
    Wyswietla kompletna analize odleglosci.
    """

    extremes = find_extreme_pairs(
        D,
        indices,
        y_sample,
    )

    neighbors = find_nearest_neighbors(
        D,
        indices,
        y_sample,
        k=k,
    )

    statistics = class_distance_statistics(
        D,
        indices,
        y_sample,
    )

    print("=" * TABLE_WIDTH)
    print("ANALIZA ODLEGLOSCI")
    print("=" * TABLE_WIDTH)

    for key, title in (
        ("nearest", "NAJBLIZSZA PARA"),
        ("farthest", "NAJDALSZA PARA"),
    ):

        pair = extremes[key]

        print(f"\n{title}:")

        print(
            f"Obserwacje: "
            f"{pair['index_a']} i "
            f"{pair['index_b']}"
        )

        print(
            f"Klasy: "
            f"{pair['class_a']} - "
            f"{pair['class_b']}"
        )

        print(
            f"Odleglosc: "
            f"{pair['distance']:.10f}"
        )

    print(
        f"\nLiczba unikalnych par: "
        f"{extremes['n_pairs']}"
    )

    print(
        f"Rozstep odleglosci: "
        f"{extremes['distance_range']:.10f}"
    )

    print("\n" + "-" * TABLE_WIDTH)

    print(
        f"{k} NAJBLIZSZYCH SASIADOW "
        "KAZDEJ OBSERWACJI"
    )

    print("-" * TABLE_WIDTH)

    for index, items in neighbors.items():

        position = int(
            np.flatnonzero(indices == index)[0]
        )

        class_name = TARGET_NAMES[
            int(y_sample[position])
        ]

        description = " | ".join(
            f"{item['index']} "
            f"({item['class']}, "
            f"d={item['distance']:.4f})"
            for item in items
        )

        print(
            f"{index:>3} ({class_name}): "
            f"{description}"
        )

    print("\n" + "-" * TABLE_WIDTH)
    print("ODLEGLOSCI WEWNATRZ KLAS I MIEDZY KLASAMI")
    print("-" * TABLE_WIDTH)

    for key, title in (
        ("within_class", "Wewnatrz klas"),
        ("between_classes", "Miedzy klasami"),
    ):

        print(f"\n{title}:")

        for name, value in statistics[key].items():

            if value is None:
                print(f"  {name}: brak danych")

            elif isinstance(value, float):
                print(f"  {name}: {value:.10f}")

            else:
                print(f"  {name}: {value}")

    print(
        "\nSrednia odleglosc wewnatrz klas mniejsza: "
        + {
            True: "TAK",
            False: "NIE",
            None: "BRAK DANYCH",
        }[statistics["within_mean_smaller"]]
    )

    print("=" * TABLE_WIDTH)


# ============================================================
# GLOWNY PROGRAM I KONCOWA WERYFIKACJA
# ============================================================

def print_statistics_section(
    title: str,
    statistics: dict,
) -> None:
    """
    Wyswietla sekcje statystyk programu.
    """

    print("\n" + "=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)

    for name, value in statistics.items():

        if isinstance(value, (bool, np.bool_)):
            formatted = "TAK" if value else "NIE"

        elif isinstance(value, (float, np.floating)):
            formatted = f"{value:.12g}"

        elif value is None:
            formatted = "brak danych"

        else:
            formatted = str(value)

        print(f"{name:<35}: {formatted}")


def print_final_verification(
    checks: dict,
) -> bool:
    """
    Wyswietla wyniki koncowych kontroli.

    Zwraca True, jezeli wszystkie kontrole
    zakonczyly sie pomyslnie.
    """

    if not isinstance(checks, dict):
        raise TypeError(
            "Kontrole musza byc slownikiem"
        )

    if not checks:
        raise ValueError(
            "Lista kontroli nie moze byc pusta"
        )

    for name, value in checks.items():

        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "Niepoprawna nazwa kontroli"
            )

        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(
                "Wynik kontroli musi byc bool"
            )

    print("\n" + "=" * TABLE_WIDTH)
    print("KONCOWA WERYFIKACJA PROGRAMU")
    print("=" * TABLE_WIDTH)

    for number, (name, passed) in enumerate(
        checks.items(),
        start=1,
    ):

        print(
            f"{number:02d}. "
            f"{name:<75} "
            f"{'PASS' if passed else 'FAIL'}"
        )

    n_checks = len(checks)

    n_passed = sum(
        bool(value)
        for value in checks.values()
    )

    n_failed = n_checks - n_passed

    success = n_failed == 0

    print("-" * TABLE_WIDTH)

    print(
        f"WYNIK: {n_passed}/{n_checks}"
    )

    print(
        f"Skutecznosc kontroli: "
        f"{100.0 * n_passed / n_checks:.2f}%"
    )

    print(f"Nieudane kontrole: {n_failed}")

    print(
        "STATUS KONCOWY:",
        "PASS" if success else "FAIL",
    )

    print("=" * TABLE_WIDTH)

    return success


def main() -> int:
    """
    Realizuje kompletne zadanie 10.

    Etapy:
    1. Generowanie datasetu.
    2. Losowanie obserwacji.
    3. Obliczanie macierzy odleglosci.
    4. Weryfikacja matematyczna.
    5. Obliczanie kwantyli.
    6. Generowanie tekstowej heatmapy.
    7. Prezentacja legendy.
    8. Analiza najblizszych sasiadow.
    9. Koncowa weryfikacja.

    Zwraca:
        0 - wszystkie kontrole zakonczone PASS.
        1 - co najmniej jedna kontrola FAIL.
    """

    # --------------------------------------------------------
    # 1. Naglowek i dataset
    # --------------------------------------------------------

    print_header()

    X, y, features, targets = generate_dataset()

    data_statistics = dataset_info(
        X,
        y,
        features,
        targets,
    )

    print_statistics_section(
        "STATYSTYKI DATASETU",
        data_statistics,
    )

    # --------------------------------------------------------
    # 2. Losowanie obserwacji
    # --------------------------------------------------------

    X_sample, y_sample, indices = sample_observations(
        X,
        y,
    )

    print()

    print_sample_observations(
        X_sample,
        y_sample,
        indices,
    )

    # --------------------------------------------------------
    # 3. Macierz odleglosci
    # --------------------------------------------------------

    D = compute_sample_distance_matrix(
        X_sample
    )

    print()

    print_distance_matrix(
        D,
        indices,
    )

    matrix_statistics = distance_matrix_diagnostics(D)

    print_statistics_section(
        "DIAGNOSTYKA MACIERZY ODLEGLOSCI",
        matrix_statistics,
    )

    # --------------------------------------------------------
    # 4. Niezalezna weryfikacja matematyczna
    # --------------------------------------------------------

    D_reference = reference_euclidean_distances(
        X_sample,
        X_sample,
    )

    comparison = compare_distance_matrices(
        D,
        D_reference,
    )

    print_statistics_section(
        "POROWNANIE Z METODA REFERENCYJNA",
        comparison,
    )

    triangle = triangle_inequality_diagnostics(D)

    print_statistics_section(
        "NIEROWNOSC TROJKATA",
        triangle,
    )

    # --------------------------------------------------------
    # 5. Statystyki unikalnych odleglosci
    # --------------------------------------------------------

    unique_statistics = unique_distance_statistics(D)

    print_statistics_section(
        "STATYSTYKI UNIKALNYCH ODLEGLOSCI",
        unique_statistics,
    )

    # --------------------------------------------------------
    # 6. Kwantyle i heatmapa
    # --------------------------------------------------------

    result = build_distance_heatmap(D)

    unique_distances = result["unique_distances"]
    thresholds = result["thresholds"]
    levels = result["levels"]
    heatmap = result["heatmap"]
    level_statistics = result["statistics"]
    heatmap_checks = result["diagnostics"]

    print("\n" + "=" * TABLE_WIDTH)
    print("PROGI KWANTYLOWE")
    print("=" * TABLE_WIDTH)

    for probability, threshold in zip(
        QUANTILE_PROBABILITIES,
        thresholds,
    ):

        print(
            f"Q{int(probability * 100):02d}: "
            f"{threshold:.12f}"
        )

    print()

    print_text_heatmap(
        heatmap,
        indices,
    )

    # --------------------------------------------------------
    # 7. Legenda i rozklad poziomow
    # --------------------------------------------------------

    print()

    print_heatmap_legend(thresholds)

    print_statistics_section(
        "STATYSTYKI POZIOMOW HEATMAPY",
        level_statistics,
    )

    print_statistics_section(
        "DIAGNOSTYKA HEATMAPY",
        heatmap_checks,
    )

    # --------------------------------------------------------
    # 8. Analiza odleglosci i sasiedztwa
    # --------------------------------------------------------

    print()

    print_distance_analysis(
        D,
        indices,
        y_sample,
        k=3,
    )

    extremes = find_extreme_pairs(
        D,
        indices,
        y_sample,
    )

    neighbors = find_nearest_neighbors(
        D,
        indices,
        y_sample,
        k=3,
    )

    class_statistics = class_distance_statistics(
        D,
        indices,
        y_sample,
    )

    # --------------------------------------------------------
    # 9. Koncowa weryfikacja
    # --------------------------------------------------------

    checks = {
        "Dataset - poprawny ksztalt":
            X.shape == DATASET_SHAPE,

        "Dataset - poprawne etykiety":
            y.shape == LABELS_SHAPE,

        "Dataset - skonczone wartosci":
            bool(np.all(np.isfinite(X))),

        "Dataset - trzy klasy":
            len(np.unique(y)) == N_CLASSES,

        "Dataset - zrownowazone klasy":
            data_statistics["balanced"],

        "Probka - poprawny ksztalt":
            X_sample.shape == SAMPLE_SHAPE,

        "Probka - poprawne etykiety":
            y_sample.shape == (SAMPLE_SIZE,),

        "Probka - dziesiec indeksow":
            indices.shape == SAMPLE_INDICES_SHAPE,

        "Probka - unikalne indeksy":
            np.unique(indices).size == SAMPLE_SIZE,

        "Probka - indeksy w zakresie":
            bool(np.all(
                (indices >= 0)
                & (indices < N_SAMPLES)
            )),

        "Probka - powtarzalne losowanie":
            tuple(indices) == EXPECTED_SAMPLE_INDICES,

        "Probka - zgodnosc obserwacji":
            np.array_equal(
                X_sample,
                X[indices],
            ),

        "Probka - zgodnosc etykiet":
            np.array_equal(
                y_sample,
                y[indices],
            ),

        "Macierz - poprawny ksztalt":
            D.shape == DISTANCE_MATRIX_SHAPE,

        "Macierz - 100 elementow":
            D.size == N_DISTANCE_VALUES,

        "Macierz - skonczone wartosci":
            matrix_statistics["is_finite"],

        "Macierz - nieujemne wartosci":
            matrix_statistics["is_nonnegative"],

        "Macierz - symetria":
            matrix_statistics["is_symmetric"],

        "Macierz - diagonala bliska zeru":
            matrix_statistics["is_diagonal_near_zero"],

        "Macierz - zgodnosc z referencja":
            comparison["all_match"],

        "Macierz - 100 zgodnych odleglosci":
            comparison["matches_within_tolerance"]
            == N_DISTANCE_VALUES,

        "Macierz - nierownosc trojkata":
            triangle["all_passed"],

        "Macierz - brak naruszen nierownosci":
            triangle["n_violations"] == 0,

        "Odleglosci - 45 unikalnych par":
            unique_distances.size == N_UNIQUE_PAIRS,

        "Odleglosci - poprawna liczba par":
            unique_statistics["n_pairs"]
            == N_UNIQUE_PAIRS,

        "Kwantyle - cztery progi":
            thresholds.shape == (
                N_HEATMAP_LEVELS - 1,
            ),

        "Kwantyle - niemalejace progi":
            bool(np.all(
                thresholds[1:] >= thresholds[:-1]
            )),

        "Kwantyle - zgodnosc z referencja":
            heatmap_checks["checks"][
                "thresholds_match"
            ],

        "Poziomy - poprawny ksztalt":
            levels.shape == DISTANCE_MATRIX_SHAPE,

        "Poziomy - poprawny zakres":
            bool(np.all(
                (levels >= 0)
                & (levels < N_HEATMAP_LEVELS)
            )),

        "Poziomy - symetria":
            np.array_equal(
                levels,
                levels.T,
            ),

        "Poziomy - zerowa diagonala":
            bool(np.all(np.diag(levels) == 0)),

        "Heatmapa - poprawny ksztalt":
            heatmap.shape == DISTANCE_MATRIX_SHAPE,

        "Heatmapa - dozwolone symbole":
            bool(np.all(
                np.isin(
                    heatmap,
                    HEATMAP_SYMBOLS,
                )
            )),

        "Heatmapa - symetria":
            np.array_equal(
                heatmap,
                heatmap.T,
            ),

        "Heatmapa - poprawna diagonala":
            bool(np.all(
                np.diag(heatmap)
                == HEATMAP_SYMBOLS[0]
            )),

        "Heatmapa - zgodnosc poziomow":
            heatmap_checks["n_matching_levels"]
            == N_DISTANCE_VALUES,

        "Heatmapa - zgodnosc symboli":
            heatmap_checks["n_matching_symbols"]
            == N_DISTANCE_VALUES,

        "Heatmapa - zgodnosc mapowania":
            heatmap_checks["n_matching_mappings"]
            == N_DISTANCE_VALUES,

        "Heatmapa - suma liczebnosci":
            int(np.sum(
                level_statistics["all_counts"]
            )) == N_DISTANCE_VALUES,

        "Heatmapa - suma unikalnych par":
            int(np.sum(
                level_statistics["pair_counts"]
            )) == N_UNIQUE_PAIRS,

        "Heatmapa - kompletna diagnostyka":
            heatmap_checks["all_passed"],

        "Analiza - poprawna najblizsza para":
            np.isclose(
                extremes["nearest"]["distance"],
                unique_distances.min(),
                atol=ATOL,
                rtol=RTOL,
            ),

        "Analiza - poprawna najdalsza para":
            np.isclose(
                extremes["farthest"]["distance"],
                unique_distances.max(),
                atol=ATOL,
                rtol=RTOL,
            ),

        "Analiza - 10 list sasiadow":
            len(neighbors) == SAMPLE_SIZE,

        "Analiza - trzech sasiadow":
            all(
                len(items) == 3
                for items in neighbors.values()
            ),

        "Analiza - brak siebie wsrod sasiadow":
            all(
                item["index"] != index
                for index, items in neighbors.items()
                for item in items
            ),

        "Analiza - poprawna liczba par klas":
            (
                class_statistics["within_class"]["count"]
                + class_statistics["between_classes"]["count"]
            ) == N_UNIQUE_PAIRS,

        "Legenda - piec poziomow":
            len(build_heatmap_legend(thresholds))
            == N_HEATMAP_LEVELS,

        "Wymagania mentora - kompletna heatmapa":
            (
                D.shape == (10, 10)
                and heatmap.shape == (10, 10)
                and heatmap_checks["all_passed"]
            ),
    }

    success = print_final_verification(checks)

    if success:

        print("\nZADANIE 10 - WYKONANE POPRAWNIE")

        print(
            "Macierz odleglosci i tekstowa "
            "heatmapa zostaly wygenerowane."
        )

    else:

        print("\nZADANIE 10 - WERYFIKACJA NIEUDANA")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
