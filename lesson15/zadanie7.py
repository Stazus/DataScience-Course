"""
Lekcja 15 - Algebra liniowa w praktyce Data Science
Zadanie 7 - Odleglosc miedzy obserwacjami

Cele zadania:
1. Wygenerowanie syntetycznego zbioru danych kwiatow.
2. Wybranie pierwszej i ostatniej obserwacji.
3. Obliczenie roznicy wektorow.
4. Obliczenie odleglosci euklidesowej (L2).
5. Obliczenie odleglosci Manhattan (L1).
6. Porownanie metod NumPy i metod recznych.
7. Weryfikacja wlasciwosci matematycznych odleglosci.
8. Analiza udzialu poszczegolnych cech.
9. Prezentacja wynikow w postaci tabel i wykresow ASCII.

Wymagania:
- Python 3
- NumPy

Bez scikit-learn, SciPy, matplotlib i seaborn.
"""

import numpy as np


# ============================================================
# 1. KONFIGURACJA PROGRAMU
# ============================================================

LESSON_NUMBER = 15
TASK_NUMBER = 7
TASK_TITLE = "Odleglosc miedzy obserwacjami"

TABLE_WIDTH = 90
DECIMAL_PLACES = 6
BAR_WIDTH = 40

RANDOM_SEED = 42

N_PER_CLASS = 50
N_CLASSES = 3
N_FEATURES = 4
N_SAMPLES = N_PER_CLASS * N_CLASSES

DATASET_SHAPE = (N_SAMPLES, N_FEATURES)
LABELS_SHAPE = (N_SAMPLES,)
OBSERVATION_SHAPE = (N_FEATURES,)

VECTOR_DTYPE = np.float64

FIRST_INDEX = 0
LAST_INDEX = -1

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

SUPPORTED_ORDERS = (1, 2)

RTOL = 1e-9
ATOL = 1e-12


# ============================================================
# 2. WARTOSCI REFERENCYJNE
# ============================================================

EXPECTED_FIRST_CLASS = 0
EXPECTED_LAST_CLASS = 2

EXPECTED_FIRST_OBSERVATION = (
    5.106651,
    3.036006,
    1.837703,
    0.435141,
)

EXPECTED_LAST_OBSERVATION = (
    6.417794,
    3.284410,
    5.708747,
    1.556259,
)

EXPECTED_DIFFERENCE = (
    -1.311143,
    -0.248405,
    -3.871044,
    -1.121118,
)

EXPECTED_DISTANCE_L2 = 4.245313627166
EXPECTED_DISTANCE_L1 = 6.551710107283

EXPECTED_MAX_DIFFERENCE_INDEX = 2
EXPECTED_MAX_DIFFERENCE_FEATURE = "petal_length"

# Wartosci obserwacji i roznicy zostaly zapisane
# z dokladnoscia do szesciu miejsc po przecinku.
# Wymagaja osobnej tolerancji porownania.

REFERENCE_ATOL = 2e-6


# ============================================================
# 3. NAGLOWEK PROGRAMU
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

    print(f"NumPy: {np.__version__}")
    print(f"Ziarno losowe: {RANDOM_SEED}")
    print(f"Liczba obserwacji: {N_SAMPLES}")
    print(f"Liczba cech: {N_FEATURES}")
    print(f"Liczba klas: {N_CLASSES}")
    print(f"Obserwacje na klase: {N_PER_CLASS}")
    print(f"Ksztalt datasetu: {DATASET_SHAPE}")
    print(f"Typ danych: {np.dtype(VECTOR_DTYPE)}")

    print(
        f"Pierwsza obserwacja: X[{FIRST_INDEX}]"
    )

    print(
        f"Ostatnia obserwacja: X[{LAST_INDEX}]"
    )

    print("Odleglosci: L1 (Manhattan), L2 (euklidesowa)")

    print(
        f"Dokladnosc prezentacji: "
        f"{DECIMAL_PLACES} miejsc po przecinku"
    )

    print("=" * TABLE_WIDTH)


# ============================================================
# 4. GENERATOR DANYCH SYNTETYCZNYCH
# ============================================================

def validate_seed(seed) -> None:
    """Sprawdza poprawnosc ziarna generatora."""

    if isinstance(seed, (bool, np.bool_)):
        raise TypeError(
            "Ziarno nie moze byc wartoscia logiczna."
        )

    if not isinstance(seed, (int, np.integer)):
        raise TypeError(
            "Ziarno musi byc liczba calkowita."
        )

    if seed < 0:
        raise ValueError(
            "Ziarno nie moze byc ujemne."
        )


def make_synthetic_flowers(seed=RANDOM_SEED):
    """
    Generuje syntetyczny zbior danych kwiatow.

    Zwraca:
        X: macierz obserwacji (150, 4).
        y: etykiety klas (150,).
        feature_names: nazwy czterech cech.
        target_names: nazwy trzech klas.

    Generator jest zgodny z materialem lekcji
    oraz generatorem wykorzystanym w zadaniu 2.
    """

    validate_seed(seed)

    rng = np.random.default_rng(int(seed))

    centers = np.asarray(
        CLASS_CENTERS,
        dtype=VECTOR_DTYPE
    )

    stds = np.asarray(
        FEATURE_STDS,
        dtype=VECTOR_DTYPE
    )

    observations = []
    labels = []

    for class_index, center in enumerate(centers):

        class_data = rng.normal(
            loc=center,
            scale=stds,
            size=(N_PER_CLASS, N_FEATURES)
        )

        class_labels = np.full(
            N_PER_CLASS,
            class_index
        )

        observations.append(class_data)
        labels.append(class_labels)

    X = np.vstack(observations)
    y = np.concatenate(labels)

    return (
        X,
        y,
        list(FEATURE_NAMES),
        list(TARGET_NAMES)
    )


# ============================================================
# 5. WALIDACJA DATASETU
# ============================================================

def validate_dataset(X: np.ndarray) -> None:
    """Sprawdza poprawnosc macierzy obserwacji."""

    if not isinstance(X, np.ndarray):
        raise TypeError(
            "Dataset musi byc tablica NumPy."
        )

    if X.ndim != 2:
        raise ValueError(
            "Dataset musi byc dwuwymiarowy."
        )

    if X.shape[0] == 0:
        raise ValueError(
            "Dataset nie moze byc pusty."
        )

    if X.shape[1] == 0:
        raise ValueError(
            "Dataset musi zawierac przynajmniej jedna ceche."
        )

    if X.dtype.kind not in "iuf":
        raise TypeError(
            "Dataset musi zawierac liczby rzeczywiste."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "Dataset musi zawierac skonczone wartosci."
        )


def validate_labels(
    X: np.ndarray,
    y: np.ndarray
) -> None:
    """Sprawdza etykiety klas i ich zgodnosc z X."""

    validate_dataset(X)

    if not isinstance(y, np.ndarray):
        raise TypeError(
            "Etykiety musza byc tablica NumPy."
        )

    if y.ndim != 1:
        raise ValueError(
            "Etykiety musza byc jednowymiarowe."
        )

    if y.shape[0] != X.shape[0]:
        raise ValueError(
            "Liczba etykiet musi odpowiadac "
            "liczbie obserwacji."
        )

    if y.dtype.kind not in "iu":
        raise TypeError(
            "Etykiety musza byc liczbami calkowitymi."
        )

    if np.any(y < 0) or np.any(y >= N_CLASSES):
        raise ValueError(
            "Etykiety musza nalezec do klas 0, 1, 2."
        )


# ============================================================
# 6. WYBOR OBSERWACJI
# ============================================================

def select_observation(
    X: np.ndarray,
    index: int
) -> np.ndarray:
    """
    Zwraca niezalezna kopie wybranej obserwacji.

    Obsluguje indeksy dodatnie i ujemne.
    Wynik ma typ float64.
    """

    validate_dataset(X)

    if isinstance(index, (bool, np.bool_)):
        raise TypeError(
            "Indeks nie moze byc wartoscia logiczna."
        )

    if not isinstance(index, (int, np.integer)):
        raise TypeError(
            "Indeks musi byc liczba calkowita."
        )

    index = int(index)

    if not -X.shape[0] <= index < X.shape[0]:
        raise IndexError(
            "Indeks obserwacji poza zakresem."
        )

    try:
        with np.errstate(
            over="raise",
            invalid="raise"
        ):
            observation = X[index].astype(
                VECTOR_DTYPE,
                copy=True
            )

    except FloatingPointError as error:
        raise ValueError(
            "Obserwacja przekracza zakres float64."
        ) from error

    if not np.all(np.isfinite(observation)):
        raise ValueError(
            "Nie mozna przekonwertowac obserwacji."
        )

    return observation


def select_observations(
    X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca pierwsza i ostatnia obserwacje."""

    first = select_observation(
        X,
        FIRST_INDEX
    )

    last = select_observation(
        X,
        LAST_INDEX
    )

    return first, last


# ============================================================
# 7. WALIDACJA WEKTOROW
# ============================================================

def validate_vector(vector: np.ndarray) -> None:
    """Sprawdza poprawnosc pojedynczej obserwacji."""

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


def to_float_vector(
    vector: np.ndarray
) -> np.ndarray:
    """Zwraca niezalezna kopie wektora typu float64."""

    validate_vector(vector)

    try:
        with np.errstate(
            over="raise",
            invalid="raise"
        ):
            result = vector.astype(
                VECTOR_DTYPE,
                copy=True
            )

    except FloatingPointError as error:
        raise ValueError(
            "Wektor przekracza zakres float64."
        ) from error

    if not np.all(np.isfinite(result)):
        raise ValueError(
            "Nie mozna przekonwertowac wektora."
        )

    return result


def validate_vector_pair(
    a: np.ndarray,
    b: np.ndarray
) -> None:
    """Sprawdza oba wektory i zgodnosc ich ksztaltow."""

    validate_vector(a)
    validate_vector(b)

    if a.shape != b.shape:
        raise ValueError(
            "Wektory musza miec identyczne ksztalty."
        )


# ============================================================
# 8. OBLICZANIE ROZNICY WEKTOROW
# ============================================================

def calculate_difference(
    a: np.ndarray,
    b: np.ndarray
) -> np.ndarray:
    """
    Oblicza roznice wektorow a - b metoda NumPy.

    Nie modyfikuje danych wejsciowych.
    Nie dopuszcza przypadkowego broadcastingu.
    """

    validate_vector_pair(a, b)

    first = to_float_vector(a)
    second = to_float_vector(b)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore"
        ):
            result = first - second

    except FloatingPointError as error:
        raise OverflowError(
            "Roznica przekracza zakres float64."
        ) from error

    if not np.all(np.isfinite(result)):
        raise OverflowError(
            "Roznica zawiera nieskonczone wartosci."
        )

    return result


def calculate_difference_manual(
    a: np.ndarray,
    b: np.ndarray
) -> np.ndarray:
    """Oblicza roznice element po elemencie."""

    validate_vector_pair(a, b)

    first = to_float_vector(a)
    second = to_float_vector(b)

    result = np.empty(
        first.shape,
        dtype=VECTOR_DTYPE
    )

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore"
        ):
            for index in range(first.size):
                result[index] = (
                    first[index] - second[index]
                )

    except FloatingPointError as error:
        raise OverflowError(
            "Roznica przekracza zakres float64."
        ) from error

    if not np.all(np.isfinite(result)):
        raise OverflowError(
            "Roznica zawiera nieskonczone wartosci."
        )

    return result


def calculate_absolute_difference(
    a: np.ndarray,
    b: np.ndarray
) -> np.ndarray:
    """Oblicza bezwzgledne roznice poszczegolnych cech."""

    diff = calculate_difference(a, b)

    return np.abs(diff)


def calculate_squared_difference(
    a: np.ndarray,
    b: np.ndarray
) -> np.ndarray:
    """Oblicza kwadraty roznic poszczegolnych cech."""

    diff = calculate_difference(a, b)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore"
        ):
            result = np.square(diff)

    except FloatingPointError as error:
        raise OverflowError(
            "Kwadraty roznic przekraczaja zakres float64."
        ) from error

    if not np.all(np.isfinite(result)):
        raise OverflowError(
            "Kwadraty roznic nie sa skonczone."
        )

    return result


# ============================================================
# 9. WALIDACJA RODZAJU NORMY
# ============================================================

def validate_order(order) -> None:
    """Sprawdza rodzaj normy wykorzystywanej do odleglosci."""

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

    if order not in (1, 2):
        raise ValueError(
            "Obslugiwane normy: L1 oraz L2."
        )


# ============================================================
# 10. ODLEGLOSCI MIEDZY OBSERWACJAMI
# ============================================================

def calculate_distance(
    a: np.ndarray,
    b: np.ndarray,
    order=2
) -> float:
    """
    Oblicza odleglosc L1 lub L2 za pomoca NumPy.

    Skalowanie ogranicza przepelnienie i niedomiar
    podczas obliczania normy.
    """

    validate_order(order)

    diff = calculate_difference(a, b)

    scale = float(np.max(np.abs(diff)))

    if scale == 0.0:
        return 0.0

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore"
        ):
            scaled = diff / scale

            distance = float(
                np.linalg.norm(
                    scaled,
                    ord=order
                )
            ) * scale

    except FloatingPointError as error:
        raise OverflowError(
            "Nie mozna obliczyc odleglosci."
        ) from error

    if not np.isfinite(distance):
        raise OverflowError(
            "Odleglosc przekracza zakres float64."
        )

    return distance


def calculate_distance_manual(
    a: np.ndarray,
    b: np.ndarray,
    order=2
) -> float:
    """
    Oblicza odleglosc bez np.linalg.norm().

    L1: suma wartosci bezwzglednych.
    L2: pierwiastek sumy kwadratow.
    """

    validate_order(order)

    diff = calculate_difference_manual(a, b)

    scale = float(np.max(np.abs(diff)))

    if scale == 0.0:
        return 0.0

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore"
        ):
            scaled = diff / scale

            if order == 1:
                distance = float(
                    np.sum(np.abs(scaled))
                ) * scale

            else:
                distance = float(
                    np.sqrt(
                        np.sum(scaled ** 2)
                    )
                ) * scale

    except FloatingPointError as error:
        raise OverflowError(
            "Nie mozna obliczyc odleglosci."
        ) from error

    if not np.isfinite(distance):
        raise OverflowError(
            "Odleglosc przekracza zakres float64."
        )

    return distance


def euclidean_distance(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Zwraca odleglosc euklidesowa L2."""

    return calculate_distance(
        a,
        b,
        order=2
    )


def manhattan_distance(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """Zwraca odleglosc Manhattan L1."""

    return calculate_distance(
        a,
        b,
        order=1
    )


def calculate_all_distances(
    a: np.ndarray,
    b: np.ndarray
) -> dict[str, float]:
    """Zwraca obie odleglosci obliczone przez NumPy."""

    return {
        "L1": manhattan_distance(a, b),
        "L2": euclidean_distance(a, b)
    }


def calculate_all_distances_manual(
    a: np.ndarray,
    b: np.ndarray
) -> dict[str, float]:
    """Zwraca obie odleglosci obliczone recznie."""

    return {
        "L1": calculate_distance_manual(
            a, b, order=1
        ),
        "L2": calculate_distance_manual(
            a, b, order=2
        )
    }


def calculate_distance_ratio(
    a: np.ndarray,
    b: np.ndarray
) -> float:
    """
    Zwraca stosunek odleglosci L1 do L2.

    Dla identycznych obserwacji stosunek 0/0
    jest niezdefiniowany.
    """

    diff = calculate_difference(a, b)

    scale = float(np.max(np.abs(diff)))

    if scale == 0.0:
        raise ValueError(
            "Stosunek odleglosci zerowych "
            "jest niezdefiniowany."
        )

    with np.errstate(under="ignore"):

        scaled = diff / scale

        l1 = np.linalg.norm(
            scaled,
            ord=1
        )

        l2 = np.linalg.norm(
            scaled,
            ord=2
        )

        return float(l1 / l2)


# ============================================================
# 11. ANALIZA UDZIALU CECH W ODLEGLOSCIACH
# ============================================================

def calculate_feature_contributions(
    a: np.ndarray,
    b: np.ndarray
) -> dict[str, np.ndarray]:
    """
    Oblicza procentowy udzial poszczegolnych cech.

    L1: udzial w sumie roznic bezwzglednych.
    L2: udzial w sumie kwadratow roznic.

    Dla identycznych obserwacji zwraca zera.
    """

    diff = calculate_difference(a, b)

    scale = float(np.max(np.abs(diff)))

    if scale == 0.0:
        return {
            "L1": np.zeros_like(diff),
            "L2": np.zeros_like(diff)
        }

    with np.errstate(under="ignore"):

        absolute = np.abs(diff / scale)

        squared = absolute ** 2

        return {
            "L1": absolute / np.sum(absolute) * 100.0,
            "L2": squared / np.sum(squared) * 100.0
        }


def analyze_observations(
    a: np.ndarray,
    b: np.ndarray
) -> dict:
    """Przeprowadza kompleksowa analize obserwacji."""

    diff = calculate_difference(a, b)

    absolute = calculate_absolute_difference(a, b)

    squared = calculate_squared_difference(a, b)

    distances = calculate_all_distances(a, b)

    manual = calculate_all_distances_manual(a, b)

    contributions = calculate_feature_contributions(a, b)

    identical = bool(np.all(diff == 0.0))

    return {
        "dimension": int(diff.size),
        "difference": diff,
        "absolute_difference": absolute,
        "squared_difference": squared,
        "distances": distances,
        "manual_distances": manual,
        "contributions": contributions,
        "ratio": (
            None if identical
            else calculate_distance_ratio(a, b)
        ),
        "identical": identical,
        "largest_difference_index": (
            None if identical
            else int(np.argmax(absolute))
        ),
        "smallest_difference_index": int(
            np.argmin(absolute)
        ),
        "positive_count": int(np.count_nonzero(diff > 0)),
        "negative_count": int(np.count_nonzero(diff < 0)),
        "zero_count": int(np.count_nonzero(diff == 0)),
        "sum_absolute": float(np.sum(absolute)),
        "sum_squared": float(np.sum(squared))
    }


# ============================================================
# 12. PREZENTACJA DANYCH
# ============================================================

def print_dataset_info(
    X: np.ndarray,
    y: np.ndarray,
    feature_names,
    target_names
) -> None:
    """Wyswietla informacje o zbiorze danych."""

    print("\nINFORMACJE O ZBIORZE DANYCH")
    print("-" * 90)

    print(f"Ksztalt X: {X.shape}")
    print(f"Ksztalt y: {y.shape}")
    print(f"Typ danych: {X.dtype}")
    print(f"Liczba obserwacji: {X.shape[0]}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Cechy: {', '.join(feature_names)}")
    print(f"Klasy: {', '.join(target_names)}")

    print("\nLICZEBNOSC KLAS")

    for index, name in enumerate(target_names):

        count = np.count_nonzero(y == index)

        print(f"Klasa {name}: {count}")


def print_observations_table(
    a: np.ndarray,
    b: np.ndarray,
    feature_names,
    analysis: dict
) -> None:
    """Wyswietla porownanie cech obserwacji."""

    print("\nPOROWNANIE OBSERWACJI")
    print("-" * 90)

    print(
        f"{'Cecha':<20}"
        f"{'X[0]':>14}"
        f"{'X[-1]':>14}"
        f"{'Roznica':>14}"
        f"{'|Roznica|':>14}"
        f"{'Kwadrat':>14}"
    )

    print("-" * 90)

    for index, name in enumerate(feature_names):

        print(
            f"{name:<20}"
            f"{a[index]:>14.6f}"
            f"{b[index]:>14.6f}"
            f"{analysis['difference'][index]:>14.6f}"
            f"{analysis['absolute_difference'][index]:>14.6f}"
            f"{analysis['squared_difference'][index]:>14.6f}"
        )

    print("-" * 90)

    print(
        f"Suma roznic bezwzglednych: "
        f"{analysis['sum_absolute']:.12f}"
    )

    print(
        f"Suma kwadratow roznic: "
        f"{analysis['sum_squared']:.12f}"
    )

    index = analysis["largest_difference_index"]

    if index is None:
        print("Obserwacje sa identyczne.")

    else:
        print(
            f"Najwieksza roznica: "
            f"{feature_names[index]}"
        )


def print_distances_table(analysis: dict) -> None:
    """Porownuje odleglosci obliczone dwiema metodami."""

    print("\nPOROWNANIE ODLEGLOSCI")
    print("-" * 90)

    print(
        f"{'Metryka':<18}"
        f"{'NumPy':>22}"
        f"{'Metoda reczna':>22}"
        f"{'Roznica metod':>22}"
    )

    print("-" * 90)

    for name in ("L1", "L2"):

        result = analysis["distances"][name]

        manual = analysis["manual_distances"][name]

        print(
            f"{name:<18}"
            f"{result:>22.12f}"
            f"{manual:>22.12f}"
            f"{abs(result - manual):>22.12e}"
        )

    print("-" * 90)

    ratio = analysis["ratio"]

    if ratio is None:
        print("L1 / L2: niezdefiniowany")

    else:
        print(f"L1 / L2: {ratio:.12f}")

        print(
            f"L1 jest wieksza od L2 o: "
            f"{(ratio - 1.0) * 100.0:.2f}%"
        )


def print_ascii_visualization(
    feature_names,
    contributions: dict,
    width: int = 40
) -> None:
    """Wyswietla procentowy udzial cech w formie ASCII."""

    if isinstance(width, (bool, np.bool_)):
        raise TypeError("Szerokosc musi byc liczba calkowita.")

    if not isinstance(width, (int, np.integer)):
        raise TypeError("Szerokosc musi byc liczba calkowita.")

    if not 1 <= width <= 50:
        raise ValueError("Szerokosc musi nalezec do zakresu 1-50.")

    for name in ("L1", "L2"):

        values = contributions[name]

        if len(feature_names) != len(values):
            raise ValueError("Niezgodna liczba cech.")

        print(f"\nUDZIAL CECH - {name}")
        print("-" * 90)

        if name == "L2":
            print("Udzial w kwadracie odleglosci L2.")

        else:
            print("Udzial w odleglosci L1.")

        for feature, value in zip(feature_names, values):

            length = int(round(value / 100.0 * width))

            bar = "#" * length

            print(
                f"{feature:<20} "
                f"|{bar:<{width}}| "
                f"{value:>7.2f}%"
            )

        print(f"Suma udzialow: {np.sum(values):.6f}%")


# ============================================================
# 13. AUTOMATYCZNA WERYFIKACJA
# ============================================================

def verify_results(
    X: np.ndarray,
    y: np.ndarray,
    feature_names,
    target_names,
    a: np.ndarray,
    b: np.ndarray,
    analysis: dict
) -> dict[str, bool]:
    """Weryfikuje wyniki dla danych zadania 7."""

    diff = analysis["difference"]

    absolute = analysis["absolute_difference"]

    squared = analysis["squared_difference"]

    distances = analysis["distances"]

    manual = analysis["manual_distances"]

    contributions = analysis["contributions"]

    expected_diff = a - b

    l1 = distances["L1"]

    l2 = distances["L2"]

    checks = {
        "Poprawny ksztalt X":
            X.shape == (150, 4),

        "Poprawny ksztalt y":
            y.shape == (150,),

        "Typ danych X":
            X.dtype == np.float64,

        "Skonczone dane":
            np.all(np.isfinite(X)),

        "Cztery cechy":
            len(feature_names) == 4,

        "Trzy klasy":
            len(target_names) == 3,

        "Poprawne etykiety":
            np.array_equal(
                np.unique(y),
                np.array([0, 1, 2])
            ),

        "Poprawna liczebnosc klas":
            np.array_equal(
                np.bincount(y),
                np.array([50, 50, 50])
            ),

        "Pierwsza obserwacja":
            np.array_equal(a, X[0]),

        "Ostatnia obserwacja":
            np.array_equal(b, X[-1]),

        "Pierwsza klasa":
            y[0] == 0,

        "Ostatnia klasa":
            y[-1] == 2,

        "Ksztalt pierwszej obserwacji":
            a.shape == (4,),

        "Ksztalt ostatniej obserwacji":
            b.shape == (4,),

        "Poprawny wymiar analizy":
            analysis["dimension"] == 4,

        "Poprawna roznica":
            np.allclose(diff, expected_diff),

        "Poprawna roznica reczna":
            np.allclose(
                diff,
                calculate_difference_manual(a, b)
            ),

        "Poprawne roznice bezwzgledne":
            np.allclose(absolute, np.abs(expected_diff)),

        "Poprawne kwadraty":
            np.allclose(squared, expected_diff ** 2),

        "Wszystkie roznice ujemne":
            np.all(diff < 0),

        "Nieujemne roznice bezwzgledne":
            np.all(absolute >= 0),

        "Nieujemne kwadraty":
            np.all(squared >= 0),

        "Poprawna odleglosc L1":
            np.isclose(
                l1, EXPECTED_DISTANCE_L1,
                rtol=RTOL, atol=ATOL
            ),

        "Poprawna odleglosc L2":
            np.isclose(
                l2, EXPECTED_DISTANCE_L2,
                rtol=RTOL, atol=ATOL
            ),

        "L1 zgodna z metoda reczna":
            np.isclose(l1, manual["L1"]),

        "L2 zgodna z metoda reczna":
            np.isclose(l2, manual["L2"]),

        "L1 zgodna z NumPy":
            np.isclose(
                l1, np.linalg.norm(expected_diff, ord=1)
            ),

        "L2 zgodna z NumPy":
            np.isclose(
                l2, np.linalg.norm(expected_diff, ord=2)
            ),

        "Dodatnie odleglosci":
            l1 > 0 and l2 > 0,

        "Poprawna kolejnosc odleglosci":
            l1 >= l2,

        "Gorne ograniczenie L1":
            l1 <= np.sqrt(a.size) * l2,

        "Poprawny stosunek odleglosci":
            np.isclose(
                analysis["ratio"],
                EXPECTED_DISTANCE_L1 / EXPECTED_DISTANCE_L2
            ),

        "Poprawna suma roznic":
            np.isclose(analysis["sum_absolute"], l1),

        "Poprawna suma kwadratow":
            np.isclose(analysis["sum_squared"], l2 ** 2),

        "Suma udzialow L1":
            np.isclose(np.sum(contributions["L1"]), 100.0),

        "Suma udzialow L2":
            np.isclose(np.sum(contributions["L2"]), 100.0),

        "Poprawne udzialy L1":
            np.allclose(
                contributions["L1"],
                np.abs(expected_diff) / np.sum(np.abs(expected_diff)) * 100.0
            ),

        "Poprawne udzialy L2":
            np.allclose(
                contributions["L2"],
                expected_diff ** 2 / np.sum(expected_diff ** 2) * 100.0
            ),

        "Najwieksza roznica":
            analysis["largest_difference_index"] == 2,

        "Najmniejsza roznica":
            analysis["smallest_difference_index"] == 1,

        "Liczba dodatnich roznic":
            analysis["positive_count"] == 0,

        "Liczba ujemnych roznic":
            analysis["negative_count"] == 4,

        "Liczba zerowych roznic":
            analysis["zero_count"] == 0,

        "Obserwacje rozne":
            not analysis["identical"],

        "Symetria L1":
            np.isclose(l1, manhattan_distance(b, a)),

        "Symetria L2":
            np.isclose(l2, euclidean_distance(b, a)),

        "Zerowa odleglosc L1":
            manhattan_distance(a, a) == 0.0,

        "Zerowa odleglosc L2":
            euclidean_distance(b, b) == 0.0,

        "Niezalezne tablice roznic":
            not np.shares_memory(diff, absolute)
            and not np.shares_memory(diff, squared)
            and not np.shares_memory(absolute, squared),

        "Niezalezne tablice udzialow":
            not np.shares_memory(
                contributions["L1"],
                contributions["L2"]
            )
    }

    return {
        name: bool(passed)
        for name, passed in checks.items()
    }


def print_verification(checks: dict[str, bool]) -> None:
    """Wyswietla wyniki automatycznej weryfikacji."""

    print("\nWERYFIKACJA WYNIKOW")
    print("-" * 90)

    for name, passed in checks.items():

        print(
            f"{name:<75}"
            f"{'PASS' if passed else 'FAIL'}"
        )

    passed = sum(bool(value) for value in checks.values())

    print("-" * 90)

    print(f"Zaliczone kontrole: {passed}/{len(checks)}")

    print(
        f"STATUS KONCOWY: "
        f"{'PASS' if checks and all(checks.values()) else 'FAIL'}"
    )


def print_conclusions() -> None:
    """Przedstawia wnioski i zastosowania w Data Science."""

    print("\nWNIOSKI I ZASTOSOWANIA W DATA SCIENCE")
    print("-" * 90)

    conclusions = (
        "L1 sumuje bezwzgledne roznice wspolrzednych.",
        "L2 mierzy odleglosc euklidesowa.",
        "Obie metryki sa nieujemne i symetryczne.",
        "Identyczne obserwacje maja odleglosc zero.",
        "L1 jest nie mniejsza od L2.",
        "Cecha petal_length ma najwiekszy udzial w odleglosci.",
        "Skalowanie cech moze zmienic wyniki odleglosci.",
        "Odleglosci sa wykorzystywane w algorytmie k-NN.",
        "Metryki wspieraja grupowanie i wykrywanie anomalii.",
        "Skalowanie obliczen ogranicza problemy numeryczne."
    )

    for index, conclusion in enumerate(conclusions, 1):
        print(f"{index:>2}. {conclusion}")


# ============================================================
# 14. FUNKCJA GLOWNA
# ============================================================

def main() -> int:
    """Uruchamia kompletna analize zadania 7."""

    print_header()

    X, y, feature_names, target_names = (
        make_synthetic_flowers()
    )

    a, b = select_observations(X)

    analysis = analyze_observations(a, b)

    print_dataset_info(
        X, y, feature_names, target_names
    )

    print(f"\nKlasa pierwszej obserwacji: {target_names[y[0]]}")
    print(f"Klasa ostatniej obserwacji: {target_names[y[-1]]}")

    print_observations_table(
        a, b, feature_names, analysis
    )

    print_distances_table(analysis)

    print_ascii_visualization(
        feature_names,
        analysis["contributions"]
    )

    checks = verify_results(
        X, y, feature_names, target_names,
        a, b, analysis
    )

    print_verification(checks)

    print_conclusions()

    return 0 if checks and all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
