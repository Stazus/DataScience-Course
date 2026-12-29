"""
Lekcja 18 - Zadanie 1
Pierwszy model klasyfikacji.

Cel:
    - wczytanie datasetu Iris,
    - podzial danych 80/20,
    - standaryzacja cech,
    - trening LogisticRegression,
    - ocena accuracy na zbiorze testowym,
    - unikanie Data Leakage.
"""

import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ============================================================
# KONFIGURACJA
# ============================================================

LESSON_NUMBER = 18
TASK_NUMBER = 1
TASK_TITLE = "Pierwszy model klasyfikacji"

DATASET_NAME = "Iris"
TEST_SIZE = 0.20
RANDOM_STATE = 42
MAX_ITER = 1000

EXPECTED_SAMPLES = 150
EXPECTED_FEATURES = 4
EXPECTED_CLASSES = 3

TABLE_WIDTH = 90
DECIMAL_PLACES = 4


# ============================================================
# FUNKCJE POMOCNICZE
# ============================================================

def print_header(title):
    """Wyswietla naglowek sekcji."""

    print()
    print("=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)


def print_check(name, result):
    """Wyswietla wynik pojedynczej kontroli."""

    status = "PASS" if result else "FAIL"

    print(f"{name:<75} {status}")


# ============================================================
# WCZYTANIE I WALIDACJA DANYCH
# ============================================================

def load_dataset():
    """Wczytuje oryginalny dataset Iris."""

    return load_iris()


def validate_dataset(X, y):
    """Sprawdza poprawnosc danych wejsciowych."""

    if X.shape != (EXPECTED_SAMPLES, EXPECTED_FEATURES):
        raise ValueError("Niepoprawny rozmiar macierzy X.")

    if y.shape != (EXPECTED_SAMPLES,):
        raise ValueError("Niepoprawny rozmiar wektora y.")

    if not np.isfinite(X).all():
        raise ValueError("Dane zawieraja NaN lub inf.")

    if not np.array_equal(
        np.unique(y),
        np.arange(EXPECTED_CLASSES)
    ):
        raise ValueError("Niepoprawne etykiety klas.")

    if not np.array_equal(
        np.bincount(y),
        np.array([50, 50, 50])
    ):
        raise ValueError("Niepoprawny rozklad klas.")


def print_dataset_info(iris):
    """Wyswietla informacje o datasecie."""

    X = iris.data
    y = iris.target

    print_header("1. DATASET IRIS")

    print(f"Nazwa datasetu:       {DATASET_NAME}")
    print(f"Liczba obserwacji:    {X.shape[0]}")
    print(f"Liczba cech:          {X.shape[1]}")
    print(f"Liczba klas:          {len(np.unique(y))}")
    print(f"Rozmiar X:            {X.shape}")
    print(f"Rozmiar y:            {y.shape}")

    print("\nCechy:")

    for i, name in enumerate(iris.feature_names, start=1):
        print(f"  {i}. {name}")

    print("\nRozklad klas:")

    for i, name in enumerate(iris.target_names):
        count = int(np.sum(y == i))

        print(f"  {i}: {name:<15} {count} obserwacji")


# ============================================================
# PODZIAL DANYCH
# ============================================================

def split_dataset(X, y):
    """Dzieli dane na zbiory treningowy i testowy."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def print_split_info(X_train, X_test, y_train, y_test,
                     target_names):
    """Wyswietla informacje o podziale danych."""

    print_header("2. PODZIAL DANYCH TRAIN / TEST")

    total = len(X_train) + len(X_test)

    print(
        f"Train: {len(X_train)} obserwacji "
        f"({len(X_train) / total:.0%})"
    )

    print(
        f"Test:  {len(X_test)} obserwacji "
        f"({len(X_test) / total:.0%})"
    )

    print(f"\nRozmiar X_train: {X_train.shape}")
    print(f"Rozmiar X_test:  {X_test.shape}")
    print(f"Rozmiar y_train: {y_train.shape}")
    print(f"Rozmiar y_test:  {y_test.shape}")

    print("\nRozklad klas:")

    print(f"{'Klasa':<20}{'Train':>10}{'Test':>10}")
    print("-" * 40)

    for i, name in enumerate(target_names):
        train_count = int(np.sum(y_train == i))
        test_count = int(np.sum(y_test == i))

        print(
            f"{name:<20}"
            f"{train_count:>10}"
            f"{test_count:>10}"
        )


# ============================================================
# STANDARYZACJA
# ============================================================

def standardize_data(X_train, X_test):
    """
    Standaryzuje dane bez Data Leakage.

    Scaler jest dopasowany wylacznie na danych treningowych.
    Zbior testowy jest jedynie transformowany.
    """

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return scaler, X_train_scaled, X_test_scaled


def print_scaling_info(X_train_scaled, X_test_scaled,
                       feature_names):
    """Wyswietla statystyki po standaryzacji."""

    print_header("3. STANDARYZACJA DANYCH")

    print("Metoda: StandardScaler")
    print("Train: fit_transform()")
    print("Test:  transform()")
    print("Scaler dopasowany tylko na zbiorze treningowym.")

    print("\nStatystyki zbioru treningowego:")

    print(f"{'Cecha':<30}{'Mean':>15}{'Std':>15}")
    print("-" * 60)

    means = X_train_scaled.mean(axis=0)
    stds = X_train_scaled.std(axis=0)

    for name, mean, std in zip(feature_names, means, stds):
        print(f"{name:<30}{mean:>15.6f}{std:>15.6f}")

    print("\nRozmiary danych po standaryzacji:")

    print(f"Train: {X_train_scaled.shape}")
    print(f"Test:  {X_test_scaled.shape}")


# ============================================================
# TRENING MODELU
# ============================================================

def train_model(X_train_scaled, y_train):
    """Trenuje model regresji logistycznej."""

    model = LogisticRegression(
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    )

    model.fit(X_train_scaled, y_train)

    return model


def print_model_info(model):
    """Wyswietla informacje o wytrenowanym modelu."""

    print_header("4. TRENING MODELU")

    print("Algorytm: LogisticRegression")
    print(f"Random state: {RANDOM_STATE}")
    print(f"Max iter:     {MAX_ITER}")
    print(f"Solver:       {model.solver}")
    print(f"Iteracje:     {model.n_iter_}")
    print(f"Klasy:        {model.classes_}")
    print(f"Rozmiar coef: {model.coef_.shape}")

    print("\nModel zostal wytrenowany.")


# ============================================================
# PREDYKCJA I EWALUACJA
# ============================================================

def evaluate_model(model, X_test_scaled, y_test):
    """Wykonuje predykcje i oblicza accuracy."""

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)

    return y_pred, float(accuracy)


def print_predictions(y_test, y_pred, target_names):
    """Wyswietla wszystkie predykcje testowe."""

    print_header("5. PREDYKCJE NA ZBIORZE TESTOWYM")

    print(
        f"{'Nr':>4} "
        f"{'Rzeczywista klasa':<22}"
        f"{'Przewidziana klasa':<22}"
        f"{'Wynik':>10}"
    )

    print("-" * 60)

    for i, (actual, predicted) in enumerate(
        zip(y_test, y_pred),
        start=1
    ):
        actual_name = target_names[actual]
        predicted_name = target_names[predicted]

        status = "OK" if actual == predicted else "BLAD"

        print(
            f"{i:>4} "
            f"{actual_name:<22}"
            f"{predicted_name:<22}"
            f"{status:>10}"
        )


def print_evaluation(y_test, y_pred, accuracy):
    """Wyswietla koncowa ocene modelu."""

    print_header("6. EWALUACJA MODELU")

    correct = int(np.sum(y_test == y_pred))
    incorrect = int(np.sum(y_test != y_pred))
    total = len(y_test)

    print(f"Liczba probek testowych:       {total}")
    print(f"Poprawne predykcje:            {correct}")
    print(f"Bledne predykcje:              {incorrect}")

    print(f"\nAccuracy: {accuracy:.{DECIMAL_PLACES}f}")
    print(f"Accuracy: {accuracy:.2%}")

    print(
        f"\nModel poprawnie sklasyfikowal "
        f"{correct} z {total} obserwacji."
    )


# ============================================================
# KONTROLA POPRAWNOSCI
# ============================================================

def run_checks(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler,
    X_train_scaled,
    X_test_scaled,
    model,
    y_pred,
    accuracy,
):
    """Sprawdza najwazniejsze kryteria poprawnosci."""

    checks = {
        "120 obserwacji treningowych":
            X_train.shape == (120, 4),

        "30 obserwacji testowych":
            X_test.shape == (30, 4),

        "Poprawny rozmiar y_train":
            y_train.shape == (120,),

        "Poprawny rozmiar y_test":
            y_test.shape == (30,),

        "Zbalansowane klasy treningowe":
            np.array_equal(
                np.bincount(y_train),
                [40, 40, 40]
            ),

        "Zbalansowane klasy testowe":
            np.array_equal(
                np.bincount(y_test),
                [10, 10, 10]
            ),

        "Scaler dopasowany na 120 obserwacjach":
            scaler.n_samples_seen_ == 120,

        "Srednie scalera zgodne ze zbiorem train":
            np.allclose(
                scaler.mean_,
                X_train.mean(axis=0)
            ),

        "Wariancje scalera zgodne ze zbiorem train":
            np.allclose(
                scaler.var_,
                X_train.var(axis=0)
            ),

        "Srednie train po standaryzacji rowne zero":
            np.allclose(
                X_train_scaled.mean(axis=0),
                0.0,
                atol=1e-10
            ),

        "Odchylenia train po standaryzacji rowne jeden":
            np.allclose(
                X_train_scaled.std(axis=0),
                1.0,
                atol=1e-10
            ),

        "Poprawna transformacja zbioru testowego":
            np.allclose(
                X_test_scaled,
                (X_test - scaler.mean_) / scaler.scale_
            ),

        "Brak NaN i inf po standaryzacji":
            np.isfinite(X_train_scaled).all()
            and np.isfinite(X_test_scaled).all(),

        "Poprawny typ modelu":
            isinstance(model, LogisticRegression),

        "Model rozpoznaje trzy klasy":
            np.array_equal(model.classes_, [0, 1, 2]),

        "Poprawna liczba cech modelu":
            model.n_features_in_ == EXPECTED_FEATURES,

        "Model zakonczyl trening przed limitem iteracji":
            np.all(model.n_iter_ < MAX_ITER),

        "Dokladnie 30 predykcji":
            y_pred.shape == (30,),

        "Predykcje zawieraja poprawne etykiety":
            np.isin(y_pred, [0, 1, 2]).all(),

        "Accuracy w zakresie 0-1":
            0.0 <= accuracy <= 1.0,

        "Accuracy zgodne z niezaleznym obliczeniem":
            np.isclose(
                accuracy,
                np.mean(y_pred == y_test)
            ),

        "Accuracy zgodne z model.score":
            np.isclose(
                accuracy,
                model.score(X_test_scaled, y_test)
            ),
    }

    print_header("7. TESTY POPRAWNOSCI")

    for name, result in checks.items():
        print_check(name, result)

    passed = sum(bool(result) for result in checks.values())
    total = len(checks)

    print("-" * TABLE_WIDTH)

    print(f"Testy: {passed}/{total}")
    print(f"Skutecznosc testow: {passed / total:.2%}")

    success = passed == total

    print("STATUS:", "PASS" if success else "FAIL")

    return success


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():
    """Realizuje pelny workflow klasyfikacji."""

    print_header(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    iris = load_dataset()

    X = iris.data
    y = iris.target

    validate_dataset(X, y)

    print_dataset_info(iris)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print_split_info(
        X_train,
        X_test,
        y_train,
        y_test,
        iris.target_names,
    )

    scaler, X_train_scaled, X_test_scaled = standardize_data(
        X_train,
        X_test,
    )

    print_scaling_info(
        X_train_scaled,
        X_test_scaled,
        iris.feature_names,
    )

    model = train_model(X_train_scaled, y_train)

    print_model_info(model)

    y_pred, accuracy = evaluate_model(
        model,
        X_test_scaled,
        y_test,
    )

    print_predictions(
        y_test,
        y_pred,
        iris.target_names,
    )

    print_evaluation(y_test, y_pred, accuracy)

    success = run_checks(
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        X_train_scaled,
        X_test_scaled,
        model,
        y_pred,
        accuracy,
    )

    print_header("PODSUMOWANIE ZADANIA")

    print(f"Dataset: {DATASET_NAME}")
    print("Model: LogisticRegression")
    print("Podzial: 80/20")
    print("Standaryzacja: StandardScaler")
    print(f"Accuracy test: {accuracy:.2%}")

    print("STATUS KONCOWY:", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
