"""
Lekcja 18 - Zadanie 2
Porownanie trzech algorytmow.

Dataset:
    sklearn.datasets.load_wine()

Modele:
    - LogisticRegression
    - DecisionTreeClassifier
    - KNeighborsClassifier

Wymagania:
    - wspolny podzial train/test,
    - porownanie accuracy,
    - wyniki w formie tabeli,
    - ochrona przed Data Leakage.
"""

import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# ============================================================
# KONFIGURACJA
# ============================================================

LESSON_NUMBER = 18
TASK_NUMBER = 2
TASK_TITLE = "Porownanie trzech algorytmow"

DATASET_NAME = "Wine"

TEST_SIZE = 0.20
RANDOM_STATE = 42

MAX_ITER = 1000
N_NEIGHBORS = 5
TREE_CRITERION = "gini"

EXPECTED_SAMPLES = 178
EXPECTED_FEATURES = 13
EXPECTED_CLASSES = 3

EXPECTED_TRAIN = 142
EXPECTED_TEST = 36

TABLE_WIDTH = 100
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


# ============================================================
# WCZYTANIE I WALIDACJA DATASETU
# ============================================================

def load_dataset():
    """Wczytuje oryginalny dataset Wine."""

    return load_wine()


def validate_dataset(X, y):
    """Sprawdza poprawnosc danych wejsciowych."""

    if X.shape != (EXPECTED_SAMPLES, EXPECTED_FEATURES):
        raise ValueError("Niepoprawny rozmiar X.")

    if y.shape != (EXPECTED_SAMPLES,):
        raise ValueError("Niepoprawny rozmiar y.")

    if not np.isfinite(X).all():
        raise ValueError("Dane zawieraja NaN lub inf.")

    if not np.array_equal(
        np.unique(y),
        np.arange(EXPECTED_CLASSES)
    ):
        raise ValueError("Niepoprawne etykiety klas.")

    if not np.array_equal(
        np.bincount(y),
        [59, 71, 48]
    ):
        raise ValueError("Niepoprawny rozklad klas.")


def print_dataset_info(wine):
    """Wyswietla informacje o datasecie."""

    X = wine.data
    y = wine.target

    print_header("1. DATASET WINE")

    print(f"Dataset:             {DATASET_NAME}")
    print(f"Liczba obserwacji:   {len(X)}")
    print(f"Liczba cech:         {X.shape[1]}")
    print(f"Liczba klas:         {len(np.unique(y))}")
    print(f"Rozmiar X:           {X.shape}")
    print(f"Rozmiar y:           {y.shape}")

    print("\nCechy:")

    for i, name in enumerate(
        wine.feature_names,
        start=1
    ):
        print(f"  {i:2d}. {name}")

    print("\nRozklad klas:")

    for i, name in enumerate(wine.target_names):
        count = int(np.sum(y == i))

        print(f"  {name:<15} {count:>3} obserwacji")


# ============================================================
# WSPOLNY PODZIAL DANYCH
# ============================================================

def split_dataset(X, y):
    """Wykonuje jeden wspolny podzial train/test."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def print_split_info(
    X_train,
    X_test,
    y_train,
    y_test,
    target_names,
):
    """Wyswietla informacje o podziale danych."""

    print_header("2. WSPOLNY PODZIAL TRAIN / TEST")

    total = len(X_train) + len(X_test)

    print(
        f"Train: {len(X_train)} obserwacji "
        f"({len(X_train) / total:.2%})"
    )

    print(
        f"Test:  {len(X_test)} obserwacji "
        f"({len(X_test) / total:.2%})"
    )

    print(f"\nRandom state: {RANDOM_STATE}")
    print("Stratify: y")

    print(f"\nX_train: {X_train.shape}")
    print(f"X_test:  {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test:  {y_test.shape}")

    print("\nRozklad klas:")

    print(
        f"{'Klasa':<20}"
        f"{'Train':>10}"
        f"{'Test':>10}"
        f"{'Razem':>10}"
    )

    print("-" * 50)

    for i, name in enumerate(target_names):
        train_count = int(np.sum(y_train == i))
        test_count = int(np.sum(y_test == i))

        print(
            f"{name:<20}"
            f"{train_count:>10}"
            f"{test_count:>10}"
            f"{train_count + test_count:>10}"
        )

    print(
        "\nWszystkie modele otrzymaja "
        "ten sam podzial danych."
    )


# ============================================================
# KONFIGURACJA MODELI
# ============================================================

def create_models():
    """
    Tworzy trzy niezalezne klasyfikatory.

    LogisticRegression i KNN wykorzystuja Pipeline
    ze StandardScaler.

    Scaler jest dopasowywany tylko podczas fit()
    na zbiorze treningowym.

    DecisionTree nie wymaga standaryzacji.
    """

    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=MAX_ITER,
                random_state=RANDOM_STATE,
            )),
        ]),

        "DecisionTree": DecisionTreeClassifier(
            criterion=TREE_CRITERION,
            random_state=RANDOM_STATE,
        ),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(
                n_neighbors=N_NEIGHBORS,
            )),
        ]),
    }

    return models


def print_model_configuration():
    """Wyswietla konfiguracje klasyfikatorow."""

    print_header("3. KONFIGURACJA MODELI")

    print("1. LogisticRegression")
    print("   Preprocessing: StandardScaler")
    print(f"   Max iter: {MAX_ITER}")
    print(f"   Random state: {RANDOM_STATE}")

    print("\n2. DecisionTreeClassifier")
    print("   Preprocessing: brak standaryzacji")
    print(f"   Criterion: {TREE_CRITERION}")
    print(f"   Random state: {RANDOM_STATE}")

    print("\n3. KNeighborsClassifier")
    print("   Preprocessing: StandardScaler")
    print(f"   N neighbors: {N_NEIGHBORS}")

    print("\nOchrona przed Data Leakage:")
    print("Pipeline.fit() tylko na danych train.")
    print("Pipeline.predict() na danych test.")


# ============================================================
# TRENING I EWALUACJA
# ============================================================

def train_and_evaluate(
    models,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """
    Trenuje wszystkie modele na tym samym zbiorze
    treningowym i ocenia na tym samym zbiorze testowym.
    """

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        train_accuracy = float(
            accuracy_score(y_train, y_pred_train)
        )

        test_accuracy = float(
            accuracy_score(y_test, y_pred_test)
        )

        correct = int(np.sum(y_test == y_pred_test))
        incorrect = int(np.sum(y_test != y_pred_test))

        results[name] = {
            "model": model,
            "y_pred_train": y_pred_train,
            "y_pred_test": y_pred_test,
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "correct": correct,
            "incorrect": incorrect,
            "total": len(y_test),
            "scaled": isinstance(model, Pipeline),
        }

    return results


def print_training_results(results):
    """Wyswietla wyniki treningu kazdego modelu."""

    print_header("4. TRENING I EWALUACJA MODELI")

    for name, result in results.items():

        print(f"\nModel: {name}")
        print("-" * 60)

        print(
            f"Train accuracy: "
            f"{result['train_accuracy']:.2%}"
        )

        print(
            f"Test accuracy:  "
            f"{result['test_accuracy']:.2%}"
        )

        print(f"Poprawne predykcje: {result['correct']}")
        print(f"Bledne predykcje:   {result['incorrect']}")
        print(f"Liczba probek:     {result['total']}")

        print(
            "Standaryzacja:     "
            f"{'TAK' if result['scaled'] else 'NIE'}"
        )


# ============================================================
# TABELA POROWNAWCZA
# ============================================================

def rank_results(results):
    """Sortuje modele malejaco wedlug test accuracy."""

    return sorted(
        results.items(),
        key=lambda item: item[1]["test_accuracy"],
        reverse=True,
    )


def print_comparison_table(results):
    """Wyswietla tabele porownawcza wszystkich modeli."""

    print_header("5. TABELA POROWNAWCZA MODELI")

    print(
        f"{'Lp.':>3} "
        f"{'Model':<22}"
        f"{'Train acc.':>12}"
        f"{'Test acc.':>12}"
        f"{'Poprawne':>10}"
        f"{'Bledne':>9}"
        f"{'Scaler':>9}"
    )

    print("-" * 78)

    for i, (name, result) in enumerate(
        rank_results(results),
        start=1
    ):

        scaler_status = (
            "TAK" if result["scaled"] else "NIE"
        )

        print(
            f"{i:>3} "
            f"{name:<22}"
            f"{result['train_accuracy']:>12.2%}"
            f"{result['test_accuracy']:>12.2%}"
            f"{result['correct']:>10}"
            f"{result['incorrect']:>9}"
            f"{scaler_status:>9}"
        )

    print("-" * 78)


def get_best_models(results):
    """Zwraca wszystkie modele z najwyzszym accuracy."""

    best_accuracy = max(
        result["test_accuracy"]
        for result in results.values()
    )

    best_models = [
        name
        for name, result in results.items()
        if np.isclose(
            result["test_accuracy"],
            best_accuracy,
            rtol=0.0,
            atol=1e-12,
        )
    ]

    return best_models, best_accuracy


def print_summary(results):
    """Wyswietla podsumowanie porownania modeli."""

    print_header("6. ANALIZA WYNIKOW")

    best_models, best_accuracy = get_best_models(results)

    print(
        "Najlepszy wynik na zbiorze testowym: "
        f"{best_accuracy:.2%}"
    )

    if len(best_models) == 1:
        print(f"Najlepszy model: {best_models[0]}")
    else:
        print("Remis najlepszych modeli:")

        for name in best_models:
            print(f"  - {name}")

    print("\nRoznica train/test:")

    for name, result in results.items():

        gap = (
            result["train_accuracy"]
            - result["test_accuracy"]
        )

        print(f"  {name:<22} {gap * 100:>8.2f} p.p.")

    print(
        "\nWyniki dotycza jednego podzialu danych."
    )

    print(
        "Najwyzsze accuracy test nie gwarantuje "
        "najlepszej generalizacji."
    )


# ============================================================
# TESTY POPRAWNOSCI
# ============================================================

def run_checks(
    X_train,
    X_test,
    y_train,
    y_test,
    results,
):
    """Weryfikuje poprawnosc porownania modeli."""

    checks = {
        "142 obserwacje treningowe":
            X_train.shape == (EXPECTED_TRAIN, 13),

        "36 obserwacji testowych":
            X_test.shape == (EXPECTED_TEST, 13),

        "Poprawny rozmiar y_train":
            y_train.shape == (EXPECTED_TRAIN,),

        "Poprawny rozmiar y_test":
            y_test.shape == (EXPECTED_TEST,),

        "Podzial obejmuje 178 obserwacji":
            len(X_train) + len(X_test) == 178,

        "Trzy klasy w zbiorze train":
            len(np.unique(y_train)) == 3,

        "Trzy klasy w zbiorze test":
            len(np.unique(y_test)) == 3,

        "Zachowany calkowity rozklad klas":
            np.array_equal(
                np.bincount(y_train)
                + np.bincount(y_test),
                [59, 71, 48]
            ),

        "Dokladnie trzy modele":
            len(results) == 3,

        "Poprawne nazwy modeli":
            set(results) == {
                "LogisticRegression",
                "DecisionTree",
                "KNN",
            },
    }

    logistic = results["LogisticRegression"]["model"]
    tree = results["DecisionTree"]["model"]
    knn = results["KNN"]["model"]

    checks.update({
        "LogisticRegression wykorzystuje Pipeline":
            isinstance(logistic, Pipeline),

        "Poprawny typ LogisticRegression":
            isinstance(
                logistic.named_steps["model"],
                LogisticRegression
            ),

        "Poprawny max_iter LogisticRegression":
            logistic.named_steps["model"].max_iter
            == MAX_ITER,

        "Poprawny typ DecisionTree":
            isinstance(tree, DecisionTreeClassifier),

        "Poprawny criterion DecisionTree":
            tree.criterion == TREE_CRITERION,

        "DecisionTree bez standaryzacji":
            not results["DecisionTree"]["scaled"],

        "KNN wykorzystuje Pipeline":
            isinstance(knn, Pipeline),

        "Poprawny typ KNN":
            isinstance(
                knn.named_steps["model"],
                KNeighborsClassifier
            ),

        "Poprawna liczba sasiadow KNN":
            knn.named_steps["model"].n_neighbors
            == N_NEIGHBORS,

        "LogisticRegression zakonczyl trening":
            np.all(
                logistic.named_steps["model"].n_iter_
                < MAX_ITER
            ),
    })

    # Kontrola standaryzacji i Data Leakage.

    for name in ("LogisticRegression", "KNN"):

        pipeline = results[name]["model"]
        scaler = pipeline.named_steps["scaler"]

        checks[f"{name}: poprawny typ scalera"] = (
            isinstance(scaler, StandardScaler)
        )

        checks[f"{name}: scaler widzial tylko train"] = (
            scaler.n_samples_seen_ == EXPECTED_TRAIN
        )

        checks[f"{name}: srednie scalera zgodne z train"] = (
            np.allclose(
                scaler.mean_,
                X_train.mean(axis=0)
            )
        )

        checks[f"{name}: wariancje zgodne z train"] = (
            np.allclose(
                scaler.var_,
                X_train.var(axis=0)
            )
        )

        checks[f"{name}: srednie po skalowaniu = 0"] = (
            np.allclose(
                scaler.transform(X_train).mean(axis=0),
                0.0,
                atol=1e-10,
            )
        )

        checks[f"{name}: odchylenia po skalowaniu = 1"] = (
            np.allclose(
                scaler.transform(X_train).std(axis=0),
                1.0,
                atol=1e-10,
            )
        )

    # Kontrola predykcji i accuracy.

    for name, result in results.items():

        model = result["model"]
        y_pred_train = result["y_pred_train"]
        y_pred_test = result["y_pred_test"]

        checks[f"{name}: 13 cech wejsciowych"] = (
            model.n_features_in_ == EXPECTED_FEATURES
        )

        checks[f"{name}: trzy klasy"] = (
            np.array_equal(model.classes_, [0, 1, 2])
        )

        checks[f"{name}: 142 predykcje train"] = (
            y_pred_train.shape == (EXPECTED_TRAIN,)
        )

        checks[f"{name}: 36 predykcji test"] = (
            y_pred_test.shape == (EXPECTED_TEST,)
        )

        checks[f"{name}: poprawne etykiety predykcji"] = (
            np.isin(y_pred_test, [0, 1, 2]).all()
        )

        checks[f"{name}: train accuracy w zakresie 0-1"] = (
            0.0 <= result["train_accuracy"] <= 1.0
        )

        checks[f"{name}: test accuracy w zakresie 0-1"] = (
            0.0 <= result["test_accuracy"] <= 1.0
        )

        checks[f"{name}: train accuracy zgodne z obliczeniem"] = (
            np.isclose(
                result["train_accuracy"],
                np.mean(y_pred_train == y_train)
            )
        )

        checks[f"{name}: test accuracy zgodne z obliczeniem"] = (
            np.isclose(
                result["test_accuracy"],
                np.mean(y_pred_test == y_test)
            )
        )

        checks[f"{name}: accuracy zgodne z model.score"] = (
            np.isclose(
                result["test_accuracy"],
                model.score(X_test, y_test)
            )
        )

        checks[f"{name}: poprawna liczba trafien"] = (
            result["correct"]
            == np.sum(y_pred_test == y_test)
        )

        checks[f"{name}: poprawna liczba bledow"] = (
            result["incorrect"]
            == np.sum(y_pred_test != y_test)
        )

        checks[f"{name}: suma trafien i bledow = 36"] = (
            result["correct"] + result["incorrect"]
            == EXPECTED_TEST
        )

    # Kontrola rankingu i obslugi remisu.

    ranked = rank_results(results)

    scores = [
        result["test_accuracy"]
        for _, result in ranked
    ]

    best_models, best_accuracy = get_best_models(results)

    checks["Ranking posortowany malejaco"] = (
        scores == sorted(scores, reverse=True)
    )

    checks["Najlepszy wynik zgodny z maksimum"] = (
        np.isclose(best_accuracy, max(scores))
    )

    checks["Wskazano co najmniej jeden najlepszy model"] = (
        len(best_models) >= 1
    )

    checks["Wszystkie najlepsze modele maja maksymalne accuracy"] = (
        all(
            np.isclose(
                results[name]["test_accuracy"],
                best_accuracy
            )
            for name in best_models
        )
    )

    print_header("7. TESTY POPRAWNOSCI")

    for i, (name, result) in enumerate(
        checks.items(),
        start=1
    ):
        status = "PASS" if result else "FAIL"

        print(f"{i:02d}. {name:<82} {status}")

    passed = sum(bool(result) for result in checks.values())
    total = len(checks)
    success = passed == total

    print("-" * TABLE_WIDTH)

    print(f"Testy: {passed}/{total}")
    print(f"Skutecznosc testow: {passed / total:.2%}")
    print("STATUS:", "PASS" if success else "FAIL")

    return success


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():
    """Realizuje porownanie trzech klasyfikatorow."""

    print_header(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    wine = load_dataset()

    X = wine.data
    y = wine.target

    validate_dataset(X, y)

    print_dataset_info(wine)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print_split_info(
        X_train,
        X_test,
        y_train,
        y_test,
        wine.target_names,
    )

    models = create_models()

    print_model_configuration()

    results = train_and_evaluate(
        models,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print_training_results(results)

    print_comparison_table(results)

    print_summary(results)

    success = run_checks(
        X_train,
        X_test,
        y_train,
        y_test,
        results,
    )

    best_models, best_accuracy = get_best_models(results)

    print_header("PODSUMOWANIE ZADANIA")

    print(f"Dataset: {DATASET_NAME}")
    print("Liczba modeli: 3")
    print("Podzial: wspolny train/test 80/20")

    for name, result in results.items():
        print(f"{name:<22} {result['test_accuracy']:.2%}")

    print(f"\nNajlepszy model: {', '.join(best_models)}")
    print(f"Najlepsze accuracy: {best_accuracy:.2%}")

    print(
        "STATUS KONCOWY:",
        "PASS" if success else "FAIL"
    )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
