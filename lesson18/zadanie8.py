"""
Lekcja 18 - Zadanie 8
Feature Importance.

Dataset:
    sklearn.datasets.load_wine()

Model:
    RandomForestClassifier

Wymagania:
    - analiza feature importance,
    - horizontal bar plot,
    - sortowanie od najwazniejszej cechy,
    - wartosci na slupkach.

Dodatkowo:
    - podzial treningowy i testowy,
    - ocena accuracy,
    - confusion matrix,
    - analiza skumulowanej waznosci cech,
    - analiza waznosci w poszczegolnych drzewach,
    - niezalezna rekonstrukcja MDI,
    - testy poprawnosci,
    - zapis wykresu PNG.

Feature importance opisuje znaczenie cech
dla modelu, a nie zwiazki przyczynowe.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix


# ==================================================
# 1. KONFIGURACJA
# ==================================================

LESSON_NUMBER = 18
TASK_NUMBER = 8
TASK_TITLE = "Feature Importance"

DATASET_NAME = "Wine"

RANDOM_STATE = 42
TEST_SIZE = 0.20

N_ESTIMATORS = 100
N_JOBS = 1
CRITERION = "gini"

EXPECTED_SAMPLES = 178
EXPECTED_FEATURES = 13
EXPECTED_CLASSES = 3

EXPECTED_TRAIN = 142
EXPECTED_TEST = 36

EXPECTED_CLASS_COUNTS = np.array([59, 71, 48])

FIGURE_SIZE = (10, 8)
DPI = 150

TABLE_WIDTH = 100

OUTPUT_FILE = Path(__file__).resolve().with_suffix(".png")

VARIANCE_THRESHOLDS = (0.50, 0.80, 0.90, 0.95)

ATOL = 1e-10


# ==================================================
# 2. FUNKCJE POMOCNICZE
# ==================================================

def print_section(title):
    """Wyswietla naglowek sekcji."""

    print()
    print("=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)


def print_header():
    """Wyswietla naglowek programu."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)


# ==================================================
# 3. DATASET
# ==================================================

def load_dataset():
    """Wczytuje oryginalny dataset Wine."""

    return load_wine()


def validate_dataset(X, y, feature_names):
    """Sprawdza poprawnosc datasetu."""

    if X.shape != (
        EXPECTED_SAMPLES,
        EXPECTED_FEATURES,
    ):
        raise ValueError("Niepoprawny rozmiar X.")

    if y.shape != (EXPECTED_SAMPLES,):
        raise ValueError("Niepoprawny rozmiar y.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X zawiera NaN lub inf.")

    if not np.all(np.isfinite(y)):
        raise ValueError("y zawiera NaN lub inf.")

    if not np.array_equal(
        np.unique(y),
        np.arange(EXPECTED_CLASSES),
    ):
        raise ValueError("Niepoprawne etykiety klas.")

    if not np.array_equal(
        np.bincount(y),
        EXPECTED_CLASS_COUNTS,
    ):
        raise ValueError("Niepoprawny rozklad klas.")

    if len(feature_names) != EXPECTED_FEATURES:
        raise ValueError("Niepoprawna liczba nazw cech.")

    if len(set(feature_names)) != EXPECTED_FEATURES:
        raise ValueError("Nazwy cech nie sa unikalne.")

    if not np.all(np.var(X, axis=0) > 0):
        raise ValueError("Wykryto ceche stala.")


def print_dataset_info(data):
    """Wyswietla informacje o datasecie."""

    X = data.data
    y = data.target

    print_section("1. INFORMACJE O DATASECIE")

    print(f"Dataset: {DATASET_NAME}")
    print(f"Rozmiar X: {X.shape}")
    print(f"Rozmiar y: {y.shape}")
    print(f"Liczba obserwacji: {len(X)}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Liczba klas: {len(np.unique(y))}")

    print("\nCECHY:")

    for i, name in enumerate(data.feature_names, 1):
        print(f"{i:02d}. {name}")

    print("\nROZKLAD KLAS:")

    for label, name in enumerate(data.target_names):

        count = np.sum(y == label)

        print(
            f"{label}: {name} - "
            f"{count} obserwacji"
        )


# ==================================================
# 4. PODZIAL TRAIN / TEST
# ==================================================

def split_dataset(X, y):
    """Tworzy stratyfikowany podzial danych."""

    indices = np.arange(len(y))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return {
        "X_train": X[train_indices],
        "X_test": X[test_indices],
        "y_train": y[train_indices],
        "y_test": y[test_indices],
        "train_indices": train_indices,
        "test_indices": test_indices,
    }


def print_split_info(split):
    """Wyswietla informacje o podziale."""

    print_section("2. PODZIAL TRAIN / TEST")

    print(f"Test size: {TEST_SIZE:.0%}")
    print(f"Random state: {RANDOM_STATE}")
    print("Stratify: True")

    print(f"\nX_train: {split['X_train'].shape}")
    print(f"X_test:  {split['X_test'].shape}")
    print(f"y_train: {split['y_train'].shape}")
    print(f"y_test:  {split['y_test'].shape}")

    print(
        "\nKlasy treningowe:",
        np.bincount(split["y_train"]),
    )

    print(
        "Klasy testowe:   ",
        np.bincount(split["y_test"]),
    )

    overlap = np.intersect1d(
        split["train_indices"],
        split["test_indices"],
    )

    print(f"Wspolne indeksy: {len(overlap)}")


# ==================================================
# 5. MODEL RANDOM FOREST
# ==================================================

def create_model():
    """Tworzy model Random Forest."""

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        criterion=CRITERION,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


def train_model(model, split):
    """Trenuje model tylko na zbiorze treningowym."""

    model.fit(
        split["X_train"],
        split["y_train"],
    )

    return model


def evaluate_model(model, split):
    """Ocenia model na zbiorach train i test."""

    y_pred_train = model.predict(
        split["X_train"]
    )

    y_pred_test = model.predict(
        split["X_test"]
    )

    train_accuracy = accuracy_score(
        split["y_train"],
        y_pred_train,
    )

    test_accuracy = accuracy_score(
        split["y_test"],
        y_pred_test,
    )

    matrix = confusion_matrix(
        split["y_test"],
        y_pred_test,
        labels=np.arange(EXPECTED_CLASSES),
    )

    correct = int(
        np.sum(y_pred_test == split["y_test"])
    )

    incorrect = int(
        np.sum(y_pred_test != split["y_test"])
    )

    return {
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "confusion_matrix": matrix,
        "correct": correct,
        "incorrect": incorrect,
    }


def print_model_info(model, evaluation):
    """Wyswietla konfiguracje i wyniki modelu."""

    print_section("3. RANDOM FOREST")

    print(f"Liczba drzew: {len(model.estimators_)}")
    print(f"Criterion: {model.criterion}")
    print(f"Random state: {model.random_state}")
    print(f"n_jobs: {model.n_jobs}")
    print(f"Liczba cech: {model.n_features_in_}")

    print("\nWYNIKI KLASYFIKACJI:")

    print(
        f"Train accuracy: "
        f"{evaluation['train_accuracy']:.4%}"
    )

    print(
        f"Test accuracy:  "
        f"{evaluation['test_accuracy']:.4%}"
    )

    print(
        f"Poprawne predykcje: "
        f"{evaluation['correct']}"
    )

    print(
        f"Bledne predykcje: "
        f"{evaluation['incorrect']}"
    )

    print("\nCONFUSION MATRIX:")
    print(evaluation["confusion_matrix"])


# ==================================================
# 6. NIEZALEZNA REKONSTRUKCJA MDI
# ==================================================

def calculate_tree_importance(estimator, n_features):
    """
    Oblicza waznosc cech pojedynczego drzewa.

    Wklad wezla:

        N_t * I_t
        - N_left * I_left
        - N_right * I_right

    N oznacza wazona liczbe obserwacji.
    I oznacza nieczystosc wezla.
    """

    tree = estimator.tree_

    importance = np.zeros(
        n_features,
        dtype=float,
    )

    for node in range(tree.node_count):

        left = tree.children_left[node]
        right = tree.children_right[node]

        if left < 0 or right < 0:
            continue

        feature = tree.feature[node]

        parent_impurity = (
            tree.weighted_n_node_samples[node]
            * tree.impurity[node]
        )

        left_impurity = (
            tree.weighted_n_node_samples[left]
            * tree.impurity[left]
        )

        right_impurity = (
            tree.weighted_n_node_samples[right]
            * tree.impurity[right]
        )

        decrease = (
            parent_impurity
            - left_impurity
            - right_impurity
        )

        importance[feature] += decrease

    total = np.sum(importance)

    if total > 0:
        importance /= total

    return importance


def calculate_forest_importance(model):
    """Rekonstruuje waznosc cech calego lasu."""

    rows = []

    for estimator in model.estimators_:

        if estimator.tree_.node_count <= 1:
            continue

        rows.append(
            calculate_tree_importance(
                estimator,
                model.n_features_in_,
            )
        )

    if not rows:

        return np.zeros(
            model.n_features_in_,
            dtype=float,
        )

    importance = np.mean(rows, axis=0)

    total = np.sum(importance)

    if total > 0:
        importance /= total

    return importance


# ==================================================
# 7. ANALIZA FEATURE IMPORTANCE
# ==================================================

def analyze_importance(model, feature_names):
    """Tworzy ranking waznosci cech."""

    importances = model.feature_importances_.copy()

    tree_importances = np.array([
        estimator.feature_importances_
        for estimator in model.estimators_
    ])

    tree_std = np.std(
        tree_importances,
        axis=0,
        ddof=0,
    )

    sorted_indices = np.argsort(
        -importances,
        kind="stable",
    )

    sorted_importances = importances[
        sorted_indices
    ]

    sorted_names = np.asarray(
        feature_names
    )[sorted_indices]

    sorted_std = tree_std[
        sorted_indices
    ]

    cumulative = np.cumsum(
        sorted_importances
    )

    reconstructed = calculate_forest_importance(
        model
    )

    return {
        "importances": importances,
        "tree_importances": tree_importances,
        "tree_std": tree_std,
        "sorted_indices": sorted_indices,
        "sorted_names": sorted_names,
        "sorted_importances": sorted_importances,
        "sorted_std": sorted_std,
        "cumulative": cumulative,
        "reconstructed": reconstructed,
    }


def get_threshold_counts(cumulative):
    """Oblicza liczbe cech dla zadanych progow."""

    return {
        threshold: int(
            np.searchsorted(
                cumulative,
                threshold,
                side="left",
            ) + 1
        )
        for threshold in VARIANCE_THRESHOLDS
    }


def print_importance_table(analysis):
    """Wyswietla ranking waznosci cech."""

    print_section("4. FEATURE IMPORTANCE")

    print(
        f"{'Lp.':<5}"
        f"{'Cecha':<35}"
        f"{'Importance':>13}"
        f"{'Procent':>13}"
        f"{'Std':>13}"
        f"{'Skumulowana':>15}"
    )

    print("-" * TABLE_WIDTH)

    for i, name in enumerate(
        analysis["sorted_names"]
    ):

        importance = analysis[
            "sorted_importances"
        ][i]

        std = analysis["sorted_std"][i]

        cumulative = analysis[
            "cumulative"
        ][i]

        print(
            f"{i + 1:<5}"
            f"{name:<35}"
            f"{importance:>13.8f}"
            f"{importance:>12.4%}"
            f"{std:>13.6f}"
            f"{cumulative:>14.4%}"
        )

    print("-" * TABLE_WIDTH)

    total = np.sum(
        analysis["importances"]
    )

    print(f"Suma importance: {total:.10f}")
    print(f"Suma procentowa: {total:.4%}")

    print(
        f"Najwazniejsza cecha: "
        f"{analysis['sorted_names'][0]}"
    )

    print(
        f"Najmniej wazna cecha: "
        f"{analysis['sorted_names'][-1]}"
    )


def print_cumulative_analysis(analysis):
    """Wyswietla analize skumulowanej waznosci."""

    print_section(
        "5. ANALIZA SKUMULOWANEJ WAZNOSCI"
    )

    cumulative = analysis["cumulative"]

    for count in (1, 3, 5, 10):

        print(
            f"Top {count:2d} cech: "
            f"{cumulative[count - 1]:.4%}"
        )

    print("\nPROGI WAZNOSCI:")

    counts = get_threshold_counts(
        cumulative
    )

    for threshold, count in counts.items():

        print(
            f"Prog {threshold:.0%}: "
            f"{count} cech, "
            f"waznosc {cumulative[count - 1]:.4%}"
        )

    print(
        "\nUwaga: skumulowana waznosc cech "
        "nie jest miara accuracy ani wariancji PCA."
    )


def print_mdi_verification(analysis):
    """Porownuje MDI sklearn z rekonstrukcja."""

    print_section("6. WERYFIKACJA MATEMATYCZNA MDI")

    original = analysis["importances"]
    reconstructed = analysis["reconstructed"]

    difference = np.abs(
        original - reconstructed
    )

    print(
        f"Maksymalna roznica: "
        f"{np.max(difference):.12e}"
    )

    print(
        f"Srednia roznica: "
        f"{np.mean(difference):.12e}"
    )

    agreement = np.allclose(
        original,
        reconstructed,
        atol=ATOL,
        rtol=0,
    )

    print(
        "Zgodnosc MDI: "
        f"{'PASS' if agreement else 'FAIL'}"
    )


# ==================================================
# 8. WIZUALIZACJA
# ==================================================

def create_importance_plot(analysis, evaluation):
    """
    Tworzy poziomy wykres slupkowy.

    Najwazniejsza cecha znajduje sie na gorze.
    Wszystkie slupki posiadaja etykiety procentowe.
    """

    names = analysis["sorted_names"]

    values = (
        analysis["sorted_importances"] * 100
    )

    positions = np.arange(len(names))

    colors = [
        "#2563eb" if i < 3 else "#93b4e8"
        for i in positions
    ]

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    bars = ax.barh(
        positions,
        values,
        color=colors,
        edgecolor="#1e40af",
        linewidth=0.6,
        height=0.70,
    )

    ax.set_yticks(
        positions,
        labels=names,
    )

    ax.invert_yaxis()

    labels = [
        f"{value:.2f}%"
        for value in values
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=5,
        fontsize=10,
    )

    ax.set_xlim(
        0,
        max(values) * 1.25,
    )

    ax.set_title(
        "Random Forest - Feature Importance",
        fontsize=16,
        fontweight="bold",
        pad=18,
    )

    ax.set_xlabel(
        "Feature importance (%)",
        fontsize=11,
    )

    ax.set_ylabel(
        "Wine features",
        fontsize=11,
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    top_three = np.sum(
        analysis["sorted_importances"][:3]
    )

    footer = (
        f"Test accuracy: "
        f"{evaluation['test_accuracy']:.2%}"
        f" | Trees: {N_ESTIMATORS}"
        f" | Features: {EXPECTED_FEATURES}\n"
        f"Top 3 features: {top_three:.2%}"
        f" | Total importance: "
        f"{np.sum(values):.2f}%\n"
        "Importance method: Mean Decrease "
        "in Impurity (MDI)"
    )

    fig.text(
        0.5,
        0.035,
        footer,
        ha="center",
        va="bottom",
        fontsize=10,
        linespacing=1.5,
    )

    fig.subplots_adjust(
        left=0.34,
        right=0.95,
        top=0.89,
        bottom=0.17,
    )

    return fig, ax, bars


def save_plot(fig, path=OUTPUT_FILE):
    """Zapisuje wykres PNG."""

    fig.savefig(
        path,
        dpi=DPI,
        facecolor="white",
        format="png",
    )

    return Path(path)


# ==================================================
# 9. TESTY POPRAWNOSCI
# ==================================================

def run_checks(
    X,
    y,
    feature_names,
    split,
    model,
    evaluation,
    analysis,
    fig,
    ax,
    bars,
    output_path,
):
    """Przeprowadza testy poprawnosci programu."""

    print_section("7. TESTY POPRAWNOSCI")

    checks = []

    def check(name, condition):

        result = bool(condition)

        checks.append((name, result))

        print(
            f"{len(checks):02d}. "
            f"{name:<78}"
            f"{'PASS' if result else 'FAIL'}"
        )

    # ----------------------------------------------
    # Dataset
    # ----------------------------------------------

    check(
        "178 obserwacji i 13 cech",
        X.shape == (178, 13),
    )

    check(
        "Poprawny rozmiar y",
        y.shape == (178,),
    )

    check(
        "Trzy klasy",
        len(np.unique(y)) == 3,
    )

    check(
        "Poprawny rozklad klas",
        np.array_equal(
            np.bincount(y),
            [59, 71, 48],
        ),
    )

    check(
        "Trzynascie nazw cech",
        len(feature_names) == 13,
    )

    check(
        "Unikalne nazwy cech",
        len(set(feature_names)) == 13,
    )

    check(
        "Wszystkie dane skonczone",
        np.all(np.isfinite(X)),
    )

    # ----------------------------------------------
    # Podzial danych
    # ----------------------------------------------

    train_indices = split["train_indices"]
    test_indices = split["test_indices"]

    check(
        "142 obserwacje treningowe",
        split["X_train"].shape == (142, 13),
    )

    check(
        "36 obserwacji testowych",
        split["X_test"].shape == (36, 13),
    )

    check(
        "Poprawny rozmiar y_train",
        split["y_train"].shape == (142,),
    )

    check(
        "Poprawny rozmiar y_test",
        split["y_test"].shape == (36,),
    )

    check(
        "Brak wspolnych indeksow",
        np.intersect1d(
            train_indices,
            test_indices,
        ).size == 0,
    )

    check(
        "Podzial obejmuje wszystkie obserwacje",
        np.array_equal(
            np.sort(
                np.concatenate([
                    train_indices,
                    test_indices,
                ])
            ),
            np.arange(len(y)),
        ),
    )

    check(
        "Unikalne indeksy treningowe",
        len(np.unique(train_indices)) == 142,
    )

    check(
        "Unikalne indeksy testowe",
        len(np.unique(test_indices)) == 36,
    )

    check(
        "Poprawny rozklad klas treningowych",
        np.array_equal(
            np.bincount(split["y_train"]),
            [47, 57, 38],
        ),
    )

    check(
        "Poprawny rozklad klas testowych",
        np.array_equal(
            np.bincount(split["y_test"]),
            [12, 14, 10],
        ),
    )

    check(
        "X_train zgodne z indeksami",
        np.array_equal(
            split["X_train"],
            X[train_indices],
        ),
    )

    check(
        "X_test zgodne z indeksami",
        np.array_equal(
            split["X_test"],
            X[test_indices],
        ),
    )

    check(
        "y_train zgodne z indeksami",
        np.array_equal(
            split["y_train"],
            y[train_indices],
        ),
    )

    check(
        "y_test zgodne z indeksami",
        np.array_equal(
            split["y_test"],
            y[test_indices],
        ),
    )

    # ----------------------------------------------
    # Model
    # ----------------------------------------------

    check(
        "Model RandomForestClassifier",
        isinstance(
            model,
            RandomForestClassifier,
        ),
    )

    check(
        "100 drzew w modelu",
        len(model.estimators_) == 100,
    )

    check(
        "Criterion gini",
        model.criterion == "gini",
    )

    check(
        "Random state 42",
        model.random_state == 42,
    )

    check(
        "n_jobs rowne 1",
        model.n_jobs == 1,
    )

    check(
        "Model wykorzystuje 13 cech",
        model.n_features_in_ == 13,
    )

    check(
        "Model rozpoznaje trzy klasy",
        np.array_equal(
            model.classes_,
            [0, 1, 2],
        ),
    )

    # ----------------------------------------------
    # Ocena modelu
    # ----------------------------------------------

    y_pred = evaluation["y_pred_test"]

    accuracy = evaluation["test_accuracy"]

    matrix = evaluation["confusion_matrix"]

    check(
        "142 predykcje treningowe",
        evaluation["y_pred_train"].shape == (142,),
    )

    check(
        "36 predykcji testowych",
        y_pred.shape == (36,),
    )

    check(
        "Poprawne etykiety predykcji",
        np.all(
            np.isin(y_pred, [0, 1, 2])
        ),
    )

    check(
        "Train accuracy w zakresie 0-1",
        0 <= evaluation["train_accuracy"] <= 1,
    )

    check(
        "Test accuracy w zakresie 0-1",
        0 <= accuracy <= 1,
    )

    check(
        "Accuracy zgodne z obliczeniem NumPy",
        np.isclose(
            accuracy,
            np.mean(
                y_pred == split["y_test"]
            ),
        ),
    )

    check(
        "Accuracy zgodne z model.score",
        np.isclose(
            accuracy,
            model.score(
                split["X_test"],
                split["y_test"],
            ),
        ),
    )

    check(
        "Poprawne i bledne predykcje daja 36",
        evaluation["correct"]
        + evaluation["incorrect"] == 36,
    )

    check(
        "Confusion matrix 3 x 3",
        matrix.shape == (3, 3),
    )

    check(
        "Confusion matrix zawiera 36 obserwacji",
        np.sum(matrix) == 36,
    )

    check(
        "Przekatna macierzy zgodna z accuracy",
        np.isclose(
            np.trace(matrix) / 36,
            accuracy,
        ),
    )

    check(
        "Sumy wierszy zgodne z klasami testowymi",
        np.array_equal(
            matrix.sum(axis=1),
            np.bincount(split["y_test"]),
        ),
    )

    # ----------------------------------------------
    # Feature importance
    # ----------------------------------------------

    importances = analysis["importances"]

    sorted_indices = analysis["sorted_indices"]

    sorted_values = analysis[
        "sorted_importances"
    ]

    cumulative = analysis["cumulative"]

    check(
        "13 wartosci feature importance",
        importances.shape == (13,),
    )

    check(
        "Importance bez NaN i inf",
        np.all(np.isfinite(importances)),
    )

    check(
        "Importance nieujemne",
        np.all(importances >= 0),
    )

    check(
        "Importance nie przekracza 1",
        np.all(importances <= 1),
    )

    check(
        "Suma importance rowna 1",
        np.isclose(
            np.sum(importances),
            1.0,
        ),
    )

    check(
        "Importance zgodne z modelem",
        np.array_equal(
            importances,
            model.feature_importances_,
        ),
    )

    check(
        "Ranking zawiera 13 indeksow",
        sorted_indices.shape == (13,),
    )

    check(
        "Ranking obejmuje wszystkie cechy",
        np.array_equal(
            np.sort(sorted_indices),
            np.arange(13),
        ),
    )

    check(
        "Importance posortowane malejaco",
        np.all(
            np.diff(sorted_values) <= 0
        ),
    )

    check(
        "Pierwsza cecha ma maksymalna waznosc",
        np.isclose(
            sorted_values[0],
            np.max(importances),
        ),
    )

    check(
        "Ostatnia cecha ma minimalna waznosc",
        np.isclose(
            sorted_values[-1],
            np.min(importances),
        ),
    )

    check(
        "Nazwy cech zgodne z rankingiem",
        np.array_equal(
            analysis["sorted_names"],
            np.asarray(
                feature_names
            )[sorted_indices],
        ),
    )

    check(
        "Wartosci zgodne z rankingiem",
        np.array_equal(
            sorted_values,
            importances[sorted_indices],
        ),
    )

    # ----------------------------------------------
    # Analiza poszczegolnych drzew
    # ----------------------------------------------

    tree_values = analysis["tree_importances"]

    tree_std = analysis["tree_std"]

    check(
        "Macierz importance 100 x 13",
        tree_values.shape == (100, 13),
    )

    check(
        "Importance drzew skonczone",
        np.all(np.isfinite(tree_values)),
    )

    check(
        "Importance drzew nieujemne",
        np.all(tree_values >= 0),
    )

    check(
        "Suma importance kazdego drzewa rowna 1",
        np.allclose(
            tree_values.sum(axis=1),
            1.0,
        ),
    )

    check(
        "Srednia importance drzew zgodna z lasem",
        np.allclose(
            tree_values.mean(axis=0),
            importances,
            atol=ATOL,
            rtol=0,
        ),
    )

    check(
        "13 odchylen standardowych",
        tree_std.shape == (13,),
    )

    check(
        "Odchylenia standardowe nieujemne",
        np.all(tree_std >= 0),
    )

    check(
        "Odchylenia standardowe skonczone",
        np.all(np.isfinite(tree_std)),
    )

    check(
        "Std zgodne z NumPy",
        np.allclose(
            tree_std,
            np.std(
                tree_values,
                axis=0,
                ddof=0,
            ),
        ),
    )

    # ----------------------------------------------
    # Rekonstrukcja MDI
    # ----------------------------------------------

    reconstructed = analysis["reconstructed"]

    check(
        "Rekonstrukcja MDI zawiera 13 wartosci",
        reconstructed.shape == (13,),
    )

    check(
        "Rekonstrukcja MDI skonczona",
        np.all(np.isfinite(reconstructed)),
    )

    check(
        "Rekonstrukcja MDI nieujemna numerycznie",
        np.all(reconstructed >= -ATOL),
    )

    check(
        "Suma rekonstruowanego MDI rowna 1",
        np.isclose(
            reconstructed.sum(),
            1.0,
        ),
    )

    check(
        "Rekonstrukcja MDI zgodna ze sklearn",
        np.allclose(
            reconstructed,
            importances,
            atol=ATOL,
            rtol=0,
        ),
    )

    tree_agreement = all(
        np.allclose(
            calculate_tree_importance(
                estimator,
                EXPECTED_FEATURES,
            ),
            estimator.feature_importances_,
            atol=ATOL,
            rtol=0,
        )
        for estimator in model.estimators_
    )

    check(
        "Rekonstrukcja MDI wszystkich 100 drzew",
        tree_agreement,
    )

    # ----------------------------------------------
    # Skumulowana waznosc
    # ----------------------------------------------

    check(
        "13 wartosci skumulowanych",
        cumulative.shape == (13,),
    )

    check(
        "Skumulowana waznosc niemalejaca",
        np.all(
            np.diff(cumulative) >= -ATOL
        ),
    )

    check(
        "Pierwsza wartosc skumulowana poprawna",
        np.isclose(
            cumulative[0],
            sorted_values[0],
        ),
    )

    check(
        "Koncowa wartosc skumulowana rowna 1",
        np.isclose(
            cumulative[-1],
            1.0,
        ),
    )

    check(
        "Waznosc Top 3 zgodna z suma",
        np.isclose(
            cumulative[2],
            np.sum(sorted_values[:3]),
        ),
    )

    for threshold, count in get_threshold_counts(
        cumulative
    ).items():

        check(
            f"Prog {threshold:.0%} osiagniety",
            cumulative[count - 1] >= threshold,
        )

        check(
            f"Prog {threshold:.0%} minimalna liczba cech",
            count == 1
            or cumulative[count - 2] < threshold,
        )

    # ----------------------------------------------
    # Wykres
    # ----------------------------------------------

    check(
        "Wykres zawiera jedna os",
        len(fig.axes) == 1,
    )

    check(
        "Wykres zawiera 13 slupkow",
        len(bars) == 13,
    )

    check(
        "Slupki poziome",
        bars.orientation == "horizontal",
    )

    check(
        "Szerokosci slupkow zgodne z importance",
        np.allclose(
            [bar.get_width() for bar in bars],
            sorted_values * 100,
        ),
    )

    check(
        "Najwazniejsza cecha na gorze",
        ax.yaxis_inverted(),
    )

    check(
        "Poprawne etykiety osi Y",
        [
            tick.get_text()
            for tick in ax.get_yticklabels()
        ] == list(
            analysis["sorted_names"]
        ),
    )

    expected_labels = [
        f"{value * 100:.2f}%"
        for value in sorted_values
    ]

    check(
        "13 etykiet wartosci na slupkach",
        len(ax.texts) == 13,
    )

    check(
        "Poprawne wartosci etykiet slupkow",
        [
            text.get_text()
            for text in ax.texts
        ] == expected_labels,
    )

    check(
        "Poprawny tytul wykresu",
        ax.get_title()
        == "Random Forest - Feature Importance",
    )

    check(
        "Poprawna etykieta osi X",
        ax.get_xlabel()
        == "Feature importance (%)",
    )

    check(
        "Poprawna etykieta osi Y",
        ax.get_ylabel() == "Wine features",
    )

    check(
        "Os X rozpoczyna sie od zera",
        np.isclose(
            ax.get_xlim()[0],
            0,
        ),
    )

    check(
        "Os X obejmuje wszystkie slupki",
        ax.get_xlim()[1]
        > np.max(sorted_values * 100),
    )

    check(
        "Rozmiar figury 10 x 8 cali",
        np.allclose(
            fig.get_size_inches(),
            FIGURE_SIZE,
        ),
    )

    check(
        "DPI rowne 150",
        np.isclose(fig.dpi, DPI),
    )

    check(
        "Backend Agg aktywny",
        matplotlib.get_backend().lower() == "agg",
    )

    # ----------------------------------------------
    # Plik wynikowy
    # ----------------------------------------------

    check(
        "Plik PNG istnieje",
        output_path.is_file(),
    )

    check(
        "Poprawna nazwa pliku PNG",
        output_path.name == "zadanie8.png",
    )

    check(
        "Plik PNG nie jest pusty",
        output_path.stat().st_size > 0,
    )

    with output_path.open("rb") as file:
        signature = file.read(8)

    check(
        "Poprawna sygnatura PNG",
        signature == b"\x89PNG\r\n\x1a\n",
    )

    # ----------------------------------------------
    # Podsumowanie
    # ----------------------------------------------

    passed = sum(
        result
        for _, result in checks
    )

    total = len(checks)

    success = passed == total

    print("-" * TABLE_WIDTH)

    print(f"Testy: {passed}/{total}")

    print(
        f"Skutecznosc: "
        f"{passed / total:.2%}"
    )

    print(
        f"STATUS TESTOW: "
        f"{'PASS' if success else 'FAIL'}"
    )

    return success


# ==================================================
# 10. PODSUMOWANIE
# ==================================================

def print_summary(
    evaluation,
    analysis,
    output_path,
    success,
):
    """Wyswietla koncowe podsumowanie."""

    print_section("8. PODSUMOWANIE")

    print(f"Dataset: {DATASET_NAME}")
    print(f"Obserwacje: {EXPECTED_SAMPLES}")
    print(f"Cechy: {EXPECTED_FEATURES}")
    print(f"Klasy: {EXPECTED_CLASSES}")
    print(f"Drzewa: {N_ESTIMATORS}")

    print(
        f"Test accuracy: "
        f"{evaluation['test_accuracy']:.4%}"
    )

    print("\nTRZY NAJWAZNIEJSZE CECHY:")

    for i in range(3):

        name = analysis["sorted_names"][i]

        value = analysis[
            "sorted_importances"
        ][i]

        print(
            f"{i + 1}. {name}: {value:.4%}"
        )

    print(
        f"\nTop 3 lacznie: "
        f"{analysis['cumulative'][2]:.4%}"
    )

    print(
        f"Suma importance: "
        f"{analysis['importances'].sum():.4%}"
    )

    print(f"\nWykres: {output_path.name}")

    print(
        f"Rozmiar pliku: "
        f"{output_path.stat().st_size:,} bajtow"
    )

    print("\nINTERPRETACJA:")

    print(
        "MDI mierzy znormalizowana redukcje "
        "nieczystosci wezlow."
    )

    print(
        "Waznosc cech zalezy od modelu, "
        "danych i konfiguracji."
    )

    print(
        "Cechy skorelowane moga dzielic "
        "miedzy soba waznosc."
    )

    print(
        "MDI moze faworyzowac cechy "
        "o wielu mozliwych punktach podzialu."
    )

    print(
        "Waznosc cechy nie dowodzi "
        "zwiazku przyczynowego."
    )

    print(
        "Accuracy na zbiorze testowym "
        "nie gwarantuje identycznego wyniku "
        "na nowych danych."
    )

    print("=" * TABLE_WIDTH)

    print(
        f"STATUS KONCOWY: "
        f"{'PASS' if success else 'FAIL'}"
    )

    print("=" * TABLE_WIDTH)


# ==================================================
# 11. MAIN
# ==================================================

def main():
    """Glowna funkcja programu."""

    print_header()

    data = load_dataset()

    X = data.data
    y = data.target

    feature_names = data.feature_names

    validate_dataset(
        X,
        y,
        feature_names,
    )

    print_dataset_info(data)

    split = split_dataset(X, y)

    print_split_info(split)

    model = create_model()

    train_model(model, split)

    evaluation = evaluate_model(
        model,
        split,
    )

    print_model_info(
        model,
        evaluation,
    )

    analysis = analyze_importance(
        model,
        feature_names,
    )

    print_importance_table(analysis)

    print_cumulative_analysis(analysis)

    print_mdi_verification(analysis)

    fig, ax, bars = create_importance_plot(
        analysis,
        evaluation,
    )

    try:

        output_path = save_plot(fig)

        success = run_checks(
            X,
            y,
            feature_names,
            split,
            model,
            evaluation,
            analysis,
            fig,
            ax,
            bars,
            output_path,
        )

        print_summary(
            evaluation,
            analysis,
            output_path,
            success,
        )

    finally:

        plt.close(fig)

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
