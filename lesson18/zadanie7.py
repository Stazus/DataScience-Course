"""
Lekcja 18 - Zadanie 7
Cross-Validation.

Dataset:
    sklearn.datasets.load_iris()

Model:
    RandomForestClassifier

Wymagania:
    - 5-fold cross-validation,
    - StratifiedKFold,
    - mean i std accuracy,
    - boxplot wynikow accuracy.

Dodatkowo:
    - reczna walidacja krzyzowa,
    - porownanie z cross_val_score,
    - predykcje Out-of-Fold,
    - analiza statystyczna,
    - kontrola rozlacznosci zbiorow,
    - testy poprawnosci,
    - zapis wykresu PNG.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
)


# ==================================================
# 1. KONFIGURACJA
# ==================================================

LESSON_NUMBER = 18
TASK_NUMBER = 7
TASK_TITLE = "Cross-Validation"

DATASET_NAME = "Iris"

RANDOM_STATE = 42
N_SPLITS = 5
N_ESTIMATORS = 100
N_JOBS = 1

EXPECTED_SAMPLES = 150
EXPECTED_FEATURES = 4
EXPECTED_CLASSES = 3

EXPECTED_TRAIN = 120
EXPECTED_VALIDATION = 30

TABLE_WIDTH = 90

FIGURE_SIZE = (10, 8)
DPI = 150

OUTPUT_PATH = Path(__file__).resolve().with_suffix(".png")


# ==================================================
# 2. FUNKCJE POMOCNICZE
# ==================================================

def print_header(title):
    """Wyswietla naglowek sekcji."""
    print("\n" + "=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)


def print_separator():
    """Wyswietla separator."""
    print("-" * TABLE_WIDTH)


# ==================================================
# 3. DATASET
# ==================================================

def load_dataset():
    """Wczytuje dataset Iris."""
    return load_iris()


def validate_dataset(X, y):
    """Sprawdza poprawnosc danych."""

    if X.shape != (
        EXPECTED_SAMPLES,
        EXPECTED_FEATURES,
    ):
        raise ValueError("Niepoprawny rozmiar X.")

    if y.shape != (EXPECTED_SAMPLES,):
        raise ValueError("Niepoprawny rozmiar y.")

    if not np.isfinite(X).all():
        raise ValueError("X zawiera NaN lub inf.")

    if not np.isfinite(y).all():
        raise ValueError("y zawiera NaN lub inf.")

    if not np.array_equal(
        np.unique(y),
        np.arange(EXPECTED_CLASSES),
    ):
        raise ValueError("Niepoprawne etykiety klas.")

    if not np.array_equal(
        np.bincount(y),
        [50, 50, 50],
    ):
        raise ValueError("Niepoprawny rozklad klas.")


def print_dataset_info(data):
    """Wyswietla informacje o datasecie."""

    X = data.data
    y = data.target

    print_header("DATASET IRIS")

    print(f"Rozmiar X: {X.shape}")
    print(f"Rozmiar y: {y.shape}")
    print(f"Liczba obserwacji: {len(X)}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Liczba klas: {len(np.unique(y))}")

    print("\nCECHY:")

    for i, name in enumerate(
        data.feature_names,
        start=1,
    ):
        print(f"{i}. {name}")

    print("\nROZKLAD KLAS:")

    for label, name in enumerate(
        data.target_names
    ):
        count = np.sum(y == label)

        print(
            f"{label}: {name:<15}"
            f"{count:>3} obserwacji"
        )


# ==================================================
# 4. KONFIGURACJA MODELU I WALIDACJI
# ==================================================

def create_model():
    """Tworzy nowy model Random Forest."""

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


def create_cv():
    """Tworzy StratifiedKFold."""

    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def print_configuration():
    """Wyswietla konfiguracje eksperymentu."""

    print_header("KONFIGURACJA EKSPERYMENTU")

    print("Model: RandomForestClassifier")
    print(f"Liczba drzew: {N_ESTIMATORS}")
    print(f"Random state: {RANDOM_STATE}")
    print(f"N jobs: {N_JOBS}")

    print("\nWalidacja: StratifiedKFold")
    print(f"Liczba foldow: {N_SPLITS}")
    print("Shuffle: True")
    print("Scoring: accuracy")
    print(f"Trening: {EXPECTED_TRAIN}")
    print(f"Walidacja: {EXPECTED_VALIDATION}")
    print("Std: ddof=0")


# ==================================================
# 5. ANALIZA PODZIALOW
# ==================================================

def analyze_splits(X, y, splits):
    """Analizuje podzialy treningowe i walidacyjne."""

    training_counts = np.zeros(
        len(X),
        dtype=int,
    )

    validation_counts = np.zeros(
        len(X),
        dtype=int,
    )

    fold_info = []

    for fold, (train_idx, val_idx) in enumerate(
        splits,
        start=1,
    ):

        training_counts[train_idx] += 1
        validation_counts[val_idx] += 1

        train_classes = np.bincount(
            y[train_idx],
            minlength=EXPECTED_CLASSES,
        )

        val_classes = np.bincount(
            y[val_idx],
            minlength=EXPECTED_CLASSES,
        )

        overlap = np.intersect1d(
            train_idx,
            val_idx,
        )

        combined = np.union1d(
            train_idx,
            val_idx,
        )

        fold_info.append({
            "fold": fold,
            "train_idx": train_idx.copy(),
            "val_idx": val_idx.copy(),
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "train_classes": train_classes,
            "val_classes": val_classes,
            "overlap": len(overlap),
            "complete": np.array_equal(
                combined,
                np.arange(len(X)),
            ),
        })

    return {
        "fold_info": fold_info,
        "training_counts": training_counts,
        "validation_counts": validation_counts,
    }


def print_split_analysis(analysis):
    """Wyswietla analize wszystkich foldow."""

    print_header("ANALIZA PODZIALOW")

    for info in analysis["fold_info"]:

        print(f"\nFold {info['fold']}:")

        print(
            f"  Trening: {info['train_size']}"
        )

        print(
            f"  Walidacja: {info['val_size']}"
        )

        print(
            f"  Klasy treningowe: "
            f"{info['train_classes']}"
        )

        print(
            f"  Klasy walidacyjne: "
            f"{info['val_classes']}"
        )

        print(
            f"  Wspolne indeksy: "
            f"{info['overlap']}"
        )

        print(
            f"  Pelne pokrycie danych: "
            f"{info['complete']}"
        )

    print("\nCZESTOTLIWOSC WYKORZYSTANIA DANYCH")

    print(
        "Trening:",
        np.unique(
            analysis["training_counts"],
            return_counts=True,
        ),
    )

    print(
        "Walidacja:",
        np.unique(
            analysis["validation_counts"],
            return_counts=True,
        ),
    )


# ==================================================
# 6. RECZNA CROSS-VALIDATION
# ==================================================

def run_manual_cv(X, y, model, splits):
    """Trenuje osobny model w kazdym foldzie."""

    results = []

    oof_predictions = np.full(
        len(y),
        -1,
        dtype=int,
    )

    oof_counts = np.zeros(
        len(y),
        dtype=int,
    )

    for fold, (train_idx, val_idx) in enumerate(
        splits,
        start=1,
    ):

        X_train = X[train_idx]
        y_train = y[train_idx]

        X_val = X[val_idx]
        y_val = y[val_idx]

        # Kazdy fold otrzymuje nowy model.
        fold_model = clone(model)

        # Trening wylacznie na danych treningowych.
        fold_model.fit(X_train, y_train)

        train_predictions = fold_model.predict(
            X_train
        )

        val_predictions = fold_model.predict(
            X_val
        )

        train_accuracy = accuracy_score(
            y_train,
            train_predictions,
        )

        val_accuracy = accuracy_score(
            y_val,
            val_predictions,
        )

        correct = int(
            np.sum(y_val == val_predictions)
        )

        incorrect = len(y_val) - correct

        oof_predictions[val_idx] = val_predictions
        oof_counts[val_idx] += 1

        matrix = confusion_matrix(
            y_val,
            val_predictions,
            labels=np.arange(EXPECTED_CLASSES),
        )

        results.append({
            "fold": fold,
            "model": fold_model,
            "train_idx": train_idx.copy(),
            "val_idx": val_idx.copy(),
            "y_train": y_train.copy(),
            "y_val": y_val.copy(),
            "train_predictions": train_predictions,
            "val_predictions": val_predictions,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy,
            "correct": correct,
            "incorrect": incorrect,
            "confusion_matrix": matrix,
        })

    return {
        "results": results,
        "oof_predictions": oof_predictions,
        "oof_counts": oof_counts,
        "train_scores": np.array([
            result["train_accuracy"]
            for result in results
        ]),
        "val_scores": np.array([
            result["val_accuracy"]
            for result in results
        ]),
    }


# ==================================================
# 7. CROSS_VAL_SCORE
# ==================================================

def run_sklearn_cv(X, y, model, splits):
    """Referencyjna walidacja Scikit-learn."""

    return cross_val_score(
        estimator=model,
        X=X,
        y=y,
        cv=splits,
        scoring="accuracy",
        n_jobs=N_JOBS,
        error_score="raise",
    )


# ==================================================
# 8. STATYSTYKI
# ==================================================

def calculate_statistics(scores):
    """Oblicza statystyki wynikow accuracy."""

    scores = np.asarray(
        scores,
        dtype=float,
    )

    if scores.shape != (N_SPLITS,):
        raise ValueError(
            "Oczekiwano pieciu wynikow accuracy."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Wyniki zawieraja NaN lub inf."
        )

    if np.any((scores < 0) | (scores > 1)):
        raise ValueError(
            "Accuracy poza zakresem 0-1."
        )

    q1, median, q3 = np.percentile(
        scores,
        [25, 50, 75],
    )

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=0)),
        "variance": float(np.var(scores, ddof=0)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "range": float(
            np.max(scores) - np.min(scores)
        ),
    }


def print_fold_results(manual, reference_scores):
    """Wyswietla tabele wynikow foldow."""

    print_header("WYNIKI CROSS-VALIDATION")

    print(
        f"{'Fold':<7}"
        f"{'Train acc.':>14}"
        f"{'Val acc.':>14}"
        f"{'Correct':>10}"
        f"{'Incorrect':>12}"
        f"{'Sklearn':>14}"
    )

    print_separator()

    for result, reference in zip(
        manual["results"],
        reference_scores,
    ):

        print(
            f"{result['fold']:<7}"
            f"{result['train_accuracy']:>14.4%}"
            f"{result['val_accuracy']:>14.4%}"
            f"{result['correct']:>10}"
            f"{result['incorrect']:>12}"
            f"{reference:>14.4%}"
        )

    print_separator()

    correct = sum(
        result["correct"]
        for result in manual["results"]
    )

    incorrect = sum(
        result["incorrect"]
        for result in manual["results"]
    )

    print(f"Lacznie poprawnych: {correct}")
    print(f"Lacznie blednych:   {incorrect}")


def print_statistics(statistics):
    """Wyswietla statystyki accuracy."""

    print_header("STATYSTYKI ACCURACY")

    print(
        f"Mean accuracy: "
        f"{statistics['mean']:.8f}"
    )

    print(
        f"Mean accuracy: "
        f"{statistics['mean']:.4%}"
    )

    print(
        f"Std accuracy:  "
        f"{statistics['std']:.8f}"
    )

    print(
        f"Std accuracy:  "
        f"{statistics['std'] * 100:.4f} p.p."
    )

    print(
        f"Variance:      "
        f"{statistics['variance']:.8f}"
    )

    print(
        f"Minimum:       "
        f"{statistics['min']:.4%}"
    )

    print(
        f"Maximum:       "
        f"{statistics['max']:.4%}"
    )

    print(
        f"Mediana:       "
        f"{statistics['median']:.4%}"
    )

    print(
        f"Q1:            "
        f"{statistics['q1']:.4%}"
    )

    print(
        f"Q3:            "
        f"{statistics['q3']:.4%}"
    )

    print(
        f"IQR:           "
        f"{statistics['iqr'] * 100:.4f} p.p."
    )

    print(
        f"Rozstep:       "
        f"{statistics['range'] * 100:.4f} p.p."
    )


# ==================================================
# 9. OUT-OF-FOLD
# ==================================================

def evaluate_oof(y, manual):
    """Ocenia predykcje Out-of-Fold."""

    predictions = manual["oof_predictions"]

    if not np.all(manual["oof_counts"] == 1):
        raise ValueError(
            "Niepoprawne pokrycie Out-of-Fold."
        )

    if np.any(predictions < 0):
        raise ValueError(
            "Brakujace predykcje Out-of-Fold."
        )

    return {
        "accuracy": accuracy_score(
            y,
            predictions,
        ),
        "correct": int(
            np.sum(y == predictions)
        ),
        "incorrect": int(
            np.sum(y != predictions)
        ),
        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=np.arange(EXPECTED_CLASSES),
        ),
    }


def print_oof_results(oof):
    """Wyswietla wyniki Out-of-Fold."""

    print_header("PREDYKCJE OUT-OF-FOLD")

    print(
        f"Accuracy: {oof['accuracy']:.4%}"
    )

    print(f"Poprawne: {oof['correct']}")
    print(f"Bledne:   {oof['incorrect']}")

    print("\nConfusion Matrix:")
    print(oof["confusion_matrix"])

    print(
        "\nKazda obserwacja zostala oceniona "
        "przez model, ktory nie trenowal "
        "na tej obserwacji."
    )


# ==================================================
# 10. WIZUALIZACJA
# ==================================================

def create_boxplot(scores, statistics):
    """Tworzy boxplot wynikow walidacji."""

    scores_percent = np.asarray(scores) * 100

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    ax.boxplot(
        scores_percent,
        positions=[1],
        widths=0.35,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        boxprops={
            "facecolor": "#93c5fd",
            "edgecolor": "#1d4ed8",
            "linewidth": 1.8,
            "alpha": 0.65,
        },
        medianprops={
            "color": "#dc2626",
            "linewidth": 2.2,
        },
        whiskerprops={
            "color": "#1d4ed8",
            "linewidth": 1.5,
        },
        capprops={
            "color": "#1d4ed8",
            "linewidth": 1.5,
        },
        meanprops={
            "marker": "D",
            "markerfacecolor": "#16a34a",
            "markeredgecolor": "#14532d",
            "markersize": 9,
        },
    )

    # Rozsuniecie punktow pozwala zobaczyc
    # rowniez foldy z identycznym accuracy.
    offsets = np.linspace(
        -0.10,
        0.10,
        N_SPLITS,
    )

    colors = [
        "#2563eb",
        "#ea580c",
        "#16a34a",
        "#9333ea",
        "#0891b2",
    ]

    for i, (score, offset) in enumerate(
        zip(scores_percent, offsets),
        start=1,
    ):

        ax.scatter(
            1 + offset,
            score,
            color=colors[i - 1],
            s=65,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
            label=f"Fold {i}: {score:.2f}%",
        )

    mean_percent = statistics["mean"] * 100

    ax.axhline(
        mean_percent,
        color="#16a34a",
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        label=f"Mean: {mean_percent:.2f}%",
    )

    ax.set_title(
        "Random Forest - 5-Fold Cross-Validation",
        fontsize=16,
        fontweight="bold",
        pad=18,
    )

    ax.set_ylabel(
        "Validation accuracy (%)",
        fontsize=12,
    )

    ax.set_xticks([1])

    ax.set_xticklabels([
        "Random Forest (Iris)"
    ])

    ax.set_xlim(0.55, 1.45)

    lower = max(
        0,
        float(scores_percent.min()) - 5,
    )

    upper = min(
        101,
        float(scores_percent.max()) + 5,
    )

    ax.set_ylim(lower, upper)

    ax.grid(
        axis="y",
        alpha=0.25,
        linestyle="--",
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="lower right",
        fontsize=9,
        framealpha=0.95,
    )

    fig.text(
        0.5,
        0.055,
        (
            f"Mean accuracy: "
            f"{statistics['mean']:.4%}"
            f" | Std: "
            f"{statistics['std'] * 100:.4f} p.p.\n"
            f"Min: {statistics['min']:.2%}"
            f" | Max: {statistics['max']:.2%}"
            f" | Folds: {N_SPLITS}\n"
            "150 observations | StratifiedKFold"
        ),
        ha="center",
        va="center",
        fontsize=10,
    )

    fig.tight_layout(
        rect=(0, 0.12, 1, 0.98)
    )

    return fig, ax


def save_boxplot(scores, statistics, path):
    """Zapisuje wykres PNG."""

    fig, _ = create_boxplot(
        scores,
        statistics,
    )

    try:
        fig.savefig(
            path,
            dpi=DPI,
            facecolor="white",
        )
    finally:
        plt.close(fig)

    print_header("ZAPIS WYKRESU")

    print(f"Plik: {path.name}")
    print(f"Sciezka: {path}")
    print(f"Rozmiar: {path.stat().st_size:,} bajtow")
    print("Rozdzielczosc: 1500 x 1200")
    print(f"DPI: {DPI}")


# ==================================================
# 11. TESTY POPRAWNOSCI
# ==================================================

def run_checks(
    X,
    y,
    model,
    cv,
    splits,
    analysis,
    manual,
    reference_scores,
    statistics,
    oof,
    X_original,
    y_original,
    output_path,
):
    """Weryfikuje poprawnosc eksperymentu."""

    print_header("TESTY POPRAWNOSCI")

    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)

        print(
            f"{len(checks):02d}. "
            f"{name:<70}"
            f"{'PASS' if condition else 'FAIL'}"
        )

    # --------------------------------------------------
    # A. Dataset
    # --------------------------------------------------

    print("\nA. DATASET")
    print_separator()

    check(
        "150 obserwacji i 4 cechy",
        X.shape == (150, 4),
    )

    check(
        "Poprawny rozmiar y",
        y.shape == (150,),
    )

    check(
        "Trzy klasy",
        len(np.unique(y)) == 3,
    )

    check(
        "Po 50 obserwacji w kazdej klasie",
        np.array_equal(
            np.bincount(y),
            [50, 50, 50],
        ),
    )

    check(
        "Dane skonczone",
        np.isfinite(X).all(),
    )

    check(
        "Dane X niezmodyfikowane",
        np.array_equal(X, X_original),
    )

    check(
        "Etykiety y niezmodyfikowane",
        np.array_equal(y, y_original),
    )

    # --------------------------------------------------
    # B. Konfiguracja
    # --------------------------------------------------

    print("\nB. KONFIGURACJA")
    print_separator()

    check(
        "Model RandomForestClassifier",
        isinstance(
            model,
            RandomForestClassifier,
        ),
    )

    check(
        "100 drzew",
        model.n_estimators == 100,
    )

    check(
        "Random state modelu 42",
        model.random_state == 42,
    )

    check(
        "StratifiedKFold",
        isinstance(cv, StratifiedKFold),
    )

    check(
        "Pieciu foldow",
        cv.n_splits == 5,
    )

    check(
        "Shuffle aktywny",
        cv.shuffle,
    )

    check(
        "Random state podzialu 42",
        cv.random_state == 42,
    )

    check(
        "Model bazowy pozostaje niedopasowany",
        not hasattr(model, "estimators_"),
    )

    # --------------------------------------------------
    # C. Podzialy
    # --------------------------------------------------

    print("\nC. PODZIALY")
    print_separator()

    check(
        "Pieciu podzialow",
        len(splits) == 5,
    )

    for info in analysis["fold_info"]:

        fold = info["fold"]

        check(
            f"Fold {fold}: 120 obserwacji treningowych",
            info["train_size"] == 120,
        )

        check(
            f"Fold {fold}: 30 obserwacji walidacyjnych",
            info["val_size"] == 30,
        )

        check(
            f"Fold {fold}: rozklad klas treningowych",
            np.array_equal(
                info["train_classes"],
                [40, 40, 40],
            ),
        )

        check(
            f"Fold {fold}: rozklad klas walidacyjnych",
            np.array_equal(
                info["val_classes"],
                [10, 10, 10],
            ),
        )

        check(
            f"Fold {fold}: brak wspolnych indeksow",
            info["overlap"] == 0,
        )

        check(
            f"Fold {fold}: pelne pokrycie danych",
            info["complete"],
        )

    check(
        "Kazda obserwacja trenowana cztery razy",
        np.all(
            analysis["training_counts"] == 4
        ),
    )

    check(
        "Kazda obserwacja walidowana jeden raz",
        np.all(
            analysis["validation_counts"] == 1
        ),
    )

    reference_splits = list(
        create_cv().split(X, y)
    )

    check(
        "Powtarzalnosc podzialow",
        all(
            np.array_equal(train_a, train_b)
            and np.array_equal(val_a, val_b)
            for (train_a, val_a), (train_b, val_b)
            in zip(splits, reference_splits)
        ),
    )

    # --------------------------------------------------
    # D. Modele i predykcje
    # --------------------------------------------------

    print("\nD. MODELE I PREDYKCJE")
    print_separator()

    check(
        "Pieciu wytrenowanych modeli",
        len(manual["results"]) == 5,
    )

    check(
        "Kazdy fold ma osobny model",
        len({
            id(result["model"])
            for result in manual["results"]
        }) == 5,
    )

    for result in manual["results"]:

        fold = result["fold"]
        fold_model = result["model"]

        check(
            f"Fold {fold}: model wytrenowany",
            hasattr(fold_model, "estimators_"),
        )

        check(
            f"Fold {fold}: 100 wytrenowanych drzew",
            len(fold_model.estimators_) == 100,
        )

        check(
            f"Fold {fold}: 120 predykcji treningowych",
            result["train_predictions"].shape
            == (120,),
        )

        check(
            f"Fold {fold}: 30 predykcji walidacyjnych",
            result["val_predictions"].shape
            == (30,),
        )

        check(
            f"Fold {fold}: poprawne etykiety predykcji",
            np.isin(
                result["val_predictions"],
                [0, 1, 2],
            ).all(),
        )

        manual_accuracy = np.mean(
            result["y_val"]
            == result["val_predictions"]
        )

        check(
            f"Fold {fold}: accuracy zgodna z NumPy",
            np.isclose(
                result["val_accuracy"],
                manual_accuracy,
            ),
        )

        check(
            f"Fold {fold}: accuracy zgodna z model.score",
            np.isclose(
                result["val_accuracy"],
                fold_model.score(
                    X[result["val_idx"]],
                    y[result["val_idx"]],
                ),
            ),
        )

        check(
            f"Fold {fold}: suma poprawnych i blednych",
            result["correct"]
            + result["incorrect"] == 30,
        )

        check(
            f"Fold {fold}: macierz pomylek 3 x 3",
            result["confusion_matrix"].shape
            == (3, 3),
        )

        check(
            f"Fold {fold}: suma macierzy pomylek",
            result["confusion_matrix"].sum()
            == 30,
        )

        check(
            f"Fold {fold}: przekatna macierzy pomylek",
            np.trace(
                result["confusion_matrix"]
            ) == result["correct"],
        )

    # --------------------------------------------------
    # E. Porownanie ze sklearn
    # --------------------------------------------------

    print("\nE. POROWNANIE ZE SKLEARN")
    print_separator()

    scores = manual["val_scores"]

    check(
        "Pieciu wynikow recznej walidacji",
        scores.shape == (5,),
    )

    check(
        "Pieciu wynikow cross_val_score",
        reference_scores.shape == (5,),
    )

    check(
        "Wszystkie wyniki skonczone",
        np.isfinite(scores).all(),
    )

    check(
        "Accuracy w zakresie 0-1",
        np.all(
            (scores >= 0) & (scores <= 1)
        ),
    )

    check(
        "Reczna walidacja zgodna z cross_val_score",
        np.allclose(
            scores,
            reference_scores,
            rtol=0,
            atol=1e-12,
        ),
    )

    check(
        "Srednia zgodna z cross_val_score",
        np.isclose(
            statistics["mean"],
            reference_scores.mean(),
        ),
    )

    check(
        "Std zgodne z cross_val_score",
        np.isclose(
            statistics["std"],
            reference_scores.std(ddof=0),
        ),
    )

    # --------------------------------------------------
    # F. Statystyki
    # --------------------------------------------------

    print("\nF. STATYSTYKI")
    print_separator()

    manual_mean = sum(scores) / len(scores)

    manual_variance = sum(
        (score - manual_mean) ** 2
        for score in scores
    ) / len(scores)

    manual_std = np.sqrt(manual_variance)

    check(
        "Srednia zgodna z definicja",
        np.isclose(
            statistics["mean"],
            manual_mean,
        ),
    )

    check(
        "Wariancja zgodna z definicja",
        np.isclose(
            statistics["variance"],
            manual_variance,
        ),
    )

    check(
        "Std zgodne z definicja",
        np.isclose(
            statistics["std"],
            manual_std,
        ),
    )

    check(
        "Std do kwadratu rowne wariancji",
        np.isclose(
            statistics["std"] ** 2,
            statistics["variance"],
        ),
    )

    check(
        "Minimum poprawne",
        np.isclose(
            statistics["min"],
            min(scores),
        ),
    )

    check(
        "Maksimum poprawne",
        np.isclose(
            statistics["max"],
            max(scores),
        ),
    )

    check(
        "Srednia pomiedzy minimum i maksimum",
        statistics["min"]
        <= statistics["mean"]
        <= statistics["max"],
    )

    check(
        "Mediana poprawna",
        np.isclose(
            statistics["median"],
            np.median(scores),
        ),
    )

    check(
        "Kwartyle uporzadkowane",
        statistics["min"]
        <= statistics["q1"]
        <= statistics["median"]
        <= statistics["q3"]
        <= statistics["max"],
    )

    check(
        "IQR zgodne z Q3 - Q1",
        np.isclose(
            statistics["iqr"],
            statistics["q3"]
            - statistics["q1"],
        ),
    )

    check(
        "Rozstep poprawny",
        np.isclose(
            statistics["range"],
            statistics["max"]
            - statistics["min"],
        ),
    )

    # --------------------------------------------------
    # G. Out-of-Fold
    # --------------------------------------------------

    print("\nG. OUT-OF-FOLD")
    print_separator()

    check(
        "150 predykcji Out-of-Fold",
        manual["oof_predictions"].shape
        == (150,),
    )

    check(
        "Kazda obserwacja przewidziana raz",
        np.all(manual["oof_counts"] == 1),
    )

    check(
        "Brak brakujacych predykcji",
        np.all(
            manual["oof_predictions"] >= 0
        ),
    )

    check(
        "Poprawne etykiety Out-of-Fold",
        np.isin(
            manual["oof_predictions"],
            [0, 1, 2],
        ).all(),
    )

    check(
        "OOF accuracy zgodna z mean accuracy",
        np.isclose(
            oof["accuracy"],
            statistics["mean"],
        ),
    )

    check(
        "Suma poprawnych i blednych OOF",
        oof["correct"]
        + oof["incorrect"] == 150,
    )

    check(
        "OOF poprawne zgodne z suma foldow",
        oof["correct"] == sum(
            result["correct"]
            for result in manual["results"]
        ),
    )

    check(
        "OOF bledne zgodne z suma foldow",
        oof["incorrect"] == sum(
            result["incorrect"]
            for result in manual["results"]
        ),
    )

    check(
        "OOF confusion matrix 3 x 3",
        oof["confusion_matrix"].shape
        == (3, 3),
    )

    check(
        "OOF confusion matrix zawiera 150 obserwacji",
        oof["confusion_matrix"].sum() == 150,
    )

    check(
        "OOF confusion matrix zgodna z suma foldow",
        np.array_equal(
            oof["confusion_matrix"],
            np.sum([
                result["confusion_matrix"]
                for result in manual["results"]
            ], axis=0),
        ),
    )

    # --------------------------------------------------
    # H. Powtarzalnosc
    # --------------------------------------------------

    print("\nH. POWTARZALNOSC")
    print_separator()

    repeated_scores = run_sklearn_cv(
        X,
        y,
        create_model(),
        reference_splits,
    )

    check(
        "Powtarzalnosc wynikow accuracy",
        np.allclose(
            scores,
            repeated_scores,
            rtol=0,
            atol=1e-12,
        ),
    )

    # --------------------------------------------------
    # I. Wykres
    # --------------------------------------------------

    print("\nI. WYKRES")
    print_separator()

    check(
        "Backend Agg aktywny",
        matplotlib.get_backend().lower()
        == "agg",
    )

    check(
        "Plik PNG istnieje",
        output_path.is_file(),
    )

    check(
        "Plik PNG nie jest pusty",
        output_path.is_file()
        and output_path.stat().st_size > 0,
    )

    check(
        "Poprawna sygnatura PNG",
        output_path.is_file()
        and output_path.read_bytes()[:8]
        == b"\x89PNG\r\n\x1a\n",
    )

    check(
        "Brak otwartych figur",
        len(plt.get_fignums()) == 0,
    )

    # --------------------------------------------------
    # J. Test regresyjny
    # --------------------------------------------------

    print("\nJ. TEST REGRESYJNY")
    print_separator()

    # Wyniki zaobserwowane podczas weryfikacji
    # srodowiska z aktualna wersja sklearn.
    expected_scores = np.array([
        29 / 30,
        29 / 30,
        28 / 30,
        29 / 30,
        27 / 30,
    ])

    check(
        "Wyniki zgodne z probna walidacja",
        np.allclose(
            scores,
            expected_scores,
            rtol=0,
            atol=1e-12,
        ),
    )

    check(
        "Mean zgodne z probna walidacja",
        np.isclose(
            statistics["mean"],
            142 / 150,
        ),
    )

    check(
        "Std zgodne z probna walidacja",
        np.isclose(
            statistics["std"],
            0.02666666666666667,
        ),
    )

    # --------------------------------------------------
    # Podsumowanie
    # --------------------------------------------------

    passed = sum(checks.values())
    total = len(checks)
    success = all(checks.values())

    print_header("PODSUMOWANIE TESTOW")

    print(f"Testy: {passed}/{total}")

    print(
        f"Skutecznosc: "
        f"{passed / total:.2%}"
    )

    print(
        "STATUS:",
        "PASS" if success else "FAIL",
    )

    return success


# ==================================================
# 12. PODSUMOWANIE EKSPERYMENTU
# ==================================================

def print_summary(statistics, oof, success):
    """Wyswietla koncowe podsumowanie."""

    print_header("PODSUMOWANIE EKSPERYMENTU")

    print(f"Dataset: {DATASET_NAME}")
    print("Model: RandomForestClassifier")
    print("Walidacja: StratifiedKFold")
    print(f"Liczba foldow: {N_SPLITS}")

    print(
        f"Mean accuracy: "
        f"{statistics['mean']:.4%}"
    )

    print(
        f"Std accuracy: "
        f"{statistics['std'] * 100:.4f} p.p."
    )

    print(
        f"Najlepszy fold: "
        f"{statistics['max']:.4%}"
    )

    print(
        f"Najslabszy fold: "
        f"{statistics['min']:.4%}"
    )

    print(
        f"OOF accuracy: "
        f"{oof['accuracy']:.4%}"
    )

    print(f"Poprawne predykcje: {oof['correct']}")
    print(f"Bledne predykcje: {oof['incorrect']}")

    print(f"\nWykres: {OUTPUT_PATH.name}")

    print(
        "\nWynik cross-validation jest "
        "oszacowaniem skutecznosci modelu "
        "na danych z tego samego rozkladu."
    )

    print(
        "Nie jest gwarancja skutecznosci "
        "na przyszlych danych."
    )

    print_separator()

    print(
        "STATUS KONCOWY:",
        "PASS" if success else "FAIL",
    )


# ==================================================
# 13. MAIN
# ==================================================

def main():
    """Glowna funkcja programu."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)

    data = load_dataset()

    X = data.data
    y = data.target

    validate_dataset(X, y)

    X_original = X.copy()
    y_original = y.copy()

    print_dataset_info(data)
    print_configuration()

    model = create_model()
    cv = create_cv()

    splits = list(cv.split(X, y))

    analysis = analyze_splits(
        X,
        y,
        splits,
    )

    print_split_analysis(analysis)

    manual = run_manual_cv(
        X,
        y,
        model,
        splits,
    )

    reference_scores = run_sklearn_cv(
        X,
        y,
        model,
        splits,
    )

    statistics = calculate_statistics(
        manual["val_scores"]
    )

    print_fold_results(
        manual,
        reference_scores,
    )

    print_statistics(statistics)

    oof = evaluate_oof(y, manual)

    print_oof_results(oof)

    save_boxplot(
        manual["val_scores"],
        statistics,
        OUTPUT_PATH,
    )

    success = run_checks(
        X=X,
        y=y,
        model=model,
        cv=cv,
        splits=splits,
        analysis=analysis,
        manual=manual,
        reference_scores=reference_scores,
        statistics=statistics,
        oof=oof,
        X_original=X_original,
        y_original=y_original,
        output_path=OUTPUT_PATH,
    )

    print_summary(
        statistics,
        oof,
        success,
    )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
