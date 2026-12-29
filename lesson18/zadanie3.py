"""
Lekcja 18 - Zadanie 3
Confusion Matrix.

Dataset:
    sklearn.datasets.load_breast_cancer()

Model:
    RandomForestClassifier

Wymagania:
    - klasyfikacja binarna,
    - confusion matrix,
    - heatmap z adnotacjami,
    - precision, recall, F1.

Dodatkowo:
    - accuracy, specificity, FPR, FNR,
    - ochrona przed Data Leakage,
    - testy poprawnosci,
    - zapis wykresu PNG.

Program przeznaczony do celow edukacyjnych,
nie do diagnostyki medycznej.
"""

import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


# ============================================================
# KONFIGURACJA
# ============================================================

LESSON_NUMBER = 18
TASK_NUMBER = 3
TASK_TITLE = "Confusion Matrix"

DATASET_NAME = "Breast Cancer"

TEST_SIZE = 0.20
RANDOM_STATE = 42

N_ESTIMATORS = 100
TREE_CRITERION = "gini"
N_JOBS = -1

POSITIVE_LABEL = 0
NEGATIVE_LABEL = 1

LABEL_ORDER = [NEGATIVE_LABEL, POSITIVE_LABEL]

CLASS_NAMES = [
    "Benign (1)",
    "Malignant (0)",
]

EXPECTED_SAMPLES = 569
EXPECTED_FEATURES = 30
EXPECTED_CLASSES = 2

EXPECTED_TRAIN = 455
EXPECTED_TEST = 114

FIGURE_SIZE = (10, 8)
DPI = 150
COLORMAP = "Blues"

PLOT_TITLE = "Confusion Matrix - Random Forest"
X_LABEL = "Predicted class"
Y_LABEL = "Actual class"

OUTPUT_FILE = Path(__file__).resolve().with_name(
    "zadanie3.png"
)

TABLE_WIDTH = 100


# ============================================================
# FUNKCJE POMOCNICZE
# ============================================================

def print_section(title):
    """Wyswietla naglowek sekcji."""

    print("\n" + "=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)


def safe_divide(numerator, denominator):
    """Dzielenie z obsluga zerowego mianownika."""

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


# ============================================================
# DATASET
# ============================================================

def load_dataset():
    """Wczytuje oryginalny dataset Breast Cancer."""

    return load_breast_cancer()


def validate_dataset(X, y):
    """Sprawdza integralnosc datasetu."""

    if X.shape != (
        EXPECTED_SAMPLES,
        EXPECTED_FEATURES,
    ):
        raise ValueError("Niepoprawny rozmiar X.")

    if y.shape != (EXPECTED_SAMPLES,):
        raise ValueError("Niepoprawny rozmiar y.")

    if not np.isfinite(X).all():
        raise ValueError("X zawiera NaN lub inf.")

    if not np.array_equal(
        np.unique(y),
        [0, 1],
    ):
        raise ValueError("Niepoprawne etykiety klas.")

    if not np.array_equal(
        np.bincount(y),
        [212, 357],
    ):
        raise ValueError("Niepoprawny rozklad klas.")


def print_dataset_info(data):
    """Wyswietla informacje o datasecie."""

    X = data.data
    y = data.target

    print_section("1. DATASET BREAST CANCER")

    print(f"Dataset:           {DATASET_NAME}")
    print(f"Liczba obserwacji: {len(X)}")
    print(f"Liczba cech:       {X.shape[1]}")
    print(f"Liczba klas:       {len(np.unique(y))}")

    print(f"Rozmiar X:         {X.shape}")
    print(f"Rozmiar y:         {y.shape}")

    print("\nCechy:")

    for i, name in enumerate(
        data.feature_names,
        start=1,
    ):
        print(f"{i:2d}. {name}")

    print("\nRozklad klas:")

    for label, name in enumerate(data.target_names):

        count = int(np.sum(y == label))

        print(
            f"{label}: {name:<12} "
            f"{count:>3} obserwacji "
            f"({count / len(y):.2%})"
        )

    print("\nKlasa pozytywna: 0 - malignant")
    print("Klasa negatywna: 1 - benign")


# ============================================================
# PODZIAL TRAIN / TEST
# ============================================================

def split_dataset(X, y):
    """Wykonuje powtarzalny podzial stratyfikowany."""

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
):
    """Wyswietla informacje o podziale danych."""

    print_section("2. PODZIAL TRAIN / TEST")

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

    for label, name in [
        (0, "Malignant"),
        (1, "Benign"),
    ]:

        train_count = int(
            np.sum(y_train == label)
        )

        test_count = int(
            np.sum(y_test == label)
        )

        print(
            f"{name:<20}"
            f"{train_count:>10}"
            f"{test_count:>10}"
            f"{train_count + test_count:>10}"
        )


# ============================================================
# RANDOM FOREST
# ============================================================

def create_model():
    """Tworzy klasyfikator Random Forest."""

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        criterion=TREE_CRITERION,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


def print_model_configuration():
    """Wyswietla konfiguracje modelu."""

    print_section("3. KONFIGURACJA RANDOM FOREST")

    print("Model: RandomForestClassifier")
    print(f"Liczba drzew: {N_ESTIMATORS}")
    print(f"Criterion: {TREE_CRITERION}")
    print(f"Random state: {RANDOM_STATE}")
    print(f"N jobs: {N_JOBS}")

    print("\nStandaryzacja: NIE")
    print(
        "Random Forest nie wymaga "
        "standaryzacji cech."
    )

    print("\nOchrona przed Data Leakage:")
    print("Model.fit() tylko na danych train.")
    print("Model.predict() na danych test.")


def train_model(model, X_train, y_train):
    """Trenuje model tylko na zbiorze treningowym."""

    model.fit(X_train, y_train)

    return model


# ============================================================
# CONFUSION MATRIX
# ============================================================

def calculate_confusion_matrix(y_true, y_pred):
    """Tworzy macierz w kolejnosci benign, malignant."""

    return confusion_matrix(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
    )


def calculate_metrics(y_true, y_pred):
    """Oblicza metryki klasyfikacji binarnej."""

    cm = calculate_confusion_matrix(
        y_true,
        y_pred,
    )

    tn, fp, fn, tp = (
        int(value)
        for value in cm.ravel()
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=POSITIVE_LABEL,
        zero_division=0,
    )

    specificity = safe_divide(
        tn,
        tn + fp,
    )

    fpr = safe_divide(
        fp,
        fp + tn,
    )

    fnr = safe_divide(
        fn,
        fn + tp,
    )

    return {
        "confusion_matrix": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": specificity,
        "fpr": fpr,
        "fnr": fnr,
        "correct": tn + tp,
        "incorrect": fp + fn,
        "total": int(cm.sum()),
    }


def evaluate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """Wykonuje predykcje i oblicza metryki."""

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    probabilities = model.predict_proba(X_test)

    metrics = calculate_metrics(
        y_test,
        y_pred_test,
    )

    return {
        "model": model,
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
        "probabilities": probabilities,
        "train_accuracy": float(
            accuracy_score(
                y_train,
                y_pred_train,
            )
        ),
        "metrics": metrics,
    }


# ============================================================
# PREZENTACJA WYNIKOW
# ============================================================

def print_training_results(results):
    """Wyswietla wyniki treningu i predykcji."""

    print_section("4. TRENING I EWALUACJA")

    model = results["model"]
    metrics = results["metrics"]

    print(
        f"Liczba wytrenowanych drzew: "
        f"{len(model.estimators_)}"
    )

    print(
        f"Train accuracy: "
        f"{results['train_accuracy']:.2%}"
    )

    print(
        f"Test accuracy:  "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Poprawne predykcje: "
        f"{metrics['correct']}"
    )

    print(
        f"Bledne predykcje:   "
        f"{metrics['incorrect']}"
    )

    print(
        f"Liczba probek:     "
        f"{metrics['total']}"
    )

    gap = (
        results["train_accuracy"]
        - metrics["accuracy"]
    )

    print(
        f"Roznica train/test: "
        f"{gap * 100:.2f} p.p."
    )


def print_confusion_matrix(metrics):
    """Wyswietla macierz pomylek w terminalu."""

    print_section("5. CONFUSION MATRIX")

    cm = metrics["confusion_matrix"]

    print("Wiersze: klasy rzeczywiste.")
    print("Kolumny: klasy przewidziane.")

    print(
        f"\n{'Actual / Predicted':<25}"
        f"{'Benign (1)':>15}"
        f"{'Malignant (0)':>18}"
    )

    print("-" * 58)

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name:<25}"
            f"{cm[i, 0]:>15}"
            f"{cm[i, 1]:>18}"
        )

    print("\nMacierz NumPy:")
    print(cm)

    print("\nInterpretacja:")

    print(
        f"TN = {metrics['tn']:>3} - "
        "poprawnie rozpoznane benign"
    )

    print(
        f"FP = {metrics['fp']:>3} - "
        "benign blednie jako malignant"
    )

    print(
        f"FN = {metrics['fn']:>3} - "
        "malignant blednie jako benign"
    )

    print(
        f"TP = {metrics['tp']:>3} - "
        "poprawnie rozpoznane malignant"
    )


def print_metrics(metrics):
    """Wyswietla metryki w formie tabeli."""

    print_section("6. METRYKI KLASYFIKACJI")

    descriptions = [
        (
            "Accuracy",
            "accuracy",
            "Ogolna skutecznosc",
        ),
        (
            "Precision",
            "precision",
            "Precyzja klasy pozytywnej",
        ),
        (
            "Recall",
            "recall",
            "Czulosc klasy pozytywnej",
        ),
        (
            "F1-score",
            "f1",
            "Srednia harmoniczna",
        ),
        (
            "Specificity",
            "specificity",
            "Swoistosc",
        ),
        (
            "FPR",
            "fpr",
            "False Positive Rate",
        ),
        (
            "FNR",
            "fnr",
            "False Negative Rate",
        ),
    ]

    print(
        f"{'Metryka':<18}"
        f"{'Wartosc':>12}"
        f"{'Procent':>12}"
        f"  Opis"
    )

    print("-" * 85)

    for name, key, description in descriptions:

        value = metrics[key]

        print(
            f"{name:<18}"
            f"{value:>12.6f}"
            f"{value:>12.2%}"
            f"  {description}"
        )

    print("\nKlasa pozytywna: malignant (0).")


def print_classification_report(
    y_true,
    y_pred,
):
    """Wyswietla raport dla obu klas."""

    print_section("7. CLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABEL_ORDER,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )


# ============================================================
# WIZUALIZACJA
# ============================================================

def create_annotations(cm):
    """Tworzy adnotacje TN, FP, FN, TP."""

    return np.array([
        [
            f"TN\n{cm[0, 0]}",
            f"FP\n{cm[0, 1]}",
        ],
        [
            f"FN\n{cm[1, 0]}",
            f"TP\n{cm[1, 1]}",
        ],
    ])


def create_heatmap(metrics):
    """Tworzy heatmape macierzy pomylek."""

    cm = metrics["confusion_matrix"]

    annotations = create_annotations(cm)

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    # Lokalna obsluga ostrzezenia kompatybilnosci
    # Seaborn i nowszych wersji Matplotlib.
    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message=(
                r"The get_cmap function was deprecated.*"
            ),
            category=matplotlib.MatplotlibDeprecationWarning,
            module=r"seaborn(\..*)?",
        )

        sns.heatmap(
            cm,
            annot=annotations,
            fmt="",
            cmap=COLORMAP,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=1.5,
            linecolor="white",
            square=True,
            cbar=True,
            vmin=0,
            annot_kws={
                "fontsize": 17,
                "fontweight": "bold",
            },
            cbar_kws={
                "label": "Number of observations",
            },
            ax=ax,
        )

    ax.set_title(
        PLOT_TITLE,
        fontsize=17,
        fontweight="bold",
        pad=20,
    )

    ax.set_xlabel(
        X_LABEL,
        fontsize=13,
        labelpad=12,
    )

    ax.set_ylabel(
        Y_LABEL,
        fontsize=13,
        labelpad=12,
    )

    ax.tick_params(
        axis="both",
        labelsize=11,
    )

    ax.set_yticklabels(
        CLASS_NAMES,
        rotation=0,
    )

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=0,
    )

    metrics_text = (
        f"Accuracy: {metrics['accuracy']:.2%}  |  "
        f"Precision: {metrics['precision']:.2%}\n"
        f"Recall: {metrics['recall']:.2%}  |  "
        f"F1-score: {metrics['f1']:.2%}\n"
        "Positive class: Malignant (0)"
    )

    fig.text(
        0.5,
        0.035,
        metrics_text,
        ha="center",
        va="bottom",
        fontsize=11,
        linespacing=1.6,
    )

    fig.tight_layout(
        rect=(0, 0.14, 1, 1)
    )

    return fig, ax


def save_heatmap(fig, output_file=OUTPUT_FILE):
    """Zapisuje wykres PNG."""

    output_file = Path(output_file)

    fig.savefig(
        output_file,
        dpi=DPI,
        facecolor="white",
        format="png",
    )

    return output_file


def print_plot_info(output_file):
    """Wyswietla informacje o zapisanym wykresie."""

    print_section("8. WIZUALIZACJA")

    print(f"Plik: {output_file.name}")
    print(f"Sciezka: {output_file}")
    print(f"Colormap: {COLORMAP}")
    print(f"Rozmiar figury: {FIGURE_SIZE}")
    print(f"DPI: {DPI}")

    print(
        f"Rozmiar pliku: "
        f"{output_file.stat().st_size:,} bajtow"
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
    fig,
    ax,
    output_file,
):
    """Weryfikuje model, metryki i wizualizacje."""

    model = results["model"]
    metrics = results["metrics"]

    pred_train = results["y_pred_train"]
    pred_test = results["y_pred_test"]

    probabilities = results["probabilities"]

    cm = metrics["confusion_matrix"]

    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    checks = {
        # Podzial danych
        "455 obserwacji treningowych":
            X_train.shape == (455, 30),

        "114 obserwacji testowych":
            X_test.shape == (114, 30),

        "Poprawny rozmiar y_train":
            y_train.shape == (455,),

        "Poprawny rozmiar y_test":
            y_test.shape == (114,),

        "Podzial obejmuje 569 obserwacji":
            len(X_train) + len(X_test) == 569,

        "Dwie klasy w train":
            np.array_equal(
                np.unique(y_train),
                [0, 1],
            ),

        "Dwie klasy w test":
            np.array_equal(
                np.unique(y_test),
                [0, 1],
            ),

        "Zachowany rozklad klas":
            np.array_equal(
                np.bincount(y_train)
                + np.bincount(y_test),
                [212, 357],
            ),

        # Model
        "Poprawny typ Random Forest":
            isinstance(
                model,
                RandomForestClassifier,
            ),

        "Poprawna liczba estymatorow":
            model.n_estimators == 100,

        "100 wytrenowanych drzew":
            len(model.estimators_) == 100,

        "Poprawny random state":
            model.random_state == 42,

        "Poprawny criterion":
            model.criterion == "gini",

        "Model rozpoznaje 30 cech":
            model.n_features_in_ == 30,

        "Poprawne klasy modelu":
            np.array_equal(
                model.classes_,
                [0, 1],
            ),

        # Predykcje
        "455 predykcji treningowych":
            pred_train.shape == (455,),

        "114 predykcji testowych":
            pred_test.shape == (114,),

        "Poprawne etykiety train":
            np.isin(
                pred_train,
                [0, 1],
            ).all(),

        "Poprawne etykiety test":
            np.isin(
                pred_test,
                [0, 1],
            ).all(),

        "Poprawny rozmiar prawdopodobienstw":
            probabilities.shape == (114, 2),

        "Prawdopodobienstwa skonczone":
            np.isfinite(probabilities).all(),

        "Prawdopodobienstwa w zakresie 0-1":
            np.all(probabilities >= 0)
            and np.all(probabilities <= 1),

        "Suma prawdopodobienstw rowna jeden":
            np.allclose(
                probabilities.sum(axis=1),
                1,
            ),

        "Predykcje zgodne z argmax":
            np.array_equal(
                pred_test,
                model.classes_[
                    probabilities.argmax(axis=1)
                ],
            ),

        # Confusion matrix
        "Macierz ma rozmiar 2x2":
            cm.shape == (2, 2),

        "Macierz zawiera liczby calkowite":
            np.issubdtype(
                cm.dtype,
                np.integer,
            ),

        "Macierz bez wartosci ujemnych":
            np.all(cm >= 0),

        "Macierz obejmuje 114 probek":
            cm.sum() == 114,

        "TN zgodne z obliczeniem recznym":
            tn == np.sum(
                (y_test == NEGATIVE_LABEL)
                & (pred_test == NEGATIVE_LABEL)
            ),

        "FP zgodne z obliczeniem recznym":
            fp == np.sum(
                (y_test == NEGATIVE_LABEL)
                & (pred_test == POSITIVE_LABEL)
            ),

        "FN zgodne z obliczeniem recznym":
            fn == np.sum(
                (y_test == POSITIVE_LABEL)
                & (pred_test == NEGATIVE_LABEL)
            ),

        "TP zgodne z obliczeniem recznym":
            tp == np.sum(
                (y_test == POSITIVE_LABEL)
                & (pred_test == POSITIVE_LABEL)
            ),

        "Suma TN FP FN TP rowna 114":
            tn + fp + fn + tp == 114,

        "Poprawne predykcje zgodne z przekatna":
            metrics["correct"] == np.trace(cm),

        "Bledne predykcje zgodne z FP i FN":
            metrics["incorrect"] == fp + fn,

        "Poprawna liczba wszystkich predykcji":
            metrics["total"] == 114,

        # Metryki
        "Accuracy zgodne z obliczeniem recznym":
            np.isclose(
                metrics["accuracy"],
                safe_divide(
                    tp + tn,
                    tp + tn + fp + fn,
                ),
            ),

        "Accuracy zgodne z model.score":
            np.isclose(
                metrics["accuracy"],
                model.score(X_test, y_test),
            ),

        "Train accuracy zgodne z model.score":
            np.isclose(
                results["train_accuracy"],
                model.score(X_train, y_train),
            ),

        "Precision zgodne z obliczeniem recznym":
            np.isclose(
                metrics["precision"],
                safe_divide(tp, tp + fp),
            ),

        "Recall zgodne z obliczeniem recznym":
            np.isclose(
                metrics["recall"],
                safe_divide(tp, tp + fn),
            ),

        "F1 zgodne z obliczeniem recznym":
            np.isclose(
                metrics["f1"],
                safe_divide(
                    2 * tp,
                    2 * tp + fp + fn,
                ),
            ),

        "Specificity zgodne z obliczeniem recznym":
            np.isclose(
                metrics["specificity"],
                safe_divide(tn, tn + fp),
            ),

        "FPR zgodne z obliczeniem recznym":
            np.isclose(
                metrics["fpr"],
                safe_divide(fp, fp + tn),
            ),

        "FNR zgodne z obliczeniem recznym":
            np.isclose(
                metrics["fnr"],
                safe_divide(fn, fn + tp),
            ),

        "Recall + FNR rowne jeden":
            np.isclose(
                metrics["recall"]
                + metrics["fnr"],
                1,
            ),

        "Specificity + FPR rowne jeden":
            np.isclose(
                metrics["specificity"]
                + metrics["fpr"],
                1,
            ),

        "Wszystkie metryki w zakresie 0-1":
            all(
                0 <= metrics[key] <= 1
                for key in [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "specificity",
                    "fpr",
                    "fnr",
                ]
            ),

        # Wizualizacja
        "Poprawny rozmiar figury":
            np.allclose(
                fig.get_size_inches(),
                FIGURE_SIZE,
            ),

        "Poprawne DPI":
            fig.dpi == DPI,

        "Poprawny tytul wykresu":
            ax.get_title() == PLOT_TITLE,

        "Poprawna etykieta osi X":
            ax.get_xlabel() == X_LABEL,

        "Poprawna etykieta osi Y":
            ax.get_ylabel() == Y_LABEL,

        "Poprawne klasy osi X":
            [
                tick.get_text()
                for tick in ax.get_xticklabels()
            ] == CLASS_NAMES,

        "Poprawne klasy osi Y":
            [
                tick.get_text()
                for tick in ax.get_yticklabels()
            ] == CLASS_NAMES,

        "Cztery adnotacje heatmapy":
            len(ax.texts) == 4,

        "Adnotacje zgodne z macierza":
            [
                text.get_text()
                for text in ax.texts
            ] == create_annotations(cm).ravel().tolist(),

        "Heatmapa zawiera dane":
            len(ax.collections) >= 1,

        "Dane heatmapy zgodne z macierza":
            np.array_equal(
                np.asarray(
                    ax.collections[0].get_array()
                ).reshape(2, 2),
                cm,
            ),

        "Wykres zawiera colorbar":
            len(fig.axes) == 2,

        # Plik wynikowy
        "Plik PNG istnieje":
            output_file.is_file(),

        "Plik PNG nie jest pusty":
            output_file.is_file()
            and output_file.stat().st_size > 0,

        "Poprawne rozszerzenie PNG":
            output_file.suffix == ".png",

        "Poprawna sygnatura PNG":
            output_file.is_file()
            and output_file.read_bytes()[:8]
            == b"\x89PNG\r\n\x1a\n",
    }

    print_section("9. TESTY POPRAWNOSCI")

    for i, (name, result) in enumerate(
        checks.items(),
        start=1,
    ):

        print(
            f"{i:02d}. {name:<80} "
            f"{'PASS' if result else 'FAIL'}"
        )

    passed = sum(
        bool(result)
        for result in checks.values()
    )

    total = len(checks)
    success = passed == total

    print("-" * TABLE_WIDTH)

    print(f"Testy: {passed}/{total}")

    print(
        f"Skutecznosc testow: "
        f"{passed / total:.2%}"
    )

    print(
        "STATUS:",
        "PASS" if success else "FAIL",
    )

    return success


# ============================================================
# PODSUMOWANIE
# ============================================================

def print_summary(results, output_file, success):
    """Wyswietla podsumowanie zadania."""

    metrics = results["metrics"]

    print_section("PODSUMOWANIE ZADANIA")

    print(f"Dataset: {DATASET_NAME}")
    print("Model: RandomForestClassifier")

    print(f"Liczba drzew: {N_ESTIMATORS}")

    print(
        f"Accuracy:    "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Precision:   "
        f"{metrics['precision']:.2%}"
    )

    print(
        f"Recall:      "
        f"{metrics['recall']:.2%}"
    )

    print(
        f"F1-score:    "
        f"{metrics['f1']:.2%}"
    )

    print(
        f"Specificity: "
        f"{metrics['specificity']:.2%}"
    )

    print(
        f"\nTN={metrics['tn']}, "
        f"FP={metrics['fp']}, "
        f"FN={metrics['fn']}, "
        f"TP={metrics['tp']}"
    )

    print(f"\nWizualizacja: {output_file.name}")

    print(
        "\nModel przeznaczony wylacznie "
        "do celow edukacyjnych."
    )

    print(
        "STATUS KONCOWY:",
        "PASS" if success else "FAIL",
    )


# ============================================================
# MAIN
# ============================================================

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

    print_dataset_info(data)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print_split_info(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print_model_configuration()

    model = create_model()

    train_model(
        model,
        X_train,
        y_train,
    )

    results = evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    metrics = results["metrics"]

    print_training_results(results)

    print_confusion_matrix(metrics)

    print_metrics(metrics)

    print_classification_report(
        y_test,
        results["y_pred_test"],
    )

    fig, ax = create_heatmap(metrics)

    try:

        output_file = save_heatmap(fig)

        print_plot_info(output_file)

        success = run_checks(
            X_train,
            X_test,
            y_train,
            y_test,
            results,
            fig,
            ax,
            output_file,
        )

    finally:
        plt.close(fig)

    print_summary(
        results,
        output_file,
        success,
    )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
