"""
Lekcja 18 - Zadanie 4
Regresja liniowa.

Dataset:
    sklearn.datasets.fetch_california_housing()

Model:
    LinearRegression

Wymagania:
    - standaryzacja cech,
    - obliczenie RMSE i R2,
    - scatter plot: predicted vs actual.

Dodatkowo:
    - Pipeline i ochrona przed Data Leakage,
    - MAE i MSE,
    - analiza wspolczynnikow regresji,
    - porownanie z modelem bazowym,
    - testy poprawnosci,
    - zapis wykresu PNG.

Wartosci zmiennej docelowej wyrazone sa
w jednostkach 100000 USD.
"""


from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
)


# ============================================================
# KONFIGURACJA
# ============================================================

LESSON_NUMBER = 18
TASK_NUMBER = 4
TASK_TITLE = "Regresja liniowa"

DATASET_NAME = "California Housing"

TEST_SIZE = 0.20
RANDOM_STATE = 42

FIT_INTERCEPT = True

EXPECTED_SAMPLES = 20640
EXPECTED_FEATURES = 8

EXPECTED_TRAIN = 16512
EXPECTED_TEST = 4128

TARGET_NAME = "MedHouseVal"

TARGET_MULTIPLIER = 100000

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

FIGURE_SIZE = (10, 8)
DPI = 150

SCATTER_COLOR = "royalblue"
SCATTER_ALPHA = 0.30
SCATTER_SIZE = 15

REFERENCE_COLOR = "red"
REFERENCE_LINESTYLE = "--"

PLOT_TITLE = "Linear Regression - Predicted vs Actual"

X_LABEL = "Actual values (100,000 USD)"
Y_LABEL = "Predicted values (100,000 USD)"

OUTPUT_FILE = Path(__file__).resolve().with_name(
    "zadanie4.png"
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


def to_usd(value):
    """Przelicza jednostki datasetu na USD."""

    return value * TARGET_MULTIPLIER


# ============================================================
# DATASET
# ============================================================

def load_dataset():
    """Wczytuje oryginalny dataset California Housing."""

    return fetch_california_housing()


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

    if not np.isfinite(y).all():
        raise ValueError("y zawiera NaN lub inf.")

    if not np.all(y > 0):
        raise ValueError(
            "Zmienna docelowa musi byc dodatnia."
        )

    if np.var(y) <= 0:
        raise ValueError(
            "Zmienna docelowa ma zerowa wariancje."
        )


def print_dataset_info(data):
    """Wyswietla informacje o datasecie."""

    X = data.data
    y = data.target

    print_section("1. DATASET CALIFORNIA HOUSING")

    print(f"Dataset:           {DATASET_NAME}")
    print(f"Liczba obserwacji: {len(X)}")
    print(f"Liczba cech:       {X.shape[1]}")

    print(f"Rozmiar X:         {X.shape}")
    print(f"Rozmiar y:         {y.shape}")

    print(f"\nZmienna docelowa: {TARGET_NAME}")
    print("Jednostka: 100000 USD")

    print("\nCechy:")

    for i, name in enumerate(
        data.feature_names,
        start=1,
    ):
        print(f"{i:2d}. {name}")

    statistics = {
        "Minimum": np.min(y),
        "Maksimum": np.max(y),
        "Srednia": np.mean(y),
        "Mediana": np.median(y),
        "Odch. standardowe": np.std(y),
    }

    print("\nSTATYSTYKI ZMIENNEJ DOCELOWEJ")

    print(
        f"{'Statystyka':<25}"
        f"{'Wartosc':>15}"
        f"{'USD':>20}"
    )

    print("-" * 60)

    for name, value in statistics.items():

        print(
            f"{name:<25}"
            f"{value:>15.6f}"
            f"{to_usd(value):>20,.2f}"
        )

    print(
        "\nDane historyczne. "
        "Nie reprezentuja aktualnych cen."
    )

    print(
        "Zmienna docelowa jest ograniczona "
        "od gory."
    )


# ============================================================
# PODZIAL TRAIN / TEST
# ============================================================

def split_dataset(X, y):
    """Wykonuje powtarzalny podzial train/test."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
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
    print("Shuffle: True")
    print("Stratify: None")

    print(f"\nX_train: {X_train.shape}")
    print(f"X_test:  {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test:  {y_test.shape}")

    print("\nStatystyki zmiennej docelowej:")

    print(
        f"{'Statystyka':<25}"
        f"{'Train':>15}"
        f"{'Test':>15}"
    )

    print("-" * 55)

    for name, function in [
        ("Minimum", np.min),
        ("Maksimum", np.max),
        ("Srednia", np.mean),
        ("Mediana", np.median),
        ("Odch. standardowe", np.std),
    ]:

        print(
            f"{name:<25}"
            f"{function(y_train):>15.6f}"
            f"{function(y_test):>15.6f}"
        )


# ============================================================
# MODEL I PIPELINE
# ============================================================

def create_model():
    """Tworzy Pipeline ze standaryzacja i regresja."""

    return Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "model",
            LinearRegression(
                fit_intercept=FIT_INTERCEPT,
            ),
        ),
    ])


def print_model_configuration():
    """Wyswietla konfiguracje modelu."""

    print_section("3. KONFIGURACJA MODELU")

    print("Model: LinearRegression")
    print(f"Fit intercept: {FIT_INTERCEPT}")

    print("\nPipeline:")
    print("1. StandardScaler")
    print("2. LinearRegression")

    print("\nOchrona przed Data Leakage:")

    print(
        "StandardScaler.fit() "
        "tylko na danych train."
    )

    print(
        "LinearRegression.fit() "
        "tylko na danych train."
    )

    print(
        "Dane testowe sa transformowane "
        "przez dopasowany scaler."
    )

    print(
        "Zmienna docelowa nie jest "
        "standaryzowana."
    )


def train_model(model, X_train, y_train):
    """Trenuje Pipeline tylko na danych train."""

    model.fit(X_train, y_train)

    return model


# ============================================================
# STANDARYZACJA
# ============================================================

def print_scaler_info(model, X_train, X_test):
    """Wyswietla parametry standaryzacji."""

    print_section("4. STANDARYZACJA CECH")

    scaler = model.named_steps["scaler"]

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(
        f"Liczba obserwacji uzytych przez scaler: "
        f"{scaler.n_samples_seen_}"
    )

    print("\nPARAMETRY SCALERA")

    print(
        f"{'Cecha':<15}"
        f"{'Srednia train':>20}"
        f"{'Skala train':>20}"
        f"{'Wariancja train':>22}"
    )

    print("-" * 77)

    for i, name in enumerate(FEATURE_NAMES):

        print(
            f"{name:<15}"
            f"{scaler.mean_[i]:>20.6f}"
            f"{scaler.scale_[i]:>20.6f}"
            f"{scaler.var_[i]:>22.6f}"
        )

    print("\nDANE PO STANDARYZACJI")

    print(
        f"{'Cecha':<15}"
        f"{'Train mean':>15}"
        f"{'Train std':>15}"
        f"{'Test mean':>15}"
        f"{'Test std':>15}"
    )

    print("-" * 75)

    for i, name in enumerate(FEATURE_NAMES):

        print(
            f"{name:<15}"
            f"{X_train_scaled[:, i].mean():>15.6f}"
            f"{X_train_scaled[:, i].std():>15.6f}"
            f"{X_test_scaled[:, i].mean():>15.6f}"
            f"{X_test_scaled[:, i].std():>15.6f}"
        )

    print(
        "\nTrain: srednia okolo 0, "
        "odchylenie standardowe okolo 1."
    )

    print(
        "Test: srednia i odchylenie "
        "nie musza wynosic 0 i 1."
    )


# ============================================================
# METRYKI REGRESJI
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Oblicza metryki regresji."""

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    mse = mean_squared_error(
        y_true,
        y_pred,
    )

    rmse = root_mean_squared_error(
        y_true,
        y_pred,
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2),
        "mae_usd": float(to_usd(mae)),
        "rmse_usd": float(to_usd(rmse)),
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

    train_metrics = calculate_metrics(
        y_train,
        y_pred_train,
    )

    test_metrics = calculate_metrics(
        y_test,
        y_pred_test,
    )

    residuals = y_test - y_pred_test

    # Model bazowy przewiduje srednia
    # wylacznie ze zbioru treningowego.

    baseline_value = float(np.mean(y_train))

    baseline_predictions = np.full(
        y_test.shape,
        baseline_value,
        dtype=float,
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
    )

    return {
        "model": model,
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "residuals": residuals,
        "baseline_value": baseline_value,
        "baseline_predictions": baseline_predictions,
        "baseline_metrics": baseline_metrics,
    }


# ============================================================
# WSPOLCZYNNIKI REGRESJI
# ============================================================

def print_coefficients(model):
    """Wyswietla wspolczynniki regresji."""

    print_section("5. WSPOLCZYNNIKI REGRESJI")

    regression = model.named_steps["model"]

    coefficients = regression.coef_

    print(
        f"Intercept: {regression.intercept_:.8f}"
    )

    print(
        f"Liczba wspolczynnikow: "
        f"{len(coefficients)}"
    )

    print(
        f"Rzad macierzy: {regression.rank_}"
    )

    print("\nWSPOLCZYNNIKI DLA CECH STANDARYZOWANYCH")

    print(
        f"{'Cecha':<20}"
        f"{'Wspolczynnik':>20}"
        f"{'Kierunek':>15}"
    )

    print("-" * 55)

    for name, coefficient in zip(
        FEATURE_NAMES,
        coefficients,
    ):

        if coefficient > 0:
            direction = "Dodatni"

        elif coefficient < 0:
            direction = "Ujemny"

        else:
            direction = "Zerowy"

        print(
            f"{name:<20}"
            f"{coefficient:>20.8f}"
            f"{direction:>15}"
        )

    print(
        "\nWspolczynniki opisuja zaleznosci "
        "w modelu, a nie zwiazki przyczynowe."
    )


# ============================================================
# PREZENTACJA WYNIKOW
# ============================================================

def print_metrics(results):
    """Wyswietla metryki train i test."""

    print_section("6. METRYKI REGRESJI")

    train = results["train_metrics"]
    test = results["test_metrics"]

    print(
        f"{'Metryka':<20}"
        f"{'Train':>18}"
        f"{'Test':>18}"
    )

    print("-" * 56)

    for label, key in [
        ("MAE", "mae"),
        ("MSE", "mse"),
        ("RMSE", "rmse"),
        ("R2", "r2"),
    ]:

        print(
            f"{label:<20}"
            f"{train[key]:>18.8f}"
            f"{test[key]:>18.8f}"
        )

    print("\nBLEDY W USD")

    print(
        f"{'MAE':<20}"
        f"{train['mae_usd']:>18,.2f}"
        f"{test['mae_usd']:>18,.2f}"
    )

    print(
        f"{'RMSE':<20}"
        f"{train['rmse_usd']:>18,.2f}"
        f"{test['rmse_usd']:>18,.2f}"
    )

    print(
        f"\nRoznica R2 train/test: "
        f"{train['r2'] - test['r2']:.6f}"
    )

    print("\nINTERPRETACJA")

    print(
        f"RMSE test: {test['rmse']:.6f}, "
        f"czyli {test['rmse_usd']:,.2f} USD."
    )

    if test["r2"] >= 0:

        print(
            f"Model wyjasnia "
            f"{test['r2']:.2%} "
            "zmiennosci zbioru testowego "
            "w sensie metryki R2."
        )

    else:

        print(
            "Ujemne R2: model jest gorszy "
            "od predykcji sredniej "
            "zbioru testowego."
        )

    print(
        "RMSE nie jest maksymalnym "
        "ani srednim bezwzglednym bledem."
    )


def print_baseline_comparison(results):
    """Porownuje regresje z modelem bazowym."""

    print_section("7. POROWNANIE Z MODELEM BAZOWYM")

    baseline = results["baseline_metrics"]
    test = results["test_metrics"]

    print(
        f"Predykcja modelu bazowego: "
        f"{results['baseline_value']:.6f}"
    )

    print(
        "Model bazowy zawsze przewiduje "
        "srednia ze zbioru treningowego."
    )

    print(
        f"\n{'Metryka':<15}"
        f"{'Baseline':>18}"
        f"{'LinearRegression':>22}"
    )

    print("-" * 55)

    for label, key in [
        ("MAE", "mae"),
        ("MSE", "mse"),
        ("RMSE", "rmse"),
        ("R2", "r2"),
    ]:

        print(
            f"{label:<15}"
            f"{baseline[key]:>18.8f}"
            f"{test[key]:>22.8f}"
        )

    improvement = (
        1 - test["rmse"] / baseline["rmse"]
    )

    print(
        f"\nRedukcja RMSE wzgledem baseline: "
        f"{improvement:.2%}"
    )


def print_prediction_info(y_test, results):
    """Wyswietla przykladowe predykcje."""

    print_section("8. PREDYKCJE I RESZTY")

    predictions = results["y_pred_test"]
    residuals = results["residuals"]

    print(
        f"{'Nr':>5}"
        f"{'Actual':>15}"
        f"{'Predicted':>15}"
        f"{'Residual':>15}"
        f"{'Abs error USD':>20}"
    )

    print("-" * 70)

    for i in range(min(15, len(y_test))):

        print(
            f"{i + 1:>5}"
            f"{y_test[i]:>15.6f}"
            f"{predictions[i]:>15.6f}"
            f"{residuals[i]:>15.6f}"
            f"{to_usd(abs(residuals[i])):>20,.2f}"
        )

    print("\nSTATYSTYKI RESZT")

    print(f"Minimum:  {residuals.min():.6f}")
    print(f"Maksimum: {residuals.max():.6f}")
    print(f"Srednia:  {residuals.mean():.6f}")
    print(f"Mediana:  {np.median(residuals):.6f}")
    print(f"Std:      {residuals.std():.6f}")

    print(
        f"\nLiczba predykcji ujemnych: "
        f"{np.sum(predictions < 0)}"
    )

    print(
        f"Liczba predykcji ponad maksimum y_test: "
        f"{np.sum(predictions > y_test.max())}"
    )

    print(
        "Regresja liniowa nie ogranicza "
        "automatycznie zakresu predykcji."
    )

    print(
        "Predykcje nie sa przycinane, "
        "aby zachowac rzeczywisty wynik modelu."
    )


# ============================================================
# WIZUALIZACJA
# ============================================================

def calculate_plot_limits(y_true, y_pred):
    """Wyznacza wspolne granice obu osi."""

    lower = float(
        min(
            np.min(y_true),
            np.min(y_pred),
        )
    )

    upper = float(
        max(
            np.max(y_true),
            np.max(y_pred),
        )
    )

    span = upper - lower

    padding = 0.05 * span if span > 0 else 0.5

    return lower - padding, upper + padding


def create_scatter_plot(y_true, y_pred, metrics):
    """Tworzy scatter plot predicted vs actual."""

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    ax.scatter(
        y_true,
        y_pred,
        color=SCATTER_COLOR,
        alpha=SCATTER_ALPHA,
        s=SCATTER_SIZE,
        edgecolors="none",
        label="Test predictions",
    )

    lower, upper = calculate_plot_limits(
        y_true,
        y_pred,
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        color=REFERENCE_COLOR,
        linestyle=REFERENCE_LINESTYLE,
        linewidth=2,
        label="Perfect prediction (y = x)",
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set_title(
        PLOT_TITLE,
        fontsize=16,
        fontweight="bold",
        pad=18,
    )

    ax.set_xlabel(
        X_LABEL,
        fontsize=12,
        labelpad=10,
    )

    ax.set_ylabel(
        Y_LABEL,
        fontsize=12,
        labelpad=10,
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper left",
        fontsize=10,
    )

    metrics_text = (
        f"RMSE: {metrics['rmse']:.4f}  |  "
        f"R\u00b2: {metrics['r2']:.4f}\n"
        f"RMSE: {metrics['rmse_usd']:,.2f} USD  |  "
        f"MAE: {metrics['mae_usd']:,.2f} USD\n"
        f"Test observations: {len(y_true):,}"
    )

    fig.text(
        0.5,
        0.025,
        metrics_text,
        ha="center",
        va="bottom",
        fontsize=11,
        linespacing=1.5,
    )

    fig.tight_layout(
        rect=(0, 0.13, 1, 1)
    )

    return fig, ax


def save_plot(fig, output_file=OUTPUT_FILE):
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

    print_section("9. WIZUALIZACJA")

    print(f"Plik: {output_file.name}")
    print(f"Sciezka: {output_file}")

    print(f"Rozmiar figury: {FIGURE_SIZE}")
    print(f"DPI: {DPI}")

    print(
        f"Rozmiar pliku: "
        f"{output_file.stat().st_size:,} bajtow"
    )

    print("Os X: wartosci rzeczywiste.")
    print("Os Y: wartosci przewidywane.")
    print("Linia referencyjna: y = x.")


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

    scaler = model.named_steps["scaler"]
    regression = model.named_steps["model"]

    pred_train = results["y_pred_train"]
    pred_test = results["y_pred_test"]

    train = results["train_metrics"]
    test = results["test_metrics"]

    baseline = results["baseline_metrics"]

    residuals = results["residuals"]

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    checks = {
        # Podzial danych

        "16512 obserwacji treningowych":
            X_train.shape == (16512, 8),

        "4128 obserwacji testowych":
            X_test.shape == (4128, 8),

        "Poprawny rozmiar y_train":
            y_train.shape == (16512,),

        "Poprawny rozmiar y_test":
            y_test.shape == (4128,),

        "Podzial obejmuje 20640 obserwacji":
            len(X_train) + len(X_test) == 20640,

        "X_train bez NaN i inf":
            np.isfinite(X_train).all(),

        "X_test bez NaN i inf":
            np.isfinite(X_test).all(),

        "y_train bez NaN i inf":
            np.isfinite(y_train).all(),

        "y_test bez NaN i inf":
            np.isfinite(y_test).all(),

        # Pipeline i konfiguracja

        "Poprawny typ Pipeline":
            isinstance(model, Pipeline),

        "Pipeline ma dwa etapy":
            len(model.steps) == 2,

        "Poprawna kolejnosc etapow":
            list(model.named_steps)
            == ["scaler", "model"],

        "Poprawny typ StandardScaler":
            isinstance(scaler, StandardScaler),

        "Poprawny typ LinearRegression":
            isinstance(regression, LinearRegression),

        "Fit intercept aktywny":
            regression.fit_intercept is True,

        "Scaler rozpoznaje 8 cech":
            scaler.n_features_in_ == 8,

        "Model rozpoznaje 8 cech":
            regression.n_features_in_ == 8,

        # Standaryzacja i Data Leakage

        "Scaler dopasowany na 16512 obserwacjach":
            scaler.n_samples_seen_ == 16512,

        "Scaler mean zgodne z train":
            np.allclose(
                scaler.mean_,
                X_train.mean(axis=0),
            ),

        "Scaler var zgodne z train":
            np.allclose(
                scaler.var_,
                X_train.var(axis=0),
            ),

        "Scaler scale zgodne z train":
            np.allclose(
                scaler.scale_,
                X_train.std(axis=0),
            ),

        "Train po standaryzacji ma poprawny rozmiar":
            X_train_scaled.shape == (16512, 8),

        "Test po standaryzacji ma poprawny rozmiar":
            X_test_scaled.shape == (4128, 8),

        "Srednie train po standaryzacji rowne zero":
            np.allclose(
                X_train_scaled.mean(axis=0),
                0,
                atol=1e-10,
            ),

        "Odchylenia train po standaryzacji rowne jeden":
            np.allclose(
                X_train_scaled.std(axis=0),
                1,
                atol=1e-10,
            ),

        "Transformacja test zgodna z parametrami train":
            np.allclose(
                X_test_scaled,
                (X_test - scaler.mean_)
                / scaler.scale_,
            ),

        "Odwrotna transformacja train":
            np.allclose(
                scaler.inverse_transform(
                    X_train_scaled
                ),
                X_train,
            ),

        "Odwrotna transformacja test":
            np.allclose(
                scaler.inverse_transform(
                    X_test_scaled
                ),
                X_test,
            ),

        "Standaryzacja train bez NaN i inf":
            np.isfinite(X_train_scaled).all(),

        "Standaryzacja test bez NaN i inf":
            np.isfinite(X_test_scaled).all(),

        # Wspolczynniki modelu

        "Osiem wspolczynnikow regresji":
            regression.coef_.shape == (8,),

        "Wspolczynniki skonczone":
            np.isfinite(regression.coef_).all(),

        "Intercept skonczony":
            np.isfinite(regression.intercept_),

        "Intercept zgodny ze srednia y_train":
            np.isclose(
                regression.intercept_,
                y_train.mean(),
            ),

        "Pelny rzad macierzy":
            regression.rank_ == 8,

        # Predykcje

        "16512 predykcji treningowych":
            pred_train.shape == (16512,),

        "4128 predykcji testowych":
            pred_test.shape == (4128,),

        "Predykcje train skonczone":
            np.isfinite(pred_train).all(),

        "Predykcje test skonczone":
            np.isfinite(pred_test).all(),

        "Predykcje train zgodne z rownaniem regresji":
            np.allclose(
                pred_train,
                X_train_scaled @ regression.coef_
                + regression.intercept_,
            ),

        "Predykcje test zgodne z rownaniem regresji":
            np.allclose(
                pred_test,
                X_test_scaled @ regression.coef_
                + regression.intercept_,
            ),

        # Reszty

        "Poprawny rozmiar reszt":
            residuals.shape == (4128,),

        "Reszty zgodne z obliczeniem recznym":
            np.allclose(
                residuals,
                y_test - pred_test,
            ),

        "Reszty skonczone":
            np.isfinite(residuals).all(),

        "Srednia reszt treningowych bliska zero":
            np.isclose(
                np.mean(y_train - pred_train),
                0,
                atol=1e-10,
            ),

        # Metryki testowe

        "MAE zgodne z obliczeniem recznym":
            np.isclose(
                test["mae"],
                np.mean(np.abs(residuals)),
            ),

        "MSE zgodne z obliczeniem recznym":
            np.isclose(
                test["mse"],
                np.mean(residuals ** 2),
            ),

        "RMSE zgodne z obliczeniem recznym":
            np.isclose(
                test["rmse"],
                np.sqrt(
                    np.mean(residuals ** 2)
                ),
            ),

        "RMSE rowne pierwiastkowi MSE":
            np.isclose(
                test["rmse"],
                np.sqrt(test["mse"]),
            ),

        "R2 zgodne z obliczeniem recznym":
            np.isclose(
                test["r2"],
                1 - (
                    np.sum(residuals ** 2)
                    / np.sum(
                        (y_test - y_test.mean()) ** 2
                    )
                ),
            ),

        "R2 test zgodne z model.score":
            np.isclose(
                test["r2"],
                model.score(X_test, y_test),
            ),

        "R2 train zgodne z model.score":
            np.isclose(
                train["r2"],
                model.score(X_train, y_train),
            ),

        "MAE w USD poprawne":
            np.isclose(
                test["mae_usd"],
                test["mae"] * 100000,
            ),

        "RMSE w USD poprawne":
            np.isclose(
                test["rmse_usd"],
                test["rmse"] * 100000,
            ),

        "MAE nieujemne":
            test["mae"] >= 0,

        "MSE nieujemne":
            test["mse"] >= 0,

        "RMSE nieujemne":
            test["rmse"] >= 0,

        "RMSE nie mniejsze od MAE":
            test["rmse"] + 1e-12 >= test["mae"],

        "R2 test nie przekracza jeden":
            test["r2"] <= 1,

        "Metryki train skonczone":
            all(
                np.isfinite(value)
                for value in train.values()
            ),

        "Metryki test skonczone":
            all(
                np.isfinite(value)
                for value in test.values()
            ),

        # Model bazowy

        "Baseline wykorzystuje srednia train":
            np.isclose(
                results["baseline_value"],
                y_train.mean(),
            ),

        "4128 predykcji baseline":
            results["baseline_predictions"].shape
            == (4128,),

        "Wszystkie predykcje baseline jednakowe":
            np.allclose(
                results["baseline_predictions"],
                y_train.mean(),
            ),

        "RMSE modelu mniejsze od baseline":
            test["rmse"] < baseline["rmse"],

        "R2 modelu wieksze od baseline":
            test["r2"] > baseline["r2"],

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

        "Jedna kolekcja punktow":
            len(ax.collections) == 1,

        "4128 punktow scatter plot":
            ax.collections[0].get_offsets().shape
            == (4128, 2),

        "Os X zawiera wartosci rzeczywiste":
            np.allclose(
                np.asarray(
                    ax.collections[0].get_offsets()
                )[:, 0],
                y_test,
            ),

        "Os Y zawiera wartosci przewidywane":
            np.allclose(
                np.asarray(
                    ax.collections[0].get_offsets()
                )[:, 1],
                pred_test,
            ),

        "Jedna linia referencyjna":
            len(ax.lines) == 1,

        "Linia referencyjna y = x":
            np.allclose(
                ax.lines[0].get_xdata(),
                ax.lines[0].get_ydata(),
            ),

        "Linia referencyjna czerwona":
            ax.lines[0].get_color()
            == REFERENCE_COLOR,

        "Linia referencyjna przerywana":
            ax.lines[0].get_linestyle()
            == REFERENCE_LINESTYLE,

        "Identyczne granice obu osi":
            np.allclose(
                ax.get_xlim(),
                ax.get_ylim(),
            ),

        "Wszystkie wartosci rzeczywiste w granicach osi":
            ax.get_xlim()[0] <= y_test.min()
            and ax.get_xlim()[1] >= y_test.max(),

        "Wszystkie predykcje w granicach osi":
            ax.get_ylim()[0] <= pred_test.min()
            and ax.get_ylim()[1] >= pred_test.max(),

        "Jednakowa skala obu osi":
            float(ax.get_aspect()) == 1.0,

        "Poprawna przezroczystosc punktow":
            np.isclose(
                ax.collections[0].get_alpha(),
                SCATTER_ALPHA,
            ),

        "Legenda istnieje":
            ax.get_legend() is not None,

        "Stopka zawiera RMSE":
            any(
                f"RMSE: {test['rmse']:.4f}"
                in text.get_text()
                for text in fig.texts
            ),

        "Stopka zawiera R2":
            any(
                f"R\u00b2: {test['r2']:.4f}"
                in text.get_text()
                for text in fig.texts
            ),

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

    print_section("10. TESTY POPRAWNOSCI")

    for i, (name, result) in enumerate(
        checks.items(),
        start=1,
    ):

        print(
            f"{i:02d}. {name:<85} "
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

    test = results["test_metrics"]
    baseline = results["baseline_metrics"]

    print_section("PODSUMOWANIE ZADANIA")

    print(f"Dataset: {DATASET_NAME}")
    print("Model: LinearRegression")
    print("Standaryzacja: StandardScaler")
    print("Pipeline: TAK")

    print(f"\nRMSE: {test['rmse']:.8f}")
    print(f"R2:   {test['r2']:.8f}")
    print(f"MAE:  {test['mae']:.8f}")
    print(f"MSE:  {test['mse']:.8f}")

    print(
        f"\nRMSE w USD: "
        f"{test['rmse_usd']:,.2f}"
    )

    print(
        f"MAE w USD: "
        f"{test['mae_usd']:,.2f}"
    )

    print(
        f"\nRMSE baseline: "
        f"{baseline['rmse']:.8f}"
    )

    print(
        f"R2 baseline: "
        f"{baseline['r2']:.8f}"
    )

    print(f"\nWizualizacja: {output_file.name}")

    print(
        "\nModel edukacyjny, oparty "
        "na danych historycznych."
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

    if list(data.feature_names) != FEATURE_NAMES:
        raise ValueError(
            "Niepoprawne nazwy cech."
        )

    if list(data.target_names) != [TARGET_NAME]:
        raise ValueError(
            "Niepoprawna nazwa zmiennej docelowej."
        )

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

    print_scaler_info(
        model,
        X_train,
        X_test,
    )

    results = evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print_coefficients(model)

    print_metrics(results)

    print_baseline_comparison(results)

    print_prediction_info(
        y_test,
        results,
    )

    fig, ax = create_scatter_plot(
        y_test,
        results["y_pred_test"],
        results["test_metrics"],
    )

    try:

        output_file = save_plot(fig)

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
