"""Lekcja 17 - Zadanie 3 - Wykres slupkowy."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


LESSON_NUMBER = 17
TASK_NUMBER = 3
TASK_TITLE = "Wykres slupkowy"

DATASET_NAME = "titanic"

PASSENGER_CLASSES = (1, 2, 3)

CLASS_LABELS = (
    "Klasa 1",
    "Klasa 2",
    "Klasa 3",
)

BAR_COLORS = (
    "steelblue",
    "darkorange",
    "seagreen",
)

BAR_WIDTH = 0.6
BAR_ALPHA = 0.85

FIGURE_SIZE = (10, 6)
DPI = 150
TABLE_WIDTH = 90

PLOT_TITLE = "Srednia cena biletu na Titanicu wedlug klasy"
X_LABEL = "Klasa pasazerska"
Y_LABEL = "Srednia cena biletu"

OUTPUT_FILE = Path(__file__).resolve().with_suffix(".png")


def load_titanic():
    """Wczytuje dataset Titanic z biblioteki Seaborn."""
    return sns.load_dataset(DATASET_NAME)


def validate_data(df):
    """Sprawdza poprawnosc danych wejsciowych."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Dane musza byc obiektem DataFrame.")

    required_columns = {"pclass", "fare"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Brak wymaganych kolumn.")

    if df.empty:
        raise ValueError("Dataset jest pusty.")

    if df[["pclass", "fare"]].isna().any().any():
        raise ValueError("Dane zawieraja brakujace wartosci.")

    if not pd.api.types.is_numeric_dtype(df["fare"]):
        raise ValueError("Ceny biletow musza byc liczbami.")

    if not np.isfinite(df["fare"].to_numpy()).all():
        raise ValueError("Ceny zawieraja nieskonczonosci.")

    if (df["fare"] < 0).any():
        raise ValueError("Ceny biletow nie moga byc ujemne.")

    classes = set(df["pclass"].unique())

    if classes != set(PASSENGER_CLASSES):
        raise ValueError("Niepoprawne klasy pasazerskie.")


def calculate_mean_fares(df):
    """Oblicza srednia cene biletu wedlug klasy."""
    validate_data(df)

    mean_fares = (
        df.groupby("pclass")["fare"]
        .mean()
        .sort_index()
    )

    return mean_fares


def calculate_statistics(df):
    """Oblicza statystyki opisowe wedlug klasy."""
    validate_data(df)

    statistics = (
        df.groupby("pclass")["fare"]
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max",
        ])
        .sort_index()
    )

    return statistics


def create_plot(mean_fares):
    """Tworzy wykres slupkowy srednich cen."""
    if not isinstance(mean_fares, pd.Series):
        raise TypeError("Srednie musza byc obiektem Series.")

    if list(mean_fares.index) != list(PASSENGER_CLASSES):
        raise ValueError("Niepoprawny indeks klas.")

    values = mean_fares.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Niepoprawne wartosci srednich.")

    if (values < 0).any():
        raise ValueError("Srednie nie moga byc ujemne.")

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    bars = ax.bar(
        CLASS_LABELS,
        values,
        color=BAR_COLORS,
        width=BAR_WIDTH,
        alpha=BAR_ALPHA,
        edgecolor="black",
        linewidth=0.7,
    )

    ax.bar_label(
        bars,
        labels=[f"{value:.2f}" for value in values],
        padding=5,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_title(
        PLOT_TITLE,
        fontsize=16,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(X_LABEL, fontsize=12)
    ax.set_ylabel(Y_LABEL, fontsize=12)

    ax.set_ylim(
        0,
        max(float(values.max()) * 1.2, 1.0),
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    return fig, ax


def save_plot(fig, output_path=OUTPUT_FILE):
    """Zapisuje wykres do pliku PNG."""
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
        format="png",
    )

    return output_path


def print_header():
    """Wyswietla naglowek programu."""
    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)


def print_dataset_information(df):
    """Wyswietla informacje o datasecie."""
    print("\nDATASET TITANIC")
    print("-" * TABLE_WIDTH)

    print(f"Rozmiar datasetu: {df.shape}")
    print(f"Liczba pasazerow: {len(df)}")

    print("\nBrakujace wartosci:")

    print(
        df[["pclass", "fare"]]
        .isna()
        .sum()
        .to_string()
    )


def print_statistics(statistics):
    """Wyswietla tabele statystyk opisowych."""
    print("\nSTATYSTYKI CEN BILETOW")
    print("-" * TABLE_WIDTH)

    print(
        statistics.to_string(
            float_format=lambda value: f"{value:.6f}"
        )
    )


def print_mean_fares(mean_fares, statistics):
    """Wyswietla srednie ceny wedlug klasy."""
    print("\nSREDNIA CENA BILETU WEDLUG KLASY")
    print("-" * TABLE_WIDTH)

    print(
        f"{'Klasa':<15}"
        f"{'Liczba pasazerow':>20}"
        f"{'Srednia cena':>20}"
    )

    print("-" * TABLE_WIDTH)

    for passenger_class, mean_fare in mean_fares.items():
        count = int(
            statistics.loc[passenger_class, "count"]
        )

        print(
            f"{passenger_class:<15}"
            f"{count:>20}"
            f"{mean_fare:>20.6f}"
        )

    print("-" * TABLE_WIDTH)

    print(
        "Laczna liczba pasazerow: "
        f"{int(statistics['count'].sum())}"
    )


def print_plot_information(output_path):
    """Wyswietla parametry wykresu."""
    print("\nINFORMACJE O WYKRESIE")
    print("-" * TABLE_WIDTH)

    print(f"Tytul: {PLOT_TITLE}")
    print(f"Os X: {X_LABEL}")
    print(f"Os Y: {Y_LABEL}")
    print(f"Liczba slupkow: {len(PASSENGER_CLASSES)}")
    print(f"Kolory: {', '.join(BAR_COLORS)}")
    print(f"Przezroczystosc: {BAR_ALPHA}")
    print("Wartosci nad slupkami: TAK")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_path}")
    print(f"Rozmiar pliku: {output_path.stat().st_size} B")


def print_interpretation(mean_fares):
    """Interpretuje wyniki analizy."""
    print("\nINTERPRETACJA")
    print("-" * TABLE_WIDTH)

    first = float(mean_fares.loc[1])
    second = float(mean_fares.loc[2])
    third = float(mean_fares.loc[3])

    print(f"Srednia cena klasy 1: {first:.2f}")
    print(f"Srednia cena klasy 2: {second:.2f}")
    print(f"Srednia cena klasy 3: {third:.2f}")

    print(
        f"Najwyzsza srednia cena: "
        f"klasa {mean_fares.idxmax()}."
    )

    print(
        f"Najnizsza srednia cena: "
        f"klasa {mean_fares.idxmin()}."
    )

    print(
        f"Roznica klasy 1 i klasy 2: "
        f"{first - second:.2f}"
    )

    print(
        f"Roznica klasy 1 i klasy 3: "
        f"{first - third:.2f}"
    )

    print(
        f"Roznica klasy 2 i klasy 3: "
        f"{second - third:.2f}"
    )

    if third > 0:
        print(
            "Stosunek sredniej ceny klasy 1 "
            f"do klasy 3: {first / third:.2f}"
        )

    print(
        "Wykres umozliwia porownanie srednich "
        "cen biletow pomiedzy klasami."
    )

    print(
        "Srednia nie przedstawia pelnego "
        "rozkladu cen biletow."
    )

    print(
        "Analiza ma charakter opisowy "
        "i nie jest testem statystycznym."
    )


def main():
    """Glowna funkcja programu."""
    print_header()

    titanic = load_titanic()

    validate_data(titanic)

    mean_fares = calculate_mean_fares(titanic)
    statistics = calculate_statistics(titanic)

    print_dataset_information(titanic)
    print_statistics(statistics)
    print_mean_fares(mean_fares, statistics)

    fig, ax = create_plot(mean_fares)

    try:
        output_path = save_plot(fig)
    finally:
        plt.close(fig)

    print_plot_information(output_path)
    print_interpretation(mean_fares)

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
