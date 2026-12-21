"""Lekcja 17 - Zadanie 4 - Scatter plot."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


LESSON_NUMBER = 17
TASK_NUMBER = 4
TASK_TITLE = "Scatter plot"

DATASET_NAME = "iris"

X_COLUMN = "sepal_length"
Y_COLUMN = "petal_length"
SPECIES_COLUMN = "species"

SPECIES = (
    "setosa",
    "versicolor",
    "virginica",
)

SPECIES_COLORS = {
    "setosa": "steelblue",
    "versicolor": "darkorange",
    "virginica": "seagreen",
}

REQUIRED_COLUMNS = (
    X_COLUMN,
    Y_COLUMN,
    SPECIES_COLUMN,
)

POINT_ALPHA = 0.6
POINT_SIZE = 65

FIGURE_SIZE = (10, 6)
DPI = 150
TABLE_WIDTH = 90

PLOT_TITLE = (
    "Zaleznosc dlugosci dzialki kielicha "
    "od dlugosci platka"
)

X_LABEL = "Dlugosc dzialki kielicha (cm)"
Y_LABEL = "Dlugosc platka (cm)"
LEGEND_TITLE = "Gatunek"

OUTPUT_PATH = Path(__file__).with_suffix(".png")


def print_header():
    """Wyswietla naglowek programu."""
    print("=" * TABLE_WIDTH)
    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )
    print("=" * TABLE_WIDTH)


def print_section(title):
    """Wyswietla naglowek sekcji."""
    print(f"\n{title}")
    print("-" * TABLE_WIDTH)


def load_iris():
    """Wczytuje dataset Iris z Seaborn."""
    return sns.load_dataset(DATASET_NAME)


def validate_data(df):
    """Sprawdza poprawnosc danych wejsciowych."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Dane musza byc obiektem DataFrame."
        )

    if df.empty:
        raise ValueError("Dataset jest pusty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Brak wymaganych kolumn: {missing_columns}"
        )

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            "Dane zawieraja brakujace wartosci."
        )

    for column in (X_COLUMN, Y_COLUMN):

        if not pd.api.types.is_numeric_dtype(
            df[column]
        ):
            raise ValueError(
                f"Kolumna {column} musi byc numeryczna."
            )

        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Kolumna {column} zawiera "
                "wartosci nieskonczone."
            )

        if np.any(values <= 0):
            raise ValueError(
                f"Kolumna {column} musi zawierac "
                "wartosci dodatnie."
            )

    if set(df[SPECIES_COLUMN]) != set(SPECIES):
        raise ValueError(
            "Dataset zawiera niepoprawne gatunki "
            "lub brakuje wymaganego gatunku."
        )


def calculate_statistics(df):
    """Oblicza statystyki opisowe cech."""
    validate_data(df)

    return df[
        [X_COLUMN, Y_COLUMN]
    ].describe()


def calculate_species_statistics(df):
    """Oblicza statystyki wedlug gatunku."""
    validate_data(df)

    statistics = df.groupby(
        SPECIES_COLUMN,
        observed=True,
    ).agg(
        count=(X_COLUMN, "size"),
        sepal_mean=(X_COLUMN, "mean"),
        sepal_std=(X_COLUMN, "std"),
        petal_mean=(Y_COLUMN, "mean"),
        petal_std=(Y_COLUMN, "std"),
    )

    return statistics.reindex(list(SPECIES))


def calculate_correlation(df):
    """Oblicza korelacje Pearsona."""
    validate_data(df)

    if (
        df[X_COLUMN].nunique() < 2
        or df[Y_COLUMN].nunique() < 2
    ):
        raise ValueError(
            "Korelacja wymaga zmiennych "
            "o niezerowej wariancji."
        )

    correlation = df[X_COLUMN].corr(
        df[Y_COLUMN],
        method="pearson",
    )

    if not np.isfinite(correlation):
        raise ValueError(
            "Nie mozna obliczyc korelacji."
        )

    return float(correlation)


def create_plot(df):
    """Tworzy wykres punktowy wedlug gatunku."""
    validate_data(df)

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    for species in SPECIES:

        group = df.loc[
            df[SPECIES_COLUMN] == species
        ]

        ax.scatter(
            group[X_COLUMN],
            group[Y_COLUMN],
            color=SPECIES_COLORS[species],
            alpha=POINT_ALPHA,
            s=POINT_SIZE,
            label=species,
            edgecolors="none",
        )

    ax.set_title(
        PLOT_TITLE,
        fontsize=15,
        fontweight="bold",
        pad=12,
    )

    ax.set_xlabel(
        X_LABEL,
        fontsize=11,
    )

    ax.set_ylabel(
        Y_LABEL,
        fontsize=11,
    )

    ax.legend(
        title=LEGEND_TITLE,
        loc="upper left",
        frameon=True,
    )

    ax.set_axisbelow(True)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3,
    )

    ax.margins(
        x=0.05,
        y=0.05,
    )

    fig.tight_layout()

    return fig, ax


def save_plot(fig, output_path=OUTPUT_PATH):
    """Zapisuje wykres do pliku PNG."""
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=DPI,
        format="png",
        bbox_inches="tight",
        facecolor="white",
    )

    if not output_path.is_file():
        raise OSError(
            "Nie udalo sie zapisac wykresu."
        )

    if output_path.stat().st_size == 0:
        raise OSError(
            "Wygenerowany plik PNG jest pusty."
        )

    return output_path


def print_dataset_information(df):
    """Wyswietla informacje o zbiorze danych."""
    print_section("DATASET IRIS")

    print(f"Rozmiar datasetu: {df.shape}")
    print(f"Liczba obserwacji: {len(df)}")

    print("\nKolumny datasetu:")

    for column in df.columns:
        print(f"  - {column}")

    print("\nBrakujace wartosci:")

    print(
        df[list(REQUIRED_COLUMNS)]
        .isna()
        .sum()
        .to_string()
    )


def print_statistics(statistics):
    """Wyswietla statystyki opisowe."""
    print_section("STATYSTYKI OPISOWE")

    print(
        statistics.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )


def print_species_statistics(statistics):
    """Wyswietla statystyki wedlug gatunku."""
    print_section("STATYSTYKI WEDLUG GATUNKU")

    print(
        statistics.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(
        "\nLaczna liczba obserwacji: "
        f"{statistics['count'].sum()}"
    )


def print_correlation(correlation):
    """Wyswietla wspolczynnik korelacji."""
    print_section("KORELACJA PEARSONA")

    print(
        f"Wspolczynnik korelacji: "
        f"{correlation:.12f}"
    )

    print("Zakres wspolczynnika: od -1 do 1")


def print_plot_information(ax, output_path):
    """Wyswietla informacje o wykresie."""
    print_section("INFORMACJE O WYKRESIE")

    print(f"Tytul: {ax.get_title()}")
    print(f"Os X: {ax.get_xlabel()}")
    print(f"Os Y: {ax.get_ylabel()}")

    print(f"Liczba gatunkow: {len(SPECIES)}")

    print(
        "Liczba grup punktow: "
        f"{len(ax.collections)}"
    )

    total_points = sum(
        len(collection.get_offsets())
        for collection in ax.collections
    )

    print(f"Liczba punktow: {total_points}")

    print("\nKolory gatunkow:")

    for species in SPECIES:
        print(
            f"  {species}: "
            f"{SPECIES_COLORS[species]}"
        )

    print(f"\nPrzezroczystosc: {POINT_ALPHA}")
    print(f"Rozmiar punktow: {POINT_SIZE}")

    print(
        "Legenda:",
        "TAK" if ax.get_legend() else "NIE",
    )

    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_path.resolve()}")

    print(
        "Rozmiar pliku: "
        f"{output_path.stat().st_size} B"
    )


def print_interpretation(statistics, correlation):
    """Wyswietla interpretacje wynikow."""
    print_section("INTERPRETACJA")

    for species in SPECIES:

        row = statistics.loc[species]

        print(
            f"{species}: "
            f"srednia dlugosc dzialki kielicha = "
            f"{row['sepal_mean']:.3f} cm, "
            f"srednia dlugosc platka = "
            f"{row['petal_mean']:.3f} cm."
        )

    print(
        f"\nKorelacja Pearsona: "
        f"{correlation:.6f}."
    )

    if correlation >= 0.7:
        print("Silna dodatnia korelacja.")
    elif correlation <= -0.7:
        print("Silna ujemna korelacja.")
    elif correlation > 0:
        print("Dodatnia korelacja.")
    elif correlation < 0:
        print("Ujemna korelacja.")
    else:
        print("Brak korelacji liniowej.")

    print(
        "Wykres pozwala porownac polozenie "
        "obserwacji poszczegolnych gatunkow."
    )

    print(
        "Przezroczystosc 0.6 ulatwia "
        "obserwacje nakladajacych sie punktow."
    )

    print(
        "Korelacja dotyczy calego datasetu."
    )

    print(
        "Korelacja nie dowodzi zwiazku "
        "przyczynowego."
    )


def main():
    """Glowna funkcja programu."""
    print_header()

    df = load_iris()

    validate_data(df)

    statistics = calculate_statistics(df)

    species_statistics = (
        calculate_species_statistics(df)
    )

    correlation = calculate_correlation(df)

    print_dataset_information(df)

    print_statistics(statistics)

    print_species_statistics(
        species_statistics
    )

    print_correlation(correlation)

    fig, ax = create_plot(df)

    try:
        output_path = save_plot(fig)

        print_plot_information(
            ax,
            output_path,
        )

        print_interpretation(
            species_statistics,
            correlation,
        )

    finally:
        plt.close(fig)

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
