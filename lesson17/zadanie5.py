"""Lekcja 17 - Zadanie 5 - Box plot porownawczy."""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


LESSON_NUMBER = 17
TASK_NUMBER = 5
TASK_TITLE = "Box plot porownawczy"

DATASET_NAME = "titanic"

CLASS_COLUMN = "pclass"
AGE_COLUMN = "age"
SEX_COLUMN = "sex"

REQUIRED_COLUMNS = (
    CLASS_COLUMN,
    AGE_COLUMN,
    SEX_COLUMN,
)

PASSENGER_CLASSES = (1, 2, 3)

SEX_ORDER = ("female", "male")

SEX_LABELS = {
    "female": "Kobiety",
    "male": "Mezczyzni",
}

PALETTE = {
    "female": "palevioletred",
    "male": "steelblue",
}

FIGURE_SIZE = (10, 6)
DPI = 150
BOX_WIDTH = 0.7
IQR_MULTIPLIER = 1.5
TABLE_WIDTH = 90

PLOT_TITLE = "Wiek pasazerow Titanica wedlug klasy i plci"
X_LABEL = "Klasa pasazerska"
Y_LABEL = "Wiek (lata)"
LEGEND_TITLE = "Plec"

OUTPUT_FILE = Path(__file__).resolve().with_suffix(".png")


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
    print()
    print(title)
    print("-" * TABLE_WIDTH)


def load_titanic():
    """Wczytuje dataset Titanic z biblioteki Seaborn."""
    return sns.load_dataset(DATASET_NAME)


def validate_dataframe(df):
    """Sprawdza podstawowa poprawnosc danych."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Dane musza byc obiektem DataFrame.")

    if df.empty:
        raise ValueError("Dataset nie moze byc pusty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Brak wymaganych kolumn: {missing_columns}"
        )

    if not pd.api.types.is_numeric_dtype(df[AGE_COLUMN]):
        raise TypeError("Wiek musi byc liczbowy.")

    if not pd.api.types.is_numeric_dtype(df[CLASS_COLUMN]):
        raise TypeError("Klasa musi byc liczbowa.")

    classes = df[CLASS_COLUMN].dropna()

    if not classes.isin(PASSENGER_CLASSES).all():
        raise ValueError("Niepoprawna klasa pasazerska.")

    sexes = df[SEX_COLUMN].dropna()

    if not sexes.isin(SEX_ORDER).all():
        raise ValueError("Niepoprawna kategoria plci.")

    ages = df[AGE_COLUMN].dropna().to_numpy(dtype=float)

    if not np.isfinite(ages).all():
        raise ValueError("Wiek zawiera nieskonczonosci.")

    if (ages <= 0).any():
        raise ValueError("Wiek musi byc dodatni.")


def validate_clean_data(data):
    """Sprawdza dane przygotowane do analizy."""
    validate_dataframe(data)

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Dane zawieraja brakujace wartosci.")

    counts = (
        data.groupby(
            [CLASS_COLUMN, SEX_COLUMN],
            observed=True,
        )[AGE_COLUMN]
        .size()
    )

    expected_groups = pd.MultiIndex.from_product(
        [PASSENGER_CLASSES, SEX_ORDER],
        names=[CLASS_COLUMN, SEX_COLUMN],
    )

    counts = counts.reindex(
        expected_groups,
        fill_value=0,
    )

    if (counts == 0).any():
        raise ValueError(
            "Wszystkie szesc grup musi zawierac obserwacje."
        )


def prepare_data(df):
    """Usuwa brakujace wartosci bez zmiany oryginalu."""
    validate_dataframe(df)

    data = (
        df.loc[:, list(REQUIRED_COLUMNS)]
        .dropna()
        .copy()
    )

    if data.empty:
        raise ValueError("Brak poprawnych obserwacji.")

    validate_clean_data(data)

    return data


def calculate_group_counts(data):
    """Oblicza liczebnosci wedlug klasy i plci."""
    validate_clean_data(data)

    return pd.crosstab(
        data[CLASS_COLUMN],
        data[SEX_COLUMN],
    ).reindex(
        index=list(PASSENGER_CLASSES),
        columns=list(SEX_ORDER),
        fill_value=0,
    )


def calculate_statistics(data):
    """Oblicza statystyki wieku dla szesciu grup."""
    validate_clean_data(data)

    grouped = data.groupby(
        [CLASS_COLUMN, SEX_COLUMN],
        observed=True,
        sort=True,
    )[AGE_COLUMN]

    statistics = grouped.agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max",
    )

    return statistics


def calculate_quartiles(data):
    """Oblicza kwartyle, IQR i granice obserwacji odstajacych."""
    validate_clean_data(data)

    grouped = data.groupby(
        [CLASS_COLUMN, SEX_COLUMN],
        observed=True,
        sort=True,
    )[AGE_COLUMN]

    quartiles = grouped.quantile(
        [0.25, 0.5, 0.75]
    ).unstack()

    quartiles.columns = ["Q1", "median", "Q3"]

    quartiles["IQR"] = (
        quartiles["Q3"] - quartiles["Q1"]
    )

    quartiles["lower_fence"] = (
        quartiles["Q1"]
        - IQR_MULTIPLIER * quartiles["IQR"]
    )

    quartiles["upper_fence"] = (
        quartiles["Q3"]
        + IQR_MULTIPLIER * quartiles["IQR"]
    )

    return quartiles


def calculate_outliers(data):
    """Oblicza liczbe obserwacji odstajacych."""
    validate_clean_data(data)

    quartiles = calculate_quartiles(data)

    records = []

    for passenger_class in PASSENGER_CLASSES:
        for sex in SEX_ORDER:

            ages = data.loc[
                (data[CLASS_COLUMN] == passenger_class)
                & (data[SEX_COLUMN] == sex),
                AGE_COLUMN,
            ]

            limits = quartiles.loc[
                (passenger_class, sex)
            ]

            lower_fence = limits["lower_fence"]
            upper_fence = limits["upper_fence"]

            lower_count = int(
                (ages < lower_fence).sum()
            )

            upper_count = int(
                (ages > upper_fence).sum()
            )

            total = lower_count + upper_count

            records.append({
                CLASS_COLUMN: passenger_class,
                SEX_COLUMN: sex,
                "lower_outliers": lower_count,
                "upper_outliers": upper_count,
                "total_outliers": total,
                "percentage": 100 * total / len(ages),
            })

    return pd.DataFrame(records).set_index(
        [CLASS_COLUMN, SEX_COLUMN]
    )


def create_plot(data):
    """Tworzy porownawczy wykres pudelkowy."""
    validate_clean_data(data)

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    # Compatibility: Seaborn 0.13.2 / Matplotlib 3.11
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"vert: bool was deprecated.*",
            category=matplotlib.MatplotlibDeprecationWarning,
        )
        sns.boxplot(
            data=data,
            x=CLASS_COLUMN,
            y=AGE_COLUMN,
            hue=SEX_COLUMN,
            order=list(PASSENGER_CLASSES),
            hue_order=list(SEX_ORDER),
            palette=PALETTE,
            width=BOX_WIDTH,
            whis=IQR_MULTIPLIER,
            showfliers=True,
            saturation=0.85,
            linewidth=1.2,
            ax=ax,
        )

    ax.set_title(
        PLOT_TITLE,
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        X_LABEL,
        fontsize=12,
    )

    ax.set_ylabel(
        Y_LABEL,
        fontsize=12,
    )

    ax.set_xticks(
        range(len(PASSENGER_CLASSES)),
        labels=[
            f"Klasa {number}"
            for number in PASSENGER_CLASSES
        ],
    )

    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles,
        [
            SEX_LABELS.get(label, label)
            for label in labels
        ],
        title=LEGEND_TITLE,
        loc="upper right",
        frameon=True,
    )

    ax.set_ylim(
        bottom=0,
        top=float(data[AGE_COLUMN].max()) + 5,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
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
        format="png",
        bbox_inches="tight",
        facecolor="white",
    )

    return output_path


def print_dataset_information(df, data):
    """Wyswietla informacje o zbiorze danych."""
    print_section("DATASET TITANIC")

    print(f"Rozmiar datasetu: {df.shape}")
    print(f"Liczba pasazerow: {len(df)}")

    print("\nBrakujace wartosci:")

    print(
        df[list(REQUIRED_COLUMNS)]
        .isna()
        .sum()
        .to_string()
    )

    removed = len(df) - len(data)

    print("\nDANE PO OCZYSZCZENIU")

    print(f"Rozmiar: {data.shape}")
    print(f"Liczba poprawnych obserwacji: {len(data)}")
    print(f"Liczba usunietych obserwacji: {removed}")

    print(
        "Procent zachowanych obserwacji: "
        f"{100 * len(data) / len(df):.2f}%"
    )


def print_statistics(data, counts, statistics):
    """Wyswietla liczebnosci i statystyki opisowe."""
    print_section("LICZEBNOSC WEDLUG KLASY I PLCI")

    print(counts.to_string())

    print(
        f"\nLaczna liczba obserwacji: "
        f"{counts.to_numpy().sum()}"
    )

    print_section("STATYSTYKI WIEKU")

    print(
        data[AGE_COLUMN].describe().to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_section("STATYSTYKI WEDLUG KLASY I PLCI")

    print(
        statistics.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )


def print_quartiles(quartiles, outliers):
    """Wyswietla kwartyle i obserwacje odstajace."""
    print_section("KWARTYLE I ROZSTEP MIEDZYKWARTYLOWY")

    print(
        quartiles.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_section("OBSERWACJE ODSTAJACE")

    print(
        outliers.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        "\nLaczna liczba obserwacji odstajacych: "
        f"{outliers['total_outliers'].sum()}"
    )

    print(
        "Obserwacje odstajace pozostaja "
        "w analizowanym zbiorze danych."
    )


def print_plot_information(data, output_path):
    """Wyswietla parametry wygenerowanego wykresu."""
    print_section("INFORMACJE O WYKRESIE")

    print(f"Tytul: {PLOT_TITLE}")
    print(f"Os X: {X_LABEL}")
    print(f"Os Y: {Y_LABEL}")
    print(f"Kolumna hue: {SEX_COLUMN}")
    print(f"Liczba klas: {len(PASSENGER_CLASSES)}")
    print(f"Liczba kategorii plci: {len(SEX_ORDER)}")
    print(f"Liczba pudelek: {len(PASSENGER_CLASSES) * len(SEX_ORDER)}")
    print(f"Liczba obserwacji: {len(data)}")

    print("\nKolory:")

    for sex in SEX_ORDER:
        print(f"  {SEX_LABELS[sex]}: {PALETTE[sex]}")

    print(f"\nSzerokosc pudelek: {BOX_WIDTH}")
    print(f"Mnoznik IQR: {IQR_MULTIPLIER}")
    print("Legenda: TAK")
    print("Obserwacje odstajace: TAK")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_path}")
    print(f"Rozmiar pliku: {output_path.stat().st_size} B")


def print_interpretation(statistics, quartiles):
    """Interpretuje wyniki analizy opisowej."""
    print_section("INTERPRETACJA")

    for passenger_class in PASSENGER_CLASSES:

        female_median = statistics.loc[
            (passenger_class, "female"),
            "median",
        ]

        male_median = statistics.loc[
            (passenger_class, "male"),
            "median",
        ]

        difference = male_median - female_median

        print(
            f"Klasa {passenger_class}: "
            f"mediana kobiet = {female_median:.2f}, "
            f"mediana mezczyzn = {male_median:.2f}."
        )

        print(
            f"Roznica median (M - K): "
            f"{difference:.2f} lat."
        )

    highest = statistics["median"].idxmax()
    lowest = statistics["median"].idxmin()

    print(
        "\nNajwyzsza mediana wieku: "
        f"klasa {highest[0]}, "
        f"{SEX_LABELS[highest[1]]}, "
        f"{statistics.loc[highest, 'median']:.2f} lat."
    )

    print(
        "Najnizsza mediana wieku: "
        f"klasa {lowest[0]}, "
        f"{SEX_LABELS[lowest[1]]}, "
        f"{statistics.loc[lowest, 'median']:.2f} lat."
    )

    widest = quartiles["IQR"].idxmax()

    print(
        "Najwiekszy rozstep miedzykwartylowy: "
        f"klasa {widest[0]}, "
        f"{SEX_LABELS[widest[1]]}, "
        f"IQR = {quartiles.loc[widest, 'IQR']:.2f} lat."
    )

    print("\nZNACZENIE ELEMENTOW WYKRESU")

    print("Pudelko obejmuje zakres od Q1 do Q3.")
    print("Linia wewnatrz pudelka oznacza mediane.")
    print("IQR = Q3 - Q1.")
    print("Pudelko obejmuje srodkowe 50% rozkladu.")
    print("Wasy siegaja skrajnych obserwacji w granicach 1.5 IQR.")
    print("Punkty poza wasami oznaczaja obserwacje odstajace.")
    print("Obserwacja odstajaca nie musi oznaczac bledu.")

    print(
        "\nAnaliza obejmuje tylko pasazerow "
        "ze znanym wiekiem."
    )

    print(
        "Roznice pomiedzy grupami maja charakter opisowy."
    )

    print(
        "Wykres nie dowodzi istotnosci statystycznej "
        "ani zwiazku przyczynowego."
    )


def main():
    """Uruchamia kompletna analize i tworzy wykres."""
    print_header()

    df = load_titanic()

    data = prepare_data(df)

    counts = calculate_group_counts(data)

    statistics = calculate_statistics(data)

    quartiles = calculate_quartiles(data)

    outliers = calculate_outliers(data)

    print_dataset_information(df, data)

    print_statistics(data, counts, statistics)

    print_quartiles(quartiles, outliers)

    fig, ax = create_plot(data)

    try:
        output_path = save_plot(fig)
    finally:
        plt.close(fig)

    print_plot_information(data, output_path)

    print_interpretation(statistics, quartiles)

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
