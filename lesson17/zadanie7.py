"""Lekcja 17 - Zadanie 7 - Subplots 2x2."""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib import MatplotlibDeprecationWarning


LESSON_NUMBER = 17
TASK_NUMBER = 7
TASK_TITLE = "Subplots 2x2"

DATASET_NAME = "tips"

BILL_COLUMN = "total_bill"
TIP_COLUMN = "tip"
DAY_COLUMN = "day"

REQUIRED_COLUMNS = (
    BILL_COLUMN,
    TIP_COLUMN,
    DAY_COLUMN,
)

DAYS = ("Thur", "Fri", "Sat", "Sun")

DAY_LABELS = {
    "Thur": "Czwartek",
    "Fri": "Piatek",
    "Sat": "Sobota",
    "Sun": "Niedziela",
}

DAY_COLORS = {
    "Thur": "steelblue",
    "Fri": "darkorange",
    "Sat": "seagreen",
    "Sun": "mediumpurple",
}

N_ROWS = 2
N_COLS = 2
N_BINS = 20

BILL_COLOR = "steelblue"
TIP_COLOR = "darkorange"
SCATTER_COLOR = "seagreen"

HIST_ALPHA = 0.75
SCATTER_ALPHA = 0.6
SCATTER_SIZE = 45

BOX_WIDTH = 0.6
BOX_WHIS = 1.5

FIGSIZE = (14, 10)
DPI = 150

FIGURE_TITLE = "Analiza rachunkow i napiwkow - dataset Tips"

OUTPUT_FILE = Path(__file__).with_suffix(".png")

TABLE_WIDTH = 90


def print_header(title):
    """Wyswietla naglowek sekcji."""
    print()
    print(title)
    print("-" * TABLE_WIDTH)


def load_tips():
    """Wczytuje dataset Tips z biblioteki Seaborn."""
    return sns.load_dataset(DATASET_NAME)


def validate_data(data):
    """Sprawdza poprawnosc danych wejsciowych."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dane musza byc obiektem DataFrame.")

    if data.empty:
        raise ValueError("Dataset nie moze byc pusty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Brak wymaganych kolumn: {missing_columns}"
        )

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Dane zawieraja brakujace wartosci.")

    for column in (BILL_COLUMN, TIP_COLUMN):

        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(
                f"Kolumna {column} musi byc numeryczna."
            )

        values = data[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Kolumna {column} zawiera nieskonczonosci."
            )

        if (values <= 0).any():
            raise ValueError(
                f"Kolumna {column} musi zawierac dodatnie wartosci."
            )

    observed_days = set(data[DAY_COLUMN].unique())

    if observed_days != set(DAYS):
        raise ValueError(
            "Dataset musi zawierac cztery wymagane dni."
        )


def calculate_statistics(data):
    """Oblicza statystyki opisowe rachunkow i napiwkow."""

    validate_data(data)

    return data[
        [BILL_COLUMN, TIP_COLUMN]
    ].describe()


def calculate_day_statistics(data):
    """Oblicza statystyki napiwkow wedlug dnia."""

    validate_data(data)

    statistics = (
        data.groupby(
            DAY_COLUMN,
            observed=True,
        )[TIP_COLUMN]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
        .reindex(DAYS)
    )

    return statistics


def calculate_quartiles(data):
    """Oblicza kwartyle i IQR napiwkow wedlug dnia."""

    validate_data(data)

    quartiles = (
        data.groupby(
            DAY_COLUMN,
            observed=True,
        )[TIP_COLUMN]
        .quantile([0.25, 0.50, 0.75])
        .unstack()
        .reindex(DAYS)
    )

    quartiles.columns = ["Q1", "median", "Q3"]

    quartiles["IQR"] = (
        quartiles["Q3"] - quartiles["Q1"]
    )

    quartiles["lower_fence"] = (
        quartiles["Q1"]
        - BOX_WHIS * quartiles["IQR"]
    )

    quartiles["upper_fence"] = (
        quartiles["Q3"]
        + BOX_WHIS * quartiles["IQR"]
    )

    return quartiles


def calculate_correlation(data):
    """Oblicza wspolczynnik korelacji Pearsona."""

    validate_data(data)

    if data[BILL_COLUMN].nunique() < 2:
        raise ValueError("Brak zmiennosci rachunkow.")

    if data[TIP_COLUMN].nunique() < 2:
        raise ValueError("Brak zmiennosci napiwkow.")

    correlation = float(
        data[BILL_COLUMN].corr(data[TIP_COLUMN])
    )

    if not np.isfinite(correlation):
        raise ValueError("Niepoprawna korelacja.")

    return correlation


def calculate_histograms(data):
    """Oblicza liczebnosci i granice histogramow."""

    validate_data(data)

    bill_counts, bill_edges = np.histogram(
        data[BILL_COLUMN],
        bins=N_BINS,
    )

    tip_counts, tip_edges = np.histogram(
        data[TIP_COLUMN],
        bins=N_BINS,
    )

    return {
        "bill_counts": bill_counts,
        "bill_edges": bill_edges,
        "tip_counts": tip_counts,
        "tip_edges": tip_edges,
    }


def calculate_outliers(data, quartiles):
    """Zlicza obserwacje odstajace wedlug reguly 1.5 IQR."""

    validate_data(data)

    records = []

    for day in DAYS:

        values = data.loc[
            data[DAY_COLUMN] == day,
            TIP_COLUMN,
        ]

        lower = quartiles.loc[day, "lower_fence"]
        upper = quartiles.loc[day, "upper_fence"]

        lower_count = int((values < lower).sum())
        upper_count = int((values > upper).sum())

        total = lower_count + upper_count

        records.append(
            {
                "day": day,
                "lower_outliers": lower_count,
                "upper_outliers": upper_count,
                "total_outliers": total,
                "percentage": 100 * total / len(values),
            }
        )

    return pd.DataFrame(records).set_index("day")


def create_plot(data):
    """Tworzy siatke czterech wykresow 2x2."""

    validate_data(data)

    fig, axes = plt.subplots(
        N_ROWS,
        N_COLS,
        figsize=FIGSIZE,
    )

    fig.suptitle(
        FIGURE_TITLE,
        fontsize=19,
        fontweight="bold",
    )

    # Wykres 1 - histogram wartosci rachunkow.

    ax = axes[0, 0]

    ax.hist(
        data[BILL_COLUMN],
        bins=N_BINS,
        color=BILL_COLOR,
        alpha=HIST_ALPHA,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_title(
        "Rozklad wartosci rachunkow",
        fontweight="bold",
    )

    ax.set_xlabel("Wartosc rachunku (USD)")
    ax.set_ylabel("Liczebnosc")
    ax.set_ylim(bottom=0)

    # Wykres 2 - histogram napiwkow.

    ax = axes[0, 1]

    ax.hist(
        data[TIP_COLUMN],
        bins=N_BINS,
        color=TIP_COLOR,
        alpha=HIST_ALPHA,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_title(
        "Rozklad wysokosci napiwkow",
        fontweight="bold",
    )

    ax.set_xlabel("Napiwek (USD)")
    ax.set_ylabel("Liczebnosc")
    ax.set_ylim(bottom=0)

    # Wykres 3 - zaleznosc rachunku i napiwku.

    ax = axes[1, 0]

    ax.scatter(
        data[BILL_COLUMN],
        data[TIP_COLUMN],
        color=SCATTER_COLOR,
        alpha=SCATTER_ALPHA,
        s=SCATTER_SIZE,
        edgecolors="white",
        linewidths=0.4,
    )

    ax.set_title(
        "Wartosc rachunku a napiwek",
        fontweight="bold",
    )

    ax.set_xlabel("Wartosc rachunku (USD)")
    ax.set_ylabel("Napiwek (USD)")

    correlation = calculate_correlation(data)

    ax.text(
        0.04,
        0.95,
        f"Pearson r = {correlation:.4f}",
        transform=ax.transAxes,
        verticalalignment="top",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.9,
        },
    )

    # Wykres 4 - box plot napiwkow wedlug dnia.
    #
    # Seaborn 0.13.2 przekazuje parametr vert do
    # Matplotlib 3.11.2. Wyciszamy tylko konkretne
    # ostrzezenie o wycofaniu tego parametru.

    ax = axes[1, 1]

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message=r"vert: bool was deprecated.*",
            category=MatplotlibDeprecationWarning,
        )

        sns.boxplot(
            data=data,
            x=DAY_COLUMN,
            y=TIP_COLUMN,
            hue=DAY_COLUMN,
            order=list(DAYS),
            hue_order=list(DAYS),
            palette=DAY_COLORS,
            legend=False,
            dodge=False,
            width=BOX_WIDTH,
            whis=BOX_WHIS,
            showfliers=True,
            ax=ax,
        )

    ax.set_title(
        "Napiwki wedlug dnia tygodnia",
        fontweight="bold",
    )

    ax.set_xlabel("Dzien tygodnia")
    ax.set_ylabel("Napiwek (USD)")

    ax.set_xticks(
        range(len(DAYS)),
        labels=[DAY_LABELS[day] for day in DAYS],
    )

    ax.set_ylim(bottom=0)

    # Wspolne formatowanie wszystkich wykresow.

    for ax in axes.flat:

        ax.set_axisbelow(True)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3,
        )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    return fig, axes


def save_plot(fig, output_file=OUTPUT_FILE):
    """Zapisuje figure do pliku PNG."""

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_file,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    return output_file


def print_dataset_information(data):
    """Wyswietla informacje o datasecie."""

    print_header("DATASET TIPS")

    print(f"Rozmiar datasetu: {data.shape}")
    print(f"Liczba obserwacji: {len(data)}")

    print("\nKolumny datasetu:")

    for column in data.columns:
        print(f"  - {column}")

    print("\nBrakujace wartosci:")

    print(
        data[list(REQUIRED_COLUMNS)]
        .isna()
        .sum()
        .to_string()
    )

    print("\nLiczebnosc wedlug dnia:")

    counts = (
        data[DAY_COLUMN]
        .value_counts()
        .reindex(DAYS)
    )

    for day, count in counts.items():
        print(f"  {DAY_LABELS[day]}: {count}")


def print_statistics(
    statistics,
    day_statistics,
    quartiles,
    outliers,
):
    """Wyswietla obliczone statystyki."""

    print_header("STATYSTYKI OPISOWE")

    print(
        statistics.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_header("STATYSTYKI NAPIWKOW WEDLUG DNIA")

    print(
        day_statistics.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_header("KWARTYLE I ROZSTEP MIEDZYKWARTYLOWY")

    print(
        quartiles.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print_header("OBSERWACJE ODSTAJACE")

    print(
        outliers.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    total = int(outliers["total_outliers"].sum())

    print(f"\nLaczna liczba obserwacji odstajacych: {total}")

    print(
        "Obserwacje odstajace pozostaja "
        "w analizowanym zbiorze danych."
    )


def print_histogram_information(histograms):
    """Wyswietla informacje o histogramach."""

    print_header("PARAMETRY HISTOGRAMOW")

    for name, prefix in (
        ("Rachunki", "bill"),
        ("Napiwki", "tip"),
    ):

        counts = histograms[f"{prefix}_counts"]
        edges = histograms[f"{prefix}_edges"]

        print(f"\n{name}:")

        print(f"  Liczba przedzialow: {len(counts)}")
        print(f"  Suma liczebnosci: {counts.sum()}")
        print(f"  Szerokosc przedzialu: {edges[1] - edges[0]:.6f}")
        print(f"  Maksymalna liczebnosc: {counts.max()}")


def print_plot_information(output_file):
    """Wyswietla informacje o zapisanej figurze."""

    print_header("INFORMACJE O WYKRESACH")

    print(f"Uklad: {N_ROWS} x {N_COLS}")
    print(f"Liczba wykresow: {N_ROWS * N_COLS}")

    print("\nRozmieszczenie wykresow:")

    print("  [0, 0] Histogram total_bill")
    print("  [0, 1] Histogram tip")
    print("  [1, 0] Scatter total_bill vs tip")
    print("  [1, 1] Box plot tip wedlug dnia")

    print(f"\nLiczba przedzialow histogramow: {N_BINS}")
    print(f"Przezroczystosc histogramow: {HIST_ALPHA}")
    print(f"Przezroczystosc scatter: {SCATTER_ALPHA}")
    print(f"Liczba dni na box plot: {len(DAYS)}")
    print(f"Mnoznik IQR: {BOX_WHIS}")
    print(f"Rozmiar figury: {FIGSIZE}")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_file.resolve()}")
    print(f"Rozmiar pliku: {output_file.stat().st_size} B")


def print_interpretation(
    statistics,
    day_statistics,
    correlation,
):
    """Interpretuje wyniki analizy opisowej."""

    print_header("INTERPRETACJA")

    bill_mean = statistics.loc["mean", BILL_COLUMN]
    tip_mean = statistics.loc["mean", TIP_COLUMN]

    bill_median = statistics.loc["50%", BILL_COLUMN]
    tip_median = statistics.loc["50%", TIP_COLUMN]

    print(f"Srednia wartosc rachunku: {bill_mean:.2f} USD.")
    print(f"Mediana rachunku: {bill_median:.2f} USD.")
    print(f"Sredni napiwek: {tip_mean:.2f} USD.")
    print(f"Mediana napiwku: {tip_median:.2f} USD.")

    print()

    print(
        f"Wspolczynnik korelacji Pearsona: "
        f"{correlation:.6f}."
    )

    if correlation >= 0.7:
        print("Silna dodatnia korelacja.")
    elif correlation >= 0.4:
        print("Umiarkowana dodatnia korelacja.")
    elif correlation > 0:
        print("Slaba dodatnia korelacja.")
    elif correlation == 0:
        print("Brak korelacji liniowej.")
    else:
        print("Ujemna korelacja.")

    highest_day = day_statistics["mean"].idxmax()
    lowest_day = day_statistics["mean"].idxmin()

    highest_mean = day_statistics.loc[
        highest_day, "mean"
    ]

    lowest_mean = day_statistics.loc[
        lowest_day, "mean"
    ]

    print()

    print(
        f"Najwyzszy sredni napiwek: "
        f"{DAY_LABELS[highest_day]}, "
        f"{highest_mean:.2f} USD."
    )

    print(
        f"Najnizszy sredni napiwek: "
        f"{DAY_LABELS[lowest_day]}, "
        f"{lowest_mean:.2f} USD."
    )

    print("\nZNACZENIE WYKRESOW")

    print(
        "Histogramy przedstawiaja rozklady "
        "rachunkow i napiwkow."
    )

    print(
        "Scatter plot przedstawia zaleznosc "
        "miedzy rachunkiem a napiwkiem."
    )

    print(
        "Box plot porownuje mediany, kwartyle "
        "i obserwacje odstajace wedlug dnia."
    )

    print(
        "Liczebnosci obserwacji roznia sie "
        "pomiedzy dniami tygodnia."
    )

    print(
        "Korelacja nie dowodzi zwiazku przyczynowego."
    )

    print(
        "Analiza ma charakter opisowy "
        "i nie jest testem statystycznym."
    )


def main():
    """Glowna funkcja programu."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)

    data = load_tips()

    validate_data(data)

    statistics = calculate_statistics(data)

    day_statistics = calculate_day_statistics(data)

    quartiles = calculate_quartiles(data)

    outliers = calculate_outliers(data, quartiles)

    correlation = calculate_correlation(data)

    histograms = calculate_histograms(data)

    print_dataset_information(data)

    print_statistics(
        statistics,
        day_statistics,
        quartiles,
        outliers,
    )

    print_histogram_information(histograms)

    print_header("KORELACJA PEARSONA")

    print(
        f"Wspolczynnik korelacji: "
        f"{correlation:.12f}"
    )

    fig, axes = create_plot(data)

    try:
        output_file = save_plot(fig)
    finally:
        plt.close(fig)

    print_plot_information(output_file)

    print_interpretation(
        statistics,
        day_statistics,
        correlation,
    )

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
