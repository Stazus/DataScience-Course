"""Lekcja 17 - Zadanie 6 - Pie chart."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


LESSON_NUMBER = 17
TASK_NUMBER = 6
TASK_TITLE = "Pie chart"

DATASET_NAME = "iris"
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

EXPLODE_DISTANCE = 0.1
PERCENT_FORMAT = "%1.1f%%"
START_ANGLE = 90
COUNTERCLOCK = False

FIG_SIZE = (10, 6)
DPI = 150

PLOT_TITLE = "Proporcje gatunkow w datasecie Iris"

OUTPUT_FILE = Path(__file__).resolve().with_suffix(".png")

TABLE_WIDTH = 90
DECIMAL_PLACES = 6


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


def load_iris():
    """Wczytuje dataset Iris z biblioteki Seaborn."""

    return sns.load_dataset(DATASET_NAME)


def validate_data(data):
    """Sprawdza poprawnosc danych wejsciowych."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Dane musza byc obiektem DataFrame.")

    if data.empty:
        raise ValueError("Dataset nie moze byc pusty.")

    if SPECIES_COLUMN not in data.columns:
        raise ValueError("Brak kolumny species.")

    species = data[SPECIES_COLUMN]

    if species.isna().any():
        raise ValueError("Kolumna species zawiera braki.")

    if not species.isin(SPECIES).all():
        raise ValueError("Dataset zawiera nieznane gatunki.")

    if set(species.unique()) != set(SPECIES):
        raise ValueError("Brakuje wymaganych gatunkow.")


def calculate_counts(data):
    """Oblicza liczebnosc gatunkow metoda value_counts."""

    validate_data(data)

    counts = (
        data[SPECIES_COLUMN]
        .value_counts()
        .sort_index()
    )

    return counts


def validate_counts(counts):
    """Sprawdza poprawnosc liczebnosci gatunkow."""

    if not isinstance(counts, pd.Series):
        raise TypeError("Liczebnosci musza byc obiektem Series.")

    if counts.empty:
        raise ValueError("Liczebnosci nie moga byc puste.")

    if tuple(counts.index) != SPECIES:
        raise ValueError("Niepoprawny indeks gatunkow.")

    if not pd.api.types.is_numeric_dtype(counts):
        raise TypeError("Liczebnosci musza byc liczbami.")

    values = counts.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Liczebnosci musza byc skonczone.")

    if (values <= 0).any():
        raise ValueError("Liczebnosci musza byc dodatnie.")

    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Liczebnosci musza byc calkowite.")


def calculate_percentages(counts):
    """Oblicza procentowy udzial kazdego gatunku."""

    validate_counts(counts)

    return counts / counts.sum() * 100


def select_largest_species(counts):
    """Wybiera gatunek o najwiekszej liczebnosci.

    W przypadku remisu wybierany jest pierwszy gatunek
    w kolejnosci alfabetycznej.
    """

    validate_counts(counts)

    return counts.idxmax()


def calculate_explode(counts):
    """Tworzy parametr explode dla wykresu kolowego."""

    selected = select_largest_species(counts)

    return tuple(
        EXPLODE_DISTANCE if species == selected else 0.0
        for species in counts.index
    )


def calculate_statistics(counts):
    """Tworzy tabele liczebnosci i procentow."""

    validate_counts(counts)

    percentages = calculate_percentages(counts)

    statistics = pd.DataFrame(
        {
            "count": counts,
            "percentage": percentages,
        }
    )

    return statistics


def create_plot(counts):
    """Tworzy wykres kolowy proporcji gatunkow Iris."""

    validate_counts(counts)

    labels = counts.index.tolist()

    colors = [
        SPECIES_COLORS[species]
        for species in labels
    ]

    explode = calculate_explode(counts)

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    wedges, texts, autotexts = ax.pie(
        counts.to_numpy(),
        labels=labels,
        colors=colors,
        explode=explode,
        autopct=PERCENT_FORMAT,
        startangle=START_ANGLE,
        counterclock=COUNTERCLOCK,
        pctdistance=0.65,
        labeldistance=1.12,
        shadow=False,
        normalize=True,
        wedgeprops={
            "edgecolor": "white",
            "linewidth": 1.5,
        },
        textprops={
            "fontsize": 11,
        },
    )

    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(12)
        autotext.set_fontweight("bold")

    ax.set_title(
        PLOT_TITLE,
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    ax.set_aspect("equal")

    ax.legend(
        wedges,
        labels,
        title="Gatunek",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
    )

    fig.tight_layout()

    return fig, ax


def save_plot(fig, output_file=OUTPUT_FILE):
    """Zapisuje wykres do pliku PNG."""

    output_file = Path(output_file)

    fig.savefig(
        output_file,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
        format="png",
    )

    return output_file


def print_dataset_information(data):
    """Wyswietla podstawowe informacje o datasecie."""

    print_section("DATASET IRIS")

    print(f"Rozmiar datasetu: {data.shape}")
    print(f"Liczba obserwacji: {len(data)}")

    print()
    print("Kolumny datasetu:")

    for column in data.columns:
        print(f"  - {column}")

    print()
    print("Brakujace wartosci species:")

    print(data[SPECIES_COLUMN].isna().sum())


def print_statistics(statistics):
    """Wyswietla liczebnosci i udzialy procentowe."""

    print_section("LICZEBNOSC I UDZIAL PROCENTOWY")

    print(
        f"{'Gatunek':<20}"
        f"{'Liczebnosc':>15}"
        f"{'Udzial procentowy':>25}"
    )

    print("-" * TABLE_WIDTH)

    for species, row in statistics.iterrows():

        count = int(row["count"])
        percentage = row["percentage"]

        print(
            f"{species:<20}"
            f"{count:>15}"
            f"{percentage:>24.6f}%"
        )

    print("-" * TABLE_WIDTH)

    total_count = int(statistics["count"].sum())
    total_percentage = statistics["percentage"].sum()

    print(
        f"{'RAZEM':<20}"
        f"{total_count:>15}"
        f"{total_percentage:>24.6f}%"
    )


def print_explode_information(counts):
    """Wyswietla informacje o wysunietym wycinku."""

    print_section("WYBOR NAJWIEKSZEGO WYCINKA")

    max_count = counts.max()

    largest = counts[counts == max_count]

    selected = select_largest_species(counts)

    explode = calculate_explode(counts)

    print(f"Maksymalna liczebnosc: {max_count}")

    print(
        f"Liczba najwiekszych wycinkow: {len(largest)}"
    )

    print("Gatunki o maksymalnej liczebnosci:")

    for species in largest.index:
        print(f"  - {species}")

    if len(largest) > 1:
        print()
        print("Wystapil remis liczebnosci.")
        print("Wybrano pierwszy gatunek alfabetycznie.")

    print()
    print(f"Wysuniety gatunek: {selected}")
    print(f"Parametr explode: {explode}")
    print(f"Odleglosc wysuniecia: {EXPLODE_DISTANCE}")


def print_plot_information(counts, output_file):
    """Wyswietla parametry wygenerowanego wykresu."""

    print_section("INFORMACJE O WYKRESIE")

    print(f"Tytul: {PLOT_TITLE}")
    print(f"Liczba wycinkow: {len(counts)}")
    print(f"Liczba obserwacji: {counts.sum()}")

    print()
    print("Kolory gatunkow:")

    for species in counts.index:
        print(f"  {species}: {SPECIES_COLORS[species]}")

    print()
    print(f"Format procentow: {PERCENT_FORMAT}")
    print(f"Kat poczatkowy: {START_ANGLE}")
    print("Procenty na wykresie: TAK")
    print("Legenda: TAK")
    print("Wysuniety wycinek: TAK")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_file}")
    print(f"Rozmiar pliku: {output_file.stat().st_size} B")


def print_interpretation(counts):
    """Interpretuje proporcje gatunkow Iris."""

    print_section("INTERPRETACJA")

    percentages = calculate_percentages(counts)

    for species in counts.index:

        print(
            f"{species}: "
            f"{counts[species]} obserwacji, "
            f"{percentages[species]:.2f}% datasetu."
        )

    print()

    if counts.nunique() == 1:

        print("Wszystkie gatunki maja identyczna liczebnosc.")
        print("Dataset jest zbalansowany wzgledem gatunkow.")
        print("Kazdy gatunek stanowi jedna trzecia datasetu.")
        print("Nie istnieje jeden najwiekszy wycinek.")
        print("Wysuniecie wynika z przyjetej reguly remisu.")

    else:

        selected = select_largest_species(counts)

        print(f"Najliczniejszy gatunek: {selected}.")
        print("Gatunki nie maja identycznej liczebnosci.")

    print()
    print("Wykres kolowy przedstawia udzialy kategorii.")
    print("Suma udzialow wynosi 100%.")
    print("Zaokraglone etykiety moga sumowac sie do 99.9%.")
    print("Proporcje dotycza datasetu, a nie calej populacji.")


def main():
    """Glowna funkcja programu."""

    print_header()

    data = load_iris()

    validate_data(data)

    print_dataset_information(data)

    counts = calculate_counts(data)

    statistics = calculate_statistics(counts)

    print_statistics(statistics)

    print_explode_information(counts)

    fig, ax = create_plot(counts)

    try:
        output_file = save_plot(fig)
    finally:
        plt.close(fig)

    print_plot_information(counts, output_file)

    print_interpretation(counts)

    print()
    print("STATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
