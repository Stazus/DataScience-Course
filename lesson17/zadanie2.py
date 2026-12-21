"""Lekcja 17 - Zadanie 2 - Histogram z KDE."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


LESSON_NUMBER = 17
TASK_NUMBER = 2
TASK_TITLE = "Histogram z KDE"

N_SAMPLES = 1000
MEAN = 0
STD = 1
SEED = 42

N_BINS = 30
HIST_COLOR = "steelblue"
HIST_ALPHA = 0.7

MEAN_COLOR = "red"
MEAN_LINESTYLE = "--"

FIGURE_SIZE = (10, 6)
DPI = 150
TABLE_WIDTH = 80

PLOT_TITLE = "Histogram rozkladu normalnego z KDE"
X_LABEL = "Wartosc"
Y_LABEL = "Liczebnosc"

OUTPUT_FILE = Path(__file__).resolve().with_name(
    "zadanie2.png"
)


def print_header():
    """Wyswietla naglowek programu."""
    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)


def generate_data():
    """Generuje dane z rozkladu normalnego."""
    rng = np.random.default_rng(seed=SEED)

    return rng.normal(
        loc=MEAN,
        scale=STD,
        size=N_SAMPLES,
    )


def calculate_statistics(data):
    """Oblicza podstawowe statystyki opisowe."""
    return {
        "count": len(data),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "sample_std": float(np.std(data, ddof=1)),
        "median": float(np.median(data)),
        "variance": float(np.var(data)),
        "minimum": float(np.min(data)),
        "maximum": float(np.max(data)),
        "q1": float(np.percentile(data, 25)),
        "q3": float(np.percentile(data, 75)),
    }


def calculate_histogram(data):
    """Oblicza liczebnosci i granice przedzialow."""
    counts, edges = np.histogram(
        data,
        bins=N_BINS,
    )

    return counts, edges


def create_plot(data):
    """Tworzy histogram z krzywa KDE."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    sns.histplot(
        data,
        bins=N_BINS,
        kde=True,
        stat="count",
        color=HIST_COLOR,
        alpha=HIST_ALPHA,
        edgecolor="white",
        linewidth=0.8,
        label="Histogram",
        ax=ax,
    )

    # Konfiguracja krzywej KDE.
    for line in ax.get_lines():
        line.set_linewidth(2.5)
        line.set_color("navy")
        line.set_label("KDE")

    sample_mean = float(np.mean(data))

    # Pionowa linia sredniej arytmetycznej.
    ax.axvline(
        sample_mean,
        color=MEAN_COLOR,
        linestyle=MEAN_LINESTYLE,
        linewidth=2,
        label=f"Srednia = {sample_mean:.4f}",
    )

    ax.set_title(
        PLOT_TITLE,
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel(X_LABEL, fontsize=12)
    ax.set_ylabel(Y_LABEL, fontsize=12)

    ax.set_axisbelow(True)

    ax.grid(
        True,
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    return fig, ax


def save_plot(fig, output_file=OUTPUT_FILE):
    """Zapisuje wykres do pliku PNG."""
    output_file = Path(output_file)

    fig.savefig(
        output_file,
        dpi=DPI,
        bbox_inches="tight",
    )

    return output_file


def print_statistics(stats):
    """Wyswietla statystyki opisowe."""
    print("\nPARAMETRY ROZKLADU")
    print("-" * TABLE_WIDTH)

    print("Rozklad: normalny")
    print(f"Srednia teoretyczna: {MEAN}")
    print(f"Odchylenie teoretyczne: {STD}")
    print(f"Seed: {SEED}")

    print("\nSTATYSTYKI OPISOWE")
    print("-" * TABLE_WIDTH)

    print(f"Liczba obserwacji: {stats['count']}")
    print(f"Srednia:           {stats['mean']:.6f}")
    print(f"Odchylenie:        {stats['std']:.6f}")
    print(f"Odchylenie probki: {stats['sample_std']:.6f}")
    print(f"Mediana:           {stats['median']:.6f}")
    print(f"Wariancja:         {stats['variance']:.6f}")
    print(f"Minimum:           {stats['minimum']:.6f}")
    print(f"Maksimum:          {stats['maximum']:.6f}")
    print(f"Pierwszy kwartyl:  {stats['q1']:.6f}")
    print(f"Trzeci kwartyl:    {stats['q3']:.6f}")


def print_histogram(counts, edges):
    """Wyswietla tabele przedzialow histogramu."""
    print("\nTABELA HISTOGRAMU")
    print("-" * TABLE_WIDTH)

    print(
        f"{'Nr':>4}"
        f"{'Dolna granica':>18}"
        f"{'Gorna granica':>18}"
        f"{'Liczebnosc':>15}"
        f"{'Procent':>12}"
    )

    print("-" * TABLE_WIDTH)

    total = int(counts.sum())

    for i, count in enumerate(counts):
        percentage = 100 * count / total

        print(
            f"{i + 1:>4}"
            f"{edges[i]:>18.6f}"
            f"{edges[i + 1]:>18.6f}"
            f"{count:>15}"
            f"{percentage:>11.2f}%"
        )

    print("-" * TABLE_WIDTH)

    print(f"Liczba przedzialow: {len(counts)}")
    print(f"Suma liczebnosci: {total}")
    print(f"Szerokosc przedzialu: {edges[1] - edges[0]:.6f}")


def main():
    """Glowna funkcja programu."""
    print_header()

    data = generate_data()

    stats = calculate_statistics(data)

    counts, edges = calculate_histogram(data)

    print_statistics(stats)

    print_histogram(counts, edges)

    fig, ax = create_plot(data)

    try:
        output_file = save_plot(fig)
    finally:
        plt.close(fig)

    print("\nINFORMACJE O WYKRESIE")
    print("-" * TABLE_WIDTH)

    print(f"Liczba przedzialow: {N_BINS}")
    print(f"Kolor histogramu: {HIST_COLOR}")
    print(f"Przezroczystosc: {HIST_ALPHA}")
    print("Krzywa KDE: TAK")
    print(f"Kolor linii sredniej: {MEAN_COLOR}")
    print(f"Styl linii sredniej: {MEAN_LINESTYLE}")
    print(f"Polozenie sredniej: {stats['mean']:.6f}")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_file}")
    print(f"Rozmiar pliku: {output_file.stat().st_size} B")

    print("\nINTERPRETACJA")
    print("-" * TABLE_WIDTH)

    print("Histogram przedstawia rozklad 1000 obserwacji.")
    print("Dane pochodza z rozkladu normalnego N(0, 1).")
    print("KDE przedstawia wygladzony szacunek gestosci.")
    print("Krzywa KDE jest przeskalowana do liczebnosci.")
    print("Czerwona linia oznacza srednia probki.")
    print("Srednia probki jest bliska wartosci 0.")
    print("Odchylenie standardowe jest bliskie wartosci 1.")
    print("Parametry probki moga roznic sie od teoretycznych.")

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
