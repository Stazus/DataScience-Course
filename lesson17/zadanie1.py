"""Lekcja 17 - Zadanie 1 - Podstawowy wykres liniowy."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


LESSON_NUMBER = 17
TASK_NUMBER = 1
TASK_TITLE = "Podstawowy wykres liniowy"

X_MIN = -10
X_MAX = 10
N_POINTS = 100

FIGURE_SIZE = (10, 6)
DPI = 150
TABLE_WIDTH = 80

PLOT_TITLE = "Funkcja kwadratowa"
X_LABEL = "X"
Y_LABEL = "Y"

OUTPUT_FILE = Path(__file__).resolve().with_name(
    "zadanie1.png"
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
    """Generuje 100 punktow funkcji y = x**2."""
    x = np.linspace(X_MIN, X_MAX, N_POINTS)
    y = x ** 2

    return x, y


def create_plot(x, y):
    """Tworzy wykres funkcji kwadratowej."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(
        x,
        y,
        color="royalblue",
        linewidth=2,
        label="y = x²",
    )

    ax.set_title(
        PLOT_TITLE,
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel(X_LABEL, fontsize=12)
    ax.set_ylabel(Y_LABEL, fontsize=12)

    ax.set_xlim(X_MIN, X_MAX)

    ax.set_xticks(
        np.arange(X_MIN, X_MAX + 1, 2)
    )

    ax.set_yticks(
        np.arange(0, 101, 20)
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    ax.legend(loc="upper center")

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


def print_data_summary(x, y):
    """Wyswietla informacje o wygenerowanych danych."""
    print("\nPARAMETRY FUNKCJI")
    print("-" * TABLE_WIDTH)

    print("Funkcja: y = x^2")
    print(f"Liczba punktow: {len(x)}")
    print(f"Minimalne X: {x.min():.6f}")
    print(f"Maksymalne X: {x.max():.6f}")
    print(f"Minimalne Y w probce: {y.min():.6f}")
    print(f"Maksymalne Y w probce: {y.max():.6f}")

    print("\nWYBRANE WARTOSCI FUNKCJI")
    print("-" * TABLE_WIDTH)

    print(f"{'X':>12} {'Y = X^2':>15}")

    for value in [-10, -5, -2, 0, 2, 5, 10]:
        print(
            f"{value:>12.2f} "
            f"{value ** 2:>15.2f}"
        )


def main():
    """Glowna funkcja programu."""
    print_header()

    x, y = generate_data()

    print_data_summary(x, y)

    fig, ax = create_plot(x, y)

    try:
        output_file = save_plot(fig)
    finally:
        plt.close(fig)

    print("\nINFORMACJE O WYKRESIE")
    print("-" * TABLE_WIDTH)

    print(f"Tytul: {PLOT_TITLE}")
    print(f"Os X: {X_LABEL}")
    print(f"Os Y: {Y_LABEL}")
    print("Siatka: TAK")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_file}")
    print(f"Rozmiar pliku: {output_file.stat().st_size} B")

    print("\nINTERPRETACJA")
    print("-" * TABLE_WIDTH)

    print("Wykres funkcji kwadratowej jest parabola.")
    print("Ramiona paraboli sa skierowane do gory.")
    print("Funkcja jest symetryczna wzgledem osi Y.")
    print("Wierzcholek paraboli znajduje sie w (0, 0).")
    print("Funkcja maleje dla x < 0.")
    print("Funkcja rosnie dla x > 0.")

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
