"""Lekcja 16 - Zadanie 3 - Analiza rozkladu kwiatow."""

import math

import numpy as np


SEED = 42
ALPHA = 0.05

_erf_vec = np.vectorize(math.erf)


def make_synthetic_flowers(seed=SEED):
    """Generuje 150 kwiatow nalezacych do trzech gatunkow."""
    rng = np.random.default_rng(seed)
    n_per = 50

    means = np.array([
        [5.0, 3.4, 1.5, 0.25],
        [5.9, 2.8, 4.3, 1.30],
        [6.6, 3.0, 5.6, 2.00],
    ])

    std = np.array([0.35, 0.35, 0.45, 0.30])

    X_parts = [
        rng.normal(
            loc=means[i],
            scale=std,
            size=(n_per, 4),
        )
        for i in range(3)
    ]

    X = np.vstack(X_parts)
    y = np.repeat(["A", "B", "C"], n_per)

    return X, y


def skewness(x):
    """Oblicza skosnosc rozkladu."""
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 3))


def kurtosis_excess(x):
    """Oblicza kurtoze nadmiarowa."""
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 4) - 3)


def jarque_bera_manual(x):
    """Reczna implementacja testu Jarque-Bera."""
    n = len(x)

    sk = skewness(x)
    ku = kurtosis_excess(x)

    jb = n / 6.0 * (sk ** 2 + ku ** 2 / 4.0)

    p_value = math.exp(-jb / 2)

    return jb, p_value, sk, ku


def normal_cdf(z):
    """Dystrybuanta standardowego rozkladu normalnego."""
    return 0.5 * (1 + _erf_vec(z / np.sqrt(2)))


def normal_ppf(p, iterations=60):
    """Odwrotna dystrybuanta obliczana przez bisekcje."""
    p = np.asarray(p)

    lo = np.full_like(p, -8.0, dtype=float)
    hi = np.full_like(p, 8.0, dtype=float)

    for _ in range(iterations):
        mid = (lo + hi) / 2
        cdf = normal_cdf(mid)

        lo = np.where(cdf < p, mid, lo)
        hi = np.where(cdf >= p, mid, hi)

    return (lo + hi) / 2


def ascii_histogram(data, bins=20, height=10, label="Histogram"):
    """Rysuje histogram tekstowy."""
    counts, edges = np.histogram(data, bins=bins)

    max_count = max(int(counts.max()), 1)

    scaled = np.round(
        counts / max_count * height
    ).astype(int)

    print(f"\n{label} (max={max_count}):")

    for h in range(height, 0, -1):
        row = "".join(
            "█" if s >= h else " "
            for s in scaled
        )
        print(f"    {row}")

    print("    " + "─" * bins)

    print(
        f"    {edges[0]:>5.2f}"
        f"{' ' * max(bins - 10, 0)}"
        f"{edges[-1]:>5.2f}"
    )


def ascii_qq_plot(data, name="", rows=12, cols=40):
    """Porownuje kwantyle empiryczne i teoretyczne."""
    n = len(data)

    sorted_data = np.sort(data)

    z_empirical = (
        sorted_data - sorted_data.mean()
    ) / sorted_data.std()

    p = (np.arange(1, n + 1) - 0.5) / n

    z_theoretical = normal_ppf(p)

    # Wspolny zakres obu osi.
    lower = min(
        z_theoretical.min(),
        z_empirical.min(),
    )

    upper = max(
        z_theoretical.max(),
        z_empirical.max(),
    )

    span = upper - lower

    grid = [[" "] * cols for _ in range(rows)]

    # Idealna linia y = x.
    for col in range(cols):
        row = rows - 1 - round(
            col / (cols - 1) * (rows - 1)
        )
        grid[row][col] = "·"

    # Kwantyle empiryczne i teoretyczne.
    for xt, ye in zip(z_theoretical, z_empirical):
        col = round(
            (xt - lower) / span * (cols - 1)
        )

        row = rows - 1 - round(
            (ye - lower) / span * (rows - 1)
        )

        grid[row][col] = "*"

    print(f"\nQ-Q plot: {name}")
    print("(* = dane, · = idealna linia y=x)")

    for row in grid:
        print("    |" + "".join(row) + "|")

    print("     " + "─" * cols)

    print(
        f"     Kwantyle teoretyczne: "
        f"{lower:+.2f} .. {upper:+.2f}"
    )


def analyze_group(data, name):
    """Analizuje normalnosc rozkladu wybranej grupy."""
    jb, p_value, sk, ku = jarque_bera_manual(data)

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print(f"Liczba obserwacji: {len(data)}")
    print(f"Srednia: {data.mean():.4f}")
    print(f"Odchylenie standardowe: {data.std():.4f}")
    print(f"Skosnosc: {sk:+.4f}")
    print(f"Kurtoza nadmiarowa: {ku:+.4f}")
    print(f"Statystyka JB: {jb:.6f}")
    print(f"p-value: {p_value:.6f}")

    if p_value < ALPHA:
        verdict = "Odrzucamy hipoteze o normalnosci."
    else:
        verdict = "Brak podstaw do odrzucenia normalnosci."

    print(f"Wniosek: {verdict}")

    ascii_histogram(
        data,
        bins=20,
        height=10,
        label=f"Histogram - {name}",
    )

    ascii_qq_plot(data, name)

    return jb, p_value


def main():
    print("=" * 70)
    print("LEKCJA 16 - ZADANIE 3")
    print("Analiza rozkladu kwiatow")
    print("=" * 70)

    X, y = make_synthetic_flowers()

    sepal_length = X[:, 0]

    print(f"\nRozmiar datasetu: {X.shape}")
    print(f"Gatunki: {np.unique(y)}")
    print("Analizowana cecha: sepal_length")
    print(f"Poziom istotnosci: {ALPHA}")

    results = {}

    results["Cala populacja"] = analyze_group(
        sepal_length,
        "Cala populacja",
    )

    for species in np.unique(y):
        name = f"Gatunek {species}"

        results[name] = analyze_group(
            sepal_length[y == species],
            name,
        )

    print("\n" + "=" * 70)
    print("PODSUMOWANIE TESTU JARQUE-BERA")
    print("=" * 70)

    print(f"{'Grupa':<20} {'JB':>12} {'p-value':>12} {'Wniosek':>18}")
    print("-" * 70)

    for name, (jb, p_value) in results.items():
        verdict = (
            "Odrzucenie H0"
            if p_value < ALPHA
            else "Brak odrzucenia H0"
        )

        print(
            f"{name:<20} {jb:>12.6f} "
            f"{p_value:>12.6f} {verdict:>18}"
        )

    print("\nINTERPRETACJA")

    print(
        "Poszczegolne gatunki wygenerowano "
        "z rozkladow normalnych o roznych srednich."
    )

    print(
        "Cala populacja jest mieszanina tych rozkladow, "
        "ktora nie musi miec rozkladu normalnego."
    )

    print(
        "Brak odrzucenia H0 nie jest dowodem normalnosci."
    )

    print(
        "Test JB wykorzystuje skosnosc i kurtoze, "
        "a jego p-value jest asymptotyczne."
    )

    print(
        "Wyniki testu nalezy interpretowac "
        "razem z histogramami i wykresami Q-Q."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
