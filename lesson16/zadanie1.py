"""Lekcja 16 - Zadanie 1 - Generowanie rozkladu normalnego."""

import math

import numpy as np


SEED = 42
N_SAMPLES = 1000
MU = 50
SIGMA = 10
BINS = 20
HEIGHT = 10


def generate_data():
    """Generuje 1000 probek z rozkladu normalnego."""
    rng = np.random.default_rng(seed=SEED)
    return rng.normal(
        loc=MU,
        scale=SIGMA,
        size=N_SAMPLES,
    )


def normal_cdf(x, mu, sigma):
    """Dystrybuanta rozkladu normalnego."""
    erf_vec = np.vectorize(math.erf)

    return 0.5 * (
        1.0 + erf_vec(
            (x - mu) / (sigma * np.sqrt(2))
        )
    )


def ascii_histogram(data, bins=20, height=10, label="Histogram"):
    """Rysuje tekstowy histogram danych."""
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
        f"    {edges[0]:>5.1f}"
        f"{' ' * max(bins - 12, 0)}"
        f"{edges[-1]:>5.1f}"
    )


def main():
    print("=" * 70)
    print("LEKCJA 16 - ZADANIE 1")
    print("Generowanie rozkladu normalnego")
    print("=" * 70)

    x = generate_data()

    lower = MU - SIGMA
    upper = MU + SIGMA

    mask = (x >= lower) & (x <= upper)

    count = int(np.count_nonzero(mask))
    empirical = float(mask.mean())

    theoretical = float(
        normal_cdf(upper, MU, SIGMA)
        - normal_cdf(lower, MU, SIGMA)
    )

    difference = abs(empirical - theoretical) * 100

    print("\nPARAMETRY ROZKLADU")
    print(f"Seed: {SEED}")
    print(f"Liczba obserwacji: {len(x)}")
    print(f"Srednia teoretyczna: {MU}")
    print(f"Odchylenie standardowe: {SIGMA}")

    print("\nSTATYSTYKI EMPIRYCZNE")
    print(f"Srednia: {x.mean():.4f}")
    print(f"Odchylenie: {x.std():.4f}")
    print(f"Minimum: {x.min():.4f}")
    print(f"Maksimum: {x.max():.4f}")

    print("\nREGULA JEDNEJ SIGMY")
    print(f"Przedzial: [{lower}, {upper}]")
    print(f"Obserwacje w przedziale: {count}/{len(x)}")
    print(f"Wynik empiryczny: {empirical:.2%}")
    print(f"Wynik teoretyczny: {theoretical:.2%}")
    print(f"Roznica: {difference:.4f} p.p.")

    ascii_histogram(
        x,
        bins=BINS,
        height=HEIGHT,
        label="N(50,10)",
    )

    print("\nGRANICE JEDNEGO ODCHYLENIA")
    print("|------[40]======[50]======[60]------|")
    print("       mu-sigma   mu      mu+sigma")
    print("Schemat granic: od 40 do 60.")

    print("\nINTERPRETACJA")
    print(
        "W rozkladzie normalnym okolo 68.27% "
        "wartosci miesci sie w przedziale mu +/- sigma."
    )
    print(
        "Wynik empiryczny moze roznic sie od "
        "teoretycznego z powodu losowosci probki."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
