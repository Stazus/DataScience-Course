"""Lekcja 16 - Zadanie 2 - Obliczanie prawdopodobienstw."""

import math

import numpy as np


MU = 100
SIGMA = 15

_erf_vec = np.vectorize(math.erf)


def normal_cdf(x, mu, sigma):
    """Dystrybuanta rozkladu normalnego przez math.erf."""
    return 0.5 * (
        1.0 + _erf_vec(
            (x - mu) / (sigma * np.sqrt(2))
        )
    )


def calculate_probabilities():
    """Oblicza trzy wymagane prawdopodobienstwa."""
    p1 = float(normal_cdf(85, MU, SIGMA))

    p2 = float(1 - normal_cdf(120, MU, SIGMA))

    p3 = float(
        normal_cdf(110, MU, SIGMA)
        - normal_cdf(90, MU, SIGMA)
    )

    return p1, p2, p3


def main():
    print("=" * 70)
    print("LEKCJA 16 - ZADANIE 2")
    print("Obliczanie prawdopodobienstw (recznie)")
    print("=" * 70)

    print("\nPARAMETRY ROZKLADU")
    print(f"Rozklad normalny: N({MU}, {SIGMA})")
    print(f"Srednia: {MU}")
    print(f"Odchylenie standardowe: {SIGMA}")

    p1, p2, p3 = calculate_probabilities()

    print("\nWYNIKI OBLICZEN")
    print("-" * 70)

    print("1. P(X < 85)")
    print("   Wzor: normal_cdf(85, 100, 15)")
    print(f"   Prawdopodobienstwo: {p1:.8f}")
    print(f"   Wynik procentowy: {p1:.2%}")

    print("\n2. P(X > 120)")
    print("   Wzor: 1 - normal_cdf(120, 100, 15)")
    print(f"   Prawdopodobienstwo: {p2:.8f}")
    print(f"   Wynik procentowy: {p2:.2%}")

    print("\n3. P(90 < X < 110)")
    print("   Wzor: normal_cdf(110, 100, 15)")
    print("         - normal_cdf(90, 100, 15)")
    print(f"   Prawdopodobienstwo: {p3:.8f}")
    print(f"   Wynik procentowy: {p3:.2%}")

    print("\nINTERPRETACJA WYNIKOW")
    print("-" * 70)

    print(
        f"1. Prawdopodobienstwo uzyskania wartosci "
        f"mniejszej niz 85 wynosi {p1:.2%}."
    )

    print(
        f"2. Prawdopodobienstwo uzyskania wartosci "
        f"wiekszej niz 120 wynosi {p2:.2%}."
    )

    print(
        f"3. Prawdopodobienstwo uzyskania wartosci "
        f"pomiedzy 90 a 110 wynosi {p3:.2%}."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
