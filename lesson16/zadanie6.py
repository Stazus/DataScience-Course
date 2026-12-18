"""Lekcja 16 - Zadanie 6 - Test t jednej probki."""

import math

import numpy as np
import pandas as pd


DATA_URL = (
    "https://raw.githubusercontent.com/"
    "datasciencedojo/datasets/master/titanic.csv"
)

MU_0 = 30.0
ALPHA = 0.05
TABLE_WIDTH = 80


def normal_cdf(x, mu=0.0, sigma=1.0):
    """Dystrybuanta rozkladu normalnego."""
    if sigma <= 0:
        raise ValueError("Sigma musi byc dodatnia.")

    return 0.5 * (
        1.0 + math.erf(
            (x - mu) / (sigma * math.sqrt(2))
        )
    )


def load_titanic():
    """Wczytuje dataset Titanic."""
    return pd.read_csv(DATA_URL)


def one_sample_t_test(x, mu_0=MU_0):
    """Test t jednej probki z aproksymacja normalna."""
    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError("Dane musza byc jednowymiarowe.")

    n = len(x)

    if n <= 30:
        raise ValueError(
            "Aproksymacja wymaga n > 30."
        )

    if not np.isfinite(x).all():
        raise ValueError("Dane zawieraja niepoprawne wartosci.")

    mean = float(x.mean())
    std = float(x.std(ddof=1))

    if std <= 0:
        raise ValueError(
            "Odchylenie standardowe musi byc dodatnie."
        )

    standard_error = std / np.sqrt(n)

    t_stat = (mean - mu_0) / standard_error

    p_value = 2 * (
        1 - normal_cdf(abs(t_stat), 0, 1)
    )

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "standard_error": float(standard_error),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "df": n - 1,
    }


def ascii_mean_plot(mean, mu_0, width=60):
    """Pozycja sredniej empirycznej i hipotetycznej."""
    margin = max(abs(mean - mu_0) * 0.5, 0.1)

    lower = min(mean, mu_0) - margin
    upper = max(mean, mu_0) + margin

    def position(value):
        return round(
            (value - lower)
            / (upper - lower)
            * (width - 1)
        )

    mean_pos = position(mean)
    mu_pos = position(mu_0)

    axis = ["-"] * width
    axis[0] = "|"
    axis[-1] = "|"

    if mean_pos == mu_pos:
        axis[mean_pos] = "*"
    else:
        axis[mean_pos] = "X"
        axis[mu_pos] = "M"

    print("\nASCII - POROWNANIE SREDNICH")
    print("-" * TABLE_WIDTH)

    print("".join(axis))

    print(
        f"{lower:.4f}"
        f"{upper:>{width - len(f'{lower:.4f}')}.4f}"
    )

    print(f"\nX - srednia empiryczna:   {mean:.6f}")
    print(f"M - srednia hipotetyczna: {mu_0:.6f}")

    if mean_pos == mu_pos:
        print("* - obie srednie w tej samej pozycji")


def print_header():
    print("=" * TABLE_WIDTH)
    print("LEKCJA 16 - ZADANIE 6 - TEST T JEDNEJ PROBKI")
    print("=" * TABLE_WIDTH)


def main():
    print_header()

    df = load_titanic()

    ages = df["Age"].dropna().values

    print("\nDATASET TITANIC")
    print("-" * TABLE_WIDTH)
    print(f"Rozmiar datasetu: {df.shape}")
    print(f"Liczba pasazerow: {len(df)}")
    print(f"Brakujace wartosci Age: {df['Age'].isna().sum()}")
    print(f"Liczebnosc proby: {len(ages)}")

    print("\nHIPOTEZY STATYSTYCZNE")
    print("-" * TABLE_WIDTH)
    print(f"H0: mu = {MU_0:.2f}")
    print(f"H1: mu != {MU_0:.2f}")
    print(f"Poziom istotnosci alpha: {ALPHA:.2f}")
    print("Rodzaj testu: dwustronny")

    result = one_sample_t_test(ages, MU_0)

    print("\nWYNIKI OBLICZEN")
    print("-" * TABLE_WIDTH)

    print(f"Liczebnosc proby:       {result['n']}")
    print(f"Stopnie swobody:        {result['df']}")
    print(f"Srednia empiryczna:     {result['mean']:.6f}")
    print(f"Srednia hipotetyczna:   {MU_0:.6f}")
    print(f"Odchylenie standardowe: {result['std']:.6f}")
    print(f"Blad standardowy:       {result['standard_error']:.6f}")
    print(f"Statystyka t:           {result['t_stat']:+.6f}")
    print(f"p-value:                {result['p_value']:.6f}")
    print("Metoda p-value: aproksymacja normalna")

    difference = result["mean"] - MU_0

    print(f"Roznica srednich:       {difference:+.6f}")

    ascii_mean_plot(result["mean"], MU_0)

    print("\nDECYZJA STATYSTYCZNA")
    print("-" * TABLE_WIDTH)

    if result["p_value"] < ALPHA:
        print("p-value < alpha")
        print("Odrzucamy hipoteze zerowa H0.")
        print(
            "Sredni wiek rozni sie istotnie "
            "statystycznie od 30 lat."
        )
    else:
        print("p-value >= alpha")
        print("Brak podstaw do odrzucenia hipotezy H0.")
        print(
            "Nie wykazano istotnej statystycznie "
            "roznicy wzgledem 30 lat."
        )

    print("\nINTERPRETACJA")
    print("-" * TABLE_WIDTH)

    print(
        f"Sredni wiek w probie wynosi "
        f"{result['mean']:.2f} lat."
    )

    print(
        f"Roznica wzgledem 30 lat wynosi "
        f"{abs(difference):.2f} roku."
    )

    print(
        "Brak podstaw do odrzucenia H0 "
        "nie oznacza udowodnienia jej prawdziwosci."
    )

    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
