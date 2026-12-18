"""Lekcja 16 - Zadanie 4 - Korelacja Pearsona."""

import math

import numpy as np


SEED = 42
ALPHA = 0.05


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


def pearson_corr(x, y):
    """Reczna implementacja korelacji Pearsona."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    xm = x.mean()
    ym = y.mean()

    cov = np.mean((x - xm) * (y - ym))

    return float(cov / (x.std(ddof=0) * y.std(ddof=0)))


def corr_pvalue_approx(r, n):
    """Dwustronne p-value z aproksymacji normalnej."""
    t = r * np.sqrt(
        (n - 2) / max(1 - r ** 2, 1e-12)
    )

    return math.erfc(abs(t) / math.sqrt(2))


def regression_manual(x, y):
    """Reczne obliczenie wspolczynnikow regresji."""
    r = pearson_corr(x, y)

    a = r * y.std() / x.std()
    b = y.mean() - a * x.mean()

    return float(a), float(b)


def interpret_correlation(r):
    """Okresla sile i kierunek korelacji."""
    magnitude = abs(r)

    if magnitude > 0.7:
        strength = "silna"
    elif magnitude > 0.3:
        strength = "umiarkowana"
    else:
        strength = "slaba"

    if r > 0:
        direction = "dodatnia"
    elif r < 0:
        direction = "ujemna"
    else:
        return "Brak korelacji liniowej"

    return f"Korelacja {strength} {direction}"


def ascii_scatter(x, y, title, rows=20, cols=60):
    """Rysuje wykres punktowy ASCII z linia regresji."""
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    x_range = max(x_max - x_min, 1e-9)
    y_range = max(y_max - y_min, 1e-9)

    grid = [[" "] * cols for _ in range(rows)]

    # Punkty reprezentujace obserwacje.
    for xi, yi in zip(x, y):
        col = int(
            (xi - x_min) / x_range * (cols - 1)
        )

        row = rows - 1 - int(
            (yi - y_min) / y_range * (rows - 1)
        )

        if grid[row][col] == " ":
            grid[row][col] = "·"
        elif grid[row][col] == "·":
            grid[row][col] = "*"
        else:
            grid[row][col] = "#"

    # Linia regresji obliczona przez NumPy.
    slope, intercept = np.polyfit(x, y, 1)

    for col in range(cols):
        xi = x_min + col / (cols - 1) * x_range
        yi = slope * xi + intercept

        if not y_min <= yi <= y_max:
            continue

        row = rows - 1 - int(
            (yi - y_min) / y_range * (rows - 1)
        )

        if 0 <= row < rows:
            if grid[row][col] == " ":
                grid[row][col] = "─"

    print(f"\n{title}")
    print(f"y = {slope:.6f} * x {intercept:+.6f}")

    print(f"     Y max: {y_max:.2f}")

    for row in grid:
        print("    |" + "".join(row) + "|")

    print("     " + "─" * cols)
    print(f"     Y min: {y_min:.2f}")
    print(f"     X min: {x_min:.2f}   X max: {x_max:.2f}")

    print("\nLegenda:")
    print("  · = pojedyncza obserwacja")
    print("  * = dwie obserwacje")
    print("  # = co najmniej trzy obserwacje")
    print("  ─ = linia regresji")


def main():
    print("=" * 70)
    print("LEKCJA 16 - ZADANIE 4")
    print("Korelacja Pearsona")
    print("=" * 70)

    X, labels = make_synthetic_flowers()

    x = X[:, 2]
    y = X[:, 3]

    n = len(x)

    print(f"\nRozmiar datasetu: {X.shape}")
    print(f"Gatunki: {np.unique(labels)}")
    print(f"Liczba obserwacji: {n}")
    print("Zmienna X: petal_length")
    print("Zmienna Y: petal_width")

    print("\nSTATYSTYKI OPISOWE")
    print("-" * 70)

    print(f"Srednia X: {x.mean():.6f}")
    print(f"Srednia Y: {y.mean():.6f}")
    print(f"Odchylenie standardowe X: {x.std():.6f}")
    print(f"Odchylenie standardowe Y: {y.std():.6f}")

    r = pearson_corr(x, y)
    p_value = corr_pvalue_approx(r, n)

    r_numpy = float(np.corrcoef(x, y)[0, 1])

    print("\nKORELACJA PEARSONA")
    print("-" * 70)

    print(f"Pearson recznie: {r:+.10f}")
    print(f"Pearson NumPy:   {r_numpy:+.10f}")
    print(f"Roznica: {abs(r - r_numpy):.3e}")
    print(f"p-value (aproksymacja): {p_value:.6e}")
    print(f"Poziom istotnosci: {ALPHA}")

    if p_value < ALPHA:
        print("Korelacja istotna statystycznie.")
    else:
        print("Brak podstaw do odrzucenia H0: rho = 0.")

    print(f"Interpretacja: {interpret_correlation(r)}")

    a, b = regression_manual(x, y)

    a_numpy, b_numpy = np.polyfit(x, y, 1)

    print("\nREGRESJA LINIOWA")
    print("-" * 70)

    print(f"a recznie: {a:.10f}")
    print(f"a NumPy:   {a_numpy:.10f}")
    print(f"Roznica a: {abs(a - a_numpy):.3e}")

    print(f"b recznie: {b:.10f}")
    print(f"b NumPy:   {b_numpy:.10f}")
    print(f"Roznica b: {abs(b - b_numpy):.3e}")

    print(f"Rownanie regresji: y = {a:.6f} * x {b:+.6f}")

    ascii_scatter(
        x,
        y,
        title="petal_length vs petal_width",
        rows=20,
        cols=60,
    )

    print("\nINTERPRETACJA KONCOWA")
    print("-" * 70)

    print(interpret_correlation(r))

    if r > 0:
        print(
            "Wraz ze wzrostem dlugosci platka "
            "jego szerokosc ma tendencje do wzrostu."
        )
    elif r < 0:
        print(
            "Wraz ze wzrostem dlugosci platka "
            "jego szerokosc ma tendencje do spadku."
        )

    print(
        "Korelacja nie oznacza zwiazku "
        "przyczynowo-skutkowego."
    )

    print(
        "Wynik dotyczy calej populacji, "
        "obejmujacej trzy gatunki kwiatow."
    )

    print(
        "p-value jest przyblizeniem normalnym, "
        "a nie dokladnym wynikiem testu t."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
