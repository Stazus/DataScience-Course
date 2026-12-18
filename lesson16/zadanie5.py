"""Lekcja 16 - Zadanie 5 - Macierz korelacji."""

import numpy as np
import pandas as pd


SEED = 42
N_SAMPLES = 2000
TARGET = "MedHouseVal"


def make_california_housing(n_samples=2000, seed=42):
    """Generator California Housing z lekcji 12."""
    n = n_samples
    rng = np.random.default_rng(seed)

    latitude = rng.uniform(32.5, 41.5, n)
    longitude = rng.uniform(-123.5, -114.5, n)

    med_inc = rng.gamma(
        shape=2.0, scale=1.8, size=n
    ) + 0.5

    house_age = rng.integers(1, 55, n)

    ave_rooms = rng.normal(5.5, 1.5, n).clip(1, 15)

    ave_bedrms = (
        ave_rooms * rng.uniform(0.15, 0.25, n)
    ).clip(0.5, 5)

    population = rng.integers(50, 5000, n)
    ave_occup = rng.normal(3.0, 0.8, n).clip(1, 10)

    med_house_val = (
        med_inc * 0.6
        + (latitude - 36) * 0.15
        - (house_age / 100)
        + rng.normal(0, 0.3, n)
    ).clip(0.15, 5.0)

    return pd.DataFrame({
        "MedInc": med_inc.round(4),
        "HouseAge": house_age,
        "AveRooms": ave_rooms.round(4),
        "AveBedrms": ave_bedrms.round(4),
        "Population": population,
        "AveOccup": ave_occup.round(4),
        "Latitude": latitude.round(4),
        "Longitude": longitude.round(4),
        "MedHouseVal": med_house_val.round(4),
    })


def corr_to_char(r):
    """Mapuje wspolczynnik korelacji na znak."""
    if r >= 0.75:
        return "█"
    if r >= 0.50:
        return "▓"
    if r >= 0.25:
        return "▒"
    if r >= 0.05:
        return "░"
    if r > -0.05:
        return "·"
    if r > -0.25:
        return "-"
    if r > -0.50:
        return "="
    if r > -0.75:
        return "#"
    return "@"


def ascii_heatmap(M, labels):
    """Wyswietla macierz korelacji jako ASCII heatmap."""
    n = len(labels)
    short = [label[:7] for label in labels]

    print("\nASCII HEATMAP MACIERZY KORELACJI")
    print("-" * 100)

    print(
        " " * 13
        + "".join(f"{label:>9}" for label in short)
    )

    for i in range(n):
        row = f"{labels[i]:>12} "

        for j in range(n):
            r = M[i, j]
            cell = f"{corr_to_char(r)} {r:+.2f}"
            row += f"{cell:>9}"

        print(row)

    print("\nLEGENDA")
    print("  █  r >=  0.75")
    print("  ▓  r >=  0.50")
    print("  ▒  r >=  0.25")
    print("  ░  r >=  0.05")
    print("  ·  -0.05 < r < 0.05")
    print("  -  -0.25 < r <= -0.05")
    print("  =  -0.50 < r <= -0.25")
    print("  #  -0.75 < r <= -0.50")
    print("  @  r <= -0.75")


def top_correlations(C, labels, target=TARGET, k=3):
    """Zwraca najsilniejsze unikalne pary cech."""
    labels = list(labels)
    pairs = []

    for i in range(len(labels)):
        if labels[i] == target:
            continue

        for j in range(i + 1, len(labels)):
            if labels[j] == target:
                continue

            pairs.append((
                labels[i],
                labels[j],
                float(C[i, j]),
            ))

    pairs.sort(
        key=lambda pair: abs(pair[2]),
        reverse=True,
    )

    return pairs[:k]


def interpret_correlation(r):
    """Okresla sile i kierunek korelacji."""
    if r == 0:
        return "brak korelacji liniowej"

    magnitude = abs(r)

    if magnitude > 0.7:
        strength = "silna"
    elif magnitude > 0.3:
        strength = "umiarkowana"
    else:
        strength = "slaba"

    direction = "dodatnia" if r > 0 else "ujemna"

    return f"{strength} {direction}"


def explain_pair(feature1, feature2, r):
    """Interpretuje pare na podstawie generatora."""
    pair = {feature1, feature2}

    if pair == {"AveRooms", "AveBedrms"}:
        return (
            "Liczba sypialni jest generowana jako "
            "ulamek liczby pokoi. "
            "Wyjasnia to silna dodatnia korelacje."
        )

    if pair == {"Latitude", "Longitude"}:
        return (
            "Wspolrzedne sa generowane niezaleznie. "
            "Zaobserwowana korelacja moze wynikac "
            "z losowej zmiennosci proby."
        )

    return (
        "Generator nie narzuca bezposredniej "
        "zaleznosci miedzy tymi cechami. "
        "Korelacja moze wynikac z losowej "
        "zmiennosci proby."
    )


def main():
    print("=" * 100)
    print("LEKCJA 16 - ZADANIE 5 - MACIERZ KORELACJI")
    print("=" * 100)

    df = make_california_housing(
        n_samples=N_SAMPLES,
        seed=SEED,
    )

    print(f"\nRozmiar datasetu: {df.shape}")
    print(f"Liczba obserwacji: {len(df)}")
    print(f"Liczba cech: {len(df.columns) - 1}")
    print(f"Target: {TARGET}")
    print(f"Seed: {SEED}")

    print("\nPIERWSZE 5 OBSERWACJI")
    print(df.head().to_string(index=False))

    C = np.corrcoef(df.values.T)

    print(f"\nRozmiar macierzy korelacji: {C.shape}")

    ascii_heatmap(C, labels=df.columns)

    pairs = top_correlations(
        C,
        df.columns,
        target=TARGET,
        k=3,
    )

    print("\nTOP 3 PARY CECH WEDLUG |r|")
    print("-" * 100)

    print(
        f"{'Lp.':<5}"
        f"{'Cecha 1':<16}"
        f"{'Cecha 2':<16}"
        f"{'Pearson r':>12}"
        f"{'|r|':>12}"
        f"  {'Interpretacja'}"
    )

    for i, (f1, f2, r) in enumerate(pairs, 1):
        print(
            f"{i:<5}"
            f"{f1:<16}"
            f"{f2:<16}"
            f"{r:>+12.6f}"
            f"{abs(r):>12.6f}"
            f"  {interpret_correlation(r)}"
        )

    print("\nINTERPRETACJA TOP 3")
    print("-" * 100)

    for i, (f1, f2, r) in enumerate(pairs, 1):
        print(f"\n{i}. {f1} / {f2}")
        print(f"   Pearson r: {r:+.6f}")
        print(f"   {explain_pair(f1, f2, r)}")

    print("\nKORELACJA GEOGRAFICZNA")
    print("-" * 100)

    lat_idx = df.columns.get_loc("Latitude")
    lon_idx = df.columns.get_loc("Longitude")

    geo_r = C[lat_idx, lon_idx]

    print(f"Latitude / Longitude: {geo_r:+.6f}")
    print(interpret_correlation(geo_r))
    print("Wspolrzedne generowane sa niezaleznie.")

    print("\nPODSUMOWANIE")
    print("-" * 100)

    print("Macierz obejmuje wszystkie 9 zmiennych.")
    print("Ranking obejmuje tylko 8 cech.")
    print("Liczba unikalnych par cech: 28.")
    print("Pominieto diagonale, duplikaty oraz target.")
    print("Korelacja nie oznacza przyczynowosci.")

    print("=" * 100)


if __name__ == "__main__":
    main()
