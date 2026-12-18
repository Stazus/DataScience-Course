"""Lekcja 16 - Zadanie 7 - Test t dwoch prob."""

import math

import numpy as np
import pandas as pd


DATA_URL = (
    "https://raw.githubusercontent.com/"
    "datasciencedojo/datasets/master/titanic.csv"
)

ALPHA = 0.05
SEED = 42
N_PERMUTATIONS = 2000
TABLE_WIDTH = 90


def load_titanic():
    """Wczytuje dataset Titanic."""
    return pd.read_csv(DATA_URL)


def prepare_groups(df):
    """Dzieli pasazerow na dwie grupy."""
    age_survived = df.loc[
        df["Survived"] == 1, "Age"
    ].dropna().to_numpy(dtype=float)

    age_died = df.loc[
        df["Survived"] == 0, "Age"
    ].dropna().to_numpy(dtype=float)

    return age_survived, age_died


def validate_groups(a, b):
    """Sprawdza poprawnosc danych wejsciowych."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    for group in (a, b):
        if group.ndim != 1:
            raise ValueError(
                "Grupy musza byc jednowymiarowe."
            )

        if len(group) < 2:
            raise ValueError(
                "Kazda grupa musi miec co najmniej 2 elementy."
            )

        if not np.isfinite(group).all():
            raise ValueError(
                "Dane zawieraja niepoprawne wartosci."
            )

    return a, b


def normal_cdf(x, mu=0.0, sigma=1.0):
    """Dystrybuanta rozkladu normalnego."""
    if sigma <= 0:
        raise ValueError("Sigma musi byc dodatnia.")

    return 0.5 * (
        1 + math.erf(
            (x - mu) / (sigma * math.sqrt(2))
        )
    )


def welch_t_test(a, b):
    """Reczna implementacja testu t Welcha."""
    a, b = validate_groups(a, b)

    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)

    term1 = v1 / n1
    term2 = v2 / n2

    se = np.sqrt(term1 + term2)

    if se <= 0:
        raise ValueError(
            "Blad standardowy musi byc dodatni."
        )

    t_stat = (m1 - m2) / se

    # Stopnie swobody Welcha-Satterthwaite'a.
    df = (term1 + term2) ** 2 / (
        term1 ** 2 / (n1 - 1)
        + term2 ** 2 / (n2 - 1)
    )

    p_normal = 2 * (
        1 - normal_cdf(abs(t_stat))
    )

    return {
        "n1": n1,
        "n2": n2,
        "mean1": float(m1),
        "mean2": float(m2),
        "var1": float(v1),
        "var2": float(v2),
        "difference": float(m1 - m2),
        "standard_error": float(se),
        "t_stat": float(t_stat),
        "df": float(df),
        "p_normal": float(p_normal),
    }


def permutation_pvalue(
    a, b, n_perm=N_PERMUTATIONS, seed=SEED
):
    """Dwustronny test permutacyjny roznicy srednich."""
    a, b = validate_groups(a, b)

    if not isinstance(n_perm, (int, np.integer)):
        raise ValueError(
            "Liczba permutacji musi byc calkowita."
        )

    if n_perm <= 0:
        raise ValueError(
            "Liczba permutacji musi byc dodatnia."
        )

    rng = np.random.default_rng(seed)

    combined = np.concatenate([a, b])

    observed_diff = a.mean() - b.mean()

    n_a = len(a)
    count_extreme = 0

    for _ in range(n_perm):
        rng.shuffle(combined)

        perm_diff = (
            combined[:n_a].mean()
            - combined[n_a:].mean()
        )

        if abs(perm_diff) >= abs(observed_diff):
            count_extreme += 1

    return count_extreme / n_perm


def cohens_d(a, b):
    """Oblicza wielkosc efektu Cohena."""
    a, b = validate_groups(a, b)

    n1, n2 = len(a), len(b)

    v1 = a.var(ddof=1)
    v2 = b.var(ddof=1)

    pooled_std = np.sqrt(
        (
            (n1 - 1) * v1
            + (n2 - 1) * v2
        ) / (n1 + n2 - 2)
    )

    if pooled_std <= 0:
        raise ValueError(
            "Laczone odchylenie musi byc dodatnie."
        )

    return float(
        (a.mean() - b.mean()) / pooled_std
    )


def interpret_effect(d):
    """Interpretuje bezwzgledna wielkosc efektu."""
    magnitude = abs(d)

    if magnitude < 0.2:
        return "bardzo maly"
    if magnitude < 0.5:
        return "maly"
    if magnitude < 0.8:
        return "sredni"

    return "duzy"


def ascii_boxplot_two(
    a,
    b,
    label_a="Przezyli",
    label_b="Nie przezyli",
    width=60,
):
    """Rysuje dwa ASCII-boxploty na wspolnej skali."""
    a, b = validate_groups(a, b)

    if width < 10:
        raise ValueError(
            "Szerokosc wykresu musi wynosic co najmniej 10."
        )

    combined = np.concatenate([a, b])

    d_min = combined.min()
    d_max = combined.max()
    d_range = max(d_max - d_min, 1e-9)

    def position(value):
        return int(
            (value - d_min)
            / d_range
            * (width - 1)
        )

    def box_row(data, label):
        q1, median, q3 = np.percentile(
            data, [25, 50, 75]
        )

        lo, hi = data.min(), data.max()

        i_lo = position(lo)
        i_hi = position(hi)
        i_q1 = position(q1)
        i_q3 = position(q3)
        i_med = position(median)

        row = [" "] * width

        for i in range(i_lo, i_hi + 1):
            row[i] = "-"

        for i in range(i_q1, i_q3 + 1):
            row[i] = "="

        row[i_q1] = "|"
        row[i_q3] = "|"
        row[i_med] = "*"

        print(
            f"{label:<14} |{''.join(row)}|"
            f" mean={data.mean():.3f}"
        )

    print("\nASCII BOXPLOT")
    print("-" * TABLE_WIDTH)

    box_row(a, label_a)
    box_row(b, label_b)

    left = f"{d_min:.2f}"
    right = f"{d_max:.2f}"

    print(
        " " * 16
        + left
        + " " * max(
            width - len(left) - len(right), 1
        )
        + right
    )

    print("\nLEGENDA")
    print("  -  zakres od minimum do maksimum")
    print("  |  pierwszy i trzeci kwartyl")
    print("  =  rozstep miedzykwartylowy")
    print("  *  mediana")


def print_group_statistics(data, label):
    """Wyswietla statystyki opisowe grupy."""
    q1, median, q3 = np.percentile(
        data, [25, 50, 75]
    )

    print(f"\n{label}")
    print("-" * TABLE_WIDTH)

    print(f"Liczebnosc: {len(data)}")
    print(f"Srednia:    {data.mean():.6f}")
    print(f"Odchylenie: {data.std(ddof=1):.6f}")
    print(f"Minimum:    {data.min():.6f}")
    print(f"Q1:         {q1:.6f}")
    print(f"Mediana:    {median:.6f}")
    print(f"Q3:         {q3:.6f}")
    print(f"Maksimum:   {data.max():.6f}")


def main():
    print("=" * TABLE_WIDTH)
    print("LEKCJA 16 - ZADANIE 7 - TEST T DWOCH PROB")
    print("=" * TABLE_WIDTH)

    df = load_titanic()

    age_survived, age_died = prepare_groups(df)

    print("\nDATASET TITANIC")
    print("-" * TABLE_WIDTH)

    print(f"Rozmiar datasetu: {df.shape}")
    print(f"Liczba pasazerow: {len(df)}")
    print(f"Brakujace wartosci Age: {df['Age'].isna().sum()}")

    print_group_statistics(
        age_survived,
        "GRUPA 1 - PRZEZYLI"
    )

    print_group_statistics(
        age_died,
        "GRUPA 2 - NIE PRZEZYLI"
    )

    print("\nHIPOTEZY STATYSTYCZNE")
    print("-" * TABLE_WIDTH)

    print("H0: mu1 = mu2")
    print("H1: mu1 != mu2")
    print(f"Poziom istotnosci alpha: {ALPHA}")
    print("Rodzaj testu: dwustronny")

    result = welch_t_test(
        age_survived, age_died
    )

    p_perm = permutation_pvalue(
        age_survived,
        age_died,
        n_perm=N_PERMUTATIONS,
        seed=SEED,
    )

    d = cohens_d(
        age_survived, age_died
    )

    print("\nTEST T WELCHA")
    print("-" * TABLE_WIDTH)

    print(f"Roznica srednich: {result['difference']:+.6f}")
    print(f"Blad standardowy: {result['standard_error']:.6f}")
    print(f"Statystyka t:     {result['t_stat']:+.6f}")
    print(f"Stopnie swobody:  {result['df']:.6f}")
    print(f"p-value normalne: {result['p_normal']:.6f}")

    print("\nTEST PERMUTACYJNY")
    print("-" * TABLE_WIDTH)

    print(f"Liczba permutacji: {N_PERMUTATIONS}")
    print(f"Seed:              {SEED}")
    print(f"p-value:           {p_perm:.6f}")

    print("\nWIELKOSC EFEKTU COHENA")
    print("-" * TABLE_WIDTH)

    print(f"Cohen's d: {d:+.6f}")
    print(f"Wielkosc efektu: {interpret_effect(d)}")

    ascii_boxplot_two(
        age_survived,
        age_died,
        "Przezyli",
        "Nie przezyli",
    )

    print("\nDECYZJA STATYSTYCZNA")
    print("-" * TABLE_WIDTH)

    print("Decyzja na podstawie testu permutacyjnego.")

    if p_perm < ALPHA:
        print("p-value < alpha")
        print("Odrzucamy hipoteze zerowa H0.")
        print(
            "Roznica sredniego wieku jest "
            "istotna statystycznie."
        )
    else:
        print("p-value >= alpha")
        print("Brak podstaw do odrzucenia H0.")
        print(
            "Nie wykazano istotnej statystycznie "
            "roznicy sredniego wieku."
        )

    print("\nINTERPRETACJA")
    print("-" * TABLE_WIDTH)

    print(
        f"Sredni wiek osob, ktore przezyly: "
        f"{result['mean1']:.2f} lat."
    )

    print(
        f"Sredni wiek osob, ktore nie przezyly: "
        f"{result['mean2']:.2f} lat."
    )

    print(
        f"Roznica srednich: "
        f"{result['difference']:+.2f} roku."
    )

    print(
        f"Wielkosc efektu: "
        f"{interpret_effect(d)}."
    )

    print(
        "Istotnosc statystyczna i wielkosc efektu "
        "to rozne pojecia."
    )

    print(
        "Wynik nie dowodzi zwiazku przyczynowego "
        "miedzy wiekiem a przezyciem."
    )

    print(
        "Analiza obejmuje tylko pasazerow "
        "ze znanym wiekiem."
    )

    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
