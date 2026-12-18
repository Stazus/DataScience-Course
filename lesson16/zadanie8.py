"""Lekcja 16 - Zadanie 8 - Test chi-kwadrat."""

import math

import numpy as np
import pandas as pd


DATA_URL = (
    "https://raw.githubusercontent.com/"
    "datasciencedojo/datasets/master/titanic.csv"
)

LESSON_NUMBER = 16
TASK_NUMBER = 8
TASK_TITLE = "Test chi-kwadrat"

ALPHA = 0.05
N_SIMULATIONS = 3000
SEED = 43

TABLE_WIDTH = 90
BAR_WIDTH = 60


def load_titanic():
    """Wczytuje dataset Titanic."""
    return pd.read_csv(DATA_URL)


def prepare_contingency_table(df):
    """Tworzy tabele kontyngencji Pclass x Survived."""

    required_columns = ["Pclass", "Survived"]

    if not all(
        column in df.columns
        for column in required_columns
    ):
        raise ValueError(
            "Brak wymaganych kolumn."
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Dane zawieraja brakujace wartosci."
        )

    if not df["Pclass"].isin([1, 2, 3]).all():
        raise ValueError(
            "Niepoprawna klasa podrozy."
        )

    if not df["Survived"].isin([0, 1]).all():
        raise ValueError(
            "Niepoprawna wartosc Survived."
        )

    table = pd.crosstab(
        df["Pclass"],
        df["Survived"]
    )

    return table


def validate_observed(observed):
    """Sprawdza poprawnosc tabeli kontyngencji."""

    observed = np.asarray(
        observed,
        dtype=float
    )

    if observed.ndim != 2:
        raise ValueError(
            "Tabela musi byc dwuwymiarowa."
        )

    rows, cols = observed.shape

    if rows < 2 or cols < 2:
        raise ValueError(
            "Tabela musi miec co najmniej 2 x 2."
        )

    if not np.isfinite(observed).all():
        raise ValueError(
            "Tabela zawiera NaN lub nieskonczonosc."
        )

    if np.any(observed < 0):
        raise ValueError(
            "Liczebnosci nie moga byc ujemne."
        )

    if not np.equal(
        observed,
        np.floor(observed)
    ).all():
        raise ValueError(
            "Liczebnosci musza byc calkowite."
        )

    if observed.sum() <= 0:
        raise ValueError(
            "Suma liczebnosci musi byc dodatnia."
        )

    if np.any(observed.sum(axis=1) <= 0):
        raise ValueError(
            "Tabela zawiera pusty wiersz."
        )

    if np.any(observed.sum(axis=0) <= 0):
        raise ValueError(
            "Tabela zawiera pusta kolumne."
        )

    return observed


def expected_frequencies(observed):
    """Oblicza liczebnosci oczekiwane pod H0."""

    observed = validate_observed(observed)

    row_totals = observed.sum(axis=1)

    col_totals = observed.sum(axis=0)

    n_total = observed.sum()

    expected = np.outer(
        row_totals,
        col_totals
    ) / n_total

    return expected


def chi2_test(observed):
    """Reczna implementacja statystyki chi-kwadrat."""

    observed = validate_observed(observed)

    expected = expected_frequencies(
        observed
    )

    contributions = (
        (observed - expected) ** 2
        / expected
    )

    chi2_stat = contributions.sum()

    rows, cols = observed.shape

    dof = (rows - 1) * (cols - 1)

    return {
        "observed": observed,
        "expected": expected,
        "contributions": contributions,
        "chi2": float(chi2_stat),
        "dof": int(dof),
        "n_total": int(observed.sum()),
        "min_expected": float(expected.min()),
        "assumptions_met": bool(
            np.all(expected >= 5)
        ),
    }


def chi2_monte_carlo_pvalue(
    observed,
    n_sim=N_SIMULATIONS,
    seed=SEED,
):
    """Szacuje p-value metoda Monte Carlo."""

    observed = validate_observed(observed)

    if not isinstance(
        n_sim,
        (int, np.integer)
    ):
        raise ValueError(
            "Liczba symulacji musi byc calkowita."
        )

    if n_sim <= 0:
        raise ValueError(
            "Liczba symulacji musi byc dodatnia."
        )

    rng = np.random.default_rng(seed)

    n_total = int(observed.sum())

    expected = expected_frequencies(
        observed
    )

    observed_chi2 = (
        (observed - expected) ** 2
        / expected
    ).sum()

    probabilities = (
        expected.flatten()
        / n_total
    )

    count_extreme = 0

    for _ in range(n_sim):

        simulated = rng.multinomial(
            n_total,
            probabilities
        ).reshape(observed.shape)

        expected_sim = np.outer(
            simulated.sum(axis=1),
            simulated.sum(axis=0)
        ) / n_total

        # Zabezpieczenie przed dzieleniem przez zero.
        expected_sim = np.maximum(
            expected_sim,
            1e-9
        )

        chi2_sim = (
            (simulated - expected_sim) ** 2
            / expected_sim
        ).sum()

        if chi2_sim >= observed_chi2:
            count_extreme += 1

    return count_extreme / n_sim


def cramers_v(observed):
    """Oblicza wspolczynnik V Cramera."""

    result = chi2_test(observed)

    rows, cols = result["observed"].shape

    min_dim = min(
        rows - 1,
        cols - 1
    )

    value = math.sqrt(
        result["chi2"]
        / (result["n_total"] * min_dim)
    )

    return value


def interpret_strength(value):
    """Interpretuje sile zaleznosci."""

    if not math.isfinite(value):
        raise ValueError(
            "Wspolczynnik musi byc skonczony."
        )

    if not 0 <= value <= 1:
        raise ValueError(
            "Wspolczynnik musi nalezec do [0, 1]."
        )

    if value < 0.1:
        return "slaby"

    if value < 0.3:
        return "sredni"

    return "silny"


def percentage_table(table):
    """Oblicza procenty w kazdej klasie podrozy."""

    validate_observed(
        table.to_numpy()
    )

    return table.div(
        table.sum(axis=1),
        axis=0
    ) * 100


def ascii_stacked_bars(
    table,
    width=BAR_WIDTH
):
    """Rysuje procentowy wykres slupkowy ASCII."""

    if not isinstance(
        width,
        (int, np.integer)
    ):
        raise ValueError(
            "Szerokosc musi byc calkowita."
        )

    if width < 10:
        raise ValueError(
            "Szerokosc musi wynosic co najmniej 10."
        )

    if list(table.columns) != [0, 1]:
        raise ValueError(
            "Wymagane kolumny: 0 i 1."
        )

    pct = percentage_table(table)

    print("\nASCII STACKED BAR CHART")
    print("-" * TABLE_WIDTH)

    axis = [" "] * (width + 1)

    for percent in (0, 25, 50, 75, 100):

        position = round(
            percent / 100 * width
        )

        label = f"{percent}%"

        start = min(
            position,
            len(axis) - len(label)
        )

        axis[start:start + len(label)] = label

    print(" " * 12 + "".join(axis))

    for class_id, row in pct.iterrows():

        died_pct = float(row[0])

        survived_pct = float(row[1])

        died_chars = int(
            round(died_pct / 100 * width)
        )

        survived_chars = width - died_chars

        bar = (
            "." * died_chars
            + "#" * survived_chars
        )

        print(
            f"Klasa {class_id:<3} |{bar}|"
        )

        print(
            f"            Nie przezyli: "
            f"{died_pct:.2f}% | "
            f"Przezyli: {survived_pct:.2f}%"
        )

    print("\nLEGENDA")
    print("  . = Nie przezyli (0)")
    print("  # = Przezyli (1)")


def print_header():
    """Wyswietla naglowek programu."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)


def main():

    print_header()

    df = load_titanic()

    table = prepare_contingency_table(df)

    observed = table.to_numpy()

    result = chi2_test(observed)

    pct = percentage_table(table)

    print("\nDATASET TITANIC")
    print("-" * TABLE_WIDTH)

    print(f"Rozmiar datasetu: {df.shape}")

    print(f"Liczba pasazerow: {len(df)}")

    print("\nBrakujace wartosci:")

    print(
        df[["Pclass", "Survived"]]
        .isna()
        .sum()
    )

    print("\nHIPOTEZY STATYSTYCZNE")
    print("-" * TABLE_WIDTH)

    print(
        "H0: Klasa podrozy i przezycie "
        "sa niezalezne."
    )

    print(
        "H1: Klasa podrozy i przezycie "
        "sa zalezne."
    )

    print(
        f"Poziom istotnosci alpha: {ALPHA}"
    )

    print("\nTABELA KONTYNGENCJI")
    print("-" * TABLE_WIDTH)

    table_with_totals = table.copy()

    table_with_totals["Razem"] = (
        table.sum(axis=1)
    )

    table_with_totals.loc["Razem"] = (
        table_with_totals.sum(axis=0)
    )

    print(table_with_totals.to_string())

    print("\nWARTOSCI OCZEKIWANE")
    print("-" * TABLE_WIDTH)

    expected_df = pd.DataFrame(
        result["expected"],
        index=table.index,
        columns=table.columns,
    )

    print(expected_df.round(6).to_string())

    print("\nWERYFIKACJA ZALOZEN")
    print("-" * TABLE_WIDTH)

    print(
        "Minimalna wartosc oczekiwana: "
        f"{result['min_expected']:.6f}"
    )

    print(
        "Wszystkie wartosci oczekiwane >= 5:",
        result["assumptions_met"]
    )

    if not result["assumptions_met"]:
        print(
            "UWAGA: Niespelnione kryterium "
            "liczebnosci oczekiwanych."
        )

    print("\nSKLADOWE STATYSTYKI CHI-KWADRAT")
    print("-" * TABLE_WIDTH)

    contributions_df = pd.DataFrame(
        result["contributions"],
        index=table.index,
        columns=table.columns,
    )

    print(
        contributions_df
        .round(6)
        .to_string()
    )

    print("\nTEST CHI-KWADRAT")
    print("-" * TABLE_WIDTH)

    print(
        f"Statystyka chi2: "
        f"{result['chi2']:.12f}"
    )

    print(
        f"Stopnie swobody: "
        f"{result['dof']}"
    )

    print(
        f"Liczba obserwacji: "
        f"{result['n_total']}"
    )

    p_value = chi2_monte_carlo_pvalue(
        observed,
        n_sim=N_SIMULATIONS,
        seed=SEED,
    )

    print("\nSYMULACJA MONTE CARLO")
    print("-" * TABLE_WIDTH)

    print(
        f"Liczba symulacji: {N_SIMULATIONS}"
    )

    print(f"Seed: {SEED}")

    print(
        f"p-value Monte Carlo: "
        f"{p_value:.12f}"
    )

    if p_value == 0:
        print(
            "Zadna symulacja nie osiagnela "
            "obserwowanej statystyki chi2."
        )

        print(
            "Wynik 0 nie oznacza, ze "
            "rzeczywiste p-value wynosi zero."
        )

        print(
            "Rozdzielczosc symulacji: "
            f"{1 / N_SIMULATIONS:.12f}"
        )

    # Dla df = 2 rozklad chi-kwadrat
    # ma prosty wzor na prawdopodobienstwo ogonowe.

    if result["dof"] == 2:

        p_asymptotic = math.exp(
            -result["chi2"] / 2
        )

        print(
            "p-value asymptotyczne (df=2): "
            f"{p_asymptotic:.12e}"
        )

    v = cramers_v(observed)

    print("\nWSPOLCZYNNIK V CRAMERA")
    print("-" * TABLE_WIDTH)

    print(f"Cramer's V: {v:.12f}")

    print(
        f"Sila zaleznosci: "
        f"{interpret_strength(v)}"
    )

    print("\nPROCENTY WEDLUG KLASY")
    print("-" * TABLE_WIDTH)

    print(pct.round(4).to_string())

    ascii_stacked_bars(table)

    print("\nDECYZJA STATYSTYCZNA")
    print("-" * TABLE_WIDTH)

    print(
        "Decyzja na podstawie "
        "p-value Monte Carlo."
    )

    if p_value < ALPHA:

        print("p-value < alpha")

        print(
            "Odrzucamy hipoteze zerowa H0."
        )

        print(
            "Istnieje istotna statystycznie "
            "zaleznosc miedzy klasa podrozy "
            "a przezyciem."
        )

    else:

        print("p-value >= alpha")

        print(
            "Brak podstaw do odrzucenia H0."
        )

        print(
            "Nie wykazano istotnej "
            "statystycznie zaleznosci."
        )

    print("\nINTERPRETACJA")
    print("-" * TABLE_WIDTH)

    for class_id, row in pct.iterrows():

        print(
            f"Klasa {class_id}: "
            f"przezylo {row[1]:.2f}% "
            "pasazerow."
        )

    best_class = pct[1].idxmax()

    worst_class = pct[1].idxmin()

    difference = (
        pct.loc[best_class, 1]
        - pct.loc[worst_class, 1]
    )

    print(
        f"Najwyzszy odsetek przezycia: "
        f"klasa {best_class}."
    )

    print(
        f"Najnizszy odsetek przezycia: "
        f"klasa {worst_class}."
    )

    print(
        "Roznica miedzy najwyzszym "
        "a najnizszym odsetkiem: "
        f"{difference:.2f} p.p."
    )

    print(
        f"Sila zaleznosci wedlug V Cramera: "
        f"{interpret_strength(v)}."
    )

    print(
        "Zaleznosc statystyczna nie dowodzi "
        "zwiazku przyczynowego."
    )

    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
