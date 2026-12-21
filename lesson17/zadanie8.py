"""Lekcja 17 - Zadanie 8 - Heatmap korelacji."""

import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


LESSON_NUMBER = 17
TASK_NUMBER = 8
TASK_TITLE = "Heatmap korelacji"

DATASET_NAME = "tips"

NUMERIC_COLUMNS = (
    "total_bill",
    "tip",
    "size",
)

CORRELATION_METHOD = "pearson"
CORRELATION_MIN = -1.0
CORRELATION_MAX = 1.0
CORRELATION_CENTER = 0.0

ANNOTATIONS = True
ANNOTATION_FORMAT = ".2f"
ANNOTATION_SIZE = 14

COLOR_MAP = "coolwarm"
SQUARE_CELLS = True
LINE_WIDTH = 1.0
LINE_COLOR = "white"

FIGURE_SIZE = (9, 7)
DPI = 150

PLOT_TITLE = "Macierz korelacji - dataset Tips"
COLORBAR_LABEL = "Wspolczynnik korelacji Pearsona"

TABLE_WIDTH = 90
TOLERANCE = 1e-12

OUTPUT_FILE = Path(__file__).resolve().with_suffix(".png")


def print_header():
    """Wyswietla naglowek programu."""

    print("=" * TABLE_WIDTH)
    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )
    print("=" * TABLE_WIDTH)


def print_section(title):
    """Wyswietla naglowek sekcji."""

    print(f"\n{title}")
    print("-" * TABLE_WIDTH)


def load_tips():
    """Wczytuje dataset Tips z biblioteki Seaborn."""

    return sns.load_dataset(DATASET_NAME)


def validate_dataset(df):
    """Sprawdza poprawnosc danych wejsciowych."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Dane musza byc obiektem DataFrame.")

    if df.empty:
        raise ValueError("Dataset nie moze byc pusty.")

    if not df.columns.is_unique:
        raise ValueError("Nazwy kolumn musza byc unikalne.")

    missing = [
        column
        for column in NUMERIC_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Brak wymaganych kolumn: {missing}"
        )


def select_numeric_data(df):
    """Wybiera i sprawdza wszystkie kolumny numeryczne."""

    validate_dataset(df)

    numeric = df.select_dtypes(
        include="number"
    ).copy()

    if numeric.empty:
        raise ValueError(
            "Brak danych numerycznych."
        )

    if len(numeric.columns) < 2:
        raise ValueError(
            "Wymagane sa co najmniej dwie kolumny."
        )

    missing = [
        column
        for column in NUMERIC_COLUMNS
        if column not in numeric.columns
    ]

    if missing:
        raise ValueError(
            f"Kolumny nie sa numeryczne: {missing}"
        )

    if len(numeric) < 2:
        raise ValueError(
            "Wymagane sa co najmniej dwie obserwacje."
        )

    if numeric.isna().any().any():
        raise ValueError(
            "Dane zawieraja brakujace wartosci."
        )

    if not np.isfinite(
        numeric.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Dane zawieraja wartosci nieskonczone."
        )

    constant_columns = numeric.columns[
        numeric.nunique() < 2
    ].tolist()

    if constant_columns:
        raise ValueError(
            "Korelacja nie jest okreslona "
            f"dla stalych kolumn: {constant_columns}"
        )

    return numeric


def validate_correlation_matrix(corr):
    """Sprawdza wlasciwosci macierzy korelacji."""

    if not isinstance(corr, pd.DataFrame):
        raise TypeError(
            "Macierz musi byc obiektem DataFrame."
        )

    if corr.empty:
        raise ValueError(
            "Macierz korelacji jest pusta."
        )

    rows, columns = corr.shape

    if rows != columns:
        raise ValueError(
            "Macierz korelacji musi byc kwadratowa."
        )

    if not corr.index.equals(corr.columns):
        raise ValueError(
            "Etykiety wierszy i kolumn musza byc zgodne."
        )

    if not corr.columns.is_unique:
        raise ValueError(
            "Etykiety macierzy musza byc unikalne."
        )

    values = corr.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Macierz zawiera niepoprawne wartosci."
        )

    if not np.allclose(
        values,
        values.T,
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            "Macierz korelacji nie jest symetryczna."
        )

    if not np.allclose(
        np.diag(values),
        1.0,
        atol=TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            "Przekatna macierzy musi zawierac jedynki."
        )

    if np.any(
        np.abs(values) > 1.0 + TOLERANCE
    ):
        raise ValueError(
            "Korelacje musza nalezec do zakresu [-1, 1]."
        )

    eigenvalues = np.linalg.eigvalsh(values)

    if np.any(eigenvalues < -TOLERANCE):
        raise ValueError(
            "Macierz nie jest dodatnio polokreslona."
        )


def calculate_correlation(df):
    """Oblicza macierz korelacji Pearsona."""

    numeric = select_numeric_data(df)

    corr = numeric.corr(
        method=CORRELATION_METHOD
    )

    validate_correlation_matrix(corr)

    return corr


def calculate_statistics(df):
    """Oblicza statystyki opisowe danych numerycznych."""

    numeric = select_numeric_data(df)

    return numeric.describe()


def get_correlation_pairs(corr):
    """Zwraca unikalne pary zmiennych i ich korelacje."""

    validate_correlation_matrix(corr)

    pairs = []

    for first, second in combinations(
        corr.columns, 2
    ):
        pairs.append(
            (
                first,
                second,
                float(corr.loc[first, second]),
            )
        )

    return sorted(
        pairs,
        key=lambda item: abs(item[2]),
        reverse=True,
    )


def describe_correlation(value):
    """Opisuje kierunek i sile korelacji."""

    if not np.isfinite(value):
        raise ValueError(
            "Korelacja musi byc liczba skonczona."
        )

    if abs(value) > 1.0 + TOLERANCE:
        raise ValueError(
            "Korelacja poza zakresem [-1, 1]."
        )

    magnitude = abs(value)

    if magnitude <= TOLERANCE:
        return "Brak korelacji liniowej"

    if magnitude >= 0.9:
        strength = "Bardzo silna"
    elif magnitude >= 0.7:
        strength = "Silna"
    elif magnitude >= 0.4:
        strength = "Umiarkowana"
    elif magnitude >= 0.2:
        strength = "Slaba"
    else:
        strength = "Bardzo slaba"

    direction = (
        "dodatnia" if value > 0 else "ujemna"
    )

    return f"{strength} {direction} korelacja"


def create_plot(corr):
    """Tworzy mape cieplna korelacji."""

    validate_correlation_matrix(corr)

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The set_bad function will be deprecated.*",
            category=PendingDeprecationWarning,
            module=r"seaborn\.matrix",
        )

        sns.heatmap(
            corr,
            annot=ANNOTATIONS,
            fmt=ANNOTATION_FORMAT,
            cmap=COLOR_MAP,
            square=SQUARE_CELLS,
            vmin=CORRELATION_MIN,
            vmax=CORRELATION_MAX,
            center=CORRELATION_CENTER,
            linewidths=LINE_WIDTH,
            linecolor=LINE_COLOR,
            annot_kws={
                "size": ANNOTATION_SIZE,
                "weight": "bold",
            },
            cbar=True,
            cbar_kws={
                "label": COLORBAR_LABEL,
                "ticks": [
                    -1.0,
                    -0.5,
                    0.0,
                    0.5,
                    1.0,
                ],
                "shrink": 0.85,
            },
            ax=ax,
        )

    ax.set_title(
        PLOT_TITLE,
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    ax.set_xlabel(
        "Zmienne numeryczne",
        fontsize=11,
        labelpad=12,
    )

    ax.set_ylabel(
        "Zmienne numeryczne",
        fontsize=11,
        labelpad=12,
    )

    ax.tick_params(
        axis="x",
        labelrotation=0,
        labelsize=11,
    )

    ax.tick_params(
        axis="y",
        labelrotation=0,
        labelsize=11,
    )

    fig.tight_layout()

    return fig, ax


def save_plot(fig, output_file=OUTPUT_FILE):
    """Zapisuje wykres do pliku PNG."""

    output_file = Path(output_file)

    fig.savefig(
        output_file,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
        format="png",
    )

    if not output_file.is_file():
        raise RuntimeError(
            "Nie utworzono pliku PNG."
        )

    if output_file.stat().st_size == 0:
        raise RuntimeError(
            "Utworzony plik PNG jest pusty."
        )

    return output_file


def print_dataset_information(df, numeric):
    """Wyswietla informacje o zbiorze danych."""

    print_section("DATASET TIPS")

    print(f"Rozmiar datasetu: {df.shape}")
    print(f"Liczba obserwacji: {len(df)}")

    print("\nKolumny datasetu:")

    for column in df.columns:
        print(f"  - {column}")

    print("\nTypy danych:")
    print(df.dtypes.to_string())

    print("\nKolumny numeryczne:")

    for column in numeric.columns:
        print(f"  - {column}")

    print(
        f"\nLiczba kolumn numerycznych: "
        f"{len(numeric.columns)}"
    )

    print(
        f"Rozmiar danych numerycznych: "
        f"{numeric.shape}"
    )

    print("\nBrakujace wartosci:")
    print(numeric.isna().sum().to_string())


def print_statistics(statistics):
    """Wyswietla statystyki opisowe."""

    print_section("STATYSTYKI OPISOWE")

    print(
        statistics.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )


def print_correlation_matrix(corr):
    """Wyswietla macierz z roznymi dokladnosciami."""

    print_section("MACIERZ KORELACJI PEARSONA")

    print(
        corr.to_string(
            float_format=lambda x: f"{x:.12f}"
        )
    )

    print_section("MACIERZ KORELACJI - 2 MIEJSCA")

    print(
        corr.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )


def print_matrix_validation(corr):
    """Wyswietla wyniki kontroli macierzy."""

    validate_correlation_matrix(corr)

    values = corr.to_numpy(dtype=float)

    print_section("WERYFIKACJA MACIERZY")

    print(f"Rozmiar: {corr.shape}")
    print("Macierz kwadratowa: TAK")
    print("Macierz symetryczna: TAK")
    print("Jedynki na przekatnej: TAK")
    print("Zakres od -1 do 1: TAK")
    print("Wartosci skonczone: TAK")
    print("Dodatnia polokreslonosc: TAK")

    print(
        f"Najmniejsza wartosc: "
        f"{values.min():.12f}"
    )

    print(
        f"Najwieksza wartosc: "
        f"{values.max():.12f}"
    )

    print(
        f"Wyznacznik macierzy: "
        f"{np.linalg.det(values):.12f}"
    )


def print_correlation_pairs(pairs):
    """Wyswietla ranking unikalnych korelacji."""

    print_section(
        "KORELACJE POMIEDZY ZMIENNYMI"
    )

    for number, (first, second, value) in enumerate(
        pairs, start=1
    ):
        print(
            f"{number}. {first} vs {second}: "
            f"{value:.12f}"
        )

        print(
            f"   {describe_correlation(value)}"
        )


def print_plot_information(corr, output_file):
    """Wyswietla parametry wygenerowanego wykresu."""

    print_section("INFORMACJE O WYKRESIE")

    print(f"Tytul: {PLOT_TITLE}")
    print(f"Rozmiar macierzy: {corr.shape}")
    print(f"Liczba komorek: {corr.size}")
    print(f"Liczba adnotacji: {corr.size}")
    print(f"Metoda korelacji: {CORRELATION_METHOD}")
    print(f"Paleta kolorow: {COLOR_MAP}")
    print(f"Format adnotacji: {ANNOTATION_FORMAT}")
    print("Adnotacje: TAK")
    print("Kwadratowe komorki: TAK")
    print("Pasek kolorow: TAK")

    print(
        f"Zakres kolorow: "
        f"{CORRELATION_MIN} do {CORRELATION_MAX}"
    )

    print(f"Srodek skali: {CORRELATION_CENTER}")
    print(f"Rozdzielczosc: {DPI} DPI")
    print(f"Backend: {matplotlib.get_backend()}")
    print(f"Plik: {output_file}")

    print(
        f"Rozmiar pliku: "
        f"{output_file.stat().st_size} B"
    )


def print_interpretation(pairs):
    """Interpretuje wyniki analizy korelacji."""

    print_section("INTERPRETACJA")

    for first, second, value in pairs:
        print(
            f"{first} vs {second}: "
            f"r = {value:.6f}."
        )

        print(
            f"  {describe_correlation(value)}."
        )

    if pairs:
        strongest = pairs[0]
        weakest = pairs[-1]

        print(
            "\nNajsilniejsza korelacja "
            "(poza przekatna):"
        )

        print(
            f"  {strongest[0]} vs "
            f"{strongest[1]}: "
            f"{strongest[2]:.6f}"
        )

        print(
            "\nNajslabsza korelacja "
            "(poza przekatna):"
        )

        print(
            f"  {weakest[0]} vs "
            f"{weakest[1]}: "
            f"{weakest[2]:.6f}"
        )

    print("\nZNACZENIE KOLOROW")

    print(
        "Kolory czerwone oznaczaja "
        "korelacje dodatnie."
    )

    print(
        "Kolory niebieskie oznaczaja "
        "korelacje ujemne."
    )

    print(
        "Kolory neutralne oznaczaja "
        "korelacje bliskie zeru."
    )

    print(
        "Intensywnosc koloru odzwierciedla "
        "sile korelacji."
    )

    print("\nWNIOSKI")

    print(
        "Macierz pozwala porownac zaleznosci "
        "liniowe pomiedzy zmiennymi numerycznymi."
    )

    print(
        "Wartosci na przekatnej wynosza 1, "
        "poniewaz zmienna koreluje sama ze soba."
    )

    print(
        "Macierz jest symetryczna, "
        "dlatego kazda para wystepuje dwukrotnie."
    )

    print(
        "Progi interpretacji sily korelacji "
        "maja charakter umowny."
    )

    print(
        "Korelacja nie dowodzi "
        "zwiazku przyczynowego."
    )

    print(
        "Analiza ma charakter opisowy "
        "i nie jest testem istotnosci statystycznej."
    )


def main():
    """Glowna funkcja programu."""

    print_header()

    df = load_tips()

    numeric = select_numeric_data(df)

    statistics = calculate_statistics(df)

    corr = calculate_correlation(df)

    pairs = get_correlation_pairs(corr)

    print_dataset_information(df, numeric)

    print_statistics(statistics)

    print_correlation_matrix(corr)

    print_matrix_validation(corr)

    print_correlation_pairs(pairs)

    fig, ax = create_plot(corr)

    try:
        output_file = save_plot(fig)
    finally:
        plt.close(fig)

    print_plot_information(corr, output_file)

    print_interpretation(pairs)

    print("\nSTATUS: PASS")
    print("=" * TABLE_WIDTH)


if __name__ == "__main__":
    main()
