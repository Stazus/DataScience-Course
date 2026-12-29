"""
Lekcja 18 - Zadanie 6
PCA na Digits.

Dataset:
    sklearn.datasets.load_digits()

Wymagania:
    - redukcja do dwoch komponentow,
    - scatter plot z kolorowaniem wedlug cyfry,
    - procent wyjasnionej wariancji.

Dodatkowo:
    - analiza pelnego spektrum PCA,
    - analiza wartosci wlasnych,
    - wariancja skumulowana,
    - analiza bledu rekonstrukcji,
    - weryfikacja ortonormalnosci,
    - testy poprawnosci,
    - zapis dwoch wykresow PNG.

Etykiety cyfr nie uczestnicza w dopasowaniu PCA.
Sa wykorzystywane do wizualizacji danych.
"""

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.decomposition import PCA


# ==================================================
# 1. KONFIGURACJA
# ==================================================

LESSON_NUMBER = 18
TASK_NUMBER = 6
TASK_TITLE = "PCA na Digits"

DATASET_NAME = "Digits"

EXPECTED_SAMPLES = 1797
EXPECTED_FEATURES = 64
EXPECTED_CLASSES = 10

EXPECTED_COUNTS = np.array([
    178, 182, 177, 183, 181,
    182, 181, 179, 174, 180,
])

N_COMPONENTS = 2
SVD_SOLVER = "full"

VARIANCE_THRESHOLDS = (
    0.80,
    0.90,
    0.95,
    0.99,
)

FIGURE_SIZE = (10, 8)
DPI = 150

TABLE_WIDTH = 100
DECIMAL_PLACES = 6
TOLERANCE = 1e-10

OUTPUT_DIR = Path(__file__).resolve().parent

SCATTER_FILE = OUTPUT_DIR / "zadanie6.png"
VARIANCE_FILE = OUTPUT_DIR / "zadanie6_variance.png"

COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


# ==================================================
# 2. FUNKCJE POMOCNICZE
# ==================================================

def print_section(title):
    """Wyswietla naglowek sekcji."""

    print("\n" + "=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)


def print_header():
    """Wyswietla naglowek programu."""

    print_section(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )


# ==================================================
# 3. WCZYTYWANIE DATASETU
# ==================================================

def load_dataset():
    """Wczytuje oryginalny dataset Digits."""

    return load_digits()


def validate_dataset(X, y, images):
    """Sprawdza strukture i integralnosc danych."""

    if X.shape != (
        EXPECTED_SAMPLES,
        EXPECTED_FEATURES,
    ):
        raise ValueError("Niepoprawny rozmiar X.")

    if y.shape != (EXPECTED_SAMPLES,):
        raise ValueError("Niepoprawny rozmiar y.")

    if images.shape != (EXPECTED_SAMPLES, 8, 8):
        raise ValueError("Niepoprawny rozmiar obrazow.")

    if not np.isfinite(X).all():
        raise ValueError("X zawiera NaN lub inf.")

    if not np.isfinite(y).all():
        raise ValueError("y zawiera NaN lub inf.")

    if not np.all((X >= 0) & (X <= 16)):
        raise ValueError("Niepoprawny zakres pikseli.")

    classes, counts = np.unique(
        y,
        return_counts=True,
    )

    if not np.array_equal(
        classes,
        np.arange(EXPECTED_CLASSES),
    ):
        raise ValueError("Niepoprawne etykiety cyfr.")

    if not np.array_equal(
        counts,
        EXPECTED_COUNTS,
    ):
        raise ValueError("Niepoprawny rozklad klas.")

    if not np.array_equal(
        images.reshape(
            EXPECTED_SAMPLES,
            EXPECTED_FEATURES,
        ),
        X,
    ):
        raise ValueError(
            "Obrazy nie sa zgodne z macierza X."
        )

    return True


def print_dataset_info(data):
    """Wyswietla informacje o datasecie."""

    X = data.data
    y = data.target

    print_section("INFORMACJE O DATASECIE")

    print(f"Dataset: {DATASET_NAME}")
    print(f"Rozmiar X: {X.shape}")
    print(f"Rozmiar y: {y.shape}")
    print(f"Rozmiar images: {data.images.shape}")

    print(f"Liczba obserwacji: {len(X)}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Liczba klas: {len(np.unique(y))}")

    print(f"Minimum pikseli: {X.min():.6f}")
    print(f"Maksimum pikseli: {X.max():.6f}")
    print(f"Srednia pikseli: {X.mean():.6f}")
    print(f"Std pikseli: {X.std():.6f}")

    constant_features = np.flatnonzero(
        X.var(axis=0) == 0
    )

    print(
        f"Cechy o zerowej wariancji: "
        f"{constant_features}"
    )

    print("\nROZKLAD CYFR")
    print("-" * TABLE_WIDTH)

    classes, counts = np.unique(
        y,
        return_counts=True,
    )

    for digit, count in zip(classes, counts):
        print(
            f"Cyfra {digit}: "
            f"{count:3d} obserwacji "
            f"({count / len(y):.2%})"
        )

    print("\nPIERWSZY OBRAZ")
    print(f"Etykieta: {y[0]}")
    print(data.images[0].astype(int))


# ==================================================
# 4. REDUKCJA WYMIAROWOSCI PCA
# ==================================================

def create_pca(n_components=N_COMPONENTS):
    """Tworzy model PCA."""

    return PCA(
        n_components=n_components,
        svd_solver=SVD_SOLVER,
        whiten=False,
        copy=True,
    )


def reduce_dimensions(X):
    """Redukuje dane do dwoch komponentow."""

    pca = create_pca()

    X_pca = pca.fit_transform(X)

    return pca, X_pca


def fit_full_pca(X):
    """Dopasowuje PCA ze wszystkimi komponentami."""

    pca_full = create_pca(
        n_components=X.shape[1],
    )

    pca_full.fit(X)

    return pca_full


# ==================================================
# 5. ANALIZA WARIANCJI
# ==================================================

def components_for_threshold(ratios, threshold):
    """Wyznacza minimalna liczbe komponentow."""

    ratios = np.asarray(ratios, dtype=float)

    if ratios.ndim != 1 or ratios.size == 0:
        raise ValueError("Niepoprawna tablica wariancji.")

    if not np.isfinite(ratios).all():
        raise ValueError("Wariancja zawiera NaN lub inf.")

    if np.any(ratios < 0):
        raise ValueError("Wariancja nie moze byc ujemna.")

    if not 0 < threshold <= 1:
        raise ValueError("Prog musi nalezec do (0, 1].")

    cumulative = np.cumsum(ratios)

    reached = np.flatnonzero(
        cumulative >= threshold - 1e-12
    )

    if reached.size == 0:
        raise ValueError(
            "Nie mozna osiagnac zadanego progu."
        )

    return int(reached[0] + 1)


def analyze_variance(pca, pca_full):
    """Oblicza statystyki wyjasnionej wariancji."""

    ratios = pca.explained_variance_ratio_.copy()

    full_ratios = (
        pca_full.explained_variance_ratio_.copy()
    )

    cumulative = np.cumsum(full_ratios)

    thresholds = {
        threshold: components_for_threshold(
            full_ratios,
            threshold,
        )
        for threshold in VARIANCE_THRESHOLDS
    }

    return {
        "ratios": ratios,
        "eigenvalues": pca.explained_variance_.copy(),
        "total_ratio": float(ratios.sum()),
        "remaining_ratio": float(1 - ratios.sum()),
        "full_ratios": full_ratios,
        "cumulative": cumulative,
        "thresholds": thresholds,
        "dimension_reduction": (
            1 - N_COMPONENTS / EXPECTED_FEATURES
        ),
        "compression_factor": (
            EXPECTED_FEATURES / N_COMPONENTS
        ),
    }


def print_variance_analysis(variance):
    """Wyswietla analize wariancji."""

    print_section("ANALIZA WYJASNIONEJ WARIANCJI")

    print(
        f"{'Komponent':<15}"
        f"{'Wartosc wlasna':>22}"
        f"{'Wariancja':>18}"
        f"{'Skumulowana':>18}"
    )

    print("-" * TABLE_WIDTH)

    cumulative = 0.0

    for i, (eigenvalue, ratio) in enumerate(
        zip(
            variance["eigenvalues"],
            variance["ratios"],
        ),
        start=1,
    ):
        cumulative += ratio

        print(
            f"PC{i:<13}"
            f"{eigenvalue:>22.6f}"
            f"{ratio:>17.6%}"
            f"{cumulative:>18.6%}"
        )

    print("-" * TABLE_WIDTH)

    print(
        f"Laczna wyjasniona wariancja: "
        f"{variance['total_ratio']:.6%}"
    )

    print(
        f"Pozostala wariancja: "
        f"{variance['remaining_ratio']:.6%}"
    )

    print(
        f"Redukcja liczby wymiarow: "
        f"{variance['dimension_reduction']:.3%}"
    )

    print(
        f"Wspolczynnik redukcji wymiarow: "
        f"{variance['compression_factor']:.0f}:1"
    )

    print_section("PROGI WYJASNIONEJ WARIANCJI")

    print(
        f"{'Prog':<15}"
        f"{'Komponenty':>15}"
        f"{'Osiagnieta wariancja':>25}"
    )

    print("-" * TABLE_WIDTH)

    for threshold, count in (
        variance["thresholds"].items()
    ):
        achieved = variance["cumulative"][count - 1]

        print(
            f"{threshold:<15.0%}"
            f"{count:>15d}"
            f"{achieved:>25.6%}"
        )


# ==================================================
# 6. ANALIZA REKONSTRUKCJI
# ==================================================

def analyze_reconstruction(X, pca, X_pca):
    """Analizuje rekonstrukcje danych z dwoch PC."""

    reconstructed = pca.inverse_transform(X_pca)

    residuals = X - reconstructed

    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))

    sse = float(np.sum(residuals ** 2))

    centered = X - X.mean(axis=0)

    total_ss = float(np.sum(centered ** 2))

    relative_error = sse / total_ss

    return {
        "reconstructed": reconstructed,
        "residuals": residuals,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "sse": sse,
        "total_ss": total_ss,
        "relative_error": relative_error,
    }


def print_reconstruction_analysis(reconstruction):
    """Wyswietla wyniki rekonstrukcji."""

    print_section("ANALIZA REKONSTRUKCJI")

    print(
        f"Rozmiar rekonstrukcji: "
        f"{reconstruction['reconstructed'].shape}"
    )

    print(f"MSE:  {reconstruction['mse']:.8f}")
    print(f"RMSE: {reconstruction['rmse']:.8f}")
    print(f"MAE:  {reconstruction['mae']:.8f}")
    print(f"SSE:  {reconstruction['sse']:.8f}")

    print(
        f"Wzgledny blad kwadratowy: "
        f"{reconstruction['relative_error']:.6%}"
    )

    print(
        "Rekonstrukcja PCA nie jest klasyfikacja "
        "ani predykcja etykiet cyfr."
    )


# ==================================================
# 7. ANALIZA KOMPONENTOW
# ==================================================

def print_component_analysis(pca, X_pca):
    """Wyswietla informacje o komponentach."""

    print_section("ANALIZA KOMPONENTOW PCA")

    print(f"Rozmiar danych po PCA: {X_pca.shape}")
    print(f"Rozmiar komponentow: {pca.components_.shape}")

    print("\nWartosci osobliwe:")
    print(pca.singular_values_)

    print("\nSrednie komponentow:")
    print(X_pca.mean(axis=0))

    print("\nMacierz kowariancji danych po PCA:")
    print(np.cov(X_pca, rowvar=False))

    print("\nMacierz iloczynow skalarnych komponentow:")
    print(pca.components_ @ pca.components_.T)

    print("\nPierwsze 10 obserwacji po PCA:")
    print("-" * TABLE_WIDTH)

    print(
        f"{'Obserwacja':<15}"
        f"{'PC1':>18}"
        f"{'PC2':>18}"
    )

    for i, row in enumerate(X_pca[:10]):
        print(
            f"{i:<15}"
            f"{row[0]:>18.6f}"
            f"{row[1]:>18.6f}"
        )


# ==================================================
# 8. WYKRES PCA 2D
# ==================================================

def create_scatter_plot(X_pca, y, variance):
    """Tworzy wykres punktowy PCA."""

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    for digit in range(EXPECTED_CLASSES):
        mask = y == digit

        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            color=COLORS[digit],
            label=f"Digit {digit} (n={mask.sum()})",
            s=24,
            alpha=0.65,
            edgecolors="none",
        )

    ax.set_title(
        "PCA on Digits - 2D Projection",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        f"PC1 ({variance['ratios'][0]:.2%} "
        "explained variance)",
        fontsize=12,
    )

    ax.set_ylabel(
        f"PC2 ({variance['ratios'][1]:.2%} "
        "explained variance)",
        fontsize=12,
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=9,
        frameon=True,
        markerscale=1.2,
    )

    fig.text(
        0.5,
        0.055,
        (
            f"Total explained variance: "
            f"{variance['total_ratio']:.4%}\n"
            f"Dimensions: 64 -> 2 | "
            f"Observations: {len(X_pca):,}"
        ),
        ha="center",
        va="center",
        fontsize=11,
    )

    fig.subplots_adjust(
        left=0.10,
        right=0.77,
        bottom=0.15,
        top=0.90,
    )

    return fig, ax


# ==================================================
# 9. WYKRES WARIANCJI
# ==================================================

def create_variance_plot(variance):
    """Tworzy wykres wariancji i jej kumulacji."""

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    ratios = variance["full_ratios"]
    cumulative = variance["cumulative"]

    components = np.arange(
        1,
        len(ratios) + 1,
    )

    ax.bar(
        components,
        ratios * 100,
        color="#93c5fd",
        label="Individual explained variance",
        width=0.85,
        zorder=2,
    )

    ax.plot(
        components,
        cumulative * 100,
        color="#1d4ed8",
        linewidth=2.2,
        label="Cumulative explained variance",
        zorder=3,
    )

    ax.scatter(
        [N_COMPONENTS],
        [variance["total_ratio"] * 100],
        color="#dc2626",
        s=85,
        zorder=5,
        label="Selected 2 components",
    )

    ax.axvline(
        N_COMPONENTS,
        color="#dc2626",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
    )

    ax.annotate(
        f"2 PCs: {variance['total_ratio']:.2%}",
        xy=(
            N_COMPONENTS,
            variance["total_ratio"] * 100,
        ),
        xytext=(9, 20),
        arrowprops={
            "arrowstyle": "->",
            "color": "#dc2626",
        },
        color="#dc2626",
        fontsize=11,
        fontweight="bold",
    )

    threshold_colors = (
        "#16a34a",
        "#9333ea",
        "#ea580c",
        "#64748b",
    )

    for (threshold, count), color in zip(
        variance["thresholds"].items(),
        threshold_colors,
    ):
        ax.axhline(
            threshold * 100,
            color=color,
            linestyle=":",
            linewidth=1.0,
            alpha=0.75,
        )

        ax.scatter(
            [count],
            [cumulative[count - 1] * 100],
            color=color,
            s=35,
            zorder=4,
        )

    ax.set_title(
        "PCA - Explained Variance Analysis",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )

    ax.set_xlabel(
        "Number of principal components",
        fontsize=12,
    )

    ax.set_ylabel(
        "Explained variance (%)",
        fontsize=12,
    )

    ax.set_xlim(0, len(ratios) + 1)
    ax.set_ylim(0, 105)

    ax.set_xticks(
        [1, 2, 8, 16, 24, 32, 40, 48, 56, 64]
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="lower right",
        fontsize=10,
    )

    threshold_text = " | ".join(
        f"{threshold:.0%}: {count} PCs"
        for threshold, count in
        variance["thresholds"].items()
    )

    fig.text(
        0.5,
        0.055,
        (
            f"First 2 components: "
            f"{variance['total_ratio']:.4%}\n"
            f"{threshold_text}"
        ),
        ha="center",
        va="center",
        fontsize=10,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.95,
        bottom=0.15,
        top=0.90,
    )

    return fig, ax


def save_figure(fig, path):
    """Zapisuje wykres PNG."""

    fig.savefig(
        path,
        dpi=DPI,
        facecolor="white",
        transparent=False,
    )

    print(f"Zapisano: {path.name}")
    print(f"Rozmiar: {path.stat().st_size:,} bajtow")


# ==================================================
# 10. TESTY POPRAWNOSCI
# ==================================================

def run_checks(
    X,
    y,
    images,
    X_original,
    y_original,
    pca,
    X_pca,
    pca_full,
    variance,
    reconstruction,
    scatter_fig,
    scatter_ax,
    variance_fig,
    variance_ax,
):
    """Weryfikuje dane, PCA, metryki i wykresy."""

    print_section("TESTY POPRAWNOSCI")

    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)

        print(
            f"{len(checks):02d}. "
            f"{name:<78}"
            f"{'PASS' if condition else 'FAIL'}"
        )

    # ----------------------------------------------
    # Dataset
    # ----------------------------------------------

    check(
        "Poprawny rozmiar X",
        X.shape == (1797, 64),
    )

    check(
        "Poprawny rozmiar y",
        y.shape == (1797,),
    )

    check(
        "Poprawny rozmiar obrazow",
        images.shape == (1797, 8, 8),
    )

    check(
        "Dziesiec klas",
        len(np.unique(y)) == 10,
    )

    check(
        "Etykiety od 0 do 9",
        np.array_equal(
            np.unique(y),
            np.arange(10),
        ),
    )

    check(
        "Poprawne liczebnosci klas",
        np.array_equal(
            np.bincount(y),
            EXPECTED_COUNTS,
        ),
    )

    check(
        "Wszystkie dane skonczone",
        np.isfinite(X).all(),
    )

    check(
        "Piksele w zakresie 0-16",
        np.all((X >= 0) & (X <= 16)),
    )

    check(
        "Trzy stale cechy",
        np.count_nonzero(X.var(axis=0) == 0) == 3,
    )

    check(
        "Poprawne indeksy stalych cech",
        np.array_equal(
            np.flatnonzero(X.var(axis=0) == 0),
            [0, 32, 39],
        ),
    )

    check(
        "Dane X nie zostaly zmodyfikowane",
        np.array_equal(X, X_original),
    )

    check(
        "Etykiety y nie zostaly zmodyfikowane",
        np.array_equal(y, y_original),
    )

    # ----------------------------------------------
    # Konfiguracja PCA
    # ----------------------------------------------

    check(
        "Model jest instancja PCA",
        isinstance(pca, PCA),
    )

    check(
        "Dwa komponenty PCA",
        pca.n_components == 2,
    )

    check(
        "Solver full",
        pca.svd_solver == "full",
    )

    check(
        "Whitening wylaczony",
        not pca.whiten,
    )

    check(
        "Kopiowanie danych wlaczone",
        pca.copy,
    )

    check(
        "Model zna 64 cechy",
        pca.n_features_in_ == 64,
    )

    check(
        "Model zna 1797 obserwacji",
        pca.n_samples_ == 1797,
    )

    # ----------------------------------------------
    # Redukcja wymiarowosci
    # ----------------------------------------------

    check(
        "Rozmiar danych po PCA 1797 x 2",
        X_pca.shape == (1797, 2),
    )

    check(
        "Rozmiar komponentow 2 x 64",
        pca.components_.shape == (2, 64),
    )

    check(
        "Wynik PCA bez NaN i inf",
        np.isfinite(X_pca).all(),
    )

    check(
        "Komponenty bez NaN i inf",
        np.isfinite(pca.components_).all(),
    )

    check(
        "Poprawna srednia modelu",
        np.allclose(
            pca.mean_,
            X.mean(axis=0),
            atol=TOLERANCE,
        ),
    )

    check(
        "Dane po PCA wycentrowane",
        np.allclose(
            X_pca.mean(axis=0),
            0,
            atol=TOLERANCE,
        ),
    )

    check(
        "Transformacja zgodna z fit_transform",
        np.allclose(
            pca.transform(X),
            X_pca,
            atol=TOLERANCE,
        ),
    )

    manual_projection = (
        (X - pca.mean_) @ pca.components_.T
    )

    check(
        "Projekcja macierzowa zgodna z PCA",
        np.allclose(
            manual_projection,
            X_pca,
            atol=TOLERANCE,
        ),
    )

    check(
        "Komponenty ortonormalne",
        np.allclose(
            pca.components_ @ pca.components_.T,
            np.eye(2),
            atol=TOLERANCE,
        ),
    )

    check(
        "Norma PC1 rowna 1",
        np.isclose(
            np.linalg.norm(pca.components_[0]),
            1,
        ),
    )

    check(
        "Norma PC2 rowna 1",
        np.isclose(
            np.linalg.norm(pca.components_[1]),
            1,
        ),
    )

    check(
        "Iloczyn skalarny PC1 i PC2 rowny zero",
        np.isclose(
            pca.components_[0] @ pca.components_[1],
            0,
            atol=TOLERANCE,
        ),
    )

    # ----------------------------------------------
    # Wartosci wlasne i wariancja
    # ----------------------------------------------

    eigenvalues = pca.explained_variance_
    ratios = pca.explained_variance_ratio_

    check(
        "Dwie wartosci wlasne",
        eigenvalues.shape == (2,),
    )

    check(
        "Wartosci wlasne dodatnie",
        np.all(eigenvalues > 0),
    )

    check(
        "Wartosci wlasne malejace",
        eigenvalues[0] > eigenvalues[1],
    )

    check(
        "Dwie wartosci osobliwe",
        pca.singular_values_.shape == (2,),
    )

    check(
        "Wartosci osobliwe dodatnie",
        np.all(pca.singular_values_ > 0),
    )

    check(
        "Wartosci osobliwe zgodne z wariancja",
        np.allclose(
            pca.singular_values_ ** 2 / (len(X) - 1),
            eigenvalues,
        ),
    )

    check(
        "Wariancja projekcji zgodna z wartosciami wlasnymi",
        np.allclose(
            X_pca.var(axis=0, ddof=1),
            eigenvalues,
        ),
    )

    check(
        "Kowariancja komponentow rowna zero",
        np.isclose(
            np.cov(X_pca, rowvar=False)[0, 1],
            0,
            atol=TOLERANCE,
        ),
    )

    covariance = np.cov(X, rowvar=False)

    for i in range(N_COMPONENTS):
        vector = pca.components_[i]

        check(
            f"Rownanie wektora wlasnego PC{i + 1}",
            np.allclose(
                covariance @ vector,
                eigenvalues[i] * vector,
                atol=TOLERANCE,
            ),
        )

    check(
        "Dwie proporcje wyjasnionej wariancji",
        ratios.shape == (2,),
    )

    check(
        "Proporcje wariancji dodatnie",
        np.all(ratios > 0),
    )

    check(
        "PC1 wyjasnia wiecej wariancji niz PC2",
        ratios[0] > ratios[1],
    )

    check(
        "PC1 zgodny z wynikiem referencyjnym",
        np.isclose(
            ratios[0],
            0.14890594,
            atol=1e-8,
            rtol=0,
        ),
    )

    check(
        "PC2 zgodny z wynikiem referencyjnym",
        np.isclose(
            ratios[1],
            0.13618771,
            atol=1e-8,
            rtol=0,
        ),
    )

    check(
        "Laczna wariancja zgodna z wynikiem referencyjnym",
        np.isclose(
            variance["total_ratio"],
            0.28509365,
            atol=1e-8,
            rtol=0,
        ),
    )

    check(
        "Laczna wariancja jest suma PC1 i PC2",
        np.isclose(
            variance["total_ratio"],
            ratios.sum(),
        ),
    )

    check(
        "Wariancja zachowana i pozostala sumuja sie do 1",
        np.isclose(
            variance["total_ratio"]
            + variance["remaining_ratio"],
            1,
        ),
    )

    check(
        "Proporcje wariancji zgodne z macierza kowariancji",
        np.allclose(
            ratios,
            eigenvalues / np.trace(covariance),
        ),
    )

    check(
        "Redukcja wymiarowosci wynosi 96.875 procent",
        np.isclose(
            variance["dimension_reduction"],
            0.96875,
        ),
    )

    check(
        "Wspolczynnik redukcji wynosi 32",
        variance["compression_factor"] == 32,
    )

    # ----------------------------------------------
    # Pelne spektrum PCA
    # ----------------------------------------------

    full_ratios = variance["full_ratios"]
    cumulative = variance["cumulative"]

    check(
        "Pelny model zawiera 64 komponenty",
        pca_full.n_components_ == 64,
    )

    check(
        "Pelna macierz komponentow 64 x 64",
        pca_full.components_.shape == (64, 64),
    )

    check(
        "Pelna macierz komponentow ortonormalna",
        np.allclose(
            pca_full.components_
            @ pca_full.components_.T,
            np.eye(64),
            atol=TOLERANCE,
        ),
    )

    check(
        "64 proporcje wariancji",
        full_ratios.shape == (64,),
    )

    check(
        "Pelna wariancja nieujemna",
        np.all(full_ratios >= 0),
    )

    check(
        "Pelne spektrum wariancji malejace",
        np.all(np.diff(full_ratios) <= TOLERANCE),
    )

    check(
        "Suma pelnej wariancji rowna 1",
        np.isclose(full_ratios.sum(), 1),
    )

    check(
        "Pierwsze dwa PC zgodne z pelnym PCA",
        np.allclose(full_ratios[:2], ratios),
    )

    check(
        "Wariancja skumulowana niemalejaca",
        np.all(np.diff(cumulative) >= -TOLERANCE),
    )

    check(
        "Koncowa wariancja skumulowana rowna 1",
        np.isclose(cumulative[-1], 1),
    )

    check(
        "Wariancja po dwoch PC zgodna z modelem 2D",
        np.isclose(
            cumulative[1],
            variance["total_ratio"],
        ),
    )

    check(
        "Suma wartosci wlasnych zgodna z wariancja danych",
        np.isclose(
            pca_full.explained_variance_.sum(),
            np.trace(covariance),
        ),
    )

    # ----------------------------------------------
    # Progi wariancji
    # ----------------------------------------------

    for threshold, count in (
        variance["thresholds"].items()
    ):
        check(
            f"Prog {threshold:.0%} - poprawna liczba PC",
            1 <= count <= EXPECTED_FEATURES,
        )

        check(
            f"Prog {threshold:.0%} - wariancja osiagnieta",
            cumulative[count - 1] >= threshold - 1e-12,
        )

        check(
            f"Prog {threshold:.0%} - minimalna liczba PC",
            count == 1
            or cumulative[count - 2] < threshold - 1e-12,
        )

    threshold_counts = list(
        variance["thresholds"].values()
    )

    check(
        "Liczby komponentow dla progow niemalejace",
        np.all(np.diff(threshold_counts) >= 0),
    )

    # ----------------------------------------------
    # Rekonstrukcja
    # ----------------------------------------------

    reconstructed = reconstruction["reconstructed"]

    check(
        "Rekonstrukcja ma rozmiar 1797 x 64",
        reconstructed.shape == X.shape,
    )

    check(
        "Rekonstrukcja bez NaN i inf",
        np.isfinite(reconstructed).all(),
    )

    manual_reconstruction = (
        X_pca @ pca.components_ + pca.mean_
    )

    check(
        "Rekonstrukcja macierzowa zgodna z PCA",
        np.allclose(
            reconstructed,
            manual_reconstruction,
            atol=TOLERANCE,
        ),
    )

    check(
        "MSE rekonstrukcji dodatni",
        reconstruction["mse"] > 0,
    )

    check(
        "RMSE rekonstrukcji dodatni",
        reconstruction["rmse"] > 0,
    )

    check(
        "MAE rekonstrukcji dodatni",
        reconstruction["mae"] > 0,
    )

    check(
        "RMSE jest pierwiastkiem MSE",
        np.isclose(
            reconstruction["rmse"] ** 2,
            reconstruction["mse"],
        ),
    )

    check(
        "MAE nie przekracza RMSE",
        reconstruction["mae"]
        <= reconstruction["rmse"] + TOLERANCE,
    )

    check(
        "Blad wzgledny zgodny z utracona wariancja",
        np.isclose(
            reconstruction["relative_error"],
            variance["remaining_ratio"],
        ),
    )

    check(
        "SSE zgodne z odrzuconymi wartosciami wlasnymi",
        np.isclose(
            reconstruction["sse"],
            (len(X) - 1)
            * pca_full.explained_variance_[2:].sum(),
        ),
    )

    check(
        "Reszty ortogonalne do zachowanych komponentow",
        np.allclose(
            reconstruction["residuals"]
            @ pca.components_.T,
            0,
            atol=TOLERANCE,
        ),
    )

    full_reconstruction = pca_full.inverse_transform(
        pca_full.transform(X)
    )

    check(
        "Pelne PCA pozwala odtworzyc dane",
        np.allclose(
            full_reconstruction,
            X,
            atol=TOLERANCE,
        ),
    )

    # ----------------------------------------------
    # Powtarzalnosc
    # ----------------------------------------------

    second_pca, second_projection = reduce_dimensions(X)

    check(
        "Powtarzalnosc wyjasnionej wariancji",
        np.allclose(
            second_pca.explained_variance_ratio_,
            ratios,
        ),
    )

    check(
        "Powtarzalnosc podprzestrzeni PCA",
        np.allclose(
            second_pca.components_.T
            @ second_pca.components_,
            pca.components_.T @ pca.components_,
            atol=TOLERANCE,
        ),
    )

    check(
        "Powtarzalnosc projekcji z uwzglednieniem znaku",
        np.allclose(
            np.abs(second_projection),
            np.abs(X_pca),
            atol=TOLERANCE,
        ),
    )

    # ----------------------------------------------
    # Wykres PCA
    # ----------------------------------------------

    check(
        "Wykres PCA ma 10 serii punktow",
        len(scatter_ax.collections) == 10,
    )

    total_points = sum(
        len(collection.get_offsets())
        for collection in scatter_ax.collections
    )

    check(
        "Wykres PCA zawiera 1797 punktow",
        total_points == 1797,
    )

    for digit, collection in enumerate(
        scatter_ax.collections
    ):
        check(
            f"Cyfra {digit} - poprawna liczba punktow",
            len(collection.get_offsets())
            == EXPECTED_COUNTS[digit],
        )

        check(
            f"Cyfra {digit} - poprawne wspolrzedne",
            np.allclose(
                collection.get_offsets(),
                X_pca[y == digit],
            ),
        )

    check(
        "Wykres PCA ma poprawny tytul",
        scatter_ax.get_title()
        == "PCA on Digits - 2D Projection",
    )

    check(
        "Os X zawiera PC1",
        "PC1" in scatter_ax.get_xlabel(),
    )

    check(
        "Os Y zawiera PC2",
        "PC2" in scatter_ax.get_ylabel(),
    )

    check(
        "Os X zawiera procent wariancji",
        f"{ratios[0]:.2%}" in scatter_ax.get_xlabel(),
    )

    check(
        "Os Y zawiera procent wariancji",
        f"{ratios[1]:.2%}" in scatter_ax.get_ylabel(),
    )

    check(
        "Legenda zawiera 10 klas",
        len(
            scatter_ax.get_legend().get_texts()
        ) == 10,
    )

    check(
        "Wykres PCA ma 10 roznych kolorow",
        len({
            tuple(collection.get_facecolors()[0])
            for collection in scatter_ax.collections
        }) == 10,
    )

    check(
        "Wykres PCA ma poprawny rozmiar",
        np.allclose(
            scatter_fig.get_size_inches(),
            FIGURE_SIZE,
        ),
    )

    check(
        "Wykres PCA ma poprawne DPI",
        scatter_fig.dpi == DPI,
    )

    # ----------------------------------------------
    # Wykres wariancji
    # ----------------------------------------------

    check(
        "Wykres wariancji ma 64 slupki",
        len(variance_ax.patches) == 64,
    )

    bar_heights = np.array([
        patch.get_height()
        for patch in variance_ax.patches
    ])

    check(
        "Wysokosci slupkow zgodne z wariancja",
        np.allclose(
            bar_heights,
            full_ratios * 100,
        ),
    )

    cumulative_line = variance_ax.lines[0]

    check(
        "Krzywa skumulowana ma 64 punkty",
        len(cumulative_line.get_xdata()) == 64,
    )

    check(
        "Krzywa skumulowana zgodna z wynikami",
        np.allclose(
            cumulative_line.get_ydata(),
            cumulative * 100,
        ),
    )

    check(
        "Punkt wyboru dwoch komponentow poprawny",
        np.allclose(
            variance_ax.collections[0].get_offsets(),
            [[2, variance["total_ratio"] * 100]],
        ),
    )

    check(
        "Wykres wariancji ma poprawny tytul",
        variance_ax.get_title()
        == "PCA - Explained Variance Analysis",
    )

    check(
        "Wykres wariancji ma legende",
        variance_ax.get_legend() is not None,
    )

    check(
        "Wykres wariancji ma poprawny rozmiar",
        np.allclose(
            variance_fig.get_size_inches(),
            FIGURE_SIZE,
        ),
    )

    check(
        "Wykres wariancji ma poprawne DPI",
        variance_fig.dpi == DPI,
    )

    # ----------------------------------------------
    # Pliki wynikowe
    # ----------------------------------------------

    for path in (SCATTER_FILE, VARIANCE_FILE):
        check(
            f"{path.name} istnieje",
            path.is_file(),
        )

        check(
            f"{path.name} nie jest pusty",
            path.stat().st_size > 0,
        )

        check(
            f"{path.name} ma sygnature PNG",
            path.read_bytes()[:8]
            == b"\x89PNG\r\n\x1a\n",
        )

    check(
        "Oba wykresy zawieraja rozne dane",
        SCATTER_FILE.read_bytes()
        != VARIANCE_FILE.read_bytes(),
    )

    # ----------------------------------------------
    # Podsumowanie
    # ----------------------------------------------

    passed = sum(checks.values())
    total = len(checks)
    success = passed == total

    print("-" * TABLE_WIDTH)

    print(f"Testy: {passed}/{total}")
    print(f"Skutecznosc: {passed / total:.2%}")

    if not success:
        print("\nTESTY NIEZALICZONE:")

        for name, result in checks.items():
            if not result:
                print(f" - {name}")

    print(
        "STATUS TESTOW:",
        "PASS" if success else "FAIL",
    )

    return success


# ==================================================
# 11. PODSUMOWANIE PROGRAMU
# ==================================================

def print_summary(X, X_pca, variance, reconstruction):
    """Wyswietla podsumowanie zadania."""

    print_section("PODSUMOWANIE ZADANIA")

    print(f"Dataset: {DATASET_NAME}")
    print(f"Liczba obserwacji: {len(X)}")

    print(f"Wymiary przed PCA: {X.shape[1]}")
    print(f"Wymiary po PCA: {X_pca.shape[1]}")

    print(
        f"Redukcja wymiarowosci: "
        f"{variance['dimension_reduction']:.3%}"
    )

    print(
        f"PC1: {variance['ratios'][0]:.6%}"
    )

    print(
        f"PC2: {variance['ratios'][1]:.6%}"
    )

    print(
        f"Laczna wyjasniona wariancja: "
        f"{variance['total_ratio']:.6%}"
    )

    print(
        f"Pozostala wariancja: "
        f"{variance['remaining_ratio']:.6%}"
    )

    print(
        f"RMSE rekonstrukcji: "
        f"{reconstruction['rmse']:.6f}"
    )

    print("\nLICZBA KOMPONENTOW DLA PROGOW:")

    for threshold, count in (
        variance["thresholds"].items()
    ):
        print(f"{threshold:.0%}: {count} komponentow")

    print("\nPLIKI WYNIKOWE:")

    print(f"1. {SCATTER_FILE.name}")
    print(f"2. {VARIANCE_FILE.name}")

    print(
        "\nPCA jest metoda redukcji wymiarowosci. "
        "Nie wykonuje klasyfikacji cyfr."
    )


# ==================================================
# 12. FUNKCJA MAIN
# ==================================================

def main():
    """Glowna funkcja programu."""

    print_header()

    data = load_dataset()

    X = data.data
    y = data.target
    images = data.images

    X_original = X.copy()
    y_original = y.copy()

    validate_dataset(X, y, images)

    print_dataset_info(data)

    pca, X_pca = reduce_dimensions(X)

    pca_full = fit_full_pca(X)

    variance = analyze_variance(
        pca,
        pca_full,
    )

    reconstruction = analyze_reconstruction(
        X,
        pca,
        X_pca,
    )

    print_component_analysis(pca, X_pca)

    print_variance_analysis(variance)

    print_reconstruction_analysis(
        reconstruction,
    )

    print_section("GENEROWANIE WYKRESOW")

    scatter_fig, scatter_ax = create_scatter_plot(
        X_pca,
        y,
        variance,
    )

    variance_fig, variance_ax = create_variance_plot(
        variance,
    )

    try:
        save_figure(
            scatter_fig,
            SCATTER_FILE,
        )

        save_figure(
            variance_fig,
            VARIANCE_FILE,
        )

        success = run_checks(
            X,
            y,
            images,
            X_original,
            y_original,
            pca,
            X_pca,
            pca_full,
            variance,
            reconstruction,
            scatter_fig,
            scatter_ax,
            variance_fig,
            variance_ax,
        )

    finally:
        plt.close(scatter_fig)
        plt.close(variance_fig)

    print_summary(
        X,
        X_pca,
        variance,
        reconstruction,
    )

    print_section("STATUS KONCOWY")

    print(
        "STATUS KONCOWY:",
        "PASS" if success else "FAIL",
    )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
