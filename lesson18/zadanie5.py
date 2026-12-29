"""
Lekcja 18 - Zadanie 5
K-Means Clustering.

Dataset:
    sklearn.datasets.make_blobs(
        n_samples=300,
        centers=3,
    )

Wymagania:
    - klasteryzacja K-Means,
    - metoda lokcia do wyboru k,
    - wizualizacja klastrow i centroidow.

Dodatkowo:
    - automatyczne wykrywanie lokcia,
    - Silhouette Score,
    - Adjusted Rand Index,
    - Calinski-Harabasz Index,
    - Davies-Bouldin Index,
    - analiza klastrow,
    - testy poprawnosci,
    - zapis dwoch wykresow PNG.

Etykiety y_true sa wykorzystywane wylacznie
do oceny wynikow, a nie do treningu.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)


# ============================================================
# 1. KONFIGURACJA
# ============================================================

LESSON_NUMBER = 18
TASK_NUMBER = 5
TASK_TITLE = "K-Means Clustering"

N_SAMPLES = 300
N_FEATURES = 2
N_CENTERS = 3
CLUSTER_STD = 1.0

RANDOM_STATE = 42

K_MIN = 1
K_MAX = 10

INIT = "k-means++"
N_INIT = 10
MAX_ITER = 300
TOL = 1e-4
ALGORITHM = "lloyd"

FIGURE_SIZE = (10, 8)
DPI = 150
TABLE_WIDTH = 100

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = BASE_DIR / "zadanie5.png"
ELBOW_OUTPUT_FILE = BASE_DIR / "zadanie5_elbow.png"

ELBOW_TITLE = "Elbow Method - Optimal Number of Clusters"
CLUSTER_TITLE = "K-Means Clustering"

X_LABEL = "Feature 1"
Y_LABEL = "Feature 2"

CLUSTER_COLORS = (
    "#2563eb",
    "#16a34a",
    "#ea580c",
    "#9333ea",
    "#0891b2",
    "#db2777",
    "#854d0e",
    "#64748b",
    "#65a30d",
    "#0f766e",
)


# ============================================================
# 2. FUNKCJE POMOCNICZE
# ============================================================

def print_header(title):
    """Wyswietla naglowek sekcji."""

    print()
    print("=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)


def print_separator():
    """Wyswietla separator."""

    print("-" * TABLE_WIDTH)


# ============================================================
# 3. GENEROWANIE DATASETU
# ============================================================

def load_dataset():
    """Generuje powtarzalny dataset syntetyczny."""

    X, y_true = make_blobs(
        n_samples=N_SAMPLES,
        centers=N_CENTERS,
        n_features=N_FEATURES,
        cluster_std=CLUSTER_STD,
        random_state=RANDOM_STATE,
    )

    return X, y_true


def validate_dataset(X, y_true):
    """Sprawdza poprawnosc danych wejsciowych."""

    if X.shape != (N_SAMPLES, N_FEATURES):
        raise ValueError(
            "Niepoprawny rozmiar macierzy X."
        )

    if y_true.shape != (N_SAMPLES,):
        raise ValueError(
            "Niepoprawny rozmiar y_true."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Dataset zawiera NaN lub inf."
        )

    if not np.isfinite(y_true).all():
        raise ValueError(
            "Etykiety zawieraja NaN lub inf."
        )

    if np.any(X.var(axis=0) <= 0):
        raise ValueError(
            "Cecha ma zerowa wariancje."
        )

    labels, counts = np.unique(
        y_true,
        return_counts=True,
    )

    if not np.array_equal(
        labels,
        np.arange(N_CENTERS),
    ):
        raise ValueError(
            "Niepoprawne etykiety grup."
        )

    if not np.array_equal(
        counts,
        np.full(N_CENTERS, N_SAMPLES // N_CENTERS),
    ):
        raise ValueError(
            "Niepoprawny rozklad grup."
        )


def print_dataset_info(X, y_true):
    """Wyswietla informacje o datasecie."""

    print_header("DATASET MAKE_BLOBS")

    print(f"Rozmiar X: {X.shape}")
    print(f"Rozmiar y_true: {y_true.shape}")
    print(f"Liczba obserwacji: {len(X)}")
    print(f"Liczba cech: {X.shape[1]}")
    print(f"Random state: {RANDOM_STATE}")

    print("\nWygenerowane grupy:")

    labels, counts = np.unique(
        y_true,
        return_counts=True,
    )

    for label, count in zip(labels, counts):
        print(f"Grupa {label}: {count}")

    print("\nStatystyki cech:")

    print(
        f"{'Cecha':<15}"
        f"{'Minimum':>15}"
        f"{'Maksimum':>15}"
        f"{'Srednia':>15}"
        f"{'Std':>15}"
    )

    print_separator()

    for i in range(X.shape[1]):
        values = X[:, i]

        print(
            f"{i + 1:<15}"
            f"{values.min():>15.6f}"
            f"{values.max():>15.6f}"
            f"{values.mean():>15.6f}"
            f"{values.std():>15.6f}"
        )


# ============================================================
# 4. KONFIGURACJA K-MEANS
# ============================================================

def create_model(k):
    """Tworzy model KMeans."""

    if not isinstance(k, (int, np.integer)):
        raise ValueError(
            "Liczba klastrow musi byc calkowita."
        )

    if not K_MIN <= k <= K_MAX:
        raise ValueError(
            "Liczba klastrow poza zakresem."
        )

    return KMeans(
        n_clusters=int(k),
        init=INIT,
        n_init=N_INIT,
        max_iter=MAX_ITER,
        tol=TOL,
        random_state=RANDOM_STATE,
        algorithm=ALGORITHM,
    )


def print_model_configuration():
    """Wyswietla konfiguracje modelu."""

    print_header("KONFIGURACJA K-MEANS")

    parameters = {
        "Zakres k": f"{K_MIN}-{K_MAX}",
        "Init": INIT,
        "N init": N_INIT,
        "Max iter": MAX_ITER,
        "Tolerance": TOL,
        "Random state": RANDOM_STATE,
        "Algorithm": ALGORITHM,
    }

    for name, value in parameters.items():
        print(f"{name:<25}: {value}")

    print("\nModel nie wykorzystuje y_true.")


# ============================================================
# 5. ELBOW METHOD
# ============================================================

def calculate_elbow_curve(X):
    """Oblicza inertia dla kolejnych wartosci k."""

    k_values = np.arange(
        K_MIN,
        K_MAX + 1,
        dtype=int,
    )

    inertias = []

    for k in k_values:
        model = create_model(k)
        model.fit(X)

        inertias.append(
            float(model.inertia_)
        )

    return (
        k_values,
        np.asarray(inertias, dtype=float),
    )


def detect_elbow(k_values, inertias):
    """
    Wykrywa lokiec na znormalizowanej krzywej.

    Metoda:
        1. Normalizacja obu osi do [0, 1].
        2. Prosta laczaca pierwszy i ostatni punkt.
        3. Obliczenie odleglosci punktow od prostej.
        4. Wybor punktu o maksymalnej odleglosci.

    Jest to heurystyka, a nie gwarancja
    znalezienia optymalnej liczby klastrow.
    """

    k_values = np.asarray(
        k_values,
        dtype=float,
    )

    inertias = np.asarray(
        inertias,
        dtype=float,
    )

    if k_values.ndim != 1 or inertias.ndim != 1:
        raise ValueError(
            "Dane krzywej musza byc jednowymiarowe."
        )

    if len(k_values) != len(inertias):
        raise ValueError(
            "Niezgodne rozmiary krzywej."
        )

    if len(k_values) < 3:
        raise ValueError(
            "Wymagane co najmniej trzy punkty."
        )

    if not np.isfinite(k_values).all():
        raise ValueError(
            "Niepoprawne wartosci k."
        )

    if not np.isfinite(inertias).all():
        raise ValueError(
            "Niepoprawne wartosci inertia."
        )

    if np.any(np.diff(k_values) <= 0):
        raise ValueError(
            "Wartosci k musza rosnac."
        )

    if np.any(k_values != np.floor(k_values)):
        raise ValueError(
            "Wartosci k musza byc calkowite."
        )

    if np.any(k_values < 1):
        raise ValueError(
            "Wartosci k musza byc dodatnie."
        )

    if np.any(inertias < 0):
        raise ValueError(
            "Inertia nie moze byc ujemna."
        )

    if np.any(np.diff(inertias) > 1e-10):
        raise ValueError(
            "Krzywa inertia nie jest malejaca."
        )

    inertia_range = np.ptp(inertias)

    if inertia_range <= 0:
        raise ValueError(
            "Brak zmiennosci inertia."
        )

    x_norm = (
        (k_values - k_values.min())
        / np.ptp(k_values)
    )

    y_norm = (
        (inertias - inertias.min())
        / inertia_range
    )

    points = np.column_stack([
        x_norm,
        y_norm,
    ])

    start = points[0]
    end = points[-1]

    direction = end - start
    relative = points - start

    numerator = np.abs(
        direction[0] * relative[:, 1]
        - direction[1] * relative[:, 0]
    )

    distances = (
        numerator
        / np.linalg.norm(direction)
    )

    if np.max(distances[1:-1]) <= 1e-12:
        raise ValueError(
            "Nie wykryto wyraznego lokcia."
        )

    best_index = (
        int(np.argmax(distances[1:-1])) + 1
    )

    selected_k = int(
        k_values[best_index]
    )

    return selected_k, distances


def print_elbow_results(
    k_values,
    inertias,
    distances,
    selected_k,
):
    """Wyswietla wyniki metody lokcia."""

    print_header("ELBOW METHOD")

    print(
        f"{'k':>5}"
        f"{'Inertia':>18}"
        f"{'Spadek inertia':>20}"
        f"{'Spadek [%]':>15}"
        f"{'Odleglosc':>16}"
        f"{'Wybor':>15}"
    )

    print_separator()

    for i, k in enumerate(k_values):
        if i == 0:
            reduction_text = "-"
            percentage_text = "-"
        else:
            reduction = (
                inertias[i - 1] - inertias[i]
            )

            percentage = (
                reduction
                / inertias[i - 1]
                * 100
            )

            reduction_text = (
                f"{reduction:.6f}"
            )

            percentage_text = (
                f"{percentage:.2f}"
            )

        selected = (
            "LOKIEC"
            if k == selected_k
            else ""
        )

        print(
            f"{k:>5}"
            f"{inertias[i]:>18.6f}"
            f"{reduction_text:>20}"
            f"{percentage_text:>15}"
            f"{distances[i]:>16.6f}"
            f"{selected:>15}"
        )

    print_separator()

    print(
        f"Automatycznie wybrane k: {selected_k}"
    )


# ============================================================
# 6. TRENING KONCOWEGO MODELU
# ============================================================

def train_model(X, selected_k):
    """Trenuje model bez etykiet y_true."""

    model = create_model(selected_k)
    model.fit(X)

    return model


# ============================================================
# 7. OCENA KLASTERYZACJI
# ============================================================

def evaluate_model(model, X, y_true):
    """Oblicza metryki jakosci klasteryzacji."""

    labels = model.labels_.copy()

    centroids = (
        model.cluster_centers_.copy()
    )

    cluster_ids, counts = np.unique(
        labels,
        return_counts=True,
    )

    metrics = {
        "inertia": float(model.inertia_),

        "silhouette": float(
            silhouette_score(X, labels)
        ),

        "ari": float(
            adjusted_rand_score(
                y_true,
                labels,
            )
        ),

        "calinski_harabasz": float(
            calinski_harabasz_score(
                X,
                labels,
            )
        ),

        "davies_bouldin": float(
            davies_bouldin_score(
                X,
                labels,
            )
        ),
    }

    return {
        "labels": labels,
        "centroids": centroids,
        "cluster_ids": cluster_ids,
        "counts": counts,
        "metrics": metrics,
        "n_iter": int(model.n_iter_),
    }


def print_cluster_results(results):
    """Wyswietla informacje o klastrach."""

    print_header("WYNIKI KLASTERYZACJI")

    labels = results["labels"]
    centroids = results["centroids"]

    print(f"Liczba obserwacji: {len(labels)}")

    print(
        f"Liczba klastrow: {len(centroids)}"
    )

    print(
        f"Liczba iteracji: {results['n_iter']}"
    )

    print()

    print(
        f"{'Klaster':>10}"
        f"{'Liczebnosc':>15}"
        f"{'Udzial [%]':>15}"
        f"{'Centroid X':>18}"
        f"{'Centroid Y':>18}"
    )

    print_separator()

    for cluster_id, count in zip(
        results["cluster_ids"],
        results["counts"],
    ):
        center = centroids[cluster_id]

        print(
            f"{cluster_id:>10}"
            f"{count:>15}"
            f"{count / len(labels) * 100:>15.2f}"
            f"{center[0]:>18.6f}"
            f"{center[1]:>18.6f}"
        )

    print_separator()

    print(
        f"Laczna liczba obserwacji: "
        f"{results['counts'].sum()}"
    )


def print_metrics(metrics):
    """Wyswietla metryki jakosci."""

    print_header("METRYKI JAKOSCI KLASTERYZACJI")

    descriptions = {
        "inertia": (
            "Inertia",
            "Mniej = lepiej dla tego samego k",
        ),

        "silhouette": (
            "Silhouette Score",
            "Blizej 1 = lepiej",
        ),

        "ari": (
            "Adjusted Rand Index",
            "Blizej 1 = lepiej",
        ),

        "calinski_harabasz": (
            "Calinski-Harabasz",
            "Wiecej = zazwyczaj lepiej",
        ),

        "davies_bouldin": (
            "Davies-Bouldin",
            "Mniej = lepiej",
        ),
    }

    print(
        f"{'Metryka':<30}"
        f"{'Wartosc':>18}"
        f"  {'Interpretacja'}"
    )

    print_separator()

    for key, value in metrics.items():
        name, description = descriptions[key]

        print(
            f"{name:<30}"
            f"{value:>18.8f}"
            f"  {description}"
        )

    print_separator()

    print(
        "ARI wykorzystuje y_true "
        "wylacznie do oceny."
    )


# ============================================================
# 8. WYKRES ELBOW METHOD
# ============================================================

def create_elbow_plot(
    k_values,
    inertias,
    selected_k,
):
    """Tworzy wykres metody lokcia."""

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    ax.plot(
        k_values,
        inertias,
        color="#2563eb",
        marker="o",
        markersize=7,
        linewidth=2,
        label="Inertia",
    )

    selected_index = int(
        np.flatnonzero(
            k_values == selected_k
        )[0]
    )

    selected_inertia = (
        inertias[selected_index]
    )

    ax.scatter(
        [selected_k],
        [selected_inertia],
        color="#dc2626",
        s=160,
        zorder=5,
        label=f"Selected k = {selected_k}",
    )

    ax.axvline(
        selected_k,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
    )

    ax.annotate(
        f"Elbow: k = {selected_k}",
        xy=(selected_k, selected_inertia),
        xytext=(35, 40),
        textcoords="offset points",
        fontsize=12,
        fontweight="bold",
        color="#dc2626",
        arrowprops={
            "arrowstyle": "->",
            "color": "#dc2626",
        },
    )

    ax.set_title(
        ELBOW_TITLE,
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        "Number of clusters (k)",
        fontsize=12,
    )

    ax.set_ylabel(
        "Inertia (WCSS)",
        fontsize=12,
    )

    ax.set_xticks(k_values)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25,
    )

    ax.legend(loc="upper right")

    fig.text(
        0.5,
        0.035,
        (
            f"Selected k = {selected_k} | "
            f"Inertia = {selected_inertia:.4f}\n"
            "Maximum distance from normalized chord"
        ),
        ha="center",
        fontsize=11,
    )

    fig.tight_layout(
        rect=(0, 0.09, 1, 1)
    )

    return fig, ax


# ============================================================
# 9. WYKRES KLASTROW I CENTROIDOW
# ============================================================

def create_cluster_plot(X, results):
    """Tworzy wizualizacje klastrow."""

    labels = results["labels"]
    centroids = results["centroids"]
    metrics = results["metrics"]

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=DPI,
    )

    for cluster_id in results["cluster_ids"]:
        mask = labels == cluster_id

        points = X[mask]

        ax.scatter(
            points[:, 0],
            points[:, 1],
            color=CLUSTER_COLORS[
                int(cluster_id)
            ],
            s=35,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.3,
            label=(
                f"Cluster {cluster_id} "
                f"(n={len(points)})"
            ),
        )

    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="X",
        s=250,
        color="#111827",
        edgecolors="white",
        linewidths=1.5,
        zorder=10,
        label="Centroids",
    )

    for cluster_id, center in enumerate(
        centroids
    ):
        ax.annotate(
            f"C{cluster_id}",
            xy=center,
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_title(
        f"{CLUSTER_TITLE} (k={len(centroids)})",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel(
        X_LABEL,
        fontsize=12,
    )

    ax.set_ylabel(
        Y_LABEL,
        fontsize=12,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25,
    )

    ax.legend(loc="best")

    fig.text(
        0.5,
        0.035,
        (
            f"Inertia: {metrics['inertia']:.4f} | "
            f"Silhouette: {metrics['silhouette']:.4f}\n"
            f"ARI: {metrics['ari']:.4f} | "
            f"Observations: {len(X)}"
        ),
        ha="center",
        fontsize=11,
    )

    fig.tight_layout(
        rect=(0, 0.09, 1, 1)
    )

    return fig, ax


def save_plot(fig, path):
    """Zapisuje wykres PNG."""

    path = Path(path)

    fig.savefig(
        path,
        dpi=DPI,
        format="png",
        facecolor="white",
    )

    return path


# ============================================================
# 10. NIEZALEZNE OBLICZENIA POMOCNICZE
# ============================================================

def calculate_squared_distances(
    X,
    centroids,
):
    """Oblicza kwadraty odleglosci od centroidow."""

    differences = (
        X[:, np.newaxis, :]
        - centroids[np.newaxis, :, :]
    )

    return np.sum(
        differences ** 2,
        axis=2,
    )


def calculate_manual_inertia(
    X,
    labels,
    centroids,
):
    """Oblicza inertia bez sklearn."""

    assigned_centroids = (
        centroids[labels]
    )

    return float(
        np.sum(
            (X - assigned_centroids) ** 2
        )
    )


# ============================================================
# 11. TESTY POPRAWNOSCI
# ============================================================

def run_checks(
    X,
    y_true,
    k_values,
    inertias,
    distances,
    selected_k,
    model,
    results,
    elbow_ax,
    cluster_ax,
):
    """Przeprowadza testy poprawnosci programu."""

    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)

    labels = results["labels"]
    centroids = results["centroids"]
    counts = results["counts"]
    metrics = results["metrics"]

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    check(
        "Dataset ma 300 obserwacji i 2 cechy",
        X.shape == (300, 2),
    )

    check(
        "Poprawny rozmiar y_true",
        y_true.shape == (300,),
    )

    check(
        "Dataset bez NaN i inf",
        np.isfinite(X).all(),
    )

    check(
        "Cechy maja niezerowa wariancje",
        np.all(X.var(axis=0) > 0),
    )

    check(
        "Trzy wygenerowane grupy",
        np.unique(y_true).size == 3,
    )

    check(
        "Po 100 obserwacji w grupach",
        np.array_equal(
            np.unique(
                y_true,
                return_counts=True,
            )[1],
            [100, 100, 100],
        ),
    )

    X_again, y_again = load_dataset()

    check(
        "Powtarzalnosc X",
        np.array_equal(X, X_again),
    )

    check(
        "Powtarzalnosc y_true",
        np.array_equal(y_true, y_again),
    )

    # --------------------------------------------------------
    # Elbow Method
    # --------------------------------------------------------

    check(
        "Zakres k od 1 do 10",
        np.array_equal(
            k_values,
            np.arange(1, 11),
        ),
    )

    check(
        "Dziesiec wartosci inertia",
        inertias.shape == (10,),
    )

    check(
        "Dziesiec odleglosci od prostej",
        distances.shape == (10,),
    )

    check(
        "Wszystkie inertia skonczone",
        np.isfinite(inertias).all(),
    )

    check(
        "Wszystkie inertia dodatnie",
        np.all(inertias > 0),
    )

    check(
        "Inertia maleje wraz ze wzrostem k",
        np.all(np.diff(inertias) <= 1e-10),
    )

    check(
        "Inertia dla k=1 zgodna z NumPy",
        np.isclose(
            inertias[0],
            np.sum(
                (X - X.mean(axis=0)) ** 2
            ),
        ),
    )

    check(
        "Odleglosci nieujemne",
        np.all(distances >= 0),
    )

    check(
        "Pierwsza odleglosc rowna zero",
        np.isclose(distances[0], 0),
    )

    check(
        "Ostatnia odleglosc rowna zero",
        np.isclose(distances[-1], 0),
    )

    check(
        "Wybrane k wewnatrz zakresu",
        K_MIN < selected_k < K_MAX,
    )

    check(
        "Wybrane k odpowiada maksimum odleglosci",
        selected_k
        == k_values[np.argmax(distances)],
    )

    check(
        "Powtarzalnosc wyboru k",
        detect_elbow(
            k_values,
            inertias,
        )[0] == selected_k,
    )

    # --------------------------------------------------------
    # Konfiguracja modelu
    # --------------------------------------------------------

    check(
        "Model jest KMeans",
        isinstance(model, KMeans),
    )

    check(
        "Liczba klastrow zgodna z metoda lokcia",
        model.n_clusters == selected_k,
    )

    check(
        "Init k-means++",
        model.init == INIT,
    )

    check(
        "Poprawne n_init",
        model.n_init == N_INIT,
    )

    check(
        "Poprawne max_iter",
        model.max_iter == MAX_ITER,
    )

    check(
        "Poprawny random_state",
        model.random_state == RANDOM_STATE,
    )

    check(
        "Poprawny algorytm Lloyd",
        model.algorithm == ALGORITHM,
    )

    check(
        "Poprawna tolerancja",
        model.tol == TOL,
    )

    check(
        "Model zakonczyl iteracje",
        1 <= model.n_iter_ <= MAX_ITER,
    )

    # --------------------------------------------------------
    # Klastry i centroidy
    # --------------------------------------------------------

    check(
        "300 przypisanych etykiet",
        labels.shape == (300,),
    )

    check(
        "Etykiety calkowite",
        np.issubdtype(
            labels.dtype,
            np.integer,
        ),
    )

    check(
        "Poprawny zakres etykiet",
        np.array_equal(
            np.unique(labels),
            np.arange(selected_k),
        ),
    )

    check(
        "Poprawny rozmiar centroidow",
        centroids.shape == (selected_k, 2),
    )

    check(
        "Centroidy bez NaN i inf",
        np.isfinite(centroids).all(),
    )

    check(
        "Wszystkie obserwacje przypisane",
        counts.sum() == N_SAMPLES,
    )

    check(
        "Brak pustych klastrow",
        np.all(counts > 0),
    )

    check(
        "Liczebnosci zgodne z bincount",
        np.array_equal(
            counts,
            np.bincount(
                labels,
                minlength=selected_k,
            ),
        ),
    )

    check(
        "Predykcje zgodne z etykietami modelu",
        np.array_equal(
            model.predict(X),
            labels,
        ),
    )

    squared_distances = (
        calculate_squared_distances(
            X,
            centroids,
        )
    )

    nearest_labels = np.argmin(
        squared_distances,
        axis=1,
    )

    check(
        "Punkty przypisane do najblizszych centroidow",
        np.array_equal(
            labels,
            nearest_labels,
        ),
    )

    for cluster_id in range(selected_k):
        points = X[labels == cluster_id]

        check(
            f"Centroid {cluster_id} zgodny ze srednia",
            np.allclose(
                centroids[cluster_id],
                points.mean(axis=0),
                atol=1e-8,
                rtol=1e-8,
            ),
        )

    # --------------------------------------------------------
    # Inertia i metryki
    # --------------------------------------------------------

    manual_inertia = (
        calculate_manual_inertia(
            X,
            labels,
            centroids,
        )
    )

    check(
        "Inertia zgodna z niezaleznym NumPy",
        np.isclose(
            metrics["inertia"],
            manual_inertia,
        ),
    )

    check(
        "Inertia zgodna z minimalnymi odleglosciami",
        np.isclose(
            metrics["inertia"],
            squared_distances.min(axis=1).sum(),
        ),
    )

    check(
        "Inertia zgodna z krzywa Elbow",
        np.isclose(
            metrics["inertia"],
            inertias[k_values == selected_k][0],
        ),
    )

    check(
        "Silhouette w zakresie od -1 do 1",
        -1 <= metrics["silhouette"] <= 1,
    )

    check(
        "ARI w zakresie od -1 do 1",
        -1 <= metrics["ari"] <= 1,
    )

    check(
        "Calinski-Harabasz nieujemny",
        metrics["calinski_harabasz"] >= 0,
    )

    check(
        "Davies-Bouldin nieujemny",
        metrics["davies_bouldin"] >= 0,
    )

    check(
        "Wszystkie metryki skonczone",
        np.isfinite(
            list(metrics.values())
        ).all(),
    )

    check(
        "Silhouette zgodne ze sklearn",
        np.isclose(
            metrics["silhouette"],
            silhouette_score(X, labels),
        ),
    )

    check(
        "ARI zgodne ze sklearn",
        np.isclose(
            metrics["ari"],
            adjusted_rand_score(
                y_true,
                labels,
            ),
        ),
    )

    check(
        "Calinski-Harabasz zgodne ze sklearn",
        np.isclose(
            metrics["calinski_harabasz"],
            calinski_harabasz_score(
                X,
                labels,
            ),
        ),
    )

    check(
        "Davies-Bouldin zgodne ze sklearn",
        np.isclose(
            metrics["davies_bouldin"],
            davies_bouldin_score(
                X,
                labels,
            ),
        ),
    )

    # --------------------------------------------------------
    # Powtarzalnosc i brak modyfikacji danych
    # --------------------------------------------------------

    second_model = train_model(
        X,
        selected_k,
    )

    check(
        "Powtarzalnosc etykiet",
        np.array_equal(
            second_model.labels_,
            labels,
        ),
    )

    check(
        "Powtarzalnosc centroidow",
        np.allclose(
            second_model.cluster_centers_,
            centroids,
        ),
    )

    check(
        "Powtarzalnosc inertia",
        np.isclose(
            second_model.inertia_,
            metrics["inertia"],
        ),
    )

    check(
        "Oryginalne X niezmienione",
        np.array_equal(X, X_again),
    )

    check(
        "Oryginalne y_true niezmienione",
        np.array_equal(y_true, y_again),
    )

    # --------------------------------------------------------
    # Wizualizacja Elbow
    # --------------------------------------------------------

    check(
        "Poprawny tytul Elbow",
        elbow_ax.get_title() == ELBOW_TITLE,
    )

    check(
        "Poprawna etykieta osi X Elbow",
        elbow_ax.get_xlabel()
        == "Number of clusters (k)",
    )

    check(
        "Poprawna etykieta osi Y Elbow",
        elbow_ax.get_ylabel()
        == "Inertia (WCSS)",
    )

    check(
        "Wykres Elbow zawiera wszystkie k",
        np.array_equal(
            elbow_ax.lines[0].get_xdata(),
            k_values,
        ),
    )

    check(
        "Wykres Elbow zawiera poprawne inertia",
        np.allclose(
            elbow_ax.lines[0].get_ydata(),
            inertias,
        ),
    )

    check(
        "Wykres Elbow ma linie wybranego k",
        np.allclose(
            elbow_ax.lines[1].get_xdata(),
            [selected_k, selected_k],
        ),
    )

    check(
        "Wykres Elbow zawiera legende",
        elbow_ax.get_legend() is not None,
    )

    check(
        "Punkt lokcia ma poprawne wspolrzedne",
        np.allclose(
            np.asarray(
                elbow_ax.collections[0]
                .get_offsets()
            ),
            [[
                selected_k,
                metrics["inertia"],
            ]],
        ),
    )

    # --------------------------------------------------------
    # Wizualizacja klastrow
    # --------------------------------------------------------

    check(
        "Poprawny tytul klasteryzacji",
        cluster_ax.get_title()
        == f"{CLUSTER_TITLE} (k={selected_k})",
    )

    check(
        "Poprawna etykieta osi X klastrow",
        cluster_ax.get_xlabel() == X_LABEL,
    )

    check(
        "Poprawna etykieta osi Y klastrow",
        cluster_ax.get_ylabel() == Y_LABEL,
    )

    check(
        "Jednakowa skala osi",
        float(cluster_ax.get_aspect()) == 1.0,
    )

    check(
        "Poprawna liczba kolekcji punktow",
        len(cluster_ax.collections)
        == selected_k + 1,
    )

    plotted_count = sum(
        len(collection.get_offsets())
        for collection
        in cluster_ax.collections[:-1]
    )

    check(
        "Wykres zawiera 300 obserwacji",
        plotted_count == N_SAMPLES,
    )

    for cluster_id in range(selected_k):
        plotted_points = np.asarray(
            cluster_ax.collections[cluster_id]
            .get_offsets()
        )

        check(
            f"Wykres klastra {cluster_id} zgodny z X",
            np.array_equal(
                plotted_points,
                X[labels == cluster_id],
            ),
        )

    plotted_centroids = np.asarray(
        cluster_ax.collections[-1]
        .get_offsets()
    )

    check(
        "Wykres zawiera poprawne centroidy",
        np.allclose(
            plotted_centroids,
            centroids,
        ),
    )

    check(
        "Wykres klastrow zawiera legende",
        cluster_ax.get_legend() is not None,
    )

    check(
        "Wykres zawiera adnotacje centroidow",
        len(cluster_ax.texts) == selected_k,
    )

    # --------------------------------------------------------
    # Pliki wynikowe
    # --------------------------------------------------------

    for path in (
        OUTPUT_FILE,
        ELBOW_OUTPUT_FILE,
    ):
        check(
            f"Plik {path.name} istnieje",
            path.is_file(),
        )

        check(
            f"Plik {path.name} nie jest pusty",
            path.is_file()
            and path.stat().st_size > 0,
        )

        check(
            f"Poprawna sygnatura {path.name}",
            path.is_file()
            and path.read_bytes()[:8]
            == b"\x89PNG\r\n\x1a\n",
        )

    # --------------------------------------------------------
    # Podsumowanie testow
    # --------------------------------------------------------

    print_header("TESTY POPRAWNOSCI")

    for i, (name, result) in enumerate(
        checks.items(),
        start=1,
    ):
        print(
            f"{i:03d}. {name:<80}"
            f"{'PASS' if result else 'FAIL'}"
        )

    passed = sum(checks.values())
    total = len(checks)

    success = passed == total

    print_separator()

    print(f"Testy: {passed}/{total}")

    print(
        f"Skutecznosc testow: "
        f"{passed / total:.2%}"
    )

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


# ============================================================
# 12. PODSUMOWANIE
# ============================================================

def print_summary(
    selected_k,
    results,
):
    """Wyswietla podsumowanie zadania."""

    metrics = results["metrics"]

    print_header("PODSUMOWANIE ZADANIA")

    print(f"Liczba obserwacji: {N_SAMPLES}")
    print(f"Liczba cech: {N_FEATURES}")
    print(f"Wybrane k: {selected_k}")

    print(
        f"Liczba iteracji: "
        f"{results['n_iter']}"
    )

    print(
        f"Inertia: "
        f"{metrics['inertia']:.8f}"
    )

    print(
        f"Silhouette Score: "
        f"{metrics['silhouette']:.8f}"
    )

    print(
        f"Adjusted Rand Index: "
        f"{metrics['ari']:.8f}"
    )

    print(
        f"Calinski-Harabasz: "
        f"{metrics['calinski_harabasz']:.8f}"
    )

    print(
        f"Davies-Bouldin: "
        f"{metrics['davies_bouldin']:.8f}"
    )

    print("\nWygenerowane wykresy:")

    for path in (
        ELBOW_OUTPUT_FILE,
        OUTPUT_FILE,
    ):
        print(
            f"{path.name}: "
            f"{path.stat().st_size:,} bajtow"
        )

    print("\nUwagi metodologiczne:")

    print(
        "- KMeans jest algorytmem "
        "uczenia nienadzorowanego."
    )

    print(
        "- Liczba klastrow zostala wybrana "
        "na podstawie krzywej inertia."
    )

    print(
        "- Metoda lokcia jest heurystyka."
    )

    print(
        "- Etykiety y_true nie uczestniczyly "
        "w treningu ani wyborze k."
    )

    print(
        "- Nie zastosowano standaryzacji, "
        "poniewaz obie cechy syntetyczne "
        "maja wspolna skale jednostek."
    )

    print(
        "- Metryki opisuja klasteryzacje "
        "tego konkretnego datasetu."
    )


# ============================================================
# 13. PROGRAM GLOWNY
# ============================================================

def main():
    """Uruchamia wszystkie etapy zadania."""

    print("=" * TABLE_WIDTH)

    print(
        f"LEKCJA {LESSON_NUMBER} - "
        f"ZADANIE {TASK_NUMBER} - "
        f"{TASK_TITLE.upper()}"
    )

    print("=" * TABLE_WIDTH)

    X, y_true = load_dataset()

    validate_dataset(X, y_true)

    print_dataset_info(X, y_true)

    print_model_configuration()

    k_values, inertias = (
        calculate_elbow_curve(X)
    )

    selected_k, distances = detect_elbow(
        k_values,
        inertias,
    )

    print_elbow_results(
        k_values,
        inertias,
        distances,
        selected_k,
    )

    model = train_model(
        X,
        selected_k,
    )

    results = evaluate_model(
        model,
        X,
        y_true,
    )

    print_cluster_results(results)

    print_metrics(results["metrics"])

    elbow_fig, elbow_ax = create_elbow_plot(
        k_values,
        inertias,
        selected_k,
    )

    try:
        cluster_fig, cluster_ax = (
            create_cluster_plot(
                X,
                results,
            )
        )

        try:
            save_plot(
                elbow_fig,
                ELBOW_OUTPUT_FILE,
            )

            save_plot(
                cluster_fig,
                OUTPUT_FILE,
            )

            success = run_checks(
                X,
                y_true,
                k_values,
                inertias,
                distances,
                selected_k,
                model,
                results,
                elbow_ax,
                cluster_ax,
            )

        finally:
            plt.close(cluster_fig)

    finally:
        plt.close(elbow_fig)

    print_summary(
        selected_k,
        results,
    )

    print()

    print(
        "STATUS KONCOWY:",
        "PASS" if success else "FAIL",
    )

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
