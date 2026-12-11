"""
Lekcja 15 - Zadanie 10.

Testy jednostkowe i integracyjne programu:
Macierz odleglosci dla k-NN (tekstowa heatmapa).

Uruchomienie:
    python -m unittest -v zadanie10_test

Biblioteki:
    unittest
    NumPy
    numpy.testing
"""

import ast
import hashlib
import inspect
import io
import subprocess
import sys
import unittest

from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import numpy.testing as npt

import zadanie10 as z


# ============================================================
# KONFIGURACJA TESTOW
# ============================================================

EXPECTED_PROGRAM_SHA256 = (
    "ac4f62f55b44b12351fb68f725e2399f"
    "5dce75851839b3cb6e26d1dd6e038558"
)

EXPECTED_PROGRAM_LINES = 3843
EXPECTED_PROGRAM_BYTES = 83344
EXPECTED_FUNCTION_COUNT = 57

EXPECTED_INDICES = np.array(
    [146, 109, 12, 93, 63, 62, 103, 14, 30, 125],
    dtype=np.int64,
)

EXPECTED_LABELS = np.array(
    [2, 2, 0, 1, 1, 1, 2, 0, 0, 2],
    dtype=np.int64,
)

EXPECTED_QUANTILES = np.array(
    [
        0.9307793305454815,
        1.4914393902775391,
        3.4599730248964473,
        4.307683995177111,
    ],
    dtype=np.float64,
)

EXPECTED_SYMBOLS = ("·", "░", "▒", "▓", "█")

TEST_ATOL = 1e-10
TEST_RTOL = 1e-9
TEST_DIAGONAL_ATOL = 1e-6


# ============================================================
# TESTY KONFIGURACJI PROGRAMU
# ============================================================

class TestProgramConfiguration(unittest.TestCase):
    """Testy stalych konfiguracyjnych programu."""

    def test_01_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_02_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 10)

    def test_03_task_title(self):
        self.assertEqual(
            z.TASK_TITLE,
            "Macierz odleglosci dla k-NN "
            "(tekstowa heatmapa)",
        )

    def test_04_task_difficulty(self):
        self.assertEqual(z.TASK_DIFFICULTY, "Sredni")

    def test_05_table_width(self):
        self.assertEqual(z.TABLE_WIDTH, 100)

    def test_06_decimal_places(self):
        self.assertEqual(z.DECIMAL_PLACES, 2)

    def test_07_reference_decimal_places(self):
        self.assertEqual(z.REFERENCE_DECIMAL_PLACES, 10)

    def test_08_random_seed(self):
        self.assertEqual(z.RANDOM_SEED, 42)

    def test_09_sampling_seed(self):
        self.assertEqual(z.SAMPLING_SEED, 42)

    def test_10_number_of_classes(self):
        self.assertEqual(z.N_CLASSES, 3)

    def test_11_samples_per_class(self):
        self.assertEqual(z.N_PER_CLASS, 50)

    def test_12_number_of_features(self):
        self.assertEqual(z.N_FEATURES, 4)

    def test_13_number_of_samples(self):
        self.assertEqual(z.N_SAMPLES, 150)

    def test_14_data_dtype(self):
        self.assertEqual(z.DATA_DTYPE, np.float64)

    def test_15_dataset_shape(self):
        self.assertEqual(z.DATASET_SHAPE, (150, 4))

    def test_16_labels_shape(self):
        self.assertEqual(z.LABELS_SHAPE, (150,))

    def test_17_feature_names(self):
        self.assertEqual(
            z.FEATURE_NAMES,
            (
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width",
            ),
        )

    def test_18_target_names(self):
        self.assertEqual(
            z.TARGET_NAMES,
            ("A", "B", "C"),
        )

    def test_19_class_centers(self):
        npt.assert_array_equal(
            z.CLASS_CENTERS,
            [
                [5.0, 3.4, 1.5, 0.2],
                [5.9, 2.8, 4.3, 1.3],
                [6.6, 3.0, 5.6, 2.0],
            ],
        )

    def test_20_feature_stds(self):
        npt.assert_array_equal(
            z.FEATURE_STDS,
            [0.35, 0.35, 0.45, 0.25],
        )

    def test_21_sample_size(self):
        self.assertEqual(z.SAMPLE_SIZE, 10)

    def test_22_sample_replace(self):
        self.assertIs(z.SAMPLE_REPLACE, False)

    def test_23_sample_shape(self):
        self.assertEqual(z.SAMPLE_SHAPE, (10, 4))

    def test_24_sample_indices_shape(self):
        self.assertEqual(
            z.SAMPLE_INDICES_SHAPE,
            (10,),
        )

    def test_25_expected_sample_indices(self):
        npt.assert_array_equal(
            z.EXPECTED_SAMPLE_INDICES,
            EXPECTED_INDICES,
        )

    def test_26_distance_matrix_shape(self):
        self.assertEqual(
            z.DISTANCE_MATRIX_SHAPE,
            (10, 10),
        )

    def test_27_number_of_distance_values(self):
        self.assertEqual(z.N_DISTANCE_VALUES, 100)

    def test_28_number_of_diagonal_values(self):
        self.assertEqual(z.N_DIAGONAL_VALUES, 10)

    def test_29_number_of_off_diagonal_values(self):
        self.assertEqual(z.N_OFF_DIAGONAL_VALUES, 90)

    def test_30_number_of_unique_pairs(self):
        self.assertEqual(z.N_UNIQUE_PAIRS, 45)

    def test_31_distance_metric(self):
        self.assertEqual(
            z.DISTANCE_METRIC,
            "Euclidean (L2)",
        )

    def test_32_distance_formula(self):
        self.assertEqual(
            z.DISTANCE_FORMULA,
            "sqrt(sum((a - b) ** 2))",
        )

    def test_33_squared_distance_formula(self):
        self.assertEqual(
            z.SQUARED_DISTANCE_FORMULA,
            "||a||^2 + ||b||^2 - 2 * a @ b",
        )

    def test_34_absolute_tolerance(self):
        self.assertEqual(z.ATOL, TEST_ATOL)

    def test_35_relative_tolerance(self):
        self.assertEqual(z.RTOL, TEST_RTOL)

    def test_36_diagonal_tolerance(self):
        self.assertEqual(
            z.DIAGONAL_ATOL,
            TEST_DIAGONAL_ATOL,
        )

    def test_37_float64_epsilon(self):
        self.assertEqual(
            z.FLOAT64_EPSILON,
            np.finfo(np.float64).eps,
        )

    def test_38_heatmap_symbols(self):
        self.assertEqual(
            z.HEATMAP_SYMBOLS,
            EXPECTED_SYMBOLS,
        )

    def test_39_number_of_heatmap_levels(self):
        self.assertEqual(z.N_HEATMAP_LEVELS, 5)

    def test_40_quantile_probabilities(self):
        self.assertEqual(
            z.QUANTILE_PROBABILITIES,
            (0.2, 0.4, 0.6, 0.8),
        )

    def test_41_quantile_method(self):
        self.assertEqual(
            z.QUANTILE_METHOD,
            "linear",
        )

    def test_42_quantile_source(self):
        self.assertEqual(
            z.QUANTILE_SOURCE,
            "upper_triangle_without_diagonal",
        )

    def test_43_heatmap_level_names(self):
        self.assertEqual(
            z.HEATMAP_LEVEL_NAMES,
            (
                "Bardzo mala odleglosc",
                "Mala odleglosc",
                "Srednia odleglosc",
                "Duza odleglosc",
                "Bardzo duza odleglosc",
            ),
        )


# ============================================================
# TESTY SPOJNOSCI KONFIGURACJI
# ============================================================

class TestConfigurationConsistency(unittest.TestCase):
    """Testy zaleznosci pomiedzy stalymi."""

    def test_01_dataset_size(self):
        self.assertEqual(
            z.N_SAMPLES,
            z.N_CLASSES * z.N_PER_CLASS,
        )

    def test_02_dataset_dimensions(self):
        self.assertEqual(
            z.DATASET_SHAPE,
            (z.N_SAMPLES, z.N_FEATURES),
        )

    def test_03_labels_dimensions(self):
        self.assertEqual(
            z.LABELS_SHAPE,
            (z.N_SAMPLES,),
        )

    def test_04_feature_names_count(self):
        self.assertEqual(
            len(z.FEATURE_NAMES),
            z.N_FEATURES,
        )

    def test_05_feature_names_unique(self):
        self.assertEqual(
            len(set(z.FEATURE_NAMES)),
            z.N_FEATURES,
        )

    def test_06_target_names_count(self):
        self.assertEqual(
            len(z.TARGET_NAMES),
            z.N_CLASSES,
        )

    def test_07_target_names_unique(self):
        self.assertEqual(
            len(set(z.TARGET_NAMES)),
            z.N_CLASSES,
        )

    def test_08_class_centers_shape(self):
        self.assertEqual(
            np.asarray(z.CLASS_CENTERS).shape,
            (z.N_CLASSES, z.N_FEATURES),
        )

    def test_09_class_centers_finite(self):
        self.assertTrue(
            np.all(np.isfinite(z.CLASS_CENTERS))
        )

    def test_10_feature_stds_shape(self):
        self.assertEqual(
            np.asarray(z.FEATURE_STDS).shape,
            (z.N_FEATURES,),
        )

    def test_11_feature_stds_positive(self):
        self.assertTrue(
            np.all(np.asarray(z.FEATURE_STDS) > 0)
        )

    def test_12_sample_size_positive(self):
        self.assertGreater(z.SAMPLE_SIZE, 0)

    def test_13_sample_size_within_dataset(self):
        self.assertLessEqual(
            z.SAMPLE_SIZE,
            z.N_SAMPLES,
        )

    def test_14_sample_dimensions(self):
        self.assertEqual(
            z.SAMPLE_SHAPE,
            (z.SAMPLE_SIZE, z.N_FEATURES),
        )

    def test_15_expected_indices_unique(self):
        self.assertEqual(
            len(set(z.EXPECTED_SAMPLE_INDICES)),
            z.SAMPLE_SIZE,
        )

    def test_16_expected_indices_nonnegative(self):
        self.assertTrue(
            np.all(EXPECTED_INDICES >= 0)
        )

    def test_17_expected_indices_upper_bound(self):
        self.assertTrue(
            np.all(EXPECTED_INDICES < z.N_SAMPLES)
        )

    def test_18_distance_dimensions(self):
        self.assertEqual(
            z.DISTANCE_MATRIX_SHAPE,
            (z.SAMPLE_SIZE, z.SAMPLE_SIZE),
        )

    def test_19_distance_values_count(self):
        self.assertEqual(
            z.N_DISTANCE_VALUES,
            z.SAMPLE_SIZE ** 2,
        )

    def test_20_diagonal_count(self):
        self.assertEqual(
            z.N_DIAGONAL_VALUES,
            z.SAMPLE_SIZE,
        )

    def test_21_off_diagonal_count(self):
        self.assertEqual(
            z.N_OFF_DIAGONAL_VALUES,
            z.N_DISTANCE_VALUES - z.N_DIAGONAL_VALUES,
        )

    def test_22_unique_pairs_formula(self):
        self.assertEqual(
            z.N_UNIQUE_PAIRS,
            z.SAMPLE_SIZE * (z.SAMPLE_SIZE - 1) // 2,
        )

    def test_23_unique_pairs_symmetry(self):
        self.assertEqual(
            2 * z.N_UNIQUE_PAIRS,
            z.N_OFF_DIAGONAL_VALUES,
        )

    def test_24_absolute_tolerance_positive(self):
        self.assertGreater(z.ATOL, 0)

    def test_25_relative_tolerance_positive(self):
        self.assertGreater(z.RTOL, 0)

    def test_26_diagonal_tolerance_positive(self):
        self.assertGreater(z.DIAGONAL_ATOL, 0)

    def test_27_diagonal_tolerance_larger(self):
        self.assertGreater(
            z.DIAGONAL_ATOL,
            z.ATOL,
        )

    def test_28_heatmap_symbols_count(self):
        self.assertEqual(
            len(z.HEATMAP_SYMBOLS),
            z.N_HEATMAP_LEVELS,
        )

    def test_29_heatmap_symbols_unique(self):
        self.assertEqual(
            len(set(z.HEATMAP_SYMBOLS)),
            z.N_HEATMAP_LEVELS,
        )

    def test_30_heatmap_symbols_single_character(self):
        for symbol in z.HEATMAP_SYMBOLS:
            with self.subTest(symbol=symbol):
                self.assertEqual(len(symbol), 1)

    def test_31_quantile_count(self):
        self.assertEqual(
            len(z.QUANTILE_PROBABILITIES),
            z.N_HEATMAP_LEVELS - 1,
        )

    def test_32_quantile_lower_bound(self):
        self.assertTrue(
            np.all(
                np.asarray(z.QUANTILE_PROBABILITIES) > 0
            )
        )

    def test_33_quantile_upper_bound(self):
        self.assertTrue(
            np.all(
                np.asarray(z.QUANTILE_PROBABILITIES) < 1
            )
        )

    def test_34_quantiles_strictly_increasing(self):
        self.assertTrue(
            np.all(np.diff(z.QUANTILE_PROBABILITIES) > 0)
        )

    def test_35_heatmap_level_names_count(self):
        self.assertEqual(
            len(z.HEATMAP_LEVEL_NAMES),
            z.N_HEATMAP_LEVELS,
        )


# ============================================================
# TESTY STRUKTURY PROGRAMU
# ============================================================

class TestProgramStructure(unittest.TestCase):
    """Testy struktury i integralnosci programu."""

    @classmethod
    def setUpClass(cls):
        cls.path = Path(z.__file__)
        cls.raw = cls.path.read_bytes()
        cls.source = cls.raw.decode("utf-8")
        cls.tree = ast.parse(cls.source)

        cls.functions = [
            node
            for node in cls.tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        cls.names = [
            node.name
            for node in cls.functions
        ]

    def test_01_program_exists(self):
        self.assertTrue(self.path.is_file())

    def test_02_program_filename(self):
        self.assertEqual(
            self.path.name,
            "zadanie10.py",
        )

    def test_03_program_utf8(self):
        self.assertIsInstance(self.source, str)

    def test_04_program_ast(self):
        self.assertIsInstance(
            self.tree,
            ast.Module,
        )

    def test_05_program_line_count(self):
        self.assertEqual(
            len(self.source.splitlines()),
            EXPECTED_PROGRAM_LINES,
        )

    def test_06_program_byte_count(self):
        self.assertEqual(
            len(self.raw),
            EXPECTED_PROGRAM_BYTES,
        )

    def test_07_program_sha256(self):
        self.assertEqual(
            hashlib.sha256(self.raw).hexdigest(),
            EXPECTED_PROGRAM_SHA256,
        )

    def test_08_function_count(self):
        self.assertEqual(
            len(self.functions),
            EXPECTED_FUNCTION_COUNT,
        )

    def test_09_function_names_unique(self):
        self.assertEqual(
            len(self.names),
            len(set(self.names)),
        )

    def test_10_all_functions_have_docstrings(self):
        for node in self.functions:
            with self.subTest(function=node.name):
                self.assertTrue(
                    ast.get_docstring(node)
                )

    def test_11_main_function_exists(self):
        self.assertIn("main", self.names)

    def test_12_single_main_function(self):
        self.assertEqual(
            self.names.count("main"),
            1,
        )

    def test_13_main_callable(self):
        self.assertTrue(callable(z.main))

    def test_14_main_without_arguments(self):
        self.assertEqual(
            len(inspect.signature(z.main).parameters),
            0,
        )

    def test_15_main_guard_exists(self):
        guards = [
            node
            for node in self.tree.body
            if isinstance(node, ast.If)
            and ast.unparse(node.test)
            == "__name__ == '__main__'"
        ]

        self.assertEqual(len(guards), 1)

    def test_16_main_guard_last(self):
        node = self.tree.body[-1]

        self.assertIsInstance(node, ast.If)

        self.assertEqual(
            ast.unparse(node.test),
            "__name__ == '__main__'",
        )

    def test_17_required_functions(self):
        required = {
            "make_synthetic_flowers",
            "sample_observations",
            "euclidean_distances_np",
            "compute_sample_distance_matrix",
            "calculate_distance_quantiles",
            "assign_distance_levels",
            "generate_heatmap_symbols",
            "build_distance_heatmap",
            "print_text_heatmap",
            "print_heatmap_legend",
            "main",
        }

        self.assertTrue(
            required.issubset(self.names)
        )

    def test_18_numpy_import(self):
        imports = {
            alias.name
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }

        self.assertIn("numpy", imports)

    def test_19_no_forbidden_libraries(self):
        imports = set()

        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                imports.update(
                    alias.name.split(".")[0]
                    for alias in node.names
                )

            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(
                        node.module.split(".")[0]
                    )

        forbidden = {
            "sklearn",
            "scipy",
            "matplotlib",
            "seaborn",
            "pandas",
        }

        self.assertFalse(imports & forbidden)

    def test_20_import_without_side_effects(self):
        process = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-c",
                "import zadanie10",
            ],
            capture_output=True,
            text=True,
            cwd=self.path.parent,
            timeout=30,
        )

        self.assertEqual(process.returncode, 0)
        self.assertEqual(process.stdout, "")
        self.assertEqual(process.stderr, "")


# ============================================================
# TESTY NAGLOWKA PROGRAMU
# ============================================================

class TestProgramHeader(unittest.TestCase):
    """Testy informacji wyswietlanych w naglowku."""

    def setUp(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            self.result = z.print_header()

        self.output = buffer.getvalue()

    def test_01_header_returns_none(self):
        self.assertIsNone(self.result)

    def test_02_header_not_empty(self):
        self.assertTrue(self.output.strip())

    def test_03_header_lesson_and_task(self):
        self.assertIn(
            "LEKCJA 15 - ZADANIE 10",
            self.output,
        )

    def test_04_header_title(self):
        self.assertIn(
            "MACIERZ ODLEGLOSCI DLA K-NN",
            self.output,
        )

    def test_05_header_numpy_version(self):
        self.assertIn(
            np.__version__,
            self.output,
        )

    def test_06_header_dataset_seed(self):
        self.assertIn(
            "Seed datasetu: 42",
            self.output,
        )

    def test_07_header_sampling_seed(self):
        self.assertIn(
            "Seed losowania: 42",
            self.output,
        )

    def test_08_header_dataset_shape(self):
        self.assertIn(
            "(150, 4)",
            self.output,
        )

    def test_09_header_sample_shape(self):
        self.assertIn(
            "(10, 4)",
            self.output,
        )

    def test_10_header_distance_shape(self):
        self.assertIn(
            "(10, 10)",
            self.output,
        )

    def test_11_header_distance_metric(self):
        self.assertIn(
            "Euclidean (L2)",
            self.output,
        )

    def test_12_header_heatmap_symbols(self):
        self.assertIn(
            "· ░ ▒ ▓ █",
            self.output,
        )

    def test_13_header_quantiles(self):
        self.assertIn(
            "(0.2, 0.4, 0.6, 0.8)",
            self.output,
        )

    def test_14_header_quantile_method(self):
        self.assertIn(
            "Metoda kwantyli: linear",
            self.output,
        )

    def test_15_header_unique_pairs(self):
        self.assertIn(
            "Liczba unikalnych par: 45",
            self.output,
        )


# ============================================================
# NIEZALEZNY GENERATOR REFERENCYJNY
# ============================================================

def reference_flowers(seed=42, n_per_class=50):
    """Niezalezna implementacja generatora datasetu."""

    rng = np.random.default_rng(seed)

    centers = [
        [5.0, 3.4, 1.5, 0.2],
        [5.9, 2.8, 4.3, 1.3],
        [6.6, 3.0, 5.6, 2.0],
    ]

    stds = [0.35, 0.35, 0.45, 0.25]

    X = np.vstack([
        rng.normal(
            loc=center,
            scale=stds,
            size=(n_per_class, 4),
        )
        for center in centers
    ])

    y = np.repeat(
        np.arange(3, dtype=np.int64),
        n_per_class,
    )

    return X, y


# ============================================================
# TESTY WALIDACJI PARAMETROW GENERATORA
# ============================================================

class TestGeneratorParameters(unittest.TestCase):
    """Testy poprawnych i blednych parametrow."""

    def test_01_seed_zero(self):
        self.assertIsNone(z.validate_seed(0))

    def test_02_seed_positive(self):
        self.assertIsNone(z.validate_seed(42))

    def test_03_seed_numpy_integer(self):
        self.assertIsNone(
            z.validate_seed(np.int64(42))
        )

    def test_04_seed_large_integer(self):
        self.assertIsNone(
            z.validate_seed(2 ** 64)
        )

    def test_05_seed_negative(self):
        with self.assertRaises(ValueError):
            z.validate_seed(-1)

    def test_06_seed_invalid_types(self):
        values = [
            True,
            False,
            np.bool_(True),
            42.0,
            np.float64(42),
            "42",
            None,
            [],
            {},
            1 + 2j,
        ]

        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_seed(value)

    def test_07_count_one(self):
        self.assertIsNone(
            z.validate_sample_count(1)
        )

    def test_08_count_default(self):
        self.assertIsNone(
            z.validate_sample_count(50)
        )

    def test_09_count_numpy_integer(self):
        self.assertIsNone(
            z.validate_sample_count(np.int32(10))
        )

    def test_10_count_zero(self):
        with self.assertRaises(ValueError):
            z.validate_sample_count(0)

    def test_11_count_negative(self):
        with self.assertRaises(ValueError):
            z.validate_sample_count(-10)

    def test_12_count_invalid_types(self):
        values = [
            True,
            False,
            np.bool_(False),
            50.0,
            np.float64(50),
            "50",
            None,
            [],
            {},
            1 + 2j,
        ]

        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_sample_count(value)


# ============================================================
# TESTY GENERATORA DATASETU
# ============================================================

class TestSyntheticFlowers(unittest.TestCase):
    """Testy generatora syntetycznych obserwacji."""

    @classmethod
    def setUpClass(cls):
        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.make_synthetic_flowers()

        cls.X_ref, cls.y_ref = reference_flowers()

    def test_01_result_tuple(self):
        self.assertIsInstance(
            z.make_synthetic_flowers(),
            tuple,
        )

    def test_02_result_length(self):
        self.assertEqual(
            len(z.make_synthetic_flowers()),
            4,
        )

    def test_03_X_ndarray(self):
        self.assertIsInstance(self.X, np.ndarray)

    def test_04_y_ndarray(self):
        self.assertIsInstance(self.y, np.ndarray)

    def test_05_X_shape(self):
        self.assertEqual(self.X.shape, (150, 4))

    def test_06_y_shape(self):
        self.assertEqual(self.y.shape, (150,))

    def test_07_X_dtype(self):
        self.assertEqual(self.X.dtype, np.float64)

    def test_08_y_dtype(self):
        self.assertEqual(self.y.dtype, np.int64)

    def test_09_X_finite(self):
        self.assertTrue(
            np.all(np.isfinite(self.X))
        )

    def test_10_y_finite(self):
        self.assertTrue(
            np.all(np.isfinite(self.y))
        )

    def test_11_feature_names_type(self):
        self.assertIsInstance(self.features, list)

    def test_12_target_names_type(self):
        self.assertIsInstance(self.targets, list)

    def test_13_feature_names(self):
        self.assertEqual(
            self.features,
            [
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width",
            ],
        )

    def test_14_target_names(self):
        self.assertEqual(
            self.targets,
            ["A", "B", "C"],
        )

    def test_15_unique_labels(self):
        npt.assert_array_equal(
            np.unique(self.y),
            [0, 1, 2],
        )

    def test_16_balanced_classes(self):
        npt.assert_array_equal(
            np.bincount(self.y),
            [50, 50, 50],
        )

    def test_17_class_A_labels(self):
        npt.assert_array_equal(
            self.y[:50],
            np.zeros(50, dtype=np.int64),
        )

    def test_18_class_B_labels(self):
        npt.assert_array_equal(
            self.y[50:100],
            np.ones(50, dtype=np.int64),
        )

    def test_19_class_C_labels(self):
        npt.assert_array_equal(
            self.y[100:],
            np.full(50, 2, dtype=np.int64),
        )

    def test_20_reference_X_exact(self):
        npt.assert_array_equal(
            self.X,
            self.X_ref,
        )

    def test_21_reference_y_exact(self):
        npt.assert_array_equal(
            self.y,
            self.y_ref,
        )

    def test_22_all_600_values_match(self):
        self.assertEqual(
            np.count_nonzero(self.X == self.X_ref),
            600,
        )

    def test_23_all_150_labels_match(self):
        self.assertEqual(
            np.count_nonzero(self.y == self.y_ref),
            150,
        )

    def test_24_reproducibility(self):
        X, y, _, _ = z.make_synthetic_flowers(42)

        npt.assert_array_equal(X, self.X)
        npt.assert_array_equal(y, self.y)

    def test_25_different_seed(self):
        X, y, _, _ = z.make_synthetic_flowers(43)

        self.assertFalse(
            np.array_equal(X, self.X)
        )

        npt.assert_array_equal(y, self.y)

    def test_26_multiple_seeds_reference(self):
        for seed in [0, 1, 7, 42, 100, 2026]:
            with self.subTest(seed=seed):
                X, y, _, _ = z.make_synthetic_flowers(
                    seed
                )

                X_ref, y_ref = reference_flowers(seed)

                npt.assert_array_equal(X, X_ref)
                npt.assert_array_equal(y, y_ref)

    def test_27_custom_sample_counts(self):
        for count in [1, 2, 5, 10, 25, 100]:
            with self.subTest(count=count):
                X, y, _, _ = z.make_synthetic_flowers(
                    n_per_class=count
                )

                self.assertEqual(
                    X.shape,
                    (3 * count, 4),
                )

                self.assertEqual(
                    y.shape,
                    (3 * count,),
                )

                npt.assert_array_equal(
                    np.bincount(y),
                    [count, count, count],
                )

    def test_28_custom_reference(self):
        X, y, _, _ = z.make_synthetic_flowers(
            seed=123,
            n_per_class=7,
        )

        X_ref, y_ref = reference_flowers(
            seed=123,
            n_per_class=7,
        )

        npt.assert_array_equal(X, X_ref)
        npt.assert_array_equal(y, y_ref)

    def test_29_negative_values_preserved(self):
        self.assertTrue(
            np.any(self.X[:, 3] < 0)
        )

        npt.assert_array_equal(
            self.X[:, 3],
            self.X_ref[:, 3],
        )

    def test_30_independent_arrays(self):
        X1, y1, _, _ = z.make_synthetic_flowers()
        X2, y2, _, _ = z.make_synthetic_flowers()

        self.assertFalse(
            np.shares_memory(X1, X2)
        )

        self.assertFalse(
            np.shares_memory(y1, y2)
        )

    def test_31_independent_metadata(self):
        _, _, f1, t1 = z.make_synthetic_flowers()
        _, _, f2, t2 = z.make_synthetic_flowers()

        self.assertIsNot(f1, f2)
        self.assertIsNot(t1, t2)

    def test_32_invalid_seed(self):
        with self.assertRaises(ValueError):
            z.make_synthetic_flowers(seed=-1)

    def test_33_invalid_seed_type(self):
        with self.assertRaises(TypeError):
            z.make_synthetic_flowers(seed=True)

    def test_34_invalid_count(self):
        with self.assertRaises(ValueError):
            z.make_synthetic_flowers(n_per_class=0)

    def test_35_invalid_count_type(self):
        with self.assertRaises(TypeError):
            z.make_synthetic_flowers(n_per_class=1.5)


# ============================================================
# TESTY WALIDACJI WYGENEROWANEGO DATASETU
# ============================================================

class TestGeneratedDatasetValidation(unittest.TestCase):
    """Testy struktury i poprawnosci datasetu."""

    def setUp(self):
        (
            self.X,
            self.y,
            self.features,
            self.targets,
        ) = z.make_synthetic_flowers()

    def validate(self, **changes):
        args = {
            "X": self.X,
            "y": self.y,
            "feature_names": self.features,
            "target_names": self.targets,
        }

        args.update(changes)

        return z.validate_generated_dataset(**args)

    def test_01_valid_dataset(self):
        self.assertIsNone(self.validate())

    def test_02_valid_custom_dataset(self):
        X, y, f, t = z.make_synthetic_flowers(
            n_per_class=5
        )

        self.assertIsNone(
            z.validate_generated_dataset(
                X, y, f, t, n_per_class=5
            )
        )

    def test_03_X_list_rejected(self):
        with self.assertRaises(TypeError):
            self.validate(X=self.X.tolist())

    def test_04_y_list_rejected(self):
        with self.assertRaises(TypeError):
            self.validate(y=self.y.tolist())

    def test_05_X_wrong_shape(self):
        with self.assertRaises(ValueError):
            self.validate(X=self.X[:149])

    def test_06_X_wrong_features(self):
        with self.assertRaises(ValueError):
            self.validate(X=self.X[:, :3])

    def test_07_y_wrong_shape(self):
        with self.assertRaises(ValueError):
            self.validate(y=self.y[:149])

    def test_08_y_two_dimensions(self):
        with self.assertRaises(ValueError):
            self.validate(
                y=self.y.reshape(-1, 1)
            )

    def test_09_X_wrong_dtype(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(
                X=self.X.astype(np.float32)
            )

    def test_10_y_wrong_dtype(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(
                y=self.y.astype(np.float64)
            )

    def test_11_X_nan(self):
        X = self.X.copy()
        X[0, 0] = np.nan

        with self.assertRaises(ValueError):
            self.validate(X=X)

    def test_12_X_positive_infinity(self):
        X = self.X.copy()
        X[0, 0] = np.inf

        with self.assertRaises(ValueError):
            self.validate(X=X)

    def test_13_X_negative_infinity(self):
        X = self.X.copy()
        X[0, 0] = -np.inf

        with self.assertRaises(ValueError):
            self.validate(X=X)

    def test_14_wrong_feature_names(self):
        features = self.features.copy()
        features[0] = "unknown"

        with self.assertRaises((TypeError, ValueError)):
            self.validate(feature_names=features)

    def test_15_wrong_target_names(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(
                target_names=["A", "B", "D"]
            )

    def test_16_missing_feature_name(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(
                feature_names=self.features[:3]
            )

    def test_17_missing_target_name(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(
                target_names=self.targets[:2]
            )

    def test_18_negative_label(self):
        y = self.y.copy()
        y[0] = -1

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_19_label_out_of_range(self):
        y = self.y.copy()
        y[0] = 3

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_20_wrong_label_order(self):
        y = self.y.copy()
        y[0], y[50] = y[50], y[0]

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_21_unbalanced_classes(self):
        y = self.y.copy()
        y[0] = 1

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_22_no_input_mutation(self):
        X_copy = self.X.copy()
        y_copy = self.y.copy()
        f_copy = self.features.copy()
        t_copy = self.targets.copy()

        self.validate()

        npt.assert_array_equal(self.X, X_copy)
        npt.assert_array_equal(self.y, y_copy)

        self.assertEqual(self.features, f_copy)
        self.assertEqual(self.targets, t_copy)


# ============================================================
# TESTY GENERATE_DATASET I DATASET_INFO
# ============================================================

class TestDatasetInformation(unittest.TestCase):
    """Testy generowania i statystyk datasetu."""

    @classmethod
    def setUpClass(cls):
        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.generate_dataset()

        cls.info = z.dataset_info(
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        )

    def test_01_generate_reference(self):
        X_ref, y_ref = reference_flowers()

        npt.assert_array_equal(self.X, X_ref)
        npt.assert_array_equal(self.y, y_ref)

    def test_02_generate_custom_parameters(self):
        X, y, _, _ = z.generate_dataset(
            seed=7,
            n_per_class=4,
        )

        X_ref, y_ref = reference_flowers(7, 4)

        npt.assert_array_equal(X, X_ref)
        npt.assert_array_equal(y, y_ref)

    def test_03_generate_invalid_seed(self):
        with self.assertRaises(ValueError):
            z.generate_dataset(seed=-1)

    def test_04_generate_invalid_count(self):
        with self.assertRaises(ValueError):
            z.generate_dataset(n_per_class=0)

    def test_05_info_dictionary(self):
        self.assertIsInstance(self.info, dict)

    def test_06_info_required_keys(self):
        expected = {
            "n_samples",
            "n_features",
            "n_classes",
            "matrix_shape",
            "labels_shape",
            "matrix_dtype",
            "labels_dtype",
            "matrix_size",
            "matrix_nbytes",
            "labels_nbytes",
            "total_nbytes",
            "feature_names",
            "target_names",
            "class_counts",
            "balanced",
            "all_finite",
        }

        self.assertEqual(
            set(self.info),
            expected,
        )

    def test_07_number_of_samples(self):
        self.assertEqual(
            self.info["n_samples"], 150
        )

    def test_08_number_of_features(self):
        self.assertEqual(
            self.info["n_features"], 4
        )

    def test_09_number_of_classes(self):
        self.assertEqual(
            self.info["n_classes"], 3
        )

    def test_10_matrix_shape(self):
        self.assertEqual(
            self.info["matrix_shape"],
            (150, 4),
        )

    def test_11_labels_shape(self):
        self.assertEqual(
            self.info["labels_shape"],
            (150,),
        )

    def test_12_matrix_dtype(self):
        self.assertEqual(
            str(self.info["matrix_dtype"]),
            "float64",
        )

    def test_13_labels_dtype(self):
        self.assertEqual(
            str(self.info["labels_dtype"]),
            "int64",
        )

    def test_14_matrix_size(self):
        self.assertEqual(
            self.info["matrix_size"], 600
        )

    def test_15_matrix_memory(self):
        self.assertEqual(
            self.info["matrix_nbytes"], 4800
        )

    def test_16_labels_memory(self):
        self.assertEqual(
            self.info["labels_nbytes"], 1200
        )

    def test_17_total_memory(self):
        self.assertEqual(
            self.info["total_nbytes"], 6000
        )

    def test_18_feature_names(self):
        self.assertEqual(
            self.info["feature_names"],
            tuple(self.features),
        )

    def test_19_target_names(self):
        self.assertEqual(
            self.info["target_names"],
            ("A", "B", "C"),
        )

    def test_20_class_counts(self):
        self.assertEqual(
            self.info["class_counts"],
            {"A": 50, "B": 50, "C": 50},
        )

    def test_21_balanced(self):
        self.assertTrue(self.info["balanced"])

    def test_22_all_finite(self):
        self.assertTrue(self.info["all_finite"])

    def test_23_custom_dataset_info(self):
        X, y, f, t = z.generate_dataset(
            n_per_class=5
        )

        info = z.dataset_info(
            X, y, f, t, n_per_class=5
        )

        self.assertEqual(info["n_samples"], 15)
        self.assertEqual(info["matrix_size"], 60)
        self.assertEqual(info["matrix_nbytes"], 480)
        self.assertEqual(info["labels_nbytes"], 120)
        self.assertEqual(info["total_nbytes"], 600)

        self.assertEqual(
            info["class_counts"],
            {"A": 5, "B": 5, "C": 5},
        )

    def test_24_invalid_dataset_info(self):
        with self.assertRaises(ValueError):
            z.dataset_info(
                self.X[:10],
                self.y,
                self.features,
                self.targets,
            )

    def test_25_no_input_mutation(self):
        X_copy = self.X.copy()
        y_copy = self.y.copy()

        z.dataset_info(
            self.X,
            self.y,
            self.features,
            self.targets,
        )

        npt.assert_array_equal(self.X, X_copy)
        npt.assert_array_equal(self.y, y_copy)


# ============================================================
# TESTY WALIDACJI ROZMIARU PROBKI
# ============================================================

class TestSamplingSizeValidation(unittest.TestCase):
    """Testy poprawnosci rozmiaru probki."""

    def test_01_default_size(self):
        self.assertIsNone(
            z.validate_sampling_size(150, 10)
        )

    def test_02_single_observation(self):
        self.assertIsNone(
            z.validate_sampling_size(150, 1)
        )

    def test_03_full_dataset(self):
        self.assertIsNone(
            z.validate_sampling_size(150, 150)
        )

    def test_04_smallest_dataset(self):
        self.assertIsNone(
            z.validate_sampling_size(1, 1)
        )

    def test_05_numpy_integers(self):
        self.assertIsNone(
            z.validate_sampling_size(
                np.int64(150),
                np.int32(10),
            )
        )

    def test_06_sample_larger_than_dataset(self):
        with self.assertRaises(ValueError):
            z.validate_sampling_size(150, 151)

    def test_07_zero_dataset_size(self):
        with self.assertRaises(ValueError):
            z.validate_sampling_size(0, 1)

    def test_08_negative_dataset_size(self):
        with self.assertRaises(ValueError):
            z.validate_sampling_size(-150, 10)

    def test_09_zero_sample_size(self):
        with self.assertRaises(ValueError):
            z.validate_sampling_size(150, 0)

    def test_10_negative_sample_size(self):
        with self.assertRaises(ValueError):
            z.validate_sampling_size(150, -10)

    def test_11_invalid_dataset_size_types(self):
        for value in [
            True, np.bool_(True), 150.0,
            "150", None, [], {}, 1 + 2j,
        ]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_sampling_size(value, 10)

    def test_12_invalid_sample_size_types(self):
        for value in [
            False, np.bool_(False), 10.0,
            "10", None, [], {}, 1 + 2j,
        ]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_sampling_size(150, value)


# ============================================================
# TESTY LOSOWANIA INDEKSOW
# ============================================================

class TestSampleIndices(unittest.TestCase):
    """Testy losowania bez powtorzen."""

    def setUp(self):
        self.indices = z.sample_indices()

    def test_01_ndarray(self):
        self.assertIsInstance(
            self.indices, np.ndarray
        )

    def test_02_shape(self):
        self.assertEqual(
            self.indices.shape, (10,)
        )

    def test_03_dtype(self):
        self.assertEqual(
            self.indices.dtype, np.int64
        )

    def test_04_expected_indices(self):
        npt.assert_array_equal(
            self.indices,
            [146, 109, 12, 93, 63,
             62, 103, 14, 30, 125],
        )

    def test_05_reference_indices(self):
        expected = np.random.default_rng(42).choice(
            150, size=10, replace=False
        )

        npt.assert_array_equal(
            self.indices, expected
        )

    def test_06_unique_indices(self):
        self.assertEqual(
            np.unique(self.indices).size, 10
        )

    def test_07_nonnegative_indices(self):
        self.assertTrue(
            np.all(self.indices >= 0)
        )

    def test_08_upper_bound(self):
        self.assertTrue(
            np.all(self.indices < 150)
        )

    def test_09_reproducibility(self):
        npt.assert_array_equal(
            self.indices,
            z.sample_indices(),
        )

    def test_10_different_seed(self):
        self.assertFalse(
            np.array_equal(
                self.indices,
                z.sample_indices(seed=43),
            )
        )

    def test_11_multiple_seeds_reference(self):
        for seed in [0, 1, 7, 42, 100, 2026]:
            with self.subTest(seed=seed):
                expected = np.random.default_rng(
                    seed
                ).choice(
                    150, size=10, replace=False
                )

                npt.assert_array_equal(
                    z.sample_indices(seed=seed),
                    expected,
                )

    def test_12_custom_sample_sizes(self):
        for size in [1, 2, 5, 25, 50, 150]:
            with self.subTest(size=size):
                indices = z.sample_indices(
                    sample_size=size
                )

                expected = np.random.default_rng(
                    42
                ).choice(
                    150, size=size, replace=False
                )

                self.assertEqual(
                    indices.shape, (size,)
                )

                npt.assert_array_equal(
                    indices, expected
                )

    def test_13_custom_dataset_size(self):
        indices = z.sample_indices(
            n_samples=20,
            sample_size=7,
            seed=123,
        )

        expected = np.random.default_rng(
            123
        ).choice(
            20, size=7, replace=False
        )

        npt.assert_array_equal(
            indices, expected
        )

    def test_14_smallest_dataset(self):
        npt.assert_array_equal(
            z.sample_indices(1, 1),
            [0],
        )

    def test_15_full_dataset_permutation(self):
        indices = z.sample_indices(
            sample_size=150
        )

        npt.assert_array_equal(
            np.sort(indices),
            np.arange(150),
        )

    def test_16_independent_arrays(self):
        other = z.sample_indices()

        self.assertFalse(
            np.shares_memory(
                self.indices, other
            )
        )

    def test_17_invalid_sizes(self):
        for n_samples, sample_size in [
            (0, 1),
            (-1, 1),
            (150, 0),
            (150, -1),
            (150, 151),
        ]:
            with self.subTest(
                n_samples=n_samples,
                sample_size=sample_size,
            ):
                with self.assertRaises(ValueError):
                    z.sample_indices(
                        n_samples, sample_size
                    )

    def test_18_invalid_seeds(self):
        with self.assertRaises(ValueError):
            z.sample_indices(seed=-1)

        for seed in [True, 42.0, "42", None]:
            with self.subTest(seed=seed):
                with self.assertRaises(TypeError):
                    z.sample_indices(seed=seed)


# ============================================================
# TESTY WALIDACJI INDEKSOW
# ============================================================

class TestSampleIndicesValidation(unittest.TestCase):
    """Testy typu, ksztaltu i zakresu indeksow."""

    def setUp(self):
        self.indices = z.sample_indices()

    def validate(self, indices):
        return z.validate_sample_indices(
            indices, 150, 10
        )

    def test_01_valid_indices(self):
        self.assertIsNone(
            self.validate(self.indices)
        )

    def test_02_signed_integer_types(self):
        for dtype in [np.int16, np.int32, np.int64]:
            with self.subTest(dtype=dtype):
                self.assertIsNone(
                    self.validate(
                        self.indices.astype(dtype)
                    )
                )

    def test_03_unsigned_integer_types(self):
        for dtype in [
            np.uint8, np.uint16,
            np.uint32, np.uint64,
        ]:
            with self.subTest(dtype=dtype):
                self.assertIsNone(
                    self.validate(
                        self.indices.astype(dtype)
                    )
                )

    def test_04_boundary_indices(self):
        indices = np.array(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 149]
        )

        self.assertIsNone(
            self.validate(indices)
        )

    def test_05_list_rejected(self):
        with self.assertRaises(TypeError):
            self.validate(
                self.indices.tolist()
            )

    def test_06_tuple_rejected(self):
        with self.assertRaises(TypeError):
            self.validate(
                tuple(self.indices)
            )

    def test_07_none_rejected(self):
        with self.assertRaises(TypeError):
            self.validate(None)

    def test_08_wrong_length(self):
        for indices in [
            self.indices[:9],
            np.arange(11),
            np.array([], dtype=np.int64),
        ]:
            with self.subTest(
                shape=indices.shape
            ):
                with self.assertRaises(ValueError):
                    self.validate(indices)

    def test_09_wrong_dimensions(self):
        for shape in [(10, 1), (1, 10), (2, 5)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    self.validate(
                        self.indices.reshape(shape)
                    )

    def test_10_float_indices(self):
        with self.assertRaises(TypeError):
            self.validate(
                self.indices.astype(np.float64)
            )

    def test_11_other_invalid_dtypes(self):
        for dtype in [
            bool, complex, object, str,
        ]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    self.validate(
                        self.indices.astype(dtype)
                    )

    def test_12_negative_index(self):
        indices = self.indices.copy()
        indices[0] = -1

        with self.assertRaises(ValueError):
            self.validate(indices)

    def test_13_index_out_of_range(self):
        for value in [150, 151, 1000]:
            with self.subTest(value=value):
                indices = self.indices.copy()
                indices[0] = value

                with self.assertRaises(ValueError):
                    self.validate(indices)

    def test_14_duplicate_indices(self):
        indices = self.indices.copy()
        indices[1] = indices[0]

        with self.assertRaises(ValueError):
            self.validate(indices)

    def test_15_invalid_sampling_parameters(self):
        with self.assertRaises(ValueError):
            z.validate_sample_indices(
                self.indices, 5, 10
            )

        with self.assertRaises(TypeError):
            z.validate_sample_indices(
                self.indices, 150.0, 10
            )

    def test_16_no_input_mutation(self):
        before = self.indices.copy()

        self.validate(self.indices)

        npt.assert_array_equal(
            self.indices, before
        )


# ============================================================
# TESTY LOSOWANIA OBSERWACJI
# ============================================================

class TestSampleObservations(unittest.TestCase):
    """Testy zgodnosci obserwacji i etykiet."""

    def setUp(self):
        self.X, self.y = reference_flowers()

        (
            self.X_sample,
            self.y_sample,
            self.indices,
        ) = z.sample_observations(
            self.X, self.y
        )

        self.reference_indices = (
            np.random.default_rng(42).choice(
                150, size=10, replace=False
            )
        )

    def test_01_result_tuple(self):
        result = z.sample_observations(
            self.X, self.y
        )

        self.assertIsInstance(result, tuple)

    def test_02_result_length(self):
        self.assertEqual(
            len(z.sample_observations(
                self.X, self.y
            )),
            3,
        )

    def test_03_sample_shape(self):
        self.assertEqual(
            self.X_sample.shape, (10, 4)
        )

    def test_04_labels_shape(self):
        self.assertEqual(
            self.y_sample.shape, (10,)
        )

    def test_05_indices_shape(self):
        self.assertEqual(
            self.indices.shape, (10,)
        )

    def test_06_sample_dtype(self):
        self.assertEqual(
            self.X_sample.dtype, np.float64
        )

    def test_07_labels_dtype(self):
        self.assertEqual(
            self.y_sample.dtype, np.int64
        )

    def test_08_indices_dtype(self):
        self.assertEqual(
            self.indices.dtype, np.int64
        )

    def test_09_reference_indices(self):
        npt.assert_array_equal(
            self.indices,
            self.reference_indices,
        )

    def test_10_reference_features(self):
        npt.assert_array_equal(
            self.X_sample,
            self.X[self.reference_indices],
        )

    def test_11_reference_labels(self):
        npt.assert_array_equal(
            self.y_sample,
            self.y[self.reference_indices],
        )

    def test_12_expected_labels(self):
        npt.assert_array_equal(
            self.y_sample,
            [2, 2, 0, 1, 1, 1, 2, 0, 0, 2],
        )

    def test_13_class_distribution(self):
        npt.assert_array_equal(
            np.bincount(self.y_sample),
            [3, 3, 4],
        )

    def test_14_all_features_finite(self):
        self.assertTrue(
            np.all(np.isfinite(self.X_sample))
        )

    def test_15_reproducibility(self):
        Xs, ys, indices = z.sample_observations(
            self.X, self.y
        )

        npt.assert_array_equal(
            Xs, self.X_sample
        )

        npt.assert_array_equal(
            ys, self.y_sample
        )

        npt.assert_array_equal(
            indices, self.indices
        )

    def test_16_custom_seed_and_size(self):
        for seed, size in [
            (0, 1),
            (7, 5),
            (123, 25),
            (2026, 150),
        ]:
            with self.subTest(
                seed=seed, size=size
            ):
                Xs, ys, indices = (
                    z.sample_observations(
                        self.X,
                        self.y,
                        sample_size=size,
                        seed=seed,
                    )
                )

                expected = (
                    np.random.default_rng(seed)
                    .choice(
                        150,
                        size=size,
                        replace=False,
                    )
                )

                npt.assert_array_equal(
                    indices, expected
                )

                npt.assert_array_equal(
                    Xs, self.X[expected]
                )

                npt.assert_array_equal(
                    ys, self.y[expected]
                )

    def test_17_custom_dataset(self):
        X = np.arange(60).reshape(20, 3)
        y = np.arange(20)

        Xs, ys, indices = z.sample_observations(
            X, y, sample_size=7
        )

        self.assertEqual(Xs.shape, (7, 3))

        npt.assert_array_equal(
            Xs, X[indices]
        )

        npt.assert_array_equal(
            ys, y[indices]
        )

    def test_18_preserve_input_dtypes(self):
        for dtype in [
            np.int32,
            np.uint16,
            np.float32,
            np.float64,
        ]:
            with self.subTest(dtype=dtype):
                X = np.arange(40).reshape(
                    10, 4
                ).astype(dtype)

                y = np.arange(
                    10, dtype=np.int16
                )

                Xs, ys, _ = z.sample_observations(
                    X, y, sample_size=5
                )

                self.assertEqual(
                    Xs.dtype, X.dtype
                )

                self.assertEqual(
                    ys.dtype, y.dtype
                )

    def test_19_no_input_mutation(self):
        X_before = self.X.copy()
        y_before = self.y.copy()

        z.sample_observations(
            self.X, self.y
        )

        npt.assert_array_equal(
            self.X, X_before
        )

        npt.assert_array_equal(
            self.y, y_before
        )

    def test_20_independent_feature_memory(self):
        self.assertFalse(
            np.shares_memory(
                self.X, self.X_sample
            )
        )

    def test_21_independent_label_memory(self):
        self.assertFalse(
            np.shares_memory(
                self.y, self.y_sample
            )
        )

    def test_22_X_list_rejected(self):
        with self.assertRaises(TypeError):
            z.sample_observations(
                self.X.tolist(), self.y
            )

    def test_23_y_list_rejected(self):
        with self.assertRaises(TypeError):
            z.sample_observations(
                self.X, self.y.tolist()
            )

    def test_24_invalid_X_dimensions(self):
        for X in [
            self.X.ravel(),
            self.X.reshape(150, 2, 2),
            np.array(1.0),
        ]:
            with self.subTest(shape=X.shape):
                with self.assertRaises(ValueError):
                    z.sample_observations(
                        X, self.y
                    )

    def test_25_empty_X(self):
        for shape in [(0, 4), (150, 0), (0, 0)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    z.sample_observations(
                        np.empty(shape),
                        self.y,
                    )

    def test_26_invalid_X_dtypes(self):
        for dtype in [
            bool, complex, object, str,
        ]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    z.sample_observations(
                        self.X.astype(dtype),
                        self.y,
                    )

    def test_27_nonfinite_X(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                X = self.X.copy()
                X[0, 0] = value

                with self.assertRaises(ValueError):
                    z.sample_observations(
                        X, self.y
                    )

    def test_28_invalid_y_shape(self):
        for y in [
            self.y.reshape(-1, 1),
            self.y[:149],
            self.y[:0],
        ]:
            with self.subTest(shape=y.shape):
                with self.assertRaises(ValueError):
                    z.sample_observations(
                        self.X, y
                    )

    def test_29_invalid_y_dtypes(self):
        for dtype in [
            float, bool, complex, object, str,
        ]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    z.sample_observations(
                        self.X,
                        self.y.astype(dtype),
                    )

    def test_30_invalid_sampling_parameters(self):
        for size in [0, -1, 151]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    z.sample_observations(
                        self.X,
                        self.y,
                        sample_size=size,
                    )

        with self.assertRaises(ValueError):
            z.sample_observations(
                self.X, self.y, seed=-1
            )

        with self.assertRaises(TypeError):
            z.sample_observations(
                self.X, self.y, seed=True
            )

        with self.assertRaises(TypeError):
            z.sample_observations(
                self.X,
                self.y,
                sample_size=10.0,
            )


# ============================================================
# TESTY WALIDACJI DANYCH WEJSCIOWYCH
# ============================================================

class TestDistanceInputValidation(unittest.TestCase):
    """Testy walidacji macierzy wejsciowych."""

    def test_01_valid_float_matrix(self):
        self.assertIsNone(
            z.validate_distance_input(
                np.ones((3, 4))
            )
        )

    def test_02_signed_integer_matrix(self):
        self.assertIsNone(
            z.validate_distance_input(
                np.array([[-1, 2]], dtype=np.int64)
            )
        )

    def test_03_unsigned_integer_matrix(self):
        self.assertIsNone(
            z.validate_distance_input(
                np.ones((2, 2), dtype=np.uint64)
            )
        )

    def test_04_single_element(self):
        self.assertIsNone(
            z.validate_distance_input(
                np.array([[5.0]])
            )
        )

    def test_05_invalid_container_types(self):
        for value in ([[1, 2]], ((1, 2),), None, 5):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_distance_input(value)

    def test_06_invalid_dimensions(self):
        for shape in [(), (3,), (2, 3, 4)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    z.validate_distance_input(
                        np.ones(shape)
                    )

    def test_07_empty_rows(self):
        with self.assertRaises(ValueError):
            z.validate_distance_input(
                np.empty((0, 4))
            )

    def test_08_empty_features(self):
        with self.assertRaises(ValueError):
            z.validate_distance_input(
                np.empty((3, 0))
            )

    def test_09_invalid_dtypes(self):
        for dtype in [bool, complex, object, str]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    z.validate_distance_input(
                        np.ones((2, 2), dtype=dtype)
                    )

    def test_10_nonfinite_values(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_distance_input(
                        np.array([[1.0, value]])
                    )

    def test_11_custom_name_in_error(self):
        with self.assertRaisesRegex(TypeError, "TEST"):
            z.validate_distance_input(
                [1, 2],
                name="TEST",
            )

    def test_12_no_input_mutation(self):
        A = np.array([[1.0, -2.0], [3.0, 4.0]])
        before = A.copy()

        z.validate_distance_input(A)

        np.testing.assert_array_equal(A, before)


# ============================================================
# TESTY KONWERSJI MACIERZY
# ============================================================

class TestDistanceMatrixConversion(unittest.TestCase):
    """Testy konwersji do niezaleznej macierzy float64."""

    def test_01_list_conversion(self):
        result = z.to_distance_matrix([[1, 2], [3, 4]])

        self.assertIsInstance(result, np.ndarray)
        np.testing.assert_array_equal(
            result,
            [[1, 2], [3, 4]],
        )

    def test_02_tuple_conversion(self):
        result = z.to_distance_matrix(((1, 2), (3, 4)))

        np.testing.assert_array_equal(
            result,
            [[1, 2], [3, 4]],
        )

    def test_03_integer_to_float64(self):
        result = z.to_distance_matrix(
            np.ones((2, 3), dtype=np.int32)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_04_float32_to_float64(self):
        result = z.to_distance_matrix(
            np.ones((2, 3), dtype=np.float32)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_05_independent_memory(self):
        A = np.ones((2, 3), dtype=np.float64)
        result = z.to_distance_matrix(A)

        self.assertFalse(np.shares_memory(A, result))

    def test_06_no_input_mutation(self):
        A = np.array([[1.0, 2.0]])
        before = A.copy()

        result = z.to_distance_matrix(A)
        result[0, 0] = 999.0

        np.testing.assert_array_equal(A, before)

    def test_07_invalid_dimensions(self):
        for value in [1, [1, 2], [], [[[]]]]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.to_distance_matrix(value)

    def test_08_invalid_values(self):
        cases = [
            ([[True]], TypeError),
            ([[1 + 2j]], TypeError),
            ([["abc"]], TypeError),
            ([[np.nan]], ValueError),
            ([[np.inf]], ValueError),
        ]

        for value, error in cases:
            with self.subTest(value=value):
                with self.assertRaises(error):
                    z.to_distance_matrix(value)


# ============================================================
# TESTY PRZYGOTOWANIA MACIERZY A I B
# ============================================================

class TestPrepareDistanceInputs(unittest.TestCase):
    """Testy przygotowania pary macierzy."""

    def test_01_result_tuple(self):
        result = z.prepare_distance_inputs(
            [[1, 2]], [[3, 4]]
        )

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_02_rectangular_inputs(self):
        A, B = z.prepare_distance_inputs(
            np.ones((3, 4)),
            np.ones((5, 4)),
        )

        self.assertEqual(A.shape, (3, 4))
        self.assertEqual(B.shape, (5, 4))

    def test_03_float64_conversion(self):
        A, B = z.prepare_distance_inputs(
            [[1, 2]], [[3, 4]]
        )

        self.assertEqual(A.dtype, np.float64)
        self.assertEqual(B.dtype, np.float64)

    def test_04_feature_mismatch(self):
        with self.assertRaises(ValueError):
            z.prepare_distance_inputs(
                np.ones((3, 2)),
                np.ones((3, 4)),
            )

    def test_05_invalid_first_or_second_input(self):
        valid = np.ones((2, 2))

        for A, B in [
            ([1, 2], valid),
            (valid, [1, 2]),
        ]:
            with self.subTest(A=A, B=B):
                with self.assertRaises(ValueError):
                    z.prepare_distance_inputs(A, B)

    def test_06_independent_memory(self):
        original = np.ones((3, 4))

        A, B = z.prepare_distance_inputs(
            original, original
        )

        self.assertFalse(np.shares_memory(A, original))
        self.assertFalse(np.shares_memory(B, original))
        self.assertFalse(np.shares_memory(A, B))


# ============================================================
# TESTY ODLEGLOSCI EUKLIDESOWYCH
# ============================================================

class TestEuclideanDistances(unittest.TestCase):
    """Testy matematyczne macierzy odleglosci."""

    def test_01_pythagorean_distance(self):
        D = z.euclidean_distances_np(
            [[0, 0]], [[3, 4]]
        )

        np.testing.assert_array_equal(D, [[5.0]])

    def test_02_known_square_matrix(self):
        A = np.array([
            [0.0, 0.0],
            [3.0, 4.0],
            [6.0, 8.0],
        ])

        expected = np.array([
            [0.0, 5.0, 10.0],
            [5.0, 0.0, 5.0],
            [10.0, 5.0, 0.0],
        ])

        np.testing.assert_array_equal(
            z.euclidean_distances_np(A, A),
            expected,
        )

    def test_03_rectangular_shape(self):
        D = z.euclidean_distances_np(
            np.ones((3, 4)),
            np.ones((5, 4)),
        )

        self.assertEqual(D.shape, (3, 5))

    def test_04_float64_output(self):
        D = z.euclidean_distances_np(
            [[1, 2]], [[3, 4]]
        )

        self.assertEqual(D.dtype, np.float64)

    def test_05_negative_coordinates(self):
        D = z.euclidean_distances_np(
            [[-3, -4]], [[0, 0]]
        )

        np.testing.assert_array_equal(D, [[5.0]])

    def test_06_one_dimensional_features(self):
        D = z.euclidean_distances_np(
            [[-2], [3]], [[1], [5]]
        )

        np.testing.assert_array_equal(
            D,
            [[3, 7], [2, 2]],
        )

    def test_07_identical_observations(self):
        A = np.array([[1, 2], [1, 2]])

        np.testing.assert_array_equal(
            z.euclidean_distances_np(A, A),
            np.zeros((2, 2)),
        )

    def test_08_zero_vectors(self):
        D = z.euclidean_distances_np(
            np.zeros((3, 4)),
            np.zeros((2, 4)),
        )

        np.testing.assert_array_equal(
            D, np.zeros((3, 2))
        )

    def test_09_integer_overflow_prevention(self):
        A = np.array([[50000, 0]], dtype=np.int32)
        B = np.array([[0, 0]], dtype=np.int32)

        np.testing.assert_array_equal(
            z.euclidean_distances_np(A, B),
            [[50000.0]],
        )

    def test_10_transpose_symmetry(self):
        A = np.array([[1, 2], [3, 4]])
        B = np.array([[5, 6], [7, 8], [9, 10]])

        np.testing.assert_allclose(
            z.euclidean_distances_np(A, B),
            z.euclidean_distances_np(B, A).T,
            atol=1e-10,
            rtol=1e-9,
        )

    def test_11_independent_reference(self):
        rng = np.random.default_rng(123)

        for m, n, d in [(1, 1, 1), (3, 5, 2), (8, 6, 4)]:
            with self.subTest(m=m, n=n, d=d):
                A = rng.normal(size=(m, d))
                B = rng.normal(size=(n, d))

                expected = np.array([
                    [
                        sum(
                            (float(x) - float(y)) ** 2
                            for x, y in zip(a, b)
                        ) ** 0.5
                        for b in B
                    ]
                    for a in A
                ])

                np.testing.assert_allclose(
                    z.euclidean_distances_np(A, B),
                    expected,
                    atol=1e-10,
                    rtol=1e-9,
                )

    def test_12_no_input_mutation(self):
        A = np.array([[1.0, 2.0]])
        B = np.array([[3.0, 4.0]])

        A_before = A.copy()
        B_before = B.copy()

        z.euclidean_distances_np(A, B)

        np.testing.assert_array_equal(A, A_before)
        np.testing.assert_array_equal(B, B_before)

    def test_13_invalid_feature_count(self):
        with self.assertRaises(ValueError):
            z.euclidean_distances_np(
                [[1, 2]], [[1, 2, 3]]
            )

    def test_14_nonfinite_input(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.euclidean_distances_np(
                        [[value]], [[0.0]]
                    )

    def test_15_invalid_dtype(self):
        for value in [True, "abc", 1 + 2j]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.euclidean_distances_np(
                        [[value]], [[0.0]]
                    )

    def test_16_float_overflow(self):
        with self.assertRaises(FloatingPointError):
            z.euclidean_distances_np(
                [[1e200]], [[0.0]]
            )


# ============================================================
# TESTY IMPLEMENTACJI REFERENCYJNEJ
# ============================================================

class TestReferenceEuclideanDistances(unittest.TestCase):
    """Testy niezaleznej metody referencyjnej."""

    def test_01_known_distance(self):
        np.testing.assert_array_equal(
            z.reference_euclidean_distances(
                [[0, 0]], [[3, 4]]
            ),
            [[5.0]],
        )

    def test_02_rectangular_matrix(self):
        D = z.reference_euclidean_distances(
            [[0, 0], [3, 4]],
            [[0, 0], [3, 4], [6, 8]],
        )

        np.testing.assert_array_equal(
            D,
            [[0, 5, 10], [5, 0, 5]],
        )

    def test_03_exact_zero_diagonal(self):
        rng = np.random.default_rng(42)
        A = rng.normal(size=(10, 4))

        D = z.reference_euclidean_distances(A, A)

        np.testing.assert_array_equal(
            np.diag(D),
            np.zeros(10),
        )

    def test_04_independence_from_main_algorithm(self):
        from unittest.mock import patch

        with patch.object(
            z,
            "euclidean_distances_np",
            side_effect=AssertionError(
                "Reference must be independent"
            ),
        ):
            D = z.reference_euclidean_distances(
                [[0, 0]], [[3, 4]]
            )

        np.testing.assert_array_equal(D, [[5.0]])

    def test_05_invalid_feature_count(self):
        with self.assertRaises(ValueError):
            z.reference_euclidean_distances(
                [[1, 2]], [[1, 2, 3]]
            )

    def test_06_float_overflow(self):
        with self.assertRaises(FloatingPointError):
            z.reference_euclidean_distances(
                [[1e200]], [[0.0]]
            )


# ============================================================
# TESTY MACIERZY ODLEGLOSCI PROBKI
# ============================================================

class TestComputeSampleDistanceMatrix(unittest.TestCase):
    """Testy macierzy 10x10 dla datasetu flowers."""

    @classmethod
    def setUpClass(cls):
        X, y, _, _ = z.generate_dataset()

        cls.X_sample, cls.y_sample, cls.indices = (
            z.sample_observations(X, y)
        )

        cls.D = z.compute_sample_distance_matrix(
            cls.X_sample
        )

        cls.reference = np.array([
            [
                sum(
                    (float(x) - float(y)) ** 2
                    for x, y in zip(a, b)
                ) ** 0.5
                for b in cls.X_sample
            ]
            for a in cls.X_sample
        ])

    def test_01_shape(self):
        self.assertEqual(self.D.shape, (10, 10))

    def test_02_dtype(self):
        self.assertEqual(self.D.dtype, np.float64)

    def test_03_finite_values(self):
        self.assertTrue(np.all(np.isfinite(self.D)))

    def test_04_nonnegative_values(self):
        self.assertTrue(np.all(self.D >= 0))

    def test_05_symmetry(self):
        np.testing.assert_allclose(
            self.D,
            self.D.T,
            atol=1e-10,
            rtol=1e-9,
        )

    def test_06_diagonal_near_zero(self):
        np.testing.assert_allclose(
            np.diag(self.D),
            np.zeros(10),
            atol=1e-6,
            rtol=0,
        )

    def test_07_all_off_diagonal_values(self):
        mask = ~np.eye(10, dtype=bool)

        np.testing.assert_allclose(
            self.D[mask],
            self.reference[mask],
            atol=1e-10,
            rtol=1e-9,
        )

    def test_08_expected_minimum_distance(self):
        mask = ~np.eye(10, dtype=bool)

        self.assertAlmostEqual(
            float(np.min(self.D[mask])),
            0.43431757887868694,
            places=10,
        )

    def test_09_expected_maximum_distance(self):
        self.assertAlmostEqual(
            float(np.max(self.D)),
            4.9329348208642401,
            places=10,
        )

    def test_10_no_input_mutation(self):
        X = self.X_sample.copy()
        before = X.copy()

        z.compute_sample_distance_matrix(X)

        np.testing.assert_array_equal(X, before)

    def test_11_invalid_sample_shapes(self):
        for shape in [(9, 4), (11, 4), (10, 3), (10, 5)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    z.compute_sample_distance_matrix(
                        np.ones(shape)
                    )

    def test_12_reproducibility(self):
        np.testing.assert_array_equal(
            self.D,
            z.compute_sample_distance_matrix(
                self.X_sample
            ),
        )


# ============================================================
# TESTY WALIDACJI MACIERZY ODLEGLOSCI
# ============================================================

class TestDistanceMatrixValidation(unittest.TestCase):
    """Testy podstawowej walidacji macierzy odleglosci."""

    def test_01_valid_square_matrix(self):
        D = np.array([[0.0, 5.0], [5.0, 0.0]])
        self.assertIsNone(z.validate_distance_matrix(D))

    def test_02_valid_rectangular_matrix(self):
        D = np.ones((3, 5))
        self.assertIsNone(z.validate_distance_matrix(D))

    def test_03_expected_shape(self):
        D = np.ones((3, 5))
        self.assertIsNone(
            z.validate_distance_matrix(
                D, expected_shape=(3, 5)
            )
        )

    def test_04_invalid_shape(self):
        with self.assertRaises(ValueError):
            z.validate_distance_matrix(
                np.ones((3, 5)),
                expected_shape=(5, 3),
            )

    def test_05_negative_distances(self):
        with self.assertRaises(ValueError):
            z.validate_distance_matrix(
                np.array([[0.0, -1.0]])
            )

    def test_06_nonfinite_distances(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_distance_matrix(
                        np.array([[value]])
                    )

    def test_07_invalid_input(self):
        with self.assertRaises(TypeError):
            z.validate_distance_matrix([[0.0]])

    def test_08_no_mutation(self):
        D = np.array([[0.0, 2.0], [2.0, 0.0]])
        before = D.copy()

        z.validate_distance_matrix(D)

        np.testing.assert_array_equal(D, before)


# ============================================================
# TESTY WALIDACJI MACIERZY TEGO SAMEGO ZBIORU
# ============================================================

class TestSelfDistanceMatrixValidation(unittest.TestCase):
    """Testy symetrii, rozmiaru i diagonali."""

    def test_01_valid_matrix(self):
        D = np.array([[0.0, 5.0], [5.0, 0.0]])
        self.assertIsNone(
            z.validate_self_distance_matrix(D)
        )

    def test_02_single_observation(self):
        self.assertIsNone(
            z.validate_self_distance_matrix(
                np.zeros((1, 1))
            )
        )

    def test_03_rectangular_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_self_distance_matrix(
                np.zeros((2, 3))
            )

    def test_04_expected_size(self):
        self.assertIsNone(
            z.validate_self_distance_matrix(
                np.zeros((3, 3)),
                expected_size=3,
            )
        )

    def test_05_wrong_expected_size(self):
        with self.assertRaises(ValueError):
            z.validate_self_distance_matrix(
                np.zeros((3, 3)),
                expected_size=4,
            )

    def test_06_invalid_size_parameter(self):
        for size, error in [
            (0, ValueError),
            (-1, ValueError),
            (True, TypeError),
            (2.5, TypeError),
        ]:
            with self.subTest(size=size):
                with self.assertRaises(error):
                    z.validate_self_distance_matrix(
                        np.zeros((2, 2)),
                        expected_size=size,
                    )

    def test_07_asymmetric_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_self_distance_matrix(
                np.array([[0.0, 1.0], [2.0, 0.0]])
            )

    def test_08_diagonal_within_tolerance(self):
        D = np.array([
            [5e-7, 2.0],
            [2.0, 0.0],
        ])

        self.assertIsNone(
            z.validate_self_distance_matrix(D)
        )

    def test_09_diagonal_outside_tolerance(self):
        with self.assertRaises(ValueError):
            z.validate_self_distance_matrix(
                np.array([[2e-6]])
            )

    def test_10_no_diagonal_modification(self):
        D = np.array([
            [5e-7, 2.0],
            [2.0, 0.0],
        ])

        before = D.copy()

        z.validate_self_distance_matrix(D)

        np.testing.assert_array_equal(D, before)


# ============================================================
# TESTY DIAGNOSTYKI MACIERZY
# ============================================================

class TestDistanceMatrixDiagnostics(unittest.TestCase):
    """Testy statystyk macierzy odleglosci."""

    def setUp(self):
        self.D = np.array([
            [0.0, 5.0, 10.0],
            [5.0, 0.0, 5.0],
            [10.0, 5.0, 0.0],
        ])

        self.info = z.distance_matrix_diagnostics(
            self.D
        )

    def test_01_result_dictionary(self):
        self.assertIsInstance(self.info, dict)

    def test_02_shape_and_dtype(self):
        self.assertEqual(self.info["shape"], (3, 3))
        self.assertEqual(self.info["dtype"], "float64")

    def test_03_number_of_values(self):
        self.assertEqual(self.info["n_values"], 9)
        self.assertEqual(self.info["n_diagonal"], 3)
        self.assertEqual(self.info["n_off_diagonal"], 6)

    def test_04_unique_pairs(self):
        self.assertEqual(self.info["n_unique_pairs"], 3)

    def test_05_global_statistics(self):
        self.assertEqual(self.info["minimum"], 0.0)
        self.assertEqual(self.info["maximum"], 10.0)
        self.assertAlmostEqual(
            self.info["mean"], 40 / 9
        )

    def test_06_unique_minimum_maximum(self):
        self.assertEqual(
            self.info["min_unique_distance"], 5.0
        )
        self.assertEqual(
            self.info["max_unique_distance"], 10.0
        )

    def test_07_unique_mean(self):
        self.assertAlmostEqual(
            self.info["mean_unique_distance"],
            20 / 3,
        )

    def test_08_unique_standard_deviation(self):
        expected = (50 / 9) ** 0.5

        self.assertAlmostEqual(
            self.info["std_unique_distance"],
            expected,
        )

    def test_09_validation_flags(self):
        for key in [
            "is_symmetric",
            "is_diagonal_near_zero",
            "is_nonnegative",
            "is_finite",
        ]:
            with self.subTest(key=key):
                self.assertIs(self.info[key], True)

    def test_10_errors_and_memory(self):
        self.assertEqual(self.info["max_diagonal"], 0)
        self.assertEqual(
            self.info["max_symmetry_error"], 0
        )
        self.assertEqual(self.info["memory_bytes"], 72)

    def test_11_single_observation(self):
        info = z.distance_matrix_diagnostics(
            np.zeros((1, 1))
        )

        self.assertEqual(info["n_unique_pairs"], 0)

        for key in [
            "min_unique_distance",
            "max_unique_distance",
            "mean_unique_distance",
            "std_unique_distance",
        ]:
            with self.subTest(key=key):
                self.assertIsNone(info[key])

    def test_12_invalid_matrix_and_no_mutation(self):
        before = self.D.copy()

        z.distance_matrix_diagnostics(self.D)

        np.testing.assert_array_equal(self.D, before)

        with self.assertRaises(ValueError):
            z.distance_matrix_diagnostics(
                np.array([[0.0, 1.0], [2.0, 0.0]])
            )


# ============================================================
# TESTY ZAOKRAGLANIA MACIERZY
# ============================================================

class TestRoundDistanceMatrix(unittest.TestCase):
    """Testy zaokraglania do prezentacji wynikow."""

    def test_01_default_precision(self):
        D = np.array([[1.23456, 2.98765]])

        np.testing.assert_array_equal(
            z.round_distance_matrix(D),
            [[1.23, 2.99]],
        )

    def test_02_custom_precision(self):
        D = np.array([[1.23456]])

        np.testing.assert_array_equal(
            z.round_distance_matrix(D, decimals=4),
            [[1.2346]],
        )

    def test_03_zero_decimal_places(self):
        np.testing.assert_array_equal(
            z.round_distance_matrix(
                np.array([[1.2, 1.8]]),
                decimals=0,
            ),
            [[1.0, 2.0]],
        )

    def test_04_maximum_precision(self):
        D = np.array([[1.234567890123456]])

        np.testing.assert_array_equal(
            z.round_distance_matrix(D, decimals=15),
            np.round(D, 15),
        )

    def test_05_float64_output(self):
        result = z.round_distance_matrix(
            np.array([[1, 2]], dtype=np.int32)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_06_independent_memory(self):
        D = np.array([[1.23456]])
        before = D.copy()

        result = z.round_distance_matrix(D)

        self.assertFalse(np.shares_memory(D, result))

        result[0, 0] = 999.0

        np.testing.assert_array_equal(D, before)

    def test_07_invalid_precision_values(self):
        for decimals in [-1, 16, 100]:
            with self.subTest(decimals=decimals):
                with self.assertRaises(ValueError):
                    z.round_distance_matrix(
                        np.zeros((1, 1)),
                        decimals=decimals,
                    )

    def test_08_invalid_precision_types(self):
        for decimals in [True, 2.5, "2", None]:
            with self.subTest(decimals=decimals):
                with self.assertRaises(TypeError):
                    z.round_distance_matrix(
                        np.zeros((1, 1)),
                        decimals=decimals,
                    )


# ============================================================
# TESTY PREZENTACJI MACIERZY
# ============================================================

class TestPrintDistanceMatrix(unittest.TestCase):
    """Testy tekstowej prezentacji macierzy."""

    @classmethod
    def setUpClass(cls):
        import io
        from contextlib import redirect_stdout

        X, y, _, _ = z.generate_dataset()

        X_sample, _, cls.indices = (
            z.sample_observations(X, y)
        )

        cls.D = z.compute_sample_distance_matrix(
            X_sample
        )

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            cls.result = z.print_distance_matrix(
                cls.D, cls.indices
            )

        cls.output = buffer.getvalue()

    def test_01_return_none(self):
        self.assertIsNone(self.result)

    def test_02_title_and_shape(self):
        self.assertIn(
            "MACIERZ ODLEGLOSCI EUKLIDESOWYCH",
            self.output,
        )
        self.assertIn("(10, 10)", self.output)

    def test_03_numpy_matrix_section(self):
        self.assertIn(
            "MACIERZ NUMPY (np.round(D, 2))",
            self.output,
        )

    def test_04_indexed_matrix_section(self):
        self.assertIn(
            "MACIERZ Z INDEKSAMI OBSERWACJI",
            self.output,
        )

        rows = [
            line for line in self.output.splitlines()
            if "|" in line
        ]

        self.assertEqual(len(rows), 11)

        for line, index in zip(rows[1:], self.indices):
            self.assertEqual(
                int(line.split("|")[0].strip()),
                int(index),
            )

    def test_05_diagonal_sections(self):
        self.assertIn(
            "DIAGONALA PRZED ZAOKRAGLENIEM",
            self.output,
        )
        self.assertIn(
            "DIAGONALA PO ZAOKRAGLENIU",
            self.output,
        )
        self.assertIn(
            "STATUS DIAGONALI: PASS",
            self.output,
        )

    def test_06_invalid_indices(self):
        cases = [
            (list(range(10)), TypeError),
            (np.arange(9), ValueError),
            (np.arange(10, dtype=float), TypeError),
            (np.arange(-1, 9), ValueError),
            (np.arange(150, 160), ValueError),
            (np.zeros(10, dtype=int), ValueError),
        ]

        for indices, error in cases:
            with self.subTest(indices=indices):
                with self.assertRaises(error):
                    z.print_distance_matrix(
                        self.D, indices
                    )

    def test_07_invalid_matrix_size(self):
        with self.assertRaises(ValueError):
            z.print_distance_matrix(
                np.zeros((3, 3)),
                self.indices,
            )

    def test_08_no_input_mutation(self):
        import io
        from contextlib import redirect_stdout

        D = self.D.copy()
        indices = self.indices.copy()

        D_before = D.copy()
        indices_before = indices.copy()

        with redirect_stdout(io.StringIO()):
            z.print_distance_matrix(D, indices)

        np.testing.assert_array_equal(D, D_before)
        np.testing.assert_array_equal(
            indices, indices_before
        )


# ============================================================
# TESTY POROWNYWANIA MACIERZY
# ============================================================

class TestCompareDistanceMatrices(unittest.TestCase):
    """Testy porownania z macierza referencyjna."""

    def setUp(self):
        self.D = np.array([
            [0.0, 5.0],
            [5.0, 0.0],
        ])

    def test_01_identical_matrices(self):
        info = z.compare_distance_matrices(
            self.D, self.D.copy()
        )

        self.assertTrue(info["all_match"])
        self.assertEqual(info["exact_matches"], 4)

    def test_02_zero_errors(self):
        info = z.compare_distance_matrices(
            self.D, self.D.copy()
        )

        for key in [
            "max_absolute_error",
            "mean_absolute_error",
            "rmse",
            "max_diagonal_error",
            "max_off_diagonal_error",
        ]:
            with self.subTest(key=key):
                self.assertEqual(info[key], 0.0)

    def test_03_diagonal_tolerance(self):
        reference = self.D.copy()
        reference[0, 0] = 5e-7

        info = z.compare_distance_matrices(
            self.D, reference
        )

        self.assertTrue(info["all_match"])
        self.assertEqual(info["exact_matches"], 3)
        self.assertEqual(
            info["matches_within_tolerance"], 4
        )

    def test_04_off_diagonal_tolerance(self):
        reference = self.D.copy()
        reference[0, 1] += 1e-10
        reference[1, 0] += 1e-10

        info = z.compare_distance_matrices(
            self.D, reference
        )

        self.assertTrue(info["off_diagonal_match"])
        self.assertTrue(info["all_match"])

    def test_05_detect_different_distances(self):
        reference = np.array([
            [0.0, 7.0],
            [7.0, 0.0],
        ])

        info = z.compare_distance_matrices(
            self.D, reference
        )

        self.assertFalse(info["all_match"])
        self.assertFalse(info["off_diagonal_match"])
        self.assertTrue(info["diagonal_match"])
        self.assertEqual(info["exact_matches"], 2)

    def test_06_known_error_statistics(self):
        reference = np.array([
            [0.0, 7.0],
            [7.0, 0.0],
        ])

        info = z.compare_distance_matrices(
            self.D, reference
        )

        self.assertEqual(
            info["max_absolute_error"], 2.0
        )
        self.assertEqual(
            info["mean_absolute_error"], 1.0
        )
        self.assertAlmostEqual(
            info["rmse"], 2 ** 0.5
        )
        self.assertEqual(
            info["max_off_diagonal_error"], 2.0
        )

    def test_07_single_observation(self):
        info = z.compare_distance_matrices(
            np.zeros((1, 1)),
            np.zeros((1, 1)),
        )

        self.assertTrue(info["all_match"])
        self.assertEqual(
            info["max_off_diagonal_error"], 0.0
        )

    def test_08_different_shapes(self):
        with self.assertRaises(ValueError):
            z.compare_distance_matrices(
                self.D, np.zeros((3, 3))
            )

    def test_09_invalid_reference(self):
        with self.assertRaises(ValueError):
            z.compare_distance_matrices(
                self.D,
                np.array([[0.0, 1.0], [2.0, 0.0]]),
            )

    def test_10_no_input_mutation(self):
        reference = self.D.copy()

        before = self.D.copy()
        reference_before = reference.copy()

        z.compare_distance_matrices(
            self.D, reference
        )

        np.testing.assert_array_equal(self.D, before)
        np.testing.assert_array_equal(
            reference, reference_before
        )


# ============================================================
# TESTY NIEROWNOSCI TROJKATA
# ============================================================

class TestTriangleInequalityDiagnostics(unittest.TestCase):
    """Testy poprawnosci nierownosci trojkata."""

    def setUp(self):
        self.valid = np.array([
            [0.0, 5.0, 10.0],
            [5.0, 0.0, 5.0],
            [10.0, 5.0, 0.0],
        ])

        self.invalid = np.array([
            [0.0, 1.0, 5.0],
            [1.0, 0.0, 1.0],
            [5.0, 1.0, 0.0],
        ])

    def test_01_valid_matrix(self):
        info = z.triangle_inequality_diagnostics(
            self.valid
        )

        self.assertTrue(info["all_passed"])
        self.assertEqual(info["n_violations"], 0)

    def test_02_total_combinations(self):
        info = z.triangle_inequality_diagnostics(
            self.valid
        )

        self.assertEqual(info["n_observations"], 3)
        self.assertEqual(info["n_combinations"], 27)
        self.assertEqual(info["n_passed"], 27)

    def test_03_distinct_combinations(self):
        info = z.triangle_inequality_diagnostics(
            self.valid
        )

        self.assertEqual(
            info["n_distinct_combinations"], 6
        )

    def test_04_detect_invalid_triangle(self):
        info = z.triangle_inequality_diagnostics(
            self.invalid
        )

        self.assertFalse(info["all_passed"])

    def test_05_violation_counts(self):
        info = z.triangle_inequality_diagnostics(
            self.invalid
        )

        self.assertEqual(info["n_violations"], 2)
        self.assertEqual(
            info["n_distinct_violations"], 2
        )
        self.assertEqual(info["n_passed"], 25)

    def test_06_maximum_residual(self):
        info = z.triangle_inequality_diagnostics(
            self.invalid
        )

        self.assertEqual(
            info["max_positive_residual"], 3.0
        )

    def test_07_single_observation(self):
        info = z.triangle_inequality_diagnostics(
            np.zeros((1, 1))
        )

        self.assertTrue(info["all_passed"])
        self.assertEqual(info["n_combinations"], 1)
        self.assertEqual(
            info["n_distinct_combinations"], 0
        )

    def test_08_numerical_tolerance(self):
        D = np.array([
            [0.0, 1.0, 2.0 + 5e-7],
            [1.0, 0.0, 1.0],
            [2.0 + 5e-7, 1.0, 0.0],
        ])

        info = z.triangle_inequality_diagnostics(D)

        self.assertTrue(info["all_passed"])
        self.assertEqual(info["n_violations"], 0)

    def test_09_independent_loop_reference(self):
        from itertools import product

        for D in [self.valid, self.invalid]:
            with self.subTest(D=D):
                n = D.shape[0]
                violations = 0
                distinct_violations = 0

                for i, j, k in product(
                    range(n), repeat=3
                ):
                    indirect = D[i, k] + D[k, j]

                    tolerance = (
                        1e-6 + 1e-9 * abs(indirect)
                    )

                    if D[i, j] - indirect > tolerance:
                        violations += 1

                        if len({i, j, k}) == 3:
                            distinct_violations += 1

                info = (
                    z.triangle_inequality_diagnostics(D)
                )

                self.assertEqual(
                    info["n_violations"],
                    violations,
                )

                self.assertEqual(
                    info["n_distinct_violations"],
                    distinct_violations,
                )

    def test_10_no_input_mutation(self):
        before = self.valid.copy()

        z.triangle_inequality_diagnostics(
            self.valid
        )

        np.testing.assert_array_equal(
            self.valid, before
        )


# ============================================================
# TESTY UNIKALNYCH ODLEGLOSCI I KWANTYLI
# ============================================================

class TestUpperTriangleIndices(unittest.TestCase):
    """Testy indeksow gornego trojkata macierzy."""

    def test_01_known_indices(self):
        rows, cols = z.upper_triangle_indices(3)

        np.testing.assert_array_equal(rows, [0, 0, 1])
        np.testing.assert_array_equal(cols, [1, 2, 2])

    def test_02_single_observation(self):
        rows, cols = z.upper_triangle_indices(1)

        self.assertEqual(rows.size, 0)
        self.assertEqual(cols.size, 0)

    def test_03_pair_counts(self):
        for n in [2, 3, 5, 10, 20, 50]:
            with self.subTest(n=n):
                rows, cols = z.upper_triangle_indices(n)

                expected = n * (n - 1) // 2

                self.assertEqual(rows.size, expected)
                self.assertEqual(cols.size, expected)

    def test_04_independent_loop_reference(self):
        for n in [1, 2, 5, 10, 20]:
            with self.subTest(n=n):
                rows, cols = z.upper_triangle_indices(n)

                expected = [
                    (i, j)
                    for i in range(n)
                    for j in range(i + 1, n)
                ]

                actual = list(
                    zip(rows.tolist(), cols.tolist())
                )

                self.assertEqual(actual, expected)

    def test_05_invalid_sizes(self):
        for n in [0, -1, -100]:
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    z.upper_triangle_indices(n)

    def test_06_invalid_types(self):
        for n in [True, np.bool_(False), 3.5, "3", None]:
            with self.subTest(n=n):
                with self.assertRaises(TypeError):
                    z.upper_triangle_indices(n)


class TestExtractUniqueDistances(unittest.TestCase):
    """Testy ekstrakcji unikalnych par obserwacji."""

    def setUp(self):
        self.D = np.array([
            [0.0, 5.0, 10.0],
            [5.0, 0.0, 5.0],
            [10.0, 5.0, 0.0],
        ])

    def test_01_known_distances(self):
        result = z.extract_unique_distances(self.D)

        np.testing.assert_array_equal(
            result, [5.0, 10.0, 5.0]
        )

    def test_02_repeated_values_preserved(self):
        result = z.extract_unique_distances(self.D)

        self.assertEqual(result.size, 3)
        self.assertEqual(np.count_nonzero(result == 5), 2)

    def test_03_float64_and_independent_memory(self):
        D = self.D.astype(np.int64)

        result = z.extract_unique_distances(D)

        self.assertEqual(result.dtype, np.float64)
        self.assertFalse(np.shares_memory(D, result))

    def test_04_single_observation(self):
        result = z.extract_unique_distances(
            np.zeros((1, 1))
        )

        self.assertEqual(result.shape, (0,))

    def test_05_invalid_matrices(self):
        cases = [
            np.zeros((2, 3)),
            np.array([[0., 1.], [2., 0.]]),
            np.array([[0., -1.], [-1., 0.]]),
            np.array([[1., 2.], [2., 0.]]),
            np.array([[0., np.nan], [np.nan, 0.]]),
        ]

        for D in cases:
            with self.subTest(D=D):
                with self.assertRaises(ValueError):
                    z.extract_unique_distances(D)

    def test_06_no_input_mutation(self):
        before = self.D.copy()

        result = z.extract_unique_distances(self.D)
        result[:] = 100

        np.testing.assert_array_equal(self.D, before)


class TestUniqueDistanceStatistics(unittest.TestCase):
    """Testy statystyk unikalnych odleglosci."""

    def setUp(self):
        self.D = np.array([
            [0.0, 5.0, 10.0],
            [5.0, 0.0, 5.0],
            [10.0, 5.0, 0.0],
        ])

        self.stats = z.unique_distance_statistics(self.D)

    def test_01_pair_counts(self):
        self.assertEqual(self.stats["n_pairs"], 3)
        self.assertEqual(self.stats["n_zero_distances"], 0)
        self.assertEqual(self.stats["n_positive_distances"], 3)

    def test_02_minimum_maximum_range(self):
        self.assertEqual(self.stats["minimum"], 5.0)
        self.assertEqual(self.stats["maximum"], 10.0)
        self.assertEqual(self.stats["range"], 5.0)

    def test_03_mean_median_sum(self):
        self.assertAlmostEqual(self.stats["mean"], 20 / 3)
        self.assertEqual(self.stats["median"], 5.0)
        self.assertEqual(self.stats["sum"], 20.0)

    def test_04_variance_and_standard_deviation(self):
        self.assertAlmostEqual(
            self.stats["variance"], 50 / 9
        )

        self.assertAlmostEqual(
            self.stats["std"], np.sqrt(50 / 9)
        )

    def test_05_single_observation(self):
        stats = z.unique_distance_statistics(
            np.zeros((1, 1))
        )

        self.assertEqual(stats["n_pairs"], 0)
        self.assertEqual(stats["sum"], 0.0)

        for key in [
            "minimum", "maximum", "mean", "median",
            "std", "variance", "range",
        ]:
            with self.subTest(key=key):
                self.assertIsNone(stats[key])

    def test_06_identical_observations(self):
        stats = z.unique_distance_statistics(
            np.zeros((4, 4))
        )

        self.assertEqual(stats["n_pairs"], 6)
        self.assertEqual(stats["n_zero_distances"], 6)
        self.assertEqual(stats["n_positive_distances"], 0)

        for key in [
            "minimum", "maximum", "mean", "median",
            "std", "variance", "range", "sum",
        ]:
            with self.subTest(key=key):
                self.assertEqual(stats[key], 0.0)

    def test_07_no_input_mutation(self):
        before = self.D.copy()

        z.unique_distance_statistics(self.D)

        np.testing.assert_array_equal(self.D, before)


class TestQuantileDistancesValidation(unittest.TestCase):
    """Testy walidacji danych do obliczania kwantyli."""

    def test_01_valid_numeric_arrays(self):
        for dtype in [np.int64, np.uint64, np.float32, np.float64]:
            with self.subTest(dtype=dtype):
                values = np.array([0, 1, 5], dtype=dtype)

                self.assertIsNone(
                    z.validate_quantile_distances(values)
                )

    def test_02_invalid_container_types(self):
        for values in [[1, 2], (1, 2), None, "123"]:
            with self.subTest(values=values):
                with self.assertRaises(TypeError):
                    z.validate_quantile_distances(values)

    def test_03_invalid_dimensions_and_empty_array(self):
        cases = [
            np.array(5.0),
            np.array([[1., 2.]]),
            np.zeros((2, 2, 2)),
            np.array([]),
        ]

        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    z.validate_quantile_distances(values)

    def test_04_invalid_dtypes(self):
        cases = [
            np.array([True, False]),
            np.array([1 + 2j]),
            np.array(["1", "2"]),
            np.array([1, 2], dtype=object),
        ]

        for values in cases:
            with self.subTest(dtype=values.dtype):
                with self.assertRaises(TypeError):
                    z.validate_quantile_distances(values)

    def test_05_negative_and_nonfinite_values(self):
        for value in [-1.0, np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_quantile_distances(
                        np.array([0.0, value])
                    )

    def test_06_no_input_mutation(self):
        values = np.array([5., 1., 3., 0.])
        before = values.copy()

        z.validate_quantile_distances(values)

        np.testing.assert_array_equal(values, before)


class TestQuantileThresholdsValidation(unittest.TestCase):
    """Testy walidacji czterech progow kwantylowych."""

    def test_01_valid_thresholds(self):
        self.assertIsNone(
            z.validate_quantile_thresholds(
                np.array([1., 2., 3., 4.])
            )
        )

    def test_02_repeated_thresholds(self):
        cases = [
            np.array([0., 0., 0., 0.]),
            np.array([5., 5., 5., 5.]),
            np.array([1., 1., 2., 3.]),
        ]

        for thresholds in cases:
            with self.subTest(thresholds=thresholds):
                self.assertIsNone(
                    z.validate_quantile_thresholds(thresholds)
                )

    def test_03_invalid_shape(self):
        for n in [0, 1, 2, 3, 5, 10]:
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    z.validate_quantile_thresholds(
                        np.zeros(n)
                    )

    def test_04_decreasing_thresholds(self):
        cases = [
            np.array([4., 3., 2., 1.]),
            np.array([1., 3., 2., 4.]),
        ]

        for thresholds in cases:
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(ValueError):
                    z.validate_quantile_thresholds(thresholds)

    def test_05_invalid_values(self):
        for value in [-1., np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_quantile_thresholds(
                        np.array([0., 1., 2., value])
                    )

    def test_06_invalid_types(self):
        cases = [
            [1., 2., 3., 4.],
            np.array([True] * 4),
            np.array([1 + 2j] * 4),
        ]

        for thresholds in cases:
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(TypeError):
                    z.validate_quantile_thresholds(thresholds)


class TestCalculateDistanceQuantiles(unittest.TestCase):
    """Testy glownej implementacji kwantyli."""

    def test_01_known_quantiles(self):
        result = z.calculate_distance_quantiles(
            np.array([5., 10., 5.])
        )

        np.testing.assert_allclose(
            result, [5., 5., 6., 8.]
        )

    def test_02_linear_interpolation(self):
        result = z.calculate_distance_quantiles(
            np.array([0., 10.])
        )

        np.testing.assert_allclose(
            result, [2., 4., 6., 8.]
        )

    def test_03_single_value(self):
        result = z.calculate_distance_quantiles(
            np.array([7.])
        )

        np.testing.assert_array_equal(
            result, [7., 7., 7., 7.]
        )

    def test_04_constant_values(self):
        for value in [0., 1., 5., 100.]:
            with self.subTest(value=value):
                result = z.calculate_distance_quantiles(
                    np.full(10, value)
                )

                np.testing.assert_array_equal(
                    result, np.full(4, value)
                )

    def test_05_unsorted_values(self):
        result = z.calculate_distance_quantiles(
            np.array([9., 1., 7., 2., 5.])
        )

        np.testing.assert_allclose(
            result, [1.8, 3.8, 5.8, 7.4]
        )

    def test_06_shape_dtype_and_order(self):
        result = z.calculate_distance_quantiles(
            np.arange(100, dtype=np.int64)
        )

        self.assertEqual(result.shape, (4,))
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue(np.all(np.diff(result) >= 0))

    def test_07_invalid_inputs(self):
        cases = [
            (np.array([]), ValueError),
            (np.array([-1.]), ValueError),
            (np.array([np.nan]), ValueError),
            (np.array([np.inf]), ValueError),
            ([1., 2.], TypeError),
        ]

        for values, error in cases:
            with self.subTest(values=values):
                with self.assertRaises(error):
                    z.calculate_distance_quantiles(values)

    def test_08_no_input_mutation(self):
        values = np.array([9., 1., 7., 2., 5.])
        before = values.copy()

        result = z.calculate_distance_quantiles(values)

        self.assertFalse(
            np.shares_memory(values, result)
        )

        np.testing.assert_array_equal(values, before)


class TestReferenceDistanceQuantiles(unittest.TestCase):
    """Testy niezaleznej interpolacji liniowej."""

    def test_01_known_quantiles(self):
        result = z.reference_distance_quantiles(
            np.array([5., 10., 5.])
        )

        np.testing.assert_allclose(
            result, [5., 5., 6., 8.]
        )

    def test_02_single_and_constant_values(self):
        for n in [1, 2, 10, 100]:
            with self.subTest(n=n):
                result = z.reference_distance_quantiles(
                    np.full(n, 7.)
                )

                np.testing.assert_array_equal(
                    result, np.full(4, 7.)
                )

    def test_03_repeated_values(self):
        result = z.reference_distance_quantiles(
            np.array([1., 1., 2., 2., 3.])
        )

        np.testing.assert_allclose(
            result, [1., 1.6, 2., 2.2]
        )

    def test_04_random_reference_comparison(self):
        for seed in [0, 1, 42, 100]:
            for n in [1, 2, 5, 45, 100, 1000]:
                with self.subTest(seed=seed, n=n):
                    values = np.random.default_rng(
                        seed
                    ).uniform(0, 100, size=n)

                    expected = np.quantile(
                        values,
                        [0.2, 0.4, 0.6, 0.8],
                        method="linear",
                    )

                    actual = z.reference_distance_quantiles(
                        values
                    )

                    np.testing.assert_allclose(
                        actual,
                        expected,
                        atol=1e-12,
                        rtol=1e-12,
                    )

    def test_05_independent_from_numpy_quantile(self):
        from unittest.mock import patch

        values = np.array([0., 10.])

        with patch.object(
            np,
            "quantile",
            side_effect=AssertionError("np.quantile used"),
        ), patch.object(
            np,
            "percentile",
            side_effect=AssertionError("np.percentile used"),
        ):
            result = z.reference_distance_quantiles(values)

        np.testing.assert_allclose(
            result, [2., 4., 6., 8.]
        )

    def test_06_invalid_inputs_and_no_mutation(self):
        for values in [
            np.array([]),
            np.array([-1.]),
            np.array([np.nan]),
            np.array([np.inf]),
        ]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    z.reference_distance_quantiles(values)

        values = np.array([9., 1., 7., 2., 5.])
        before = values.copy()

        result = z.reference_distance_quantiles(values)

        self.assertFalse(
            np.shares_memory(values, result)
        )

        np.testing.assert_array_equal(values, before)



# ============================================================
# TESTY POZIOMOW ODLEGLOSCI I TEKSTOWEJ HEATMAPY
# ============================================================

class TestDistanceLevelsValidation(unittest.TestCase):
    """Testy walidacji macierzy poziomow."""

    def test_01_valid_levels(self):
        levels = np.array([
            [0, 1, 4],
            [1, 0, 2],
            [4, 2, 0],
        ])

        self.assertIsNone(
            z.validate_distance_levels(levels)
        )

    def test_02_integer_dtypes(self):
        for dtype in [
            np.int8, np.int32, np.int64,
            np.uint8, np.uint64,
        ]:
            with self.subTest(dtype=dtype):
                levels = np.array(
                    [[0, 4], [4, 0]],
                    dtype=dtype,
                )

                self.assertIsNone(
                    z.validate_distance_levels(levels)
                )

    def test_03_single_observation(self):
        self.assertIsNone(
            z.validate_distance_levels(
                np.zeros((1, 1), dtype=np.int64)
            )
        )

    def test_04_invalid_containers(self):
        for levels in [
            [[0, 1], [1, 0]],
            ((0, 1), (1, 0)),
            None,
        ]:
            with self.subTest(levels=levels):
                with self.assertRaises(TypeError):
                    z.validate_distance_levels(levels)

    def test_05_invalid_shapes(self):
        cases = [
            np.array(0),
            np.array([0, 1]),
            np.zeros((0, 0), dtype=int),
            np.zeros((2, 3), dtype=int),
            np.zeros((2, 2, 2), dtype=int),
        ]

        for levels in cases:
            with self.subTest(shape=levels.shape):
                with self.assertRaises(ValueError):
                    z.validate_distance_levels(levels)

    def test_06_invalid_dtypes(self):
        for dtype in [
            float, bool, complex, str, object,
        ]:
            with self.subTest(dtype=dtype):
                levels = np.zeros((2, 2), dtype=dtype)

                with self.assertRaises(TypeError):
                    z.validate_distance_levels(levels)

    def test_07_invalid_values(self):
        cases = [
            np.array([[0, -1], [-1, 0]]),
            np.array([[0, 5], [5, 0]]),
            np.array([[0, 100], [100, 0]]),
            np.array([[0, 1], [2, 0]]),
            np.array([[1, 2], [2, 0]]),
        ]

        for levels in cases:
            with self.subTest(levels=levels):
                with self.assertRaises(ValueError):
                    z.validate_distance_levels(levels)

    def test_08_no_input_mutation(self):
        levels = np.array([[0, 4], [4, 0]])
        before = levels.copy()

        z.validate_distance_levels(levels)

        np.testing.assert_array_equal(levels, before)


class TestAssignDistanceLevels(unittest.TestCase):
    """Testy przypisywania poziomow intensywnosci."""

    def setUp(self):
        self.thresholds = np.array([1., 2., 3., 4.])

    def test_01_all_five_levels(self):
        cases = [
            (0.5, 0),
            (1.5, 1),
            (2.5, 2),
            (3.5, 3),
            (4.5, 4),
        ]

        for distance, expected in cases:
            with self.subTest(distance=distance):
                D = np.array([
                    [0., distance],
                    [distance, 0.],
                ])

                levels = z.assign_distance_levels(
                    D, self.thresholds
                )

                np.testing.assert_array_equal(
                    levels,
                    [[0, expected], [expected, 0]],
                )

    def test_02_exact_quantile_boundaries(self):
        for expected, distance in enumerate(
            self.thresholds
        ):
            with self.subTest(distance=distance):
                D = np.array([
                    [0., distance],
                    [distance, 0.],
                ])

                levels = z.assign_distance_levels(
                    D, self.thresholds
                )

                self.assertEqual(levels[0, 1], expected)

    def test_03_next_float_above_boundaries(self):
        for i, threshold in enumerate(self.thresholds):
            distance = np.nextafter(
                threshold, np.inf
            )

            D = np.array([
                [0., distance],
                [distance, 0.],
            ])

            with self.subTest(threshold=threshold):
                levels = z.assign_distance_levels(
                    D, self.thresholds
                )

                self.assertEqual(levels[0, 1], i + 1)

    def test_04_next_float_below_boundaries(self):
        for i, threshold in enumerate(self.thresholds):
            distance = np.nextafter(
                threshold, -np.inf
            )

            D = np.array([
                [0., distance],
                [distance, 0.],
            ])

            with self.subTest(threshold=threshold):
                levels = z.assign_distance_levels(
                    D, self.thresholds
                )

                self.assertEqual(levels[0, 1], i)

    def test_05_repeated_thresholds(self):
        thresholds = np.array([2., 2., 2., 2.])

        for distance, expected in [
            (0., 0),
            (2., 0),
            (2.1, 4),
        ]:
            with self.subTest(distance=distance):
                D = np.array([
                    [0., distance],
                    [distance, 0.],
                ])

                levels = z.assign_distance_levels(
                    D, thresholds
                )

                self.assertEqual(levels[0, 1], expected)

    def test_06_diagonal_numerical_error(self):
        D = np.array([
            [1e-7, 2.],
            [2., 1e-7],
        ])

        levels = z.assign_distance_levels(
            D, np.zeros(4)
        )

        np.testing.assert_array_equal(
            np.diag(levels), [0, 0]
        )

    def test_07_upper_triangle_consistency(self):
        D = np.array([
            [0., 1.],
            [1. + 1e-12, 0.],
        ])

        levels = z.assign_distance_levels(
            D, self.thresholds
        )

        np.testing.assert_array_equal(
            levels, np.zeros((2, 2), dtype=int)
        )

    def test_08_shape_dtype_and_symmetry(self):
        D = np.abs(
            np.arange(10)[:, None]
            - np.arange(10)[None, :]
        )

        levels = z.assign_distance_levels(
            D, self.thresholds
        )

        self.assertEqual(levels.shape, (10, 10))
        self.assertEqual(levels.dtype, np.int64)

        np.testing.assert_array_equal(
            levels, levels.T
        )

        np.testing.assert_array_equal(
            np.diag(levels), np.zeros(10)
        )

    def test_09_invalid_inputs(self):
        cases = [
            (
                np.zeros((2, 3)),
                self.thresholds,
            ),
            (
                np.array([[1., 2.], [2., 0.]]),
                self.thresholds,
            ),
            (
                np.zeros((2, 2)),
                np.array([4., 3., 2., 1.]),
            ),
            (
                np.zeros((2, 2)),
                np.array([1., 2.]),
            ),
        ]

        for D, thresholds in cases:
            with self.subTest(D=D, thresholds=thresholds):
                with self.assertRaises(ValueError):
                    z.assign_distance_levels(D, thresholds)

    def test_10_no_input_mutation(self):
        D = np.array([[0., 2.], [2., 0.]])

        before_D = D.copy()
        before_q = self.thresholds.copy()

        levels = z.assign_distance_levels(
            D, self.thresholds
        )

        self.assertFalse(np.shares_memory(D, levels))

        np.testing.assert_array_equal(D, before_D)

        np.testing.assert_array_equal(
            self.thresholds, before_q
        )


class TestReferenceDistanceLevels(unittest.TestCase):
    """Testy niezaleznego przypisywania poziomow."""

    def test_01_known_levels(self):
        D = np.array([
            [0., 1., 4.5],
            [1., 0., 2.5],
            [4.5, 2.5, 0.],
        ])

        result = z.reference_distance_levels(
            D, np.array([1., 2., 3., 4.])
        )

        np.testing.assert_array_equal(
            result,
            [[0, 0, 4], [0, 0, 2], [4, 2, 0]],
        )

    def test_02_random_comparison(self):
        for seed in [0, 1, 42, 100]:
            for n in [2, 3, 10, 30]:
                with self.subTest(seed=seed, n=n):
                    X = np.random.default_rng(
                        seed
                    ).normal(size=(n, 4))

                    D = np.linalg.norm(
                        X[:, None, :] - X[None, :, :],
                        axis=2,
                    )

                    values = D[np.triu_indices(n, k=1)]

                    q = np.quantile(
                        values, [0.2, 0.4, 0.6, 0.8]
                    )

                    expected = z.assign_distance_levels(D, q)

                    actual = z.reference_distance_levels(D, q)

                    np.testing.assert_array_equal(
                        actual, expected
                    )

    def test_03_independent_implementation(self):
        from unittest.mock import patch

        D = np.array([[0., 3.5], [3.5, 0.]])
        q = np.array([1., 2., 3., 4.])

        with patch.object(
            np,
            "searchsorted",
            side_effect=AssertionError("searchsorted used"),
        ), patch.object(
            z,
            "assign_distance_levels",
            side_effect=AssertionError("main algorithm used"),
        ):
            result = z.reference_distance_levels(D, q)

        np.testing.assert_array_equal(
            result, [[0, 3], [3, 0]]
        )

    def test_04_single_and_identical_observations(self):
        for n in [1, 2, 10]:
            with self.subTest(n=n):
                result = z.reference_distance_levels(
                    np.zeros((n, n)),
                    np.zeros(4),
                )

                np.testing.assert_array_equal(
                    result,
                    np.zeros((n, n), dtype=int),
                )

    def test_05_no_input_mutation(self):
        D = np.array([[0., 2.], [2., 0.]])
        q = np.array([1., 2., 3., 4.])

        before_D = D.copy()
        before_q = q.copy()

        z.reference_distance_levels(D, q)

        np.testing.assert_array_equal(D, before_D)
        np.testing.assert_array_equal(q, before_q)


class TestDistanceLevelStatistics(unittest.TestCase):
    """Testy statystyk poziomow heatmapy."""

    def setUp(self):
        self.levels = np.array([
            [0, 1, 4],
            [1, 0, 2],
            [4, 2, 0],
        ])

        self.stats = z.distance_level_statistics(
            self.levels
        )

    def test_01_number_of_values(self):
        self.assertEqual(self.stats["n_values"], 9)
        self.assertEqual(self.stats["n_pairs"], 3)
        self.assertEqual(self.stats["n_diagonal"], 3)

    def test_02_all_counts(self):
        np.testing.assert_array_equal(
            self.stats["all_counts"],
            [3, 2, 2, 0, 2],
        )

    def test_03_pair_counts(self):
        np.testing.assert_array_equal(
            self.stats["pair_counts"],
            [0, 1, 1, 0, 1],
        )

    def test_04_percentages(self):
        np.testing.assert_allclose(
            self.stats["all_percentages"],
            np.array([3, 2, 2, 0, 2]) / 9 * 100,
        )

        np.testing.assert_allclose(
            self.stats["pair_percentages"],
            np.array([0, 1, 1, 0, 1]) / 3 * 100,
        )

        self.assertAlmostEqual(
            self.stats["all_percentages"].sum(), 100.
        )

        self.assertAlmostEqual(
            self.stats["pair_percentages"].sum(), 100.
        )

    def test_05_used_levels(self):
        self.assertEqual(
            self.stats["n_used_levels"], 4
        )

        self.assertEqual(
            self.stats["n_used_pair_levels"], 3
        )

    def test_06_single_observation(self):
        stats = z.distance_level_statistics(
            np.zeros((1, 1), dtype=int)
        )

        self.assertEqual(stats["n_pairs"], 0)

        np.testing.assert_array_equal(
            stats["all_counts"], [1, 0, 0, 0, 0]
        )

        np.testing.assert_array_equal(
            stats["pair_counts"], np.zeros(5)
        )

        np.testing.assert_array_equal(
            stats["pair_percentages"], np.zeros(5)
        )

    def test_07_no_input_mutation(self):
        before = self.levels.copy()

        z.distance_level_statistics(self.levels)

        np.testing.assert_array_equal(
            self.levels, before
        )


class TestHeatmapSymbolsValidation(unittest.TestCase):
    """Testy walidacji symboli Unicode."""

    def test_01_valid_heatmap(self):
        heatmap = np.array([
            ["·", "░", "█"],
            ["░", "·", "▒"],
            ["█", "▒", "·"],
        ])

        self.assertIsNone(
            z.validate_heatmap_symbols(heatmap)
        )

    def test_02_all_allowed_symbols(self):
        for symbol in ["·", "░", "▒", "▓", "█"]:
            with self.subTest(symbol=symbol):
                heatmap = np.array([
                    ["·", symbol],
                    [symbol, "·"],
                ])

                self.assertIsNone(
                    z.validate_heatmap_symbols(heatmap)
                )

    def test_03_single_observation(self):
        self.assertIsNone(
            z.validate_heatmap_symbols(
                np.array([["·"]])
            )
        )

    def test_04_invalid_containers(self):
        for heatmap in [
            [["·"]],
            (("·",),),
            None,
        ]:
            with self.subTest(heatmap=heatmap):
                with self.assertRaises(TypeError):
                    z.validate_heatmap_symbols(heatmap)

    def test_05_invalid_shapes(self):
        cases = [
            np.array("·"),
            np.array(["·"]),
            np.empty((0, 0), dtype="U1"),
            np.full((2, 3), "·"),
            np.full((2, 2, 2), "·"),
        ]

        for heatmap in cases:
            with self.subTest(shape=heatmap.shape):
                with self.assertRaises(ValueError):
                    z.validate_heatmap_symbols(heatmap)

    def test_06_invalid_dtypes(self):
        cases = [
            np.zeros((2, 2), dtype=int),
            np.zeros((2, 2), dtype=float),
            np.full((2, 2), "·", dtype=object),
            np.full((2, 2), b"x"),
        ]

        for heatmap in cases:
            with self.subTest(dtype=heatmap.dtype):
                with self.assertRaises(TypeError):
                    z.validate_heatmap_symbols(heatmap)

    def test_07_invalid_symbols_symmetry_and_diagonal(self):
        cases = [
            np.array([["·", "X"], ["X", "·"]]),
            np.array([["·", ""], ["", "·"]]),
            np.array([["·", "░"], ["█", "·"]]),
            np.array([["█", "░"], ["░", "·"]]),
            np.array([["·", "░░"], ["░░", "·"]]),
        ]

        for heatmap in cases:
            with self.subTest(heatmap=heatmap):
                with self.assertRaises(ValueError):
                    z.validate_heatmap_symbols(heatmap)

    def test_08_no_input_mutation(self):
        heatmap = np.array([
            ["·", "█"],
            ["█", "·"],
        ])

        before = heatmap.copy()

        z.validate_heatmap_symbols(heatmap)

        np.testing.assert_array_equal(heatmap, before)


class TestGenerateHeatmapSymbols(unittest.TestCase):
    """Testy zamiany poziomow na symbole."""

    def test_01_all_five_symbols(self):
        for level, symbol in enumerate(
            ["·", "░", "▒", "▓", "█"]
        ):
            with self.subTest(level=level):
                levels = np.array([
                    [0, level],
                    [level, 0],
                ])

                result = z.generate_heatmap_symbols(levels)

                np.testing.assert_array_equal(
                    result,
                    [["·", symbol], [symbol, "·"]],
                )

    def test_02_known_heatmap(self):
        levels = np.array([
            [0, 1, 4],
            [1, 0, 2],
            [4, 2, 0],
        ])

        result = z.generate_heatmap_symbols(levels)

        np.testing.assert_array_equal(
            result,
            [
                ["·", "░", "█"],
                ["░", "·", "▒"],
                ["█", "▒", "·"],
            ],
        )

    def test_03_shape_and_dtype(self):
        result = z.generate_heatmap_symbols(
            np.zeros((10, 10), dtype=int)
        )

        self.assertEqual(result.shape, (10, 10))
        self.assertEqual(result.dtype, np.dtype("U1"))

    def test_04_symmetry_and_diagonal(self):
        levels = np.array([
            [0, 3, 4],
            [3, 0, 1],
            [4, 1, 0],
        ])

        result = z.generate_heatmap_symbols(levels)

        np.testing.assert_array_equal(
            result, result.T
        )

        np.testing.assert_array_equal(
            np.diag(result), ["·", "·", "·"]
        )

    def test_05_invalid_levels(self):
        cases = [
            np.array([[0, 5], [5, 0]]),
            np.array([[0, 1], [2, 0]]),
            np.array([[1, 0], [0, 0]]),
        ]

        for levels in cases:
            with self.subTest(levels=levels):
                with self.assertRaises(ValueError):
                    z.generate_heatmap_symbols(levels)

    def test_06_no_input_mutation(self):
        levels = np.array([[0, 4], [4, 0]])
        before = levels.copy()

        result = z.generate_heatmap_symbols(levels)

        self.assertFalse(
            np.shares_memory(levels, result)
        )

        np.testing.assert_array_equal(levels, before)


class TestReferenceHeatmapSymbols(unittest.TestCase):
    """Testy referencyjnej zamiany symboli."""

    def test_01_known_symbols(self):
        levels = np.array([
            [0, 2, 3],
            [2, 0, 4],
            [3, 4, 0],
        ])

        result = z.reference_heatmap_symbols(levels)

        np.testing.assert_array_equal(
            result,
            [
                ["·", "▒", "▓"],
                ["▒", "·", "█"],
                ["▓", "█", "·"],
            ],
        )

    def test_02_random_symmetric_levels(self):
        for seed in [0, 42, 100]:
            for n in [1, 2, 10, 30]:
                with self.subTest(seed=seed, n=n):
                    rng = np.random.default_rng(seed)

                    levels = np.triu(
                        rng.integers(0, 5, size=(n, n)),
                        k=1,
                    )

                    levels = levels + levels.T

                    actual = z.reference_heatmap_symbols(
                        levels
                    )

                    expected = z.generate_heatmap_symbols(
                        levels
                    )

                    np.testing.assert_array_equal(
                        actual, expected
                    )

    def test_03_independent_implementation(self):
        from unittest.mock import patch

        levels = np.array([[0, 4], [4, 0]])

        with patch.object(
            z,
            "generate_heatmap_symbols",
            side_effect=AssertionError("main algorithm used"),
        ):
            result = z.reference_heatmap_symbols(levels)

        np.testing.assert_array_equal(
            result,
            [["·", "█"], ["█", "·"]],
        )

    def test_04_invalid_input_and_no_mutation(self):
        with self.assertRaises(ValueError):
            z.reference_heatmap_symbols(
                np.array([[0, 5], [5, 0]])
            )

        levels = np.array([[0, 3], [3, 0]])
        before = levels.copy()

        z.reference_heatmap_symbols(levels)

        np.testing.assert_array_equal(levels, before)


class TestFormatTextHeatmap(unittest.TestCase):
    """Testy formatowania tekstowej heatmapy."""

    def setUp(self):
        self.heatmap = np.array([
            ["·", "░", "█"],
            ["░", "·", "▒"],
            ["█", "▒", "·"],
        ])

    def test_01_return_type_and_line_count(self):
        result = z.format_text_heatmap(self.heatmap)

        self.assertIsInstance(result, str)
        self.assertEqual(len(result.splitlines()), 5)

    def test_02_default_indices(self):
        lines = z.format_text_heatmap(
            self.heatmap
        ).splitlines()

        self.assertEqual(
            lines[0].split(), ["0", "1", "2"]
        )

    def test_03_custom_indices(self):
        indices = np.array([146, 109, 12])

        lines = z.format_text_heatmap(
            self.heatmap, indices
        ).splitlines()

        self.assertEqual(
            lines[0].split(), ["146", "109", "12"]
        )

        for i, line in enumerate(lines[2:]):
            label, _ = line.split("|")

            self.assertEqual(
                int(label.strip()), indices[i]
            )

    def test_04_exact_symbol_rows(self):
        lines = z.format_text_heatmap(
            self.heatmap
        ).splitlines()

        for i, line in enumerate(lines[2:]):
            _, symbols = line.split("|")

            self.assertEqual(
                symbols.split(),
                self.heatmap[i].tolist(),
            )

    def test_05_large_indices(self):
        indices = np.array([12345, 987654, 7])

        lines = z.format_text_heatmap(
            self.heatmap, indices
        ).splitlines()

        self.assertEqual(
            lines[0].split(),
            ["12345", "987654", "7"],
        )

    def test_06_single_observation(self):
        result = z.format_text_heatmap(
            np.array([["·"]])
        )

        lines = result.splitlines()

        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0].strip(), "0")
        self.assertEqual(
            lines[2].split("|")[1].strip(), "·"
        )

    def test_07_invalid_indices(self):
        cases = [
            ([1, 2, 3], TypeError),
            (np.array([1, 2]), ValueError),
            (np.array([1., 2., 3.]), TypeError),
            (np.array([1, 1, 2]), ValueError),
            (np.array([-1, 2, 3]), ValueError),
            (np.array([[1, 2, 3]]), ValueError),
        ]

        for indices, error in cases:
            with self.subTest(indices=indices):
                with self.assertRaises(error):
                    z.format_text_heatmap(
                        self.heatmap, indices
                    )

    def test_08_no_input_mutation(self):
        indices = np.array([146, 109, 12])

        before_h = self.heatmap.copy()
        before_i = indices.copy()

        z.format_text_heatmap(
            self.heatmap, indices
        )

        np.testing.assert_array_equal(
            self.heatmap, before_h
        )

        np.testing.assert_array_equal(
            indices, before_i
        )


class TestPrintTextHeatmap(unittest.TestCase):
    """Testy wyswietlania heatmapy w terminalu."""

    def setUp(self):
        self.heatmap = np.array([
            ["·", "█"],
            ["█", "·"],
        ])

    def test_01_return_none(self):
        from io import StringIO
        from contextlib import redirect_stdout

        with redirect_stdout(StringIO()):
            result = z.print_text_heatmap(self.heatmap)

        self.assertIsNone(result)

    def test_02_exact_output(self):
        from io import StringIO
        from contextlib import redirect_stdout

        output = StringIO()

        with redirect_stdout(output):
            z.print_text_heatmap(self.heatmap)

        expected = (
            z.format_text_heatmap(self.heatmap) + "\n"
        )

        self.assertEqual(output.getvalue(), expected)

    def test_03_custom_indices(self):
        from io import StringIO
        from contextlib import redirect_stdout

        indices = np.array([146, 109])
        output = StringIO()

        with redirect_stdout(output):
            z.print_text_heatmap(
                self.heatmap, indices
            )

        expected = (
            z.format_text_heatmap(
                self.heatmap, indices
            ) + "\n"
        )

        self.assertEqual(output.getvalue(), expected)

    def test_04_invalid_heatmap(self):
        from io import StringIO
        from contextlib import redirect_stdout

        output = StringIO()

        with redirect_stdout(output):
            with self.assertRaises(ValueError):
                z.print_text_heatmap(
                    np.array([["X"]])
                )

        self.assertEqual(output.getvalue(), "")



# ============================================================
# KROK 7.8 - KOMPLETNA HEATMAPA, DIAGNOSTYKA I LEGENDA
# ============================================================

import unittest
import io
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import zadanie10 as z


class TestHeatmapDiagnostics(unittest.TestCase):
    """Testy diagnostyki kompletnej heatmapy."""

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        X_sample, _, _ = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(X_sample)
        self.result = z.build_distance_heatmap(self.D)

        self.thresholds = self.result["thresholds"]
        self.levels = self.result["levels"]
        self.heatmap = self.result["heatmap"]

    def diagnose(self):
        return z.heatmap_diagnostics(
            self.D,
            self.thresholds,
            self.levels,
            self.heatmap,
        )

    def test_01_result_dictionary(self):
        self.assertIsInstance(self.diagnose(), dict)

    def test_02_shape_and_counts(self):
        result = self.diagnose()

        self.assertEqual(result["shape"], (10, 10))
        self.assertEqual(result["n_elements"], 100)
        self.assertEqual(result["n_unique_pairs"], 45)

    def test_03_all_checks_pass(self):
        result = self.diagnose()

        self.assertEqual(result["n_checks"], 10)
        self.assertEqual(result["n_passed"], 10)
        self.assertTrue(result["all_passed"])
        self.assertTrue(all(result["checks"].values()))

    def test_04_matching_thresholds(self):
        self.assertEqual(
            self.diagnose()["n_matching_thresholds"],
            4,
        )

    def test_05_matching_elements(self):
        result = self.diagnose()

        for key in (
            "n_matching_levels",
            "n_matching_symbols",
            "n_matching_mappings",
        ):
            with self.subTest(key=key):
                self.assertEqual(result[key], 100)

    def test_06_accuracy_percentages(self):
        result = self.diagnose()

        for key in (
            "level_accuracy",
            "symbol_accuracy",
            "mapping_accuracy",
        ):
            with self.subTest(key=key):
                self.assertEqual(result[key], 100.0)

    def test_07_symbol_counts(self):
        self.assertEqual(
            self.diagnose()["symbol_counts"],
            {
                "·": 28,
                "░": 18,
                "▒": 18,
                "▓": 18,
                "█": 18,
            },
        )

    def test_08_level_counts(self):
        self.assertEqual(
            self.diagnose()["level_counts"],
            {0: 28, 1: 18, 2: 18, 3: 18, 4: 18},
        )

    def test_09_detect_wrong_thresholds(self):
        self.thresholds = self.thresholds + 0.1

        result = self.diagnose()

        self.assertFalse(result["checks"]["thresholds_match"])
        self.assertFalse(result["all_passed"])

    def test_10_detect_wrong_levels(self):
        self.levels = self.levels.copy()

        old_level = int(self.levels[0, 1])
        new_level = (old_level + 1) % 5

        self.levels[0, 1] = new_level
        self.levels[1, 0] = new_level

        result = self.diagnose()

        self.assertEqual(result["n_matching_levels"], 98)
        self.assertEqual(result["level_accuracy"], 98.0)
        self.assertFalse(result["all_passed"])

    def test_11_detect_wrong_symbols(self):
        self.heatmap = self.heatmap.copy()

        old_symbol = self.heatmap[0, 1]
        new_symbol = "█" if old_symbol != "█" else "░"

        self.heatmap[0, 1] = new_symbol
        self.heatmap[1, 0] = new_symbol

        result = self.diagnose()

        self.assertEqual(result["n_matching_symbols"], 98)
        self.assertEqual(result["symbol_accuracy"], 98.0)
        self.assertFalse(result["checks"]["mapping_matches"])
        self.assertFalse(result["all_passed"])

    def test_12_invalid_shapes_and_no_mutation(self):
        originals = [
            array.copy()
            for array in (
                self.D,
                self.thresholds,
                self.levels,
                self.heatmap,
            )
        ]

        self.diagnose()

        for actual, expected in zip(
            (
                self.D,
                self.thresholds,
                self.levels,
                self.heatmap,
            ),
            originals,
        ):
            np.testing.assert_array_equal(actual, expected)

        with self.assertRaises(ValueError):
            z.heatmap_diagnostics(
                self.D,
                self.thresholds,
                np.zeros((2, 2), dtype=np.int64),
                self.heatmap,
            )

        with self.assertRaises(ValueError):
            z.heatmap_diagnostics(
                self.D,
                self.thresholds,
                self.levels,
                np.full((2, 2), "·"),
            )


class TestBuildDistanceHeatmap(unittest.TestCase):
    """Testy kompletnego procesu generowania heatmapy."""

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        X_sample, _, _ = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(X_sample)
        self.result = z.build_distance_heatmap(self.D)

    def test_01_result_keys(self):
        self.assertEqual(
            set(self.result),
            {
                "unique_distances",
                "thresholds",
                "levels",
                "heatmap",
                "statistics",
                "diagnostics",
            },
        )

    def test_02_unique_distances(self):
        expected = np.array([
            self.D[i, j]
            for i in range(10)
            for j in range(i + 1, 10)
        ])

        np.testing.assert_array_equal(
            self.result["unique_distances"],
            expected,
        )

    def test_03_quantile_reference(self):
        expected = np.quantile(
            self.result["unique_distances"],
            [0.2, 0.4, 0.6, 0.8],
            method="linear",
        )

        np.testing.assert_allclose(
            self.result["thresholds"],
            expected,
            atol=1e-12,
            rtol=0,
        )

    def test_04_independent_level_reference(self):
        expected = np.zeros((10, 10), dtype=np.int64)

        for i in range(10):
            for j in range(i + 1, 10):
                level = sum(
                    self.D[i, j] > threshold
                    for threshold in self.result["thresholds"]
                )

                expected[i, j] = level
                expected[j, i] = level

        np.testing.assert_array_equal(
            self.result["levels"],
            expected,
        )

    def test_05_independent_symbol_reference(self):
        symbols = ("·", "░", "▒", "▓", "█")

        expected = np.array([
            [symbols[int(level)] for level in row]
            for row in self.result["levels"]
        ])

        np.testing.assert_array_equal(
            self.result["heatmap"],
            expected,
        )

    def test_06_statistics(self):
        statistics = self.result["statistics"]

        np.testing.assert_array_equal(
            statistics["pair_counts"],
            [9, 9, 9, 9, 9],
        )

        np.testing.assert_array_equal(
            statistics["all_counts"],
            [28, 18, 18, 18, 18],
        )

        self.assertEqual(statistics["n_values"], 100)
        self.assertEqual(statistics["n_pairs"], 45)

    def test_07_diagnostics(self):
        diagnostics = self.result["diagnostics"]

        self.assertTrue(diagnostics["all_passed"])
        self.assertEqual(diagnostics["n_passed"], 10)

    def test_08_identical_observations(self):
        result = z.build_distance_heatmap(
            np.zeros((4, 4))
        )

        np.testing.assert_array_equal(
            result["thresholds"],
            np.zeros(4),
        )

        np.testing.assert_array_equal(
            result["levels"],
            np.zeros((4, 4)),
        )

        self.assertTrue(np.all(result["heatmap"] == "·"))
        self.assertTrue(result["diagnostics"]["all_passed"])

    def test_09_invalid_matrices(self):
        invalid_matrices = (
            np.zeros((1, 1)),
            np.zeros((2, 3)),
            np.array([[0.0, -1.0], [-1.0, 0.0]]),
            np.array([[0.0, 1.0], [2.0, 0.0]]),
        )

        for matrix in invalid_matrices:
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    z.build_distance_heatmap(matrix)

    def test_10_failure_detection_and_no_mutation(self):
        original = self.D.copy()

        with patch.object(
            z,
            "heatmap_diagnostics",
            return_value={"all_passed": False},
        ):
            with self.assertRaises(RuntimeError):
                z.build_distance_heatmap(self.D)

        np.testing.assert_array_equal(self.D, original)


class TestBuildHeatmapLegend(unittest.TestCase):
    """Testy struktury i przedzialow legendy."""

    def setUp(self):
        self.thresholds = np.array([1.0, 2.0, 3.0, 4.0])
        self.legend = z.build_heatmap_legend(self.thresholds)

    def test_01_result_type_and_length(self):
        self.assertIsInstance(self.legend, list)
        self.assertEqual(len(self.legend), 5)

    def test_02_dictionary_keys(self):
        expected = {
            "level",
            "symbol",
            "description",
            "lower",
            "upper",
            "lower_inclusive",
            "upper_inclusive",
        }

        for item in self.legend:
            self.assertEqual(set(item), expected)

    def test_03_level_order(self):
        self.assertEqual(
            [item["level"] for item in self.legend],
            [0, 1, 2, 3, 4],
        )

    def test_04_symbols(self):
        self.assertEqual(
            [item["symbol"] for item in self.legend],
            ["·", "░", "▒", "▓", "█"],
        )

    def test_05_descriptions(self):
        self.assertEqual(
            tuple(item["description"] for item in self.legend),
            z.HEATMAP_LEVEL_NAMES,
        )

    def test_06_lower_boundaries(self):
        self.assertEqual(
            [item["lower"] for item in self.legend],
            [0.0, 1.0, 2.0, 3.0, 4.0],
        )

    def test_07_upper_boundaries(self):
        self.assertEqual(
            [item["upper"] for item in self.legend],
            [1.0, 2.0, 3.0, 4.0, float("inf")],
        )

    def test_08_boundary_inclusiveness(self):
        self.assertEqual(
            [item["lower_inclusive"] for item in self.legend],
            [True, False, False, False, False],
        )

        self.assertEqual(
            [item["upper_inclusive"] for item in self.legend],
            [True, True, True, True, False],
        )

    def test_09_repeated_thresholds(self):
        legend = z.build_heatmap_legend(
            np.array([1.0, 1.0, 1.0, 1.0])
        )

        self.assertEqual(len(legend), 5)

        for item in legend[1:4]:
            self.assertEqual(item["lower"], item["upper"])
            self.assertFalse(item["lower_inclusive"])

    def test_10_invalid_inputs_and_no_mutation(self):
        original = self.thresholds.copy()

        z.build_heatmap_legend(self.thresholds)

        np.testing.assert_array_equal(
            self.thresholds,
            original,
        )

        invalid_thresholds = (
            np.array([1.0, 2.0]),
            np.array([4.0, 3.0, 2.0, 1.0]),
            np.array([-1.0, 2.0, 3.0, 4.0]),
            np.array([1.0, 2.0, 3.0, np.inf]),
        )

        for thresholds in invalid_thresholds:
            with self.subTest(thresholds=thresholds):
                with self.assertRaises(ValueError):
                    z.build_heatmap_legend(thresholds)


class TestFormatHeatmapLegend(unittest.TestCase):
    """Testy tekstowego formatowania legendy."""

    def setUp(self):
        self.thresholds = np.array([1.0, 2.0, 3.0, 4.0])
        self.output = z.format_heatmap_legend(self.thresholds)

    def test_01_return_type_and_title(self):
        self.assertIsInstance(self.output, str)
        self.assertTrue(
            self.output.startswith("LEGENDA HEATMAPY")
        )

    def test_02_all_symbols(self):
        for symbol in ("·", "░", "▒", "▓", "█"):
            with self.subTest(symbol=symbol):
                self.assertIn(symbol, self.output)

    def test_03_exact_intervals(self):
        intervals = (
            "[0.000000, 1.000000]",
            "(1.000000, 2.000000]",
            "(2.000000, 3.000000]",
            "(3.000000, 4.000000]",
            "(4.000000, +inf)",
        )

        for interval in intervals:
            with self.subTest(interval=interval):
                self.assertIn(interval, self.output)

    def test_04_explanatory_notes(self):
        self.assertIn(
            "Mniejsza odleglosc oznacza wieksze podobienstwo.",
            self.output,
        )

        self.assertIn(
            "Diagonala heatmapy zawsze zawiera symbol ·.",
            self.output,
        )

        self.assertIn(
            "Kwantyle obliczono bez diagonali",
            self.output,
        )

        self.assertFalse(self.output.endswith("\n"))

    def test_05_rounding_and_invalid_input(self):
        output = z.format_heatmap_legend(
            np.array([0.123456789, 1.0, 2.0, 3.0])
        )

        self.assertIn("0.123457", output)

        with self.assertRaises(ValueError):
            z.format_heatmap_legend(np.array([1.0]))


class TestPrintHeatmapLegend(unittest.TestCase):
    """Testy wyswietlania legendy."""

    def setUp(self):
        self.thresholds = np.array([1.0, 2.0, 3.0, 4.0])

    def test_01_return_none(self):
        with redirect_stdout(io.StringIO()):
            result = z.print_heatmap_legend(self.thresholds)

        self.assertIsNone(result)

    def test_02_exact_output(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            z.print_heatmap_legend(self.thresholds)

        self.assertEqual(
            buffer.getvalue(),
            z.format_heatmap_legend(self.thresholds) + "\n",
        )

    def test_03_invalid_input(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            with self.assertRaises(ValueError):
                z.print_heatmap_legend(np.array([1.0]))

        self.assertEqual(buffer.getvalue(), "")



# ============================================================
# KROK 7.9 - PREZENTACJA I ANALIZA ODLEGLOSCI
# ============================================================

import unittest
import io
from contextlib import redirect_stdout

import numpy as np
import zadanie10 as z


class TestSamplePresentationValidation(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

    def test_01_valid_sample(self):
        self.assertIsNone(
            z.validate_sample_presentation(
                self.X, self.y, self.indices
            )
        )

    def test_02_invalid_matrix_shape(self):
        with self.assertRaises(ValueError):
            z.validate_sample_presentation(
                self.X[:9], self.y, self.indices
            )

    def test_03_nonfinite_matrix(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                X = self.X.copy()
                X[0, 0] = value
                with self.assertRaises(ValueError):
                    z.validate_sample_presentation(
                        X, self.y, self.indices
                    )

    def test_04_invalid_label_type(self):
        for labels in (
            self.y.tolist(),
            self.y.astype(float),
            self.y.astype(bool),
        ):
            with self.subTest(labels=labels):
                with self.assertRaises(TypeError):
                    z.validate_sample_presentation(
                        self.X, labels, self.indices
                    )

    def test_05_invalid_label_shape(self):
        with self.assertRaises(ValueError):
            z.validate_sample_presentation(
                self.X, self.y[:9], self.indices
            )

    def test_06_invalid_label_range(self):
        for value in (-1, 3, 100):
            with self.subTest(value=value):
                labels = self.y.copy()
                labels[0] = value
                with self.assertRaises(ValueError):
                    z.validate_sample_presentation(
                        self.X, labels, self.indices
                    )

    def test_07_invalid_index_type(self):
        for indices in (
            self.indices.tolist(),
            self.indices.astype(float),
            self.indices.astype(bool),
        ):
            with self.subTest(indices=indices):
                with self.assertRaises(TypeError):
                    z.validate_sample_presentation(
                        self.X, self.y, indices
                    )

    def test_08_invalid_index_shape(self):
        with self.assertRaises(ValueError):
            z.validate_sample_presentation(
                self.X, self.y, self.indices[:9]
            )

    def test_09_invalid_index_range(self):
        for value in (-1, 150, 1000):
            with self.subTest(value=value):
                indices = self.indices.copy()
                indices[0] = value
                with self.assertRaises(ValueError):
                    z.validate_sample_presentation(
                        self.X, self.y, indices
                    )

    def test_10_duplicate_indices(self):
        indices = self.indices.copy()
        indices[0] = indices[1]

        with self.assertRaises(ValueError):
            z.validate_sample_presentation(
                self.X, self.y, indices
            )

    def test_11_no_mutation(self):
        X = self.X.copy()
        y = self.y.copy()
        indices = self.indices.copy()

        z.validate_sample_presentation(
            self.X, self.y, self.indices
        )

        np.testing.assert_array_equal(self.X, X)
        np.testing.assert_array_equal(self.y, y)
        np.testing.assert_array_equal(self.indices, indices)


class TestSampleClassStatisticsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        _, self.y, _ = z.sample_observations(X, y)

    def test_01_result_keys(self):
        result = z.sample_class_statistics(self.y)

        self.assertEqual(set(result), {
            "n_samples",
            "n_classes_present",
            "class_counts",
            "class_percentages",
            "all_classes_present",
        })

    def test_02_class_counts(self):
        result = z.sample_class_statistics(self.y)

        self.assertEqual(
            result["class_counts"],
            {"A": 3, "B": 3, "C": 4},
        )

    def test_03_class_percentages(self):
        result = z.sample_class_statistics(self.y)

        self.assertEqual(
            result["class_percentages"],
            {"A": 30.0, "B": 30.0, "C": 40.0},
        )

    def test_04_total_counts(self):
        result = z.sample_class_statistics(self.y)

        self.assertEqual(result["n_samples"], 10)
        self.assertEqual(
            sum(result["class_counts"].values()), 10
        )
        self.assertAlmostEqual(
            sum(result["class_percentages"].values()),
            100.0,
        )

    def test_05_all_classes_present(self):
        result = z.sample_class_statistics(self.y)

        self.assertEqual(result["n_classes_present"], 3)
        self.assertTrue(result["all_classes_present"])

    def test_06_one_class(self):
        for label, name in enumerate(("A", "B", "C")):
            with self.subTest(label=label):
                labels = np.full(10, label)
                result = z.sample_class_statistics(labels)

                self.assertEqual(
                    result["n_classes_present"], 1
                )
                self.assertEqual(
                    result["class_counts"][name], 10
                )
                self.assertEqual(
                    result["class_percentages"][name], 100.0
                )
                self.assertFalse(
                    result["all_classes_present"]
                )

    def test_07_two_classes(self):
        labels = np.array([0] * 4 + [1] * 6)

        result = z.sample_class_statistics(labels)

        self.assertEqual(result["n_classes_present"], 2)
        self.assertEqual(result["class_counts"]["C"], 0)
        self.assertFalse(result["all_classes_present"])

    def test_08_invalid_inputs(self):
        for labels in (
            self.y.tolist(),
            self.y.astype(float),
            self.y[:9],
            np.full(10, -1),
            np.full(10, 3),
        ):
            with self.subTest(labels=labels):
                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.sample_class_statistics(labels)


class TestFormatSampleObservationsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

        self.result = z.format_sample_observations(
            self.X, self.y, self.indices
        )

    def test_01_result_type(self):
        self.assertIsInstance(self.result, str)

    def test_02_title(self):
        self.assertTrue(
            self.result.startswith("WYLOSOWANE OBSERWACJE")
        )

    def test_03_feature_names(self):
        for name in (
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
        ):
            with self.subTest(name=name):
                self.assertIn(name, self.result)

    def test_04_exact_observation_rows(self):
        rows = self.result.splitlines()[4:14]

        self.assertEqual(len(rows), 10)

        for i, row in enumerate(rows):
            with self.subTest(position=i):
                expected = [
                    str(i + 1),
                    str(int(self.indices[i])),
                    ("A", "B", "C")[self.y[i]],
                    *[
                        f"{float(value):.4f}"
                        for value in self.X[i]
                    ],
                ]

                self.assertEqual(row.split(), expected)

    def test_05_sample_information(self):
        for text in (
            "Liczba obserwacji: 10",
            "Liczba cech: 4",
            "Seed losowania: 42",
            "Losowanie bez zwracania.",
        ):
            self.assertIn(text, self.result)

    def test_06_class_distribution(self):
        self.assertIn("ROZKLAD KLAS:", self.result)
        self.assertIn("30.00%", self.result)
        self.assertIn("40.00%", self.result)
        self.assertIn(
            "Wszystkie klasy obecne: TAK", self.result
        )

    def test_07_missing_classes(self):
        result = z.format_sample_observations(
            self.X,
            np.zeros(10, dtype=int),
            self.indices,
        )

        self.assertIn(
            "Wszystkie klasy obecne: NIE", result
        )

    def test_08_invalid_input(self):
        with self.assertRaises(ValueError):
            z.format_sample_observations(
                self.X[:9], self.y, self.indices
            )


class TestPrintSampleObservationsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

    def test_01_return_none(self):
        with redirect_stdout(io.StringIO()):
            result = z.print_sample_observations(
                self.X, self.y, self.indices
            )

        self.assertIsNone(result)

    def test_02_exact_output(self):
        output = io.StringIO()

        with redirect_stdout(output):
            z.print_sample_observations(
                self.X, self.y, self.indices
            )

        expected = z.format_sample_observations(
            self.X, self.y, self.indices
        ) + "\n"

        self.assertEqual(output.getvalue(), expected)

    def test_03_invalid_input(self):
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                z.print_sample_observations(
                    self.X, self.y[:9], self.indices
                )


class TestRankDistancePairsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(self.X)

        self.reference = np.linalg.norm(
            self.X[:, None, :] - self.X[None, :, :],
            axis=2,
        )

        self.pairs = z.rank_distance_pairs(
            self.D, self.indices, self.y
        )

    def test_01_pair_count(self):
        self.assertEqual(len(self.pairs), 45)

    def test_02_dictionary_keys(self):
        expected = {
            "position_a", "position_b",
            "index_a", "index_b",
            "class_a", "class_b",
            "distance", "same_class",
        }

        for pair in self.pairs:
            self.assertEqual(set(pair), expected)

    def test_03_unique_positions(self):
        positions = {
            (p["position_a"], p["position_b"])
            for p in self.pairs
        }

        expected = {
            (i, j)
            for i in range(10)
            for j in range(i + 1, 10)
        }

        self.assertEqual(positions, expected)

    def test_04_sorted_distances(self):
        distances = [
            p["distance"] for p in self.pairs
        ]

        self.assertEqual(distances, sorted(distances))

    def test_05_independent_reference(self):
        expected = sorted(
            (float(self.reference[i, j]), i, j)
            for i in range(10)
            for j in range(i + 1, 10)
        )

        for actual, (distance, i, j) in zip(
            self.pairs, expected
        ):
            self.assertEqual(actual["position_a"], i)
            self.assertEqual(actual["position_b"], j)
            self.assertAlmostEqual(
                actual["distance"], distance, places=10
            )

    def test_06_index_mapping(self):
        for pair in self.pairs:
            i = pair["position_a"]
            j = pair["position_b"]

            self.assertEqual(
                pair["index_a"], int(self.indices[i])
            )
            self.assertEqual(
                pair["index_b"], int(self.indices[j])
            )

    def test_07_class_mapping(self):
        for pair in self.pairs:
            i = pair["position_a"]
            j = pair["position_b"]

            self.assertEqual(
                pair["class_a"], ("A", "B", "C")[self.y[i]]
            )
            self.assertEqual(
                pair["class_b"], ("A", "B", "C")[self.y[j]]
            )

    def test_08_same_class_flags(self):
        for pair in self.pairs:
            self.assertEqual(
                pair["same_class"],
                pair["class_a"] == pair["class_b"],
            )

        self.assertEqual(
            sum(p["same_class"] for p in self.pairs), 12
        )

    def test_09_equal_distances(self):
        D = np.zeros((10, 10))

        pairs = z.rank_distance_pairs(
            D, self.indices, self.y
        )

        self.assertEqual(
            [
                (p["position_a"], p["position_b"])
                for p in pairs
            ],
            [
                (i, j)
                for i in range(10)
                for j in range(i + 1, 10)
            ],
        )

    def test_10_invalid_matrix(self):
        with self.assertRaises(ValueError):
            z.rank_distance_pairs(
                self.D[:9, :9], self.indices, self.y
            )

    def test_11_invalid_metadata(self):
        with self.assertRaises(ValueError):
            z.rank_distance_pairs(
                self.D, self.indices[:9], self.y
            )

    def test_12_no_mutation(self):
        D = self.D.copy()
        indices = self.indices.copy()
        y = self.y.copy()

        z.rank_distance_pairs(
            self.D, self.indices, self.y
        )

        np.testing.assert_array_equal(self.D, D)
        np.testing.assert_array_equal(self.indices, indices)
        np.testing.assert_array_equal(self.y, y)


class TestExtremePairsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(self.X)

        self.result = z.find_extreme_pairs(
            self.D, self.indices, self.y
        )

    def test_01_result_keys(self):
        self.assertEqual(set(self.result), {
            "nearest", "farthest",
            "n_pairs", "distance_range",
        })

    def test_02_nearest_pair(self):
        pair = self.result["nearest"]

        self.assertEqual(
            (pair["index_a"], pair["index_b"]),
            (63, 62),
        )

        self.assertAlmostEqual(
            pair["distance"], 0.4343175788786865,
            places=10,
        )

    def test_03_farthest_pair(self):
        pair = self.result["farthest"]

        self.assertEqual(
            (pair["index_a"], pair["index_b"]),
            (109, 14),
        )

        self.assertAlmostEqual(
            pair["distance"], 4.93293482086424,
            places=10,
        )

    def test_04_class_relationships(self):
        self.assertTrue(
            self.result["nearest"]["same_class"]
        )
        self.assertFalse(
            self.result["farthest"]["same_class"]
        )

    def test_05_pair_count_and_range(self):
        self.assertEqual(self.result["n_pairs"], 45)

        self.assertAlmostEqual(
            self.result["distance_range"],
            4.4986172419855535,
            places=10,
        )

    def test_06_equal_distances(self):
        result = z.find_extreme_pairs(
            np.zeros((10, 10)),
            self.indices,
            self.y,
        )

        self.assertEqual(result["distance_range"], 0.0)
        self.assertEqual(result["nearest"]["distance"], 0.0)
        self.assertEqual(result["farthest"]["distance"], 0.0)

    def test_07_invalid_matrix(self):
        with self.assertRaises(ValueError):
            z.find_extreme_pairs(
                np.zeros((9, 9)), self.indices, self.y
            )


class TestNearestNeighborsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(self.X)

        self.reference = np.linalg.norm(
            self.X[:, None, :] - self.X[None, :, :],
            axis=2,
        )

    def test_01_result_keys(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y
        )

        self.assertEqual(
            set(result), set(self.indices.tolist())
        )

    def test_02_default_k(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y
        )

        self.assertTrue(
            all(len(items) == 3 for items in result.values())
        )

    def test_03_all_valid_k(self):
        for k in range(1, 10):
            with self.subTest(k=k):
                result = z.find_nearest_neighbors(
                    self.D, self.indices, self.y, k=k
                )

                self.assertTrue(
                    all(
                        len(items) == k
                        for items in result.values()
                    )
                )

    def test_04_independent_neighbor_reference(self):
        for k in range(1, 10):
            result = z.find_nearest_neighbors(
                self.D, self.indices, self.y, k=k
            )

            for i in range(10):
                with self.subTest(k=k, position=i):
                    expected = sorted(
                        (
                            float(self.reference[i, j]),
                            int(self.indices[j]),
                        )
                        for j in range(10)
                        if j != i
                    )[:k]

                    actual = result[int(self.indices[i])]

                    self.assertEqual(
                        [item["index"] for item in actual],
                        [index for _, index in expected],
                    )

                    np.testing.assert_allclose(
                        [item["distance"] for item in actual],
                        [distance for distance, _ in expected],
                        atol=1e-10,
                        rtol=1e-9,
                    )

    def test_05_exclusion_of_self(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y, k=9
        )

        for index, items in result.items():
            neighbor_indices = [
                item["index"] for item in items
            ]

            self.assertNotIn(index, neighbor_indices)
            self.assertEqual(len(set(neighbor_indices)), 9)

    def test_06_neighbor_dictionary_keys(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y, k=9
        )

        for items in result.values():
            for item in items:
                self.assertEqual(set(item), {
                    "rank", "position", "index",
                    "class", "distance", "same_class",
                })

    def test_07_rank_order(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y, k=9
        )

        for items in result.values():
            self.assertEqual(
                [item["rank"] for item in items],
                list(range(1, 10)),
            )

    def test_08_metadata_mapping(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y, k=9
        )

        for i, index in enumerate(self.indices):
            for item in result[int(index)]:
                j = item["position"]

                self.assertEqual(
                    item["index"], int(self.indices[j])
                )

                self.assertEqual(
                    item["class"],
                    ("A", "B", "C")[self.y[j]],
                )

                self.assertEqual(
                    item["same_class"],
                    bool(self.y[i] == self.y[j]),
                )

    def test_09_tie_breaking(self):
        result = z.find_nearest_neighbors(
            np.zeros((10, 10)),
            self.indices,
            self.y,
            k=9,
        )

        for index, items in result.items():
            expected = sorted(
                int(value)
                for value in self.indices
                if value != index
            )

            self.assertEqual(
                [item["index"] for item in items],
                expected,
            )

    def test_10_numpy_integer_k(self):
        result = z.find_nearest_neighbors(
            self.D, self.indices, self.y, k=np.int64(3)
        )

        self.assertTrue(
            all(len(items) == 3 for items in result.values())
        )

    def test_11_invalid_k_types(self):
        for k in (True, np.bool_(False), 3.0, "3", None):
            with self.subTest(k=k):
                with self.assertRaises(TypeError):
                    z.find_nearest_neighbors(
                        self.D, self.indices, self.y, k=k
                    )

    def test_12_invalid_k_range(self):
        for k in (-10, -1, 0, 10, 100):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    z.find_nearest_neighbors(
                        self.D, self.indices, self.y, k=k
                    )

    def test_13_invalid_matrix(self):
        with self.assertRaises(ValueError):
            z.find_nearest_neighbors(
                np.zeros((9, 9)), self.indices, self.y
            )

    def test_14_invalid_metadata(self):
        with self.assertRaises(ValueError):
            z.find_nearest_neighbors(
                self.D, self.indices, self.y[:9]
            )

    def test_15_no_mutation(self):
        D = self.D.copy()
        indices = self.indices.copy()
        y = self.y.copy()

        z.find_nearest_neighbors(
            self.D, self.indices, self.y
        )

        np.testing.assert_array_equal(self.D, D)
        np.testing.assert_array_equal(self.indices, indices)
        np.testing.assert_array_equal(self.y, y)


class TestClassDistanceStatisticsStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(self.X)

        self.result = z.class_distance_statistics(
            self.D, self.indices, self.y
        )

    def test_01_result_keys(self):
        self.assertEqual(set(self.result), {
            "within_class",
            "between_classes",
            "n_pairs",
            "within_mean_smaller",
        })

    def test_02_pair_counts(self):
        self.assertEqual(self.result["n_pairs"], 45)
        self.assertEqual(
            self.result["within_class"]["count"], 12
        )
        self.assertEqual(
            self.result["between_classes"]["count"], 33
        )

    def test_03_independent_statistics(self):
        reference = np.linalg.norm(
            self.X[:, None, :] - self.X[None, :, :],
            axis=2,
        )

        for key, same_class in (
            ("within_class", True),
            ("between_classes", False),
        ):
            values = np.array([
                reference[i, j]
                for i in range(10)
                for j in range(i + 1, 10)
                if bool(self.y[i] == self.y[j]) == same_class
            ])

            expected = {
                "minimum": np.min(values),
                "maximum": np.max(values),
                "mean": np.mean(values),
                "median": np.median(values),
            }

            for name, value in expected.items():
                with self.subTest(group=key, statistic=name):
                    self.assertAlmostEqual(
                        self.result[key][name],
                        float(value),
                        places=10,
                    )

    def test_04_mean_relationship(self):
        self.assertTrue(
            self.result["within_mean_smaller"]
        )

    def test_05_single_class(self):
        result = z.class_distance_statistics(
            self.D,
            self.indices,
            np.zeros(10, dtype=int),
        )

        self.assertEqual(
            result["within_class"]["count"], 45
        )
        self.assertEqual(
            result["between_classes"]["count"], 0
        )

        for name in ("minimum", "maximum", "mean", "median"):
            self.assertIsNone(
                result["between_classes"][name]
            )

        self.assertIsNone(result["within_mean_smaller"])

    def test_06_equal_distances(self):
        result = z.class_distance_statistics(
            np.zeros((10, 10)),
            self.indices,
            self.y,
        )

        self.assertEqual(result["within_class"]["mean"], 0.0)
        self.assertEqual(result["between_classes"]["mean"], 0.0)
        self.assertFalse(result["within_mean_smaller"])

    def test_07_invalid_input(self):
        with self.assertRaises(ValueError):
            z.class_distance_statistics(
                self.D, self.indices[:9], self.y
            )


class TestPrintDistanceAnalysisStep79(unittest.TestCase):

    def setUp(self):
        X, y, _, _ = z.generate_dataset()
        self.X, self.y, self.indices = z.sample_observations(X, y)

        self.D = z.compute_sample_distance_matrix(self.X)

    def capture(self, k=3, labels=None):
        output = io.StringIO()

        if labels is None:
            labels = self.y

        with redirect_stdout(output):
            result = z.print_distance_analysis(
                self.D, self.indices, labels, k=k
            )

        return result, output.getvalue()

    def test_01_return_none(self):
        result, _ = self.capture()
        self.assertIsNone(result)

    def test_02_required_sections(self):
        _, output = self.capture()

        for text in (
            "ANALIZA ODLEGLOSCI",
            "NAJBLIZSZA PARA",
            "NAJDALSZA PARA",
            "3 NAJBLIZSZYCH SASIADOW",
            "ODLEGLOSCI WEWNATRZ KLAS I MIEDZY KLASAMI",
        ):
            self.assertIn(text, output)

    def test_03_extreme_pair_output(self):
        _, output = self.capture()

        self.assertIn("Obserwacje: 63 i 62", output)
        self.assertIn("Obserwacje: 109 i 14", output)
        self.assertIn("Liczba unikalnych par: 45", output)

    def test_04_all_observations_present(self):
        _, output = self.capture()

        for i, index in enumerate(self.indices):
            name = ("A", "B", "C")[self.y[i]]

            self.assertIn(
                f"{int(index):>3} ({name}):",
                output,
            )

    def test_05_variable_k(self):
        for k in (1, 3, 5, 9):
            with self.subTest(k=k):
                _, output = self.capture(k=k)

                self.assertIn(
                    f"{k} NAJBLIZSZYCH SASIADOW",
                    output,
                )

    def test_06_missing_class_statistics(self):
        _, output = self.capture(
            labels=np.zeros(10, dtype=int)
        )

        self.assertIn("brak danych", output)
        self.assertIn("BRAK DANYCH", output)

    def test_07_invalid_k(self):
        with self.assertRaises(ValueError):
            self.capture(k=0)



# ============================================================
# KROK 7.10 - TESTY KONCOWE I INTEGRACYJNE
# ============================================================

import io
import sys
import subprocess
import unittest

from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

import numpy as np
import zadanie10 as z


class TestStatisticsSectionStep710(unittest.TestCase):

    def capture(self, statistics):
        output = io.StringIO()

        with redirect_stdout(output):
            result = z.print_statistics_section(
                "TEST STATYSTYK",
                statistics,
            )

        return result, output.getvalue()

    def parse(self, statistics):
        _, output = self.capture(statistics)

        return {
            line.split(":", 1)[0].strip():
            line.split(":", 1)[1].strip()
            for line in output.splitlines()
            if ":" in line
        }

    def test_01_return_none_and_title(self):
        result, output = self.capture({"count": 10})

        self.assertIsNone(result)
        self.assertIn("TEST STATYSTYK", output)

    def test_02_boolean_formatting(self):
        result = self.parse({
            "a": True,
            "b": False,
            "c": np.bool_(True),
            "d": np.bool_(False),
        })

        self.assertEqual(result, {
            "a": "TAK",
            "b": "NIE",
            "c": "TAK",
            "d": "NIE",
        })

    def test_03_float_formatting(self):
        result = self.parse({
            "a": 1.23456789012345,
            "b": np.float64(2.34567890123456),
        })

        self.assertEqual(result, {
            "a": "1.23456789012",
            "b": "2.34567890123",
        })

    def test_04_none_formatting(self):
        self.assertEqual(
            self.parse({"value": None}),
            {"value": "brak danych"},
        )

    def test_05_other_value_types(self):
        result = self.parse({
            "integer": 150,
            "text": "NumPy",
            "tuple": (10, 10),
            "dictionary": {"A": 3},
        })

        self.assertEqual(result, {
            "integer": "150",
            "text": "NumPy",
            "tuple": "(10, 10)",
            "dictionary": "{'A': 3}",
        })

    def test_06_empty_statistics(self):
        result, output = self.capture({})

        self.assertIsNone(result)
        self.assertIn("TEST STATYSTYK", output)
        self.assertEqual(self.parse({}), {})

    def test_07_order_and_no_mutation(self):
        statistics = {
            "z": 10,
            "a": True,
            "m": None,
        }

        original = statistics.copy()
        result = self.parse(statistics)

        self.assertEqual(list(result), list(statistics))
        self.assertEqual(statistics, original)


class TestFinalVerificationStep710(unittest.TestCase):

    def capture(self, checks):
        output = io.StringIO()

        with redirect_stdout(output):
            result = z.print_final_verification(checks)

        return result, output.getvalue()

    def test_01_all_pass(self):
        result, output = self.capture({
            "A": True,
            "B": np.bool_(True),
            "C": True,
        })

        self.assertIs(result, True)
        self.assertIn("WYNIK: 3/3", output)
        self.assertIn("STATUS KONCOWY: PASS", output)
        self.assertIn("100.00%", output)

    def test_02_mixed_results(self):
        result, output = self.capture({
            "A": True,
            "B": False,
            "C": np.bool_(True),
            "D": np.bool_(False),
        })

        self.assertIs(result, False)
        self.assertIn("WYNIK: 2/4", output)
        self.assertIn("50.00%", output)
        self.assertIn("Nieudane kontrole: 2", output)
        self.assertIn("STATUS KONCOWY: FAIL", output)

    def test_03_all_failed(self):
        result, output = self.capture({
            "A": False,
            "B": False,
        })

        self.assertIs(result, False)
        self.assertIn("WYNIK: 0/2", output)
        self.assertIn("0.00%", output)
        self.assertIn("Nieudane kontrole: 2", output)

    def test_04_numbering_and_order(self):
        _, output = self.capture({
            "Kontrola A": True,
            "Kontrola B": False,
            "Kontrola C": True,
        })

        positions = [
            output.index(f"{i:02d}. Kontrola {name}")
            for i, name in enumerate("ABC", start=1)
        ]

        self.assertEqual(positions, sorted(positions))

    def test_05_invalid_container_types(self):
        for value in (None, [], (), "PASS", 1):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    self.capture(value)

    def test_06_empty_dictionary(self):
        with self.assertRaises(ValueError):
            self.capture({})

    def test_07_invalid_names(self):
        for name in ("", "   ", 1, None):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.capture({name: True})

    def test_08_invalid_values(self):
        for value in (
            1, 1.0, "PASS", None, [True],
            np.array([True]),
        ):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    self.capture({"A": value})

    def test_09_no_mutation(self):
        checks = {"A": True, "B": False}
        original = checks.copy()

        self.capture(checks)

        self.assertEqual(checks, original)


class TestMainIntegrationStep710(unittest.TestCase):

    def capture_main(self):
        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = z.main()

        return code, stdout.getvalue(), stderr.getvalue()

    def test_01_success_exit_code(self):
        code, _, _ = self.capture_main()

        self.assertIs(type(code), int)
        self.assertEqual(code, 0)

    def test_02_success_report(self):
        _, output, _ = self.capture_main()

        for text in (
            "WYNIK: 50/50",
            "Skutecznosc kontroli: 100.00%",
            "STATUS KONCOWY: PASS",
            "ZADANIE 10 - WYKONANE POPRAWNIE",
        ):
            self.assertIn(text, output)

    def test_03_no_stderr(self):
        _, _, errors = self.capture_main()

        self.assertEqual(errors, "")

    def test_04_reproducibility(self):
        first = self.capture_main()
        second = self.capture_main()

        self.assertEqual(first, second)

    def test_05_all_original_checks_pass(self):
        real = z.print_final_verification

        with patch.object(
            z,
            "print_final_verification",
            wraps=real,
        ) as mocked:

            code, _, _ = self.capture_main()

        mocked.assert_called_once()

        checks = mocked.call_args.args[0]

        self.assertEqual(code, 0)
        self.assertEqual(len(checks), 50)
        self.assertTrue(all(checks.values()))

    def test_06_simulated_failure(self):
        real = z.print_final_verification

        def force_failure(checks):
            modified = dict(checks)
            modified[next(iter(modified))] = False

            return real(modified)

        with patch.object(
            z,
            "print_final_verification",
            side_effect=force_failure,
        ) as mocked:

            code, output, _ = self.capture_main()

        mocked.assert_called_once()

        self.assertEqual(code, 1)
        self.assertIs(type(code), int)
        self.assertIn("WYNIK: 49/50", output)
        self.assertIn("98.00%", output)
        self.assertIn("Nieudane kontrole: 1", output)
        self.assertIn("STATUS KONCOWY: FAIL", output)
        self.assertIn(
            "ZADANIE 10 - WERYFIKACJA NIEUDANA",
            output,
        )
        self.assertNotIn(
            "ZADANIE 10 - WYKONANE POPRAWNIE",
            output,
        )
        self.assertIs(z.print_final_verification, real)

    def test_07_standalone_execution(self):
        path = Path(z.__file__).resolve()

        process = subprocess.run(
            [sys.executable, "-W", "error", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            cwd=path.parent,
        )

        self.assertEqual(process.returncode, 0)
        self.assertEqual(process.stderr, "")
        self.assertIn(
            "ZADANIE 10 - WYKONANE POPRAWNIE",
            process.stdout,
        )

    def test_08_cli_matches_main(self):
        path = Path(z.__file__).resolve()

        process = subprocess.run(
            [sys.executable, "-W", "error", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            cwd=path.parent,
        )

        code, output, errors = self.capture_main()

        self.assertEqual(process.returncode, code)
        self.assertEqual(process.stdout, output)
        self.assertEqual(process.stderr, errors)

    def test_09_silent_import(self):
        path = Path(z.__file__).resolve()

        process = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-c",
                "import zadanie10",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            cwd=path.parent,
        )

        self.assertEqual(process.returncode, 0)
        self.assertEqual(process.stdout, "")
        self.assertEqual(process.stderr, "")


class TestIndependentPipelineStep710(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        centers = (
            (5.0, 3.4, 1.5, 0.2),
            (5.9, 2.8, 4.3, 1.3),
            (6.6, 3.0, 5.6, 2.0),
        )

        stds = (0.35, 0.35, 0.45, 0.25)

        self.X_reference = np.vstack([
            rng.normal(center, stds, size=(50, 4))
            for center in centers
        ])

        self.y_reference = np.repeat(np.arange(3), 50)

        self.indices_reference = (
            np.random.default_rng(42).choice(
                150, size=10, replace=False
            )
        )

        self.X, self.y, _, _ = z.generate_dataset()

        self.Xs, self.ys, self.indices = (
            z.sample_observations(self.X, self.y)
        )

        self.D = z.compute_sample_distance_matrix(self.Xs)

        self.D_reference = np.zeros((10, 10))

        Xs_reference = self.X_reference[
            self.indices_reference
        ]

        for i in range(10):
            for j in range(10):
                self.D_reference[i, j] = np.sqrt(
                    sum(
                        float(
                            Xs_reference[i, k]
                            - Xs_reference[j, k]
                        ) ** 2
                        for k in range(4)
                    )
                )

        self.unique_reference = np.array([
            self.D_reference[i, j]
            for i in range(10)
            for j in range(i + 1, 10)
        ])

        self.thresholds_reference = np.quantile(
            self.unique_reference,
            [0.2, 0.4, 0.6, 0.8],
            method="linear",
        )

        self.result = z.build_distance_heatmap(self.D)

    def test_01_independent_dataset(self):
        np.testing.assert_array_equal(
            self.X, self.X_reference
        )

        np.testing.assert_array_equal(
            self.y, self.y_reference
        )

    def test_02_independent_sampling(self):
        np.testing.assert_array_equal(
            self.indices,
            self.indices_reference,
        )

        np.testing.assert_array_equal(
            self.Xs,
            self.X_reference[self.indices_reference],
        )

        np.testing.assert_array_equal(
            self.ys,
            self.y_reference[self.indices_reference],
        )

    def test_03_independent_distance_matrix(self):
        mask = ~np.eye(10, dtype=bool)

        np.testing.assert_allclose(
            self.D[mask],
            self.D_reference[mask],
            atol=1e-10,
            rtol=1e-9,
        )

        np.testing.assert_allclose(
            np.diag(self.D),
            0.0,
            atol=1e-6,
            rtol=0,
        )

        np.testing.assert_array_equal(
            z.round_distance_matrix(self.D),
            np.round(self.D_reference, 2),
        )

    def test_04_independent_quantiles(self):
        np.testing.assert_allclose(
            self.result["unique_distances"],
            self.unique_reference,
            atol=1e-10,
            rtol=1e-9,
        )

        np.testing.assert_allclose(
            self.result["thresholds"],
            self.thresholds_reference,
            atol=1e-10,
            rtol=1e-9,
        )

    def test_05_independent_heatmap_and_legend(self):
        symbols = ("·", "░", "▒", "▓", "█")

        levels = np.zeros((10, 10), dtype=int)

        for i in range(10):
            for j in range(10):
                if i != j:
                    levels[i, j] = sum(
                        self.D_reference[i, j] > q
                        for q in self.thresholds_reference
                    )

        heatmap = np.array([
            [symbols[level] for level in row]
            for row in levels
        ])

        np.testing.assert_array_equal(
            self.result["levels"], levels
        )

        np.testing.assert_array_equal(
            self.result["heatmap"], heatmap
        )

        legend = z.build_heatmap_legend(
            self.result["thresholds"]
        )

        self.assertEqual(len(legend), 5)

        self.assertEqual(
            tuple(item["symbol"] for item in legend),
            symbols,
        )

        self.assertEqual(legend[0]["lower"], 0.0)
        self.assertTrue(np.isposinf(legend[-1]["upper"]))

        np.testing.assert_allclose(
            [item["upper"] for item in legend[:4]],
            self.thresholds_reference,
            atol=1e-10,
            rtol=1e-9,
        )

        self.assertTrue(
            self.result["diagnostics"]["all_passed"]
        )
