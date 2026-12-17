"""
Lekcja 15 - Algebra liniowa w praktyce Data Science.

Zadanie 11 - Macierz kowariancji i korelacji.

Testy jednostkowe i integracyjne programu zadanie11.py.
"""

import ast
import hashlib
import io
import subprocess
import sys
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import zadanie11 as z


# ============================================================
# KONFIGURACJA TESTOW
# ============================================================

PROGRAM_PATH = Path(__file__).with_name("zadanie11.py")

EXPECTED_FEATURE_NAMES = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)

EXPECTED_TARGET_NAMES = ("A", "B", "C")

EXPECTED_COVARIANCE = np.array([
    [0.569072027616, -0.105686634499,
     1.104591634838, 0.501855217188],

    [-0.105686634499, 0.176167731698,
     -0.317584823739, -0.126906192884],

    [1.104591634838, -0.317584823739,
     3.004023685650, 1.255777273342],

    [0.501855217188, -0.126906192884,
     1.255777273342, 0.597161747959],
], dtype=np.float64)

EXPECTED_CORRELATION = np.array([
    [1.0, -0.333789958714,
     0.844824411228, 0.860892320433],

    [-0.333789958714, 1.0,
     -0.436560947447, -0.391267381742],

    [0.844824411228, -0.436560947447,
     1.0, 0.937594287120],

    [0.860892320433, -0.391267381742,
     0.937594287120, 1.0],
], dtype=np.float64)

EXPECTED_STRONGEST_INDICES = (2, 3)

EXPECTED_STRONGEST_CORRELATION = 0.937594287120

REFERENCE_ATOL = 1e-11


# ============================================================
# 1. TESTY KONFIGURACJI PROGRAMU
# ============================================================

class TestProgramConfiguration(unittest.TestCase):

    def test_01_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_02_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 11)

    def test_03_task_title(self):
        self.assertEqual(
            z.TASK_TITLE,
            "Macierz kowariancji i korelacji",
        )

    def test_04_task_difficulty(self):
        self.assertEqual(z.TASK_DIFFICULTY, "Sredni")

    def test_05_random_seed(self):
        self.assertEqual(z.RANDOM_SEED, 42)

    def test_06_number_of_classes(self):
        self.assertEqual(z.N_CLASSES, 3)

    def test_07_samples_per_class(self):
        self.assertEqual(z.N_PER_CLASS, 50)

    def test_08_number_of_features(self):
        self.assertEqual(z.N_FEATURES, 4)

    def test_09_number_of_samples(self):
        self.assertEqual(z.N_SAMPLES, 150)

    def test_10_sample_count_formula(self):
        self.assertEqual(
            z.N_SAMPLES,
            z.N_CLASSES * z.N_PER_CLASS,
        )

    def test_11_data_dtype(self):
        self.assertEqual(z.DATA_DTYPE, np.float64)

    def test_12_dataset_shape(self):
        self.assertEqual(z.DATASET_SHAPE, (150, 4))

    def test_13_labels_shape(self):
        self.assertEqual(z.LABELS_SHAPE, (150,))

    def test_14_feature_names(self):
        self.assertEqual(
            z.FEATURE_NAMES,
            EXPECTED_FEATURE_NAMES,
        )

    def test_15_target_names(self):
        self.assertEqual(
            z.TARGET_NAMES,
            EXPECTED_TARGET_NAMES,
        )

    def test_16_unique_feature_names(self):
        self.assertEqual(
            len(set(z.FEATURE_NAMES)),
            z.N_FEATURES,
        )

    def test_17_unique_target_names(self):
        self.assertEqual(
            len(set(z.TARGET_NAMES)),
            z.N_CLASSES,
        )

    def test_18_rowvar(self):
        self.assertIs(z.ROWVAR, False)

    def test_19_covariance_ddof(self):
        self.assertEqual(z.COVARIANCE_DDOF, 1)

    def test_20_covariance_shape(self):
        self.assertEqual(
            z.COVARIANCE_MATRIX_SHAPE,
            (4, 4),
        )

    def test_21_correlation_shape(self):
        self.assertEqual(
            z.CORRELATION_MATRIX_SHAPE,
            (4, 4),
        )

    def test_22_correlation_method(self):
        self.assertEqual(
            z.CORRELATION_METHOD,
            "Pearson",
        )

    def test_23_correlation_minimum(self):
        self.assertEqual(z.CORRELATION_MIN, -1.0)

    def test_24_correlation_maximum(self):
        self.assertEqual(z.CORRELATION_MAX, 1.0)

    def test_25_matrix_elements(self):
        self.assertEqual(z.N_MATRIX_ELEMENTS, 16)

    def test_26_diagonal_elements(self):
        self.assertEqual(z.N_DIAGONAL_ELEMENTS, 4)

    def test_27_off_diagonal_elements(self):
        self.assertEqual(
            z.N_OFF_DIAGONAL_ELEMENTS,
            12,
        )

    def test_28_unique_pairs(self):
        self.assertEqual(z.N_UNIQUE_PAIRS, 6)

    def test_29_preview_size(self):
        self.assertEqual(z.PAIR_PREVIEW_SIZE, 10)

    def test_30_decimal_places(self):
        self.assertEqual(z.DECIMAL_PLACES, 6)


# ============================================================
# NIEZALEZNY GENERATOR REFERENCYJNY
# ============================================================

def reference_flowers(seed=42, n_per_class=50):

    rng = np.random.default_rng(seed)

    centers = [
        [5.0, 3.4, 1.5, 0.2],
        [5.9, 2.8, 4.3, 1.3],
        [6.6, 3.0, 5.6, 2.0],
    ]

    stds = [0.35, 0.35, 0.45, 0.25]

    parts = []
    labels = []

    for index, center in enumerate(centers):

        parts.append(
            rng.normal(
                loc=center,
                scale=stds,
                size=(n_per_class, 4),
            )
        )

        labels.append(
            np.full(
                n_per_class,
                index,
                dtype=np.int64,
            )
        )

    return (
        np.vstack(parts),
        np.concatenate(labels),
        list(EXPECTED_FEATURE_NAMES),
        list(EXPECTED_TARGET_NAMES),
    )


# ============================================================
# 2. TESTY WALIDACJI ZIARNA LOSOWEGO
# ============================================================

class TestSeedValidation(unittest.TestCase):

    def test_01_default_seed(self):
        self.assertEqual(z.validate_seed(42), 42)

    def test_02_zero_seed(self):
        self.assertEqual(z.validate_seed(0), 0)

    def test_03_positive_seed(self):
        self.assertEqual(z.validate_seed(123), 123)

    def test_04_numpy_int32(self):
        self.assertEqual(
            z.validate_seed(np.int32(42)), 42
        )

    def test_05_numpy_int64(self):
        self.assertEqual(
            z.validate_seed(np.int64(42)), 42
        )

    def test_06_result_type(self):
        self.assertIs(
            type(z.validate_seed(np.int64(42))),
            int,
        )

    def test_07_negative_seed(self):
        with self.assertRaises(ValueError):
            z.validate_seed(-1)

    def test_08_float_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(42.0)

    def test_09_boolean_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(True)

    def test_10_numpy_boolean_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(np.bool_(True))

    def test_11_string_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed("42")

    def test_12_none_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(None)


# ============================================================
# 3. TESTY LICZBY OBSERWACJI
# ============================================================

class TestSampleCountValidation(unittest.TestCase):

    def test_01_default_count(self):
        self.assertEqual(
            z.validate_sample_count(50), 50
        )

    def test_02_single_sample(self):
        self.assertEqual(
            z.validate_sample_count(1), 1
        )

    def test_03_large_count(self):
        self.assertEqual(
            z.validate_sample_count(1000), 1000
        )

    def test_04_numpy_int32(self):
        self.assertEqual(
            z.validate_sample_count(np.int32(50)), 50
        )

    def test_05_numpy_int64(self):
        self.assertEqual(
            z.validate_sample_count(np.int64(50)), 50
        )

    def test_06_result_type(self):
        self.assertIs(
            type(z.validate_sample_count(np.int64(50))),
            int,
        )

    def test_07_zero_count(self):
        with self.assertRaises(ValueError):
            z.validate_sample_count(0)

    def test_08_negative_count(self):
        with self.assertRaises(ValueError):
            z.validate_sample_count(-1)

    def test_09_float_count(self):
        with self.assertRaises(TypeError):
            z.validate_sample_count(50.0)

    def test_10_boolean_count(self):
        with self.assertRaises(TypeError):
            z.validate_sample_count(True)

    def test_11_string_count(self):
        with self.assertRaises(TypeError):
            z.validate_sample_count("50")

    def test_12_none_count(self):
        with self.assertRaises(TypeError):
            z.validate_sample_count(None)


# ============================================================
# 4. TESTY GENERATORA DATASETU
# ============================================================

class TestSyntheticFlowersGenerator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.make_synthetic_flowers()

        (
            cls.reference_X,
            cls.reference_y,
            cls.reference_features,
            cls.reference_targets,
        ) = reference_flowers()

    def test_01_return_tuple(self):
        result = z.make_synthetic_flowers()
        self.assertIsInstance(result, tuple)

    def test_02_return_four_elements(self):
        self.assertEqual(
            len(z.make_synthetic_flowers()), 4
        )

    def test_03_data_array(self):
        self.assertIsInstance(self.X, np.ndarray)

    def test_04_labels_array(self):
        self.assertIsInstance(self.y, np.ndarray)

    def test_05_data_shape(self):
        self.assertEqual(self.X.shape, (150, 4))

    def test_06_labels_shape(self):
        self.assertEqual(self.y.shape, (150,))

    def test_07_data_dtype(self):
        self.assertEqual(self.X.dtype, np.float64)

    def test_08_labels_dtype(self):
        self.assertEqual(self.y.dtype, np.int64)

    def test_09_feature_names(self):
        self.assertEqual(
            self.features,
            list(EXPECTED_FEATURE_NAMES),
        )

    def test_10_target_names(self):
        self.assertEqual(
            self.targets,
            list(EXPECTED_TARGET_NAMES),
        )

    def test_11_all_finite(self):
        self.assertTrue(
            np.all(np.isfinite(self.X))
        )

    def test_12_no_nan(self):
        self.assertFalse(
            np.any(np.isnan(self.X))
        )

    def test_13_no_infinity(self):
        self.assertFalse(
            np.any(np.isinf(self.X))
        )

    def test_14_unique_labels(self):
        np.testing.assert_array_equal(
            np.unique(self.y),
            [0, 1, 2],
        )

    def test_15_balanced_classes(self):
        np.testing.assert_array_equal(
            np.bincount(self.y),
            [50, 50, 50],
        )

    def test_16_label_order(self):
        np.testing.assert_array_equal(
            self.y,
            np.repeat([0, 1, 2], 50),
        )

    def test_17_exact_reference_data(self):
        np.testing.assert_array_equal(
            self.X,
            self.reference_X,
        )

    def test_18_exact_reference_labels(self):
        np.testing.assert_array_equal(
            self.y,
            self.reference_y,
        )

    def test_19_reference_feature_names(self):
        self.assertEqual(
            self.features,
            self.reference_features,
        )

    def test_20_reference_target_names(self):
        self.assertEqual(
            self.targets,
            self.reference_targets,
        )

    def test_21_reproducibility(self):
        X, y, _, _ = z.make_synthetic_flowers(42)

        np.testing.assert_array_equal(X, self.X)
        np.testing.assert_array_equal(y, self.y)

    def test_22_different_seed(self):
        X, _, _, _ = z.make_synthetic_flowers(43)

        self.assertFalse(
            np.array_equal(X, self.X)
        )

    def test_23_custom_sample_count(self):
        X, y, _, _ = z.make_synthetic_flowers(
            seed=42,
            n_per_class=10,
        )

        self.assertEqual(X.shape, (30, 4))
        self.assertEqual(y.shape, (30,))

    def test_24_custom_reference_dataset(self):

        X, y, _, _ = z.make_synthetic_flowers(
            seed=123,
            n_per_class=7,
        )

        ref_X, ref_y, _, _ = reference_flowers(
            seed=123,
            n_per_class=7,
        )

        np.testing.assert_array_equal(X, ref_X)
        np.testing.assert_array_equal(y, ref_y)

    def test_25_single_sample_per_class(self):
        X, y, _, _ = z.make_synthetic_flowers(
            n_per_class=1,
        )

        self.assertEqual(X.shape, (3, 4))

        np.testing.assert_array_equal(
            y,
            [0, 1, 2],
        )

    def test_26_independent_arrays(self):
        X, y, _, _ = z.make_synthetic_flowers()

        self.assertFalse(
            np.shares_memory(X, self.X)
        )

        self.assertFalse(
            np.shares_memory(y, self.y)
        )

    def test_27_invalid_seed(self):
        with self.assertRaises(ValueError):
            z.make_synthetic_flowers(seed=-1)

    def test_28_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            z.make_synthetic_flowers(
                n_per_class=0,
            )


# ============================================================
# 5. TESTY FUNKCJI GENERATE_DATASET
# ============================================================

class TestGenerateDataset(unittest.TestCase):

    def test_01_default_shape(self):
        X, y, _, _ = z.generate_dataset()

        self.assertEqual(X.shape, (150, 4))
        self.assertEqual(y.shape, (150,))

    def test_02_reference_data(self):
        X, y, _, _ = z.generate_dataset()

        ref_X, ref_y, _, _ = reference_flowers()

        np.testing.assert_array_equal(X, ref_X)
        np.testing.assert_array_equal(y, ref_y)

    def test_03_custom_seed(self):
        X, _, _, _ = z.generate_dataset(seed=123)

        ref_X, _, _, _ = reference_flowers(seed=123)

        np.testing.assert_array_equal(X, ref_X)

    def test_04_custom_sample_count(self):
        X, y, _, _ = z.generate_dataset(
            n_per_class=5,
        )

        self.assertEqual(X.shape, (15, 4))
        self.assertEqual(y.shape, (15,))

    def test_05_generator_called(self):

        with patch.object(
            z,
            "make_synthetic_flowers",
            wraps=z.make_synthetic_flowers,
        ) as mocked:

            z.generate_dataset()

        mocked.assert_called_once()

    def test_06_validation_called(self):

        with patch.object(
            z,
            "validate_generated_dataset",
            wraps=z.validate_generated_dataset,
        ) as mocked:

            z.generate_dataset()

        mocked.assert_called_once()

    def test_07_invalid_seed(self):
        with self.assertRaises(ValueError):
            z.generate_dataset(seed=-1)

    def test_08_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            z.generate_dataset(n_per_class=0)


# ============================================================
# 6. TESTY WALIDACJI WYGENEROWANEGO DATASETU
# ============================================================

class TestGeneratedDatasetValidation(unittest.TestCase):

    def setUp(self):

        (
            self.X,
            self.y,
            self.features,
            self.targets,
        ) = reference_flowers()

    def validate(self, X=None, y=None, features=None, targets=None):

        return z.validate_generated_dataset(
            self.X if X is None else X,
            self.y if y is None else y,
            self.features if features is None else features,
            self.targets if targets is None else targets,
        )

    def test_01_valid_dataset(self):
        self.assertIsNone(self.validate())

    def test_02_valid_tuple_names(self):

        self.assertIsNone(
            self.validate(
                features=tuple(self.features),
                targets=tuple(self.targets),
            )
        )

    def test_03_invalid_data_type(self):

        with self.assertRaises(TypeError):
            self.validate(X=self.X.tolist())

    def test_04_invalid_labels_type(self):

        with self.assertRaises(TypeError):
            self.validate(y=self.y.tolist())

    def test_05_invalid_number_of_rows(self):

        with self.assertRaises(ValueError):
            self.validate(X=self.X[:-1])

    def test_06_invalid_number_of_columns(self):

        with self.assertRaises(ValueError):
            self.validate(X=self.X[:, :3])

    def test_07_invalid_data_dimensions(self):

        with self.assertRaises(ValueError):
            self.validate(X=self.X.ravel())

    def test_08_invalid_labels_length(self):

        with self.assertRaises(ValueError):
            self.validate(y=self.y[:-1])

    def test_09_invalid_labels_dimensions(self):

        with self.assertRaises(ValueError):
            self.validate(y=self.y.reshape(-1, 1))

    def test_10_invalid_data_dtype(self):

        with self.assertRaises((TypeError, ValueError)):
            self.validate(X=self.X.astype(np.float32))

    def test_11_invalid_labels_dtype(self):

        with self.assertRaises((TypeError, ValueError)):
            self.validate(y=self.y.astype(np.float64))

    def test_12_nan_value(self):

        X = self.X.copy()
        X[0, 0] = np.nan

        with self.assertRaises(ValueError):
            self.validate(X=X)

    def test_13_positive_infinity(self):

        X = self.X.copy()
        X[0, 0] = np.inf

        with self.assertRaises(ValueError):
            self.validate(X=X)

    def test_14_negative_infinity(self):

        X = self.X.copy()
        X[0, 0] = -np.inf

        with self.assertRaises(ValueError):
            self.validate(X=X)

    def test_15_invalid_feature_names(self):

        features = self.features.copy()
        features[0] = "unknown_feature"

        with self.assertRaises(ValueError):
            self.validate(features=features)

    def test_16_invalid_feature_order(self):

        with self.assertRaises(ValueError):
            self.validate(features=self.features[::-1])

    def test_17_invalid_target_names(self):

        with self.assertRaises(ValueError):
            self.validate(targets=["A", "B", "D"])

    def test_18_invalid_target_order(self):

        with self.assertRaises(ValueError):
            self.validate(targets=self.targets[::-1])

    def test_19_negative_label(self):

        y = self.y.copy()
        y[0] = -1

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_20_label_above_range(self):

        y = self.y.copy()
        y[0] = 3

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_21_unbalanced_classes(self):

        y = self.y.copy()
        y[0] = 1

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_22_invalid_label_order(self):

        y = self.y.copy()
        y[0], y[50] = y[50], y[0]

        with self.assertRaises(ValueError):
            self.validate(y=y)

    def test_23_custom_sample_count(self):

        X, y, features, targets = reference_flowers(
            n_per_class=7,
        )

        self.assertIsNone(
            z.validate_generated_dataset(
                X,
                y,
                features,
                targets,
                n_per_class=7,
            )
        )

    def test_24_no_data_mutation(self):

        X_before = self.X.copy()
        y_before = self.y.copy()

        features_before = self.features.copy()
        targets_before = self.targets.copy()

        self.validate()

        np.testing.assert_array_equal(
            self.X,
            X_before,
        )

        np.testing.assert_array_equal(
            self.y,
            y_before,
        )

        self.assertEqual(
            self.features,
            features_before,
        )

        self.assertEqual(
            self.targets,
            targets_before,
        )


# ============================================================
# 7. TESTY STATYSTYK OPISOWYCH DATASETU
# ============================================================

class TestDatasetInformation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = reference_flowers()

        cls.info = z.dataset_info(
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        )

    def test_01_return_dictionary(self):
        self.assertIsInstance(self.info, dict)

    def test_02_dataset_shape(self):
        self.assertEqual(self.info["shape"], (150, 4))

    def test_03_dataset_dtype(self):

        self.assertEqual(
            str(self.info["dtype"]),
            "float64",
        )

    def test_04_number_of_samples(self):
        self.assertEqual(self.info["n_samples"], 150)

    def test_05_number_of_features(self):
        self.assertEqual(self.info["n_features"], 4)

    def test_06_number_of_classes(self):
        self.assertEqual(self.info["n_classes"], 3)

    def test_07_number_of_values(self):
        self.assertEqual(self.info["n_values"], 600)

    def test_08_feature_names(self):

        self.assertEqual(
            tuple(self.info["feature_names"]),
            EXPECTED_FEATURE_NAMES,
        )

    def test_09_target_names(self):

        self.assertEqual(
            tuple(self.info["target_names"]),
            EXPECTED_TARGET_NAMES,
        )

    def test_10_class_counts(self):

        np.testing.assert_array_equal(
            self.info["class_counts"],
            [50, 50, 50],
        )

    def test_11_class_percentages(self):

        np.testing.assert_allclose(
            self.info["class_percentages"],
            [100.0 / 3.0] * 3,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_12_means(self):

        np.testing.assert_allclose(
            self.info["means"],
            [
                5.820115975817,
                3.052874033083,
                3.796898768143,
                1.161517053076,
            ],
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_13_medians(self):

        np.testing.assert_allclose(
            self.info["medians"],
            np.median(self.X, axis=0),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_14_minimums(self):

        np.testing.assert_array_equal(
            self.info["minimums"],
            np.min(self.X, axis=0),
        )

    def test_15_maximums(self):

        np.testing.assert_array_equal(
            self.info["maximums"],
            np.max(self.X, axis=0),
        )

    def test_16_ranges(self):

        np.testing.assert_allclose(
            self.info["ranges"],
            np.ptp(self.X, axis=0),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_17_population_variances(self):

        np.testing.assert_allclose(
            self.info["population_variances"],
            np.var(self.X, axis=0, ddof=0),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_18_sample_variances(self):

        np.testing.assert_allclose(
            self.info["sample_variances"],
            np.diag(EXPECTED_COVARIANCE),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_19_population_standard_deviations(self):

        np.testing.assert_allclose(
            self.info["population_stds"],
            np.std(self.X, axis=0, ddof=0),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_20_sample_standard_deviations(self):

        np.testing.assert_allclose(
            self.info["sample_stds"],
            [
                0.754368628468,
                0.419723399036,
                1.733211956354,
                0.772762413656,
            ],
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_21_negative_values(self):

        self.assertEqual(
            self.info["n_negative_values"],
            12,
        )

    def test_22_positive_values(self):

        self.assertEqual(
            self.info["n_positive_values"],
            588,
        )

    def test_23_zero_values(self):

        self.assertEqual(
            self.info["n_zero_values"],
            0,
        )

    def test_24_nan_values(self):

        self.assertEqual(
            self.info["n_nan_values"],
            0,
        )

    def test_25_infinite_values(self):

        self.assertEqual(
            self.info["n_infinite_values"],
            0,
        )

    def test_26_all_finite(self):
        self.assertTrue(self.info["all_finite"])

    def test_27_memory_bytes(self):

        self.assertEqual(
            self.info["memory_bytes"],
            self.X.nbytes + self.y.nbytes,
        )

        self.assertEqual(
            self.info["memory_bytes"],
            6000,
        )

    def test_28_variance_relationship(self):

        n = self.X.shape[0]

        np.testing.assert_allclose(
            self.info["sample_variances"],
            self.info["population_variances"]
            * n / (n - 1),
            atol=REFERENCE_ATOL,
            rtol=0,
        )


# ============================================================
# 8. TESTY FORMATOWANIA RAPORTU DATASETU
# ============================================================

class TestDatasetInformationFormatting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = reference_flowers()

        cls.report = z.format_dataset_info(
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        )

    def test_01_return_string(self):
        self.assertIsInstance(self.report, str)

    def test_02_report_title(self):

        self.assertIn(
            "INFORMACJE O DATASECIE",
            self.report,
        )

    def test_03_feature_names_present(self):

        for name in EXPECTED_FEATURE_NAMES:

            with self.subTest(feature=name):

                self.assertIn(name, self.report)

    def test_04_dataset_size_present(self):
        self.assertIn("150", self.report)

    def test_05_reproducible_report(self):

        second = z.format_dataset_info(
            self.X,
            self.y,
            self.features,
            self.targets,
        )

        self.assertEqual(self.report, second)


# ============================================================
# 9. TESTY WYSWIETLANIA RAPORTU DATASETU
# ============================================================

class TestDatasetInformationPrinting(unittest.TestCase):

    def setUp(self):

        (
            self.X,
            self.y,
            self.features,
            self.targets,
        ) = reference_flowers()

    def test_01_return_none(self):

        buffer = io.StringIO()

        with redirect_stdout(buffer):

            result = z.print_dataset_info(
                self.X,
                self.y,
                self.features,
                self.targets,
            )

        self.assertIsNone(result)

    def test_02_output_matches_formatter(self):

        expected = z.format_dataset_info(
            self.X,
            self.y,
            self.features,
            self.targets,
        )

        buffer = io.StringIO()

        with redirect_stdout(buffer):

            z.print_dataset_info(
                self.X,
                self.y,
                self.features,
                self.targets,
            )

        self.assertEqual(
            buffer.getvalue(),
            expected + "\n",
        )

    def test_03_no_data_mutation(self):

        X_before = self.X.copy()
        y_before = self.y.copy()

        with redirect_stdout(io.StringIO()):

            z.print_dataset_info(
                self.X,
                self.y,
                self.features,
                self.targets,
            )

        np.testing.assert_array_equal(
            self.X,
            X_before,
        )

        np.testing.assert_array_equal(
            self.y,
            y_before,
        )


# ============================================================
# 10. TESTY WALIDACJI MACIERZY
# ============================================================

class TestMatrixValidation(unittest.TestCase):

    def test_01_valid_matrix(self):
        self.assertIsNone(
            z.validate_matrix(np.eye(4))
        )

    def test_02_rectangular_matrix(self):
        self.assertIsNone(
            z.validate_matrix(np.ones((10, 4)))
        )

    def test_03_integer_matrix(self):
        self.assertIsNone(
            z.validate_matrix(
                np.array([[1, 2], [3, 4]])
            )
        )

    def test_04_list_input(self):
        with self.assertRaises(TypeError):
            z.validate_matrix([[1, 2], [3, 4]])

    def test_05_one_dimension(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([1, 2, 3]))

    def test_06_three_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones((2, 2, 2)))

    def test_07_single_row(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones((1, 4)))

    def test_08_single_column(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones((4, 1)))

    def test_09_empty_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((0, 4)))

    def test_10_nan_matrix(self):
        X = np.eye(2)
        X[0, 0] = np.nan

        with self.assertRaises(ValueError):
            z.validate_matrix(X)

    def test_11_infinite_matrix(self):
        X = np.eye(2)
        X[0, 0] = np.inf

        with self.assertRaises(ValueError):
            z.validate_matrix(X)

    def test_12_complex_matrix(self):
        X = np.eye(2, dtype=np.complex128)

        with self.assertRaises((TypeError, ValueError)):
            z.validate_matrix(X)


# ============================================================
# 11. TESTY KONWERSJI MACIERZY
# ============================================================

class TestFloatMatrixConversion(unittest.TestCase):

    def test_01_integer_conversion(self):
        X = np.array([[1, 2], [3, 4]])
        result = z.to_float_matrix(X)

        self.assertEqual(result.dtype, np.float64)

    def test_02_float32_conversion(self):
        X = np.eye(3, dtype=np.float32)
        result = z.to_float_matrix(X)

        self.assertEqual(result.dtype, np.float64)

    def test_03_preserved_values(self):
        X = np.array([[1, 2], [3, 4]])

        np.testing.assert_array_equal(
            z.to_float_matrix(X),
            X,
        )

    def test_04_independent_copy(self):
        X = np.eye(3)
        result = z.to_float_matrix(X)

        self.assertFalse(
            np.shares_memory(X, result)
        )

    def test_05_no_mutation(self):
        X = np.eye(3)
        before = X.copy()

        result = z.to_float_matrix(X)
        result[0, 0] = 100

        np.testing.assert_array_equal(X, before)

    def test_06_invalid_input(self):
        with self.assertRaises(TypeError):
            z.to_float_matrix("invalid")


# ============================================================
# 12. TESTY CENTROWANIA MACIERZY
# ============================================================

class TestMatrixCentering(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
        ])

    def test_01_centered_values(self):
        centered, means = z.center_matrix(self.X)

        np.testing.assert_allclose(
            centered,
            [[-1, -2], [0, 0], [1, 2]],
        )

    def test_02_means(self):
        centered, means = z.center_matrix(self.X)

        np.testing.assert_allclose(means, [2, 4])

    def test_03_zero_column_means(self):
        X, _, _, _ = reference_flowers()
        centered, means = z.center_matrix(X)

        np.testing.assert_allclose(
            np.mean(centered, axis=0),
            np.zeros(4),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_04_preserved_shape(self):
        centered, means = z.center_matrix(self.X)

        self.assertEqual(centered.shape, (3, 2))
        self.assertEqual(means.shape, (2,))

    def test_05_reconstruction(self):
        centered, means = z.center_matrix(self.X)

        np.testing.assert_allclose(
            centered + means,
            self.X,
        )

    def test_06_constant_columns(self):
        X = np.ones((5, 3))
        centered, means = z.center_matrix(X)

        np.testing.assert_array_equal(
            centered,
            np.zeros((5, 3)),
        )

    def test_07_no_mutation(self):
        before = self.X.copy()

        z.center_matrix(self.X)

        np.testing.assert_array_equal(
            self.X,
            before,
        )

    def test_08_independent_memory(self):
        centered, means = z.center_matrix(self.X)

        self.assertFalse(
            np.shares_memory(centered, self.X)
        )


# ============================================================
# 13. TESTY KOWARIANCJI - NUMPY
# ============================================================

class TestCovarianceMatrixNumPy(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, _, _ = reference_flowers()
        cls.covariance = z.calculate_covariance_matrix(
            cls.X
        )

    def test_01_return_array(self):
        self.assertIsInstance(
            self.covariance,
            np.ndarray,
        )

    def test_02_matrix_shape(self):
        self.assertEqual(
            self.covariance.shape,
            (4, 4),
        )

    def test_03_matrix_dtype(self):
        self.assertEqual(
            self.covariance.dtype,
            np.float64,
        )

    def test_04_reference_values(self):
        np.testing.assert_allclose(
            self.covariance,
            EXPECTED_COVARIANCE,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_05_symmetry(self):
        np.testing.assert_allclose(
            self.covariance,
            self.covariance.T,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_06_sample_variances(self):
        np.testing.assert_allclose(
            np.diag(self.covariance),
            np.var(self.X, axis=0, ddof=1),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_positive_semidefinite(self):
        eigenvalues = np.linalg.eigvalsh(
            self.covariance
        )

        self.assertTrue(
            np.all(eigenvalues >= -REFERENCE_ATOL)
        )

    def test_08_positive_covariance(self):
        X = np.array([
            [1, 2],
            [2, 4],
            [3, 6],
        ])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix(X),
            [[1, 2], [2, 4]],
        )

    def test_09_negative_covariance(self):
        X = np.array([
            [1, 6],
            [2, 4],
            [3, 2],
        ])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix(X),
            [[1, -2], [-2, 4]],
        )

    def test_10_zero_covariance(self):
        X = np.array([
            [-1, -1],
            [-1, 1],
            [1, -1],
            [1, 1],
        ])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix(X),
            [[4 / 3, 0], [0, 4 / 3]],
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_11_constant_features(self):
        X = np.ones((5, 3))

        np.testing.assert_array_equal(
            z.calculate_covariance_matrix(X),
            np.zeros((3, 3)),
        )

    def test_12_no_mutation(self):
        X = self.X.copy()
        before = X.copy()

        z.calculate_covariance_matrix(X)

        np.testing.assert_array_equal(X, before)


# ============================================================
# 14. TESTY KOWARIANCJI - METODA RECZNA
# ============================================================

class TestManualCovarianceMatrix(unittest.TestCase):

    def test_01_reference_dataset(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_manual(X),
            EXPECTED_COVARIANCE,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_02_known_example(self):
        X = np.array([[1, 2], [2, 4], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_manual(X),
            [[1, 2], [2, 4]],
        )

    def test_03_negative_covariance(self):
        X = np.array([[1, 6], [2, 4], [3, 2]])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_manual(X),
            [[1, -2], [-2, 4]],
        )

    def test_04_constant_features(self):
        X = np.ones((5, 3))

        np.testing.assert_array_equal(
            z.calculate_covariance_matrix_manual(X),
            np.zeros((3, 3)),
        )

    def test_05_two_observations(self):
        X = np.array([[1, 2], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_manual(X),
            [[2, 4], [4, 8]],
        )

    def test_06_translation_invariance(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_manual(X),
            z.calculate_covariance_matrix_manual(
                X + [10, 20, 30, 40]
            ),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_scaling_property(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_manual(3 * X),
            9 * z.calculate_covariance_matrix_manual(X),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_08_independent_of_numpy_cov(self):
        X, _, _, _ = reference_flowers()

        with patch.object(
            np,
            "cov",
            side_effect=AssertionError(
                "Metoda reczna nie powinna uzywac np.cov"
            ),
        ):
            result = z.calculate_covariance_matrix_manual(X)

        np.testing.assert_allclose(
            result,
            EXPECTED_COVARIANCE,
            atol=REFERENCE_ATOL,
            rtol=0,
        )


# ============================================================
# 15. TESTY KOWARIANCJI - METODA REFERENCYJNA
# ============================================================

class TestReferenceCovarianceMatrix(unittest.TestCase):

    def test_01_reference_dataset(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_reference(X),
            EXPECTED_COVARIANCE,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_02_known_example(self):
        X = np.array([[1, 2], [2, 4], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_reference(X),
            [[1, 2], [2, 4]],
        )

    def test_03_negative_covariance(self):
        X = np.array([[1, 6], [2, 4], [3, 2]])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_reference(X),
            [[1, -2], [-2, 4]],
        )

    def test_04_constant_features(self):
        X = np.ones((5, 3))

        np.testing.assert_array_equal(
            z.calculate_covariance_matrix_reference(X),
            np.zeros((3, 3)),
        )

    def test_05_two_observations(self):
        X = np.array([[1, 2], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_covariance_matrix_reference(X),
            [[2, 4], [4, 8]],
        )

    def test_06_symmetry(self):
        X, _, _, _ = reference_flowers()

        result = z.calculate_covariance_matrix_reference(X)

        np.testing.assert_allclose(
            result,
            result.T,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_no_mutation(self):
        X, _, _, _ = reference_flowers()
        before = X.copy()

        z.calculate_covariance_matrix_reference(X)

        np.testing.assert_array_equal(X, before)

    def test_08_independent_implementation(self):
        X, _, _, _ = reference_flowers()

        with patch.object(
            np,
            "cov",
            side_effect=AssertionError("Zakazane np.cov"),
        ), patch.object(
            z,
            "calculate_covariance_matrix_manual",
            side_effect=AssertionError(
                "Zakazana metoda reczna"
            ),
        ):
            result = z.calculate_covariance_matrix_reference(X)

        np.testing.assert_allclose(
            result,
            EXPECTED_COVARIANCE,
            atol=REFERENCE_ATOL,
            rtol=0,
        )


# ============================================================
# 16. TESTY WALIDACJI MACIERZY KOWARIANCJI
# ============================================================

class TestCovarianceMatrixValidation(unittest.TestCase):

    def test_01_valid_reference_matrix(self):
        z.validate_covariance_matrix(
            EXPECTED_COVARIANCE,
            n_features=4,
        )

    def test_02_identity_matrix(self):
        z.validate_covariance_matrix(np.eye(4))

    def test_03_zero_matrix(self):
        z.validate_covariance_matrix(
            np.zeros((4, 4))
        )

    def test_04_singular_matrix(self):
        z.validate_covariance_matrix(
            np.array([[1.0, 2.0], [2.0, 4.0]])
        )

    def test_05_non_square_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_covariance_matrix(
                np.ones((3, 4))
            )

    def test_06_wrong_feature_count(self):
        with self.assertRaises(ValueError):
            z.validate_covariance_matrix(
                np.eye(4),
                n_features=3,
            )

    def test_07_asymmetric_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_covariance_matrix(
                np.array([[1.0, 0.2], [0.5, 1.0]])
            )

    def test_08_negative_variance(self):
        with self.assertRaises(ValueError):
            z.validate_covariance_matrix(
                np.diag([-1.0, 2.0])
            )

    def test_09_cauchy_schwarz_violation(self):
        with self.assertRaises(ValueError):
            z.validate_covariance_matrix(
                np.array([[1.0, 2.0], [2.0, 1.0]])
            )

    def test_10_not_positive_semidefinite(self):
        matrix = np.array([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ])

        with self.assertRaises(ValueError):
            z.validate_covariance_matrix(matrix)


# ============================================================
# 17. TESTY POROWNANIA I WERYFIKACJI KOWARIANCJI
# ============================================================

class TestCovarianceMatrixVerification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, _, _ = reference_flowers()

        cls.result = z.verify_covariance_matrices(
            cls.X
        )

    def test_01_identical_matrices(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            np.eye(4),
        )

        self.assertTrue(result["exact_match"])
        self.assertTrue(result["allclose"])

    def test_02_identical_element_count(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            np.eye(4),
        )

        self.assertEqual(result["element_count"], 16)
        self.assertEqual(result["exact_elements"], 16)
        self.assertEqual(result["close_elements"], 16)

    def test_03_zero_errors(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            np.eye(4),
        )

        self.assertEqual(result["max_absolute_error"], 0)
        self.assertEqual(result["mean_absolute_error"], 0)
        self.assertEqual(result["rmse"], 0)

    def test_04_different_matrices(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            2 * np.eye(4),
        )

        self.assertFalse(result["exact_match"])
        self.assertFalse(result["allclose"])

    def test_05_known_maximum_error(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            2 * np.eye(4),
        )

        self.assertAlmostEqual(
            result["max_absolute_error"],
            1.0,
        )

    def test_06_known_mean_error(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            2 * np.eye(4),
        )

        self.assertAlmostEqual(
            result["mean_absolute_error"],
            0.25,
        )

    def test_07_known_rmse(self):
        result = z.compare_covariance_matrices(
            np.eye(4),
            2 * np.eye(4),
        )

        self.assertAlmostEqual(result["rmse"], 0.5)

    def test_08_different_shapes(self):
        with self.assertRaises(ValueError):
            z.compare_covariance_matrices(
                np.eye(3),
                np.eye(4),
            )

    def test_09_verification_dictionary(self):
        self.assertIsInstance(self.result, dict)

    def test_10_three_methods(self):
        self.assertEqual(
            set(self.result["matrices"]),
            {"numpy", "manual", "reference"},
        )

    def test_11_three_comparisons(self):
        self.assertEqual(
            set(self.result["comparisons"]),
            {
                "numpy_vs_manual",
                "numpy_vs_reference",
                "manual_vs_reference",
            },
        )

    def test_12_all_methods_agree(self):
        for name, matrix in self.result["matrices"].items():
            with self.subTest(method=name):
                np.testing.assert_allclose(
                    matrix,
                    EXPECTED_COVARIANCE,
                    atol=REFERENCE_ATOL,
                    rtol=0,
                )

    def test_13_all_comparisons_pass(self):
        for comparison in self.result["comparisons"].values():
            self.assertTrue(comparison["allclose"])

    def test_14_sample_variances(self):
        np.testing.assert_allclose(
            self.result["sample_variances"],
            np.diag(EXPECTED_COVARIANCE),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_15_maximum_error(self):
        self.assertLess(
            self.result["max_absolute_error"],
            1e-14,
        )

    def test_16_final_verification_status(self):
        self.assertTrue(self.result["all_passed"])


# ============================================================
# 18. TESTY ODCHYLEN STANDARDOWYCH
# ============================================================

class TestSampleStandardDeviations(unittest.TestCase):

    def test_01_reference_dataset(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_sample_standard_deviations(X),
            [0.754368628468, 0.419723399036,
             1.733211956354, 0.772762413656],
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_02_known_example(self):
        X = np.array([[1, 2], [2, 4], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_sample_standard_deviations(X),
            [1, 2],
        )

    def test_03_constant_columns(self):
        np.testing.assert_array_equal(
            z.calculate_sample_standard_deviations(
                np.ones((5, 3))
            ),
            np.zeros(3),
        )

    def test_04_output_shape(self):
        X, _, _, _ = reference_flowers()

        self.assertEqual(
            z.calculate_sample_standard_deviations(X).shape,
            (4,),
        )

    def test_05_output_dtype(self):
        X = np.array([[1, 2], [3, 4]])

        self.assertEqual(
            z.calculate_sample_standard_deviations(X).dtype,
            np.float64,
        )

    def test_06_covariance_relationship(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_sample_standard_deviations(X) ** 2,
            np.diag(EXPECTED_COVARIANCE),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_no_mutation(self):
        X, _, _, _ = reference_flowers()
        before = X.copy()

        z.calculate_sample_standard_deviations(X)

        np.testing.assert_array_equal(X, before)

    def test_08_invalid_input(self):
        with self.assertRaises(ValueError):
            z.calculate_sample_standard_deviations(
                np.ones((1, 4))
            )


# ============================================================
# 19. TESTY WALIDACJI DANYCH DO KORELACJI
# ============================================================

class TestCorrelationInputValidation(unittest.TestCase):

    def test_01_valid_dataset(self):
        X, _, _, _ = reference_flowers()
        z.validate_correlation_input(X)

    def test_02_valid_integer_matrix(self):
        z.validate_correlation_input(
            np.array([[1, 2], [2, 4], [3, 6]])
        )

    def test_03_constant_first_column(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_input(
                np.array([[1, 2], [1, 4], [1, 6]])
            )

    def test_04_constant_second_column(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_input(
                np.array([[1, 2], [2, 2], [3, 2]])
            )

    def test_05_all_constant_columns(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_input(np.ones((5, 4)))

    def test_06_nan_input(self):
        X = np.array([[1.0, 2.0], [3.0, np.nan]])

        with self.assertRaises(ValueError):
            z.validate_correlation_input(X)

    def test_07_infinite_input(self):
        X = np.array([[1.0, 2.0], [3.0, np.inf]])

        with self.assertRaises(ValueError):
            z.validate_correlation_input(X)

    def test_08_list_input(self):
        with self.assertRaises(TypeError):
            z.validate_correlation_input([[1, 2], [3, 4]])

    def test_09_single_observation(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_input(np.ones((1, 4)))

    def test_10_single_feature(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_input(
                np.arange(5).reshape(-1, 1)
            )


# ============================================================
# 20. TESTY KORELACJI - NUMPY
# ============================================================

class TestCorrelationMatrixNumPy(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, _, _ = reference_flowers()

        cls.correlation = z.calculate_correlation_matrix(
            cls.X
        )

    def test_01_return_array(self):
        self.assertIsInstance(
            self.correlation,
            np.ndarray,
        )

    def test_02_shape(self):
        self.assertEqual(self.correlation.shape, (4, 4))

    def test_03_dtype(self):
        self.assertEqual(self.correlation.dtype, np.float64)

    def test_04_reference_values(self):
        np.testing.assert_allclose(
            self.correlation,
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_05_symmetry(self):
        np.testing.assert_allclose(
            self.correlation,
            self.correlation.T,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_06_diagonal(self):
        np.testing.assert_allclose(
            np.diag(self.correlation),
            np.ones(4),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_range(self):
        self.assertTrue(
            np.all(np.abs(self.correlation) <= 1 + z.ATOL)
        )

    def test_08_perfect_positive(self):
        X = np.array([[1, 2], [2, 4], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix(X),
            np.ones((2, 2)),
        )

    def test_09_perfect_negative(self):
        X = np.array([[1, 6], [2, 4], [3, 2]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix(X),
            [[1, -1], [-1, 1]],
        )

    def test_10_zero_correlation(self):
        X = np.array([
            [-1, -1],
            [-1, 1],
            [1, -1],
            [1, 1],
        ])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix(X),
            np.eye(2),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_11_constant_feature_rejected(self):
        with self.assertRaises(ValueError):
            z.calculate_correlation_matrix(
                np.array([[1, 2], [1, 4], [1, 6]])
            )

    def test_12_no_mutation(self):
        X = self.X.copy()
        before = X.copy()

        z.calculate_correlation_matrix(X)

        np.testing.assert_array_equal(X, before)


# ============================================================
# 21. TESTY KORELACJI - METODA RECZNA
# ============================================================

class TestManualCorrelationMatrix(unittest.TestCase):

    def test_01_reference_dataset(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(X),
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_02_perfect_positive(self):
        X = np.array([[1, 2], [2, 4], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(X),
            np.ones((2, 2)),
        )

    def test_03_perfect_negative(self):
        X = np.array([[1, 6], [2, 4], [3, 2]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(X),
            [[1, -1], [-1, 1]],
        )

    def test_04_zero_correlation(self):
        X = np.array([
            [-1, -1], [-1, 1],
            [1, -1], [1, 1],
        ])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(X),
            np.eye(2),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_05_translation_invariance(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(
                X + [10, 20, 30, 40]
            ),
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_06_positive_scaling_invariance(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(
                X * [2, 3, 4, 5]
            ),
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_negative_scaling(self):
        X, _, _, _ = reference_flowers()

        signs = np.array([-1, 1, 1, 1])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_manual(X * signs),
            EXPECTED_CORRELATION * np.outer(signs, signs),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_08_constant_feature_rejected(self):
        with self.assertRaises(ValueError):
            z.calculate_correlation_matrix_manual(
                np.ones((5, 3))
            )

    def test_09_independent_of_numpy_corrcoef(self):
        X, _, _, _ = reference_flowers()

        with patch.object(
            np,
            "corrcoef",
            side_effect=AssertionError("Zakazane np.corrcoef"),
        ):
            result = z.calculate_correlation_matrix_manual(X)

        np.testing.assert_allclose(
            result,
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_10_no_mutation(self):
        X, _, _, _ = reference_flowers()
        before = X.copy()

        z.calculate_correlation_matrix_manual(X)

        np.testing.assert_array_equal(X, before)


# ============================================================
# 22. TESTY KORELACJI - METODA REFERENCYJNA
# ============================================================

class TestReferenceCorrelationMatrix(unittest.TestCase):

    def test_01_reference_dataset(self):
        X, _, _, _ = reference_flowers()

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_reference(X),
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_02_perfect_positive(self):
        X = np.array([[1, 2], [2, 4], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_reference(X),
            np.ones((2, 2)),
        )

    def test_03_perfect_negative(self):
        X = np.array([[1, 6], [2, 4], [3, 2]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_reference(X),
            [[1, -1], [-1, 1]],
        )

    def test_04_zero_correlation(self):
        X = np.array([
            [-1, -1], [-1, 1],
            [1, -1], [1, 1],
        ])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_reference(X),
            np.eye(2),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_05_two_observations(self):
        X = np.array([[1, 2], [3, 6]])

        np.testing.assert_allclose(
            z.calculate_correlation_matrix_reference(X),
            np.ones((2, 2)),
        )

    def test_06_symmetry(self):
        X, _, _, _ = reference_flowers()
        result = z.calculate_correlation_matrix_reference(X)

        np.testing.assert_allclose(
            result,
            result.T,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_diagonal(self):
        X, _, _, _ = reference_flowers()
        result = z.calculate_correlation_matrix_reference(X)

        np.testing.assert_allclose(
            np.diag(result),
            np.ones(4),
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_08_constant_feature_rejected(self):
        with self.assertRaises(ValueError):
            z.calculate_correlation_matrix_reference(
                np.ones((5, 3))
            )

    def test_09_independent_implementation(self):
        X, _, _, _ = reference_flowers()

        with patch.object(
            np,
            "corrcoef",
            side_effect=AssertionError("Zakazane np.corrcoef"),
        ), patch.object(
            np,
            "cov",
            side_effect=AssertionError("Zakazane np.cov"),
        ), patch.object(
            z,
            "calculate_correlation_matrix_manual",
            side_effect=AssertionError("Zakazana metoda reczna"),
        ):
            result = z.calculate_correlation_matrix_reference(X)

        np.testing.assert_allclose(
            result,
            EXPECTED_CORRELATION,
            atol=REFERENCE_ATOL,
            rtol=0,
        )

    def test_10_no_mutation(self):
        X, _, _, _ = reference_flowers()
        before = X.copy()

        z.calculate_correlation_matrix_reference(X)

        np.testing.assert_array_equal(X, before)


# ============================================================
# 23. TESTY WALIDACJI MACIERZY KORELACJI
# ============================================================

class TestCorrelationMatrixValidation(unittest.TestCase):

    def test_01_valid_reference_matrix(self):
        z.validate_correlation_matrix(
            EXPECTED_CORRELATION,
            n_features=4,
        )

    def test_02_identity_matrix(self):
        z.validate_correlation_matrix(np.eye(4))

    def test_03_perfect_positive_matrix(self):
        z.validate_correlation_matrix(np.ones((3, 3)))

    def test_04_perfect_negative_matrix(self):
        z.validate_correlation_matrix(
            np.array([[1.0, -1.0], [-1.0, 1.0]])
        )

    def test_05_non_square_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_matrix(np.ones((3, 4)))

    def test_06_wrong_feature_count(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_matrix(
                np.eye(4),
                n_features=3,
            )

    def test_07_asymmetric_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_matrix(
                np.array([[1.0, 0.2], [0.5, 1.0]])
            )

    def test_08_invalid_diagonal(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_matrix(
                np.array([[0.5, 0.2], [0.2, 1.0]])
            )

    def test_09_out_of_range(self):
        with self.assertRaises(ValueError):
            z.validate_correlation_matrix(
                np.array([[1.0, 1.5], [1.5, 1.0]])
            )

    def test_10_not_positive_semidefinite(self):
        matrix = np.array([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ])

        with self.assertRaises(ValueError):
            z.validate_correlation_matrix(matrix)


# ============================================================
# 24. TESTY POROWNANIA MACIERZY KORELACJI
# ============================================================

class TestCorrelationMatrixComparison(unittest.TestCase):

    def setUp(self):
        self.first = np.eye(2)

        self.second = np.array([
            [1.0, 0.5],
            [0.5, 1.0],
        ])

    def test_01_identical_matrices(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.first,
        )

        self.assertTrue(result["exact_match"])
        self.assertTrue(result["allclose"])

    def test_02_identical_element_counts(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.first,
        )

        self.assertEqual(result["element_count"], 4)
        self.assertEqual(result["exact_elements"], 4)
        self.assertEqual(result["close_elements"], 4)

    def test_03_zero_errors(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.first,
        )

        self.assertEqual(result["max_absolute_error"], 0)
        self.assertEqual(result["mean_absolute_error"], 0)
        self.assertEqual(result["rmse"], 0)

    def test_04_different_matrices(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.second,
        )

        self.assertFalse(result["exact_match"])
        self.assertFalse(result["allclose"])

    def test_05_maximum_error(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.second,
        )

        self.assertAlmostEqual(
            result["max_absolute_error"],
            0.5,
        )

    def test_06_mean_error(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.second,
        )

        self.assertAlmostEqual(
            result["mean_absolute_error"],
            0.25,
        )

    def test_07_rmse(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.second,
        )

        self.assertAlmostEqual(
            result["rmse"],
            np.sqrt(0.125),
        )

    def test_08_absolute_error_matrix(self):
        result = z.compare_correlation_matrices(
            self.first,
            self.second,
        )

        np.testing.assert_array_equal(
            result["absolute_errors"],
            [[0, 0.5], [0.5, 0]],
        )

    def test_09_different_shapes(self):
        with self.assertRaises(ValueError):
            z.compare_correlation_matrices(
                np.eye(3),
                np.eye(4),
            )

    def test_10_no_mutation(self):
        first_before = self.first.copy()
        second_before = self.second.copy()

        z.compare_correlation_matrices(
            self.first,
            self.second,
        )

        np.testing.assert_array_equal(
            self.first,
            first_before,
        )

        np.testing.assert_array_equal(
            self.second,
            second_before,
        )


# ============================================================
# 25. TESTY WERYFIKACJI MACIERZY KORELACJI
# ============================================================

class TestCorrelationMatrixVerification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, _, _ = reference_flowers()

        cls.result = z.verify_correlation_matrices(cls.X)

    def test_01_return_dictionary(self):
        self.assertIsInstance(self.result, dict)

    def test_02_three_methods(self):
        self.assertEqual(
            set(self.result["matrices"]),
            {"numpy", "manual", "reference"},
        )

    def test_03_three_comparisons(self):
        self.assertEqual(
            set(self.result["comparisons"]),
            {
                "numpy_vs_manual",
                "numpy_vs_reference",
                "manual_vs_reference",
            },
        )

    def test_04_all_methods_agree(self):
        for name, matrix in self.result["matrices"].items():
            with self.subTest(method=name):
                np.testing.assert_allclose(
                    matrix,
                    EXPECTED_CORRELATION,
                    atol=REFERENCE_ATOL,
                    rtol=0,
                )

    def test_05_all_comparisons_pass(self):
        for comparison in self.result["comparisons"].values():
            self.assertTrue(comparison["allclose"])

    def test_06_diagonal_checks(self):
        self.assertTrue(
            all(self.result["diagonal_checks"].values())
        )

    def test_07_symmetry_checks(self):
        self.assertTrue(
            all(self.result["symmetry_checks"].values())
        )

    def test_08_range_and_psd_checks(self):
        self.assertTrue(
            all(self.result["range_checks"].values())
        )

        self.assertTrue(
            all(self.result["psd_checks"].values())
        )

    def test_09_eigenvalues(self):
        expected = [
            0.060485775937,
            0.170535165453,
            0.779334739295,
            2.989644319315,
        ]

        for name, values in self.result["eigenvalues"].items():
            with self.subTest(method=name):
                np.testing.assert_allclose(
                    values,
                    expected,
                    atol=REFERENCE_ATOL,
                    rtol=0,
                )

                self.assertAlmostEqual(
                    float(np.sum(values)),
                    4.0,
                )

    def test_10_final_verification_status(self):
        self.assertTrue(self.result["all_passed"])

        self.assertLess(
            self.result["max_absolute_error"],
            1e-14,
        )


# ============================================================
# 26. TESTY WALIDACJI NAZW CECH
# ============================================================

class TestFeatureNamesValidation(unittest.TestCase):

    def test_01_valid_list(self):
        z.validate_feature_names(["a", "b"], 2)

    def test_02_valid_tuple(self):
        z.validate_feature_names(("a", "b"), 2)

    def test_03_reference_names(self):
        z.validate_feature_names(z.FEATURE_NAMES, 4)

    def test_04_numpy_integer_count(self):
        z.validate_feature_names(
            ["a", "b"],
            np.int64(2),
        )

    def test_05_wrong_number_of_names(self):
        with self.assertRaises(ValueError):
            z.validate_feature_names(["a", "b"], 3)

    def test_06_duplicate_names(self):
        with self.assertRaises(ValueError):
            z.validate_feature_names(["a", "a"], 2)

    def test_07_empty_name(self):
        with self.assertRaises(ValueError):
            z.validate_feature_names(["a", ""], 2)

    def test_08_whitespace_name(self):
        with self.assertRaises(ValueError):
            z.validate_feature_names(["a", "   "], 2)

    def test_09_non_string_name(self):
        with self.assertRaises(TypeError):
            z.validate_feature_names(["a", 123], 2)

    def test_10_invalid_container(self):
        with self.assertRaises(TypeError):
            z.validate_feature_names("ab", 2)

    def test_11_invalid_feature_count_type(self):
        for count in (True, 2.0, "2", None):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    z.validate_feature_names(
                        ["a", "b"],
                        count,
                    )

    def test_12_too_few_features(self):
        with self.assertRaises(ValueError):
            z.validate_feature_names(["a"], 1)


# ============================================================
# 27. TESTY INDEKSOW NAJSILNIEJSZEJ KORELACJI
# ============================================================

class TestStrongestCorrelationIndices(unittest.TestCase):

    def test_01_reference_dataset(self):
        result = z.find_strongest_correlation_indices(
            EXPECTED_CORRELATION
        )

        self.assertEqual(result, (2, 3))

    def test_02_return_tuple(self):
        result = z.find_strongest_correlation_indices(
            EXPECTED_CORRELATION
        )

        self.assertIsInstance(result, tuple)

    def test_03_python_integer_indices(self):
        result = z.find_strongest_correlation_indices(
            EXPECTED_CORRELATION
        )

        for index in result:
            self.assertIs(type(index), int)

    def test_04_diagonal_excluded(self):
        i, j = z.find_strongest_correlation_indices(
            EXPECTED_CORRELATION
        )

        self.assertNotEqual(i, j)

    def test_05_positive_correlation(self):
        matrix = np.array([
            [1.0, 0.9],
            [0.9, 1.0],
        ])

        self.assertEqual(
            z.find_strongest_correlation_indices(matrix),
            (0, 1),
        )

    def test_06_negative_correlation(self):
        matrix = np.array([
            [1.0, -0.95],
            [-0.95, 1.0],
        ])

        self.assertEqual(
            z.find_strongest_correlation_indices(matrix),
            (0, 1),
        )

    def test_07_absolute_value_selection(self):
        matrix = np.array([
            [1.0, 0.3, -0.8],
            [0.3, 1.0, -0.2],
            [-0.8, -0.2, 1.0],
        ])

        self.assertEqual(
            z.find_strongest_correlation_indices(matrix),
            (0, 2),
        )

    def test_08_identity_matrix(self):
        self.assertEqual(
            z.find_strongest_correlation_indices(
                np.eye(4)
            ),
            (0, 1),
        )

    def test_09_equal_correlations(self):
        matrix = np.full((4, 4), 0.5)
        np.fill_diagonal(matrix, 1.0)

        self.assertEqual(
            z.find_strongest_correlation_indices(matrix),
            (0, 1),
        )

    def test_10_independent_reference(self):
        matrix = EXPECTED_CORRELATION.copy()

        pairs = [
            (i, j)
            for i in range(matrix.shape[0])
            for j in range(i + 1, matrix.shape[1])
        ]

        expected = max(
            pairs,
            key=lambda pair: abs(float(matrix[pair])),
        )

        self.assertEqual(
            z.find_strongest_correlation_indices(matrix),
            expected,
        )

    def test_11_numpy_argmax_used(self):
        with patch.object(
            np,
            "argmax",
            wraps=np.argmax,
        ) as mocked:
            result = z.find_strongest_correlation_indices(
                EXPECTED_CORRELATION
            )

        self.assertTrue(mocked.called)
        self.assertEqual(result, (2, 3))

    def test_12_numpy_unravel_index_used(self):
        with patch.object(
            np,
            "unravel_index",
            wraps=np.unravel_index,
        ) as mocked:
            result = z.find_strongest_correlation_indices(
                EXPECTED_CORRELATION
            )

        self.assertTrue(mocked.called)
        self.assertEqual(result, (2, 3))

    def test_13_invalid_matrix_shape(self):
        with self.assertRaises(ValueError):
            z.find_strongest_correlation_indices(
                np.ones((3, 4))
            )

    def test_14_invalid_diagonal(self):
        matrix = np.eye(3)
        matrix[0, 0] = 0.5

        with self.assertRaises(ValueError):
            z.find_strongest_correlation_indices(matrix)

    def test_15_no_mutation(self):
        matrix = EXPECTED_CORRELATION.copy()
        before = matrix.copy()

        z.find_strongest_correlation_indices(matrix)

        np.testing.assert_array_equal(matrix, before)

    def test_16_repeatability(self):
        results = [
            z.find_strongest_correlation_indices(
                EXPECTED_CORRELATION
            )
            for _ in range(10)
        ]

        self.assertEqual(results, [(2, 3)] * 10)


# ============================================================
# 28. TESTY IDENTYFIKACJI NAJSILNIEJSZEJ PARY CECH
# ============================================================

class TestStrongestCorrelation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.result = z.find_strongest_correlation(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

    def test_01_return_dictionary(self):
        self.assertIsInstance(self.result, dict)

    def test_02_required_keys(self):
        self.assertTrue(
            {
                "indices",
                "feature_1",
                "feature_2",
                "correlation",
                "absolute_correlation",
            }.issubset(self.result)
        )

    def test_03_correct_indices(self):
        self.assertEqual(
            self.result["indices"],
            (2, 3),
        )

    def test_04_first_feature_name(self):
        self.assertEqual(
            self.result["feature_1"],
            "petal_length",
        )

    def test_05_second_feature_name(self):
        self.assertEqual(
            self.result["feature_2"],
            "petal_width",
        )

    def test_06_correlation_value(self):
        self.assertAlmostEqual(
            self.result["correlation"],
            0.937594287120,
            places=10,
        )

    def test_07_absolute_correlation(self):
        self.assertAlmostEqual(
            self.result["absolute_correlation"],
            abs(self.result["correlation"]),
        )

    def test_08_negative_correlation(self):
        matrix = np.array([
            [1.0, -0.9],
            [-0.9, 1.0],
        ])

        result = z.find_strongest_correlation(
            matrix,
            ["a", "b"],
        )

        self.assertAlmostEqual(
            result["correlation"],
            -0.9,
        )

        self.assertAlmostEqual(
            result["absolute_correlation"],
            0.9,
        )

    def test_09_zero_correlation(self):
        result = z.find_strongest_correlation(
            np.eye(3),
            ["a", "b", "c"],
        )

        self.assertEqual(result["indices"], (0, 1))
        self.assertEqual(result["correlation"], 0.0)

    def test_10_invalid_feature_names(self):
        with self.assertRaises(ValueError):
            z.find_strongest_correlation(
                EXPECTED_CORRELATION,
                ["a", "b"],
            )

    def test_11_no_mutation(self):
        matrix = EXPECTED_CORRELATION.copy()
        names = list(z.FEATURE_NAMES)

        matrix_before = matrix.copy()
        names_before = names.copy()

        z.find_strongest_correlation(matrix, names)

        np.testing.assert_array_equal(
            matrix,
            matrix_before,
        )

        self.assertEqual(names, names_before)

    def test_12_generated_dataset_integration(self):
        X, _, names, _ = reference_flowers()

        correlation = z.calculate_correlation_matrix(X)

        result = z.find_strongest_correlation(
            correlation,
            names,
        )

        self.assertEqual(result["indices"], (2, 3))

        self.assertAlmostEqual(
            result["correlation"],
            0.937594287120,
            places=10,
        )


# ============================================================
# 29. TESTY WALIDACJI WSPOLCZYNNIKA KORELACJI
# ============================================================

class TestCorrelationValueValidation(unittest.TestCase):

    def test_01_positive_value(self):
        self.assertEqual(
            z.validate_correlation_value(0.75),
            0.75,
        )

    def test_02_negative_value(self):
        self.assertEqual(
            z.validate_correlation_value(-0.75),
            -0.75,
        )

    def test_03_zero_value(self):
        self.assertEqual(
            z.validate_correlation_value(0.0),
            0.0,
        )

    def test_04_boundary_values(self):
        for value in (-1.0, 1.0):
            with self.subTest(value=value):
                self.assertEqual(
                    z.validate_correlation_value(value),
                    value,
                )

    def test_05_integer_values(self):
        for value in (-1, 0, 1):
            with self.subTest(value=value):
                result = z.validate_correlation_value(value)
                self.assertIs(type(result), float)
                self.assertEqual(result, float(value))

    def test_06_numpy_scalar_values(self):
        for value in (
            np.float32(0.5),
            np.float64(-0.5),
            np.int64(1),
        ):
            with self.subTest(value=value):
                result = z.validate_correlation_value(value)
                self.assertIs(type(result), float)
                self.assertEqual(result, float(value))

    def test_07_positive_tolerance(self):
        result = z.validate_correlation_value(
            1.0 + z.ATOL / 2
        )

        self.assertEqual(result, 1.0)

    def test_08_negative_tolerance(self):
        result = z.validate_correlation_value(
            -1.0 - z.ATOL / 2
        )

        self.assertEqual(result, -1.0)

    def test_09_out_of_range(self):
        for value in (-2.0, -1.01, 1.01, 2.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_correlation_value(value)

    def test_10_nonfinite_values(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_correlation_value(value)

    def test_11_boolean_values(self):
        for value in (True, False, np.bool_(True)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_correlation_value(value)

    def test_12_invalid_types(self):
        for value in (
            "0.5",
            None,
            [0.5],
            np.array([0.5]),
            0.5 + 0j,
        ):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_correlation_value(value)


# ============================================================
# 30. TESTY KLASYFIKACJI SILY KORELACJI
# ============================================================

class TestCorrelationStrengthClassification(unittest.TestCase):

    def test_01_zero_correlation(self):
        self.assertEqual(
            z.classify_correlation_strength(0.0),
            "Bardzo slaba",
        )

    def test_02_very_weak(self):
        self.assertEqual(
            z.classify_correlation_strength(0.1),
            "Bardzo slaba",
        )

    def test_03_weak(self):
        self.assertEqual(
            z.classify_correlation_strength(0.3),
            "Slaba",
        )

    def test_04_moderate(self):
        self.assertEqual(
            z.classify_correlation_strength(0.5),
            "Umiarkowana",
        )

    def test_05_strong(self):
        self.assertEqual(
            z.classify_correlation_strength(0.7),
            "Silna",
        )

    def test_06_very_strong(self):
        self.assertEqual(
            z.classify_correlation_strength(0.9),
            "Bardzo silna",
        )

    def test_07_negative_values(self):
        cases = (
            (-0.1, "Bardzo slaba"),
            (-0.3, "Slaba"),
            (-0.5, "Umiarkowana"),
            (-0.7, "Silna"),
            (-0.9, "Bardzo silna"),
        )

        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    z.classify_correlation_strength(value),
                    expected,
                )

    def test_08_exact_thresholds(self):
        cases = (
            (0.2, "Slaba"),
            (0.4, "Umiarkowana"),
            (0.6, "Silna"),
            (0.8, "Bardzo silna"),
        )

        for value, expected in cases:
            for sign in (-1, 1):
                with self.subTest(value=sign * value):
                    self.assertEqual(
                        z.classify_correlation_strength(
                            sign * value
                        ),
                        expected,
                    )

    def test_09_below_thresholds(self):
        cases = (
            (0.2, "Bardzo slaba"),
            (0.4, "Slaba"),
            (0.6, "Umiarkowana"),
            (0.8, "Silna"),
        )

        for threshold, expected in cases:
            value = np.nextafter(threshold, 0.0)

            for sign in (-1, 1):
                with self.subTest(value=sign * value):
                    self.assertEqual(
                        z.classify_correlation_strength(
                            sign * value
                        ),
                        expected,
                    )

    def test_10_perfect_correlations(self):
        for value in (-1.0, 1.0):
            with self.subTest(value=value):
                self.assertEqual(
                    z.classify_correlation_strength(value),
                    "Bardzo silna",
                )

    def test_11_reference_correlation(self):
        self.assertEqual(
            z.classify_correlation_strength(
                0.937594287120
            ),
            "Bardzo silna",
        )

    def test_12_invalid_values(self):
        for value in (np.nan, np.inf, -1.5, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.classify_correlation_strength(value)


# ============================================================
# 31. TESTY KLASYFIKACJI KIERUNKU KORELACJI
# ============================================================

class TestCorrelationDirectionClassification(unittest.TestCase):

    def test_01_positive_direction(self):
        self.assertEqual(
            z.classify_correlation_direction(0.5),
            "Dodatnia",
        )

    def test_02_negative_direction(self):
        self.assertEqual(
            z.classify_correlation_direction(-0.5),
            "Ujemna",
        )

    def test_03_zero_direction(self):
        self.assertEqual(
            z.classify_correlation_direction(0.0),
            "Zerowa",
        )

    def test_04_negative_zero(self):
        self.assertEqual(
            z.classify_correlation_direction(-0.0),
            "Zerowa",
        )

    def test_05_small_nonzero_values(self):
        for value, expected in (
            (1e-15, "Dodatnia"),
            (-1e-15, "Ujemna"),
        ):
            with self.subTest(value=value):
                self.assertEqual(
                    z.classify_correlation_direction(value),
                    expected,
                )

    def test_06_perfect_correlations(self):
        self.assertEqual(
            z.classify_correlation_direction(1.0),
            "Dodatnia",
        )

        self.assertEqual(
            z.classify_correlation_direction(-1.0),
            "Ujemna",
        )

    def test_07_invalid_values(self):
        for value in (np.nan, np.inf, -2.0, 2.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.classify_correlation_direction(value)

    def test_08_invalid_types(self):
        for value in (True, "0.5", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.classify_correlation_direction(value)


# ============================================================
# 32. TESTY INTERPRETACJI KORELACJI
# ============================================================

class TestCorrelationInterpretation(unittest.TestCase):

    def test_01_return_dictionary(self):
        self.assertIsInstance(
            z.interpret_correlation(0.5),
            dict,
        )

    def test_02_required_keys(self):
        result = z.interpret_correlation(0.5)

        self.assertTrue({
            "correlation",
            "absolute_correlation",
            "strength",
            "direction",
            "description",
            "causality_warning",
        }.issubset(result))

    def test_03_positive_interpretation(self):
        result = z.interpret_correlation(0.9)

        self.assertEqual(result["strength"], "Bardzo silna")
        self.assertEqual(result["direction"], "Dodatnia")
        self.assertIn("wzrostu", result["description"])

    def test_04_negative_interpretation(self):
        result = z.interpret_correlation(-0.7)

        self.assertEqual(result["strength"], "Silna")
        self.assertEqual(result["direction"], "Ujemna")
        self.assertIn("spadku", result["description"])

    def test_05_zero_interpretation(self):
        result = z.interpret_correlation(0.0)

        self.assertEqual(result["direction"], "Zerowa")
        self.assertIn(
            "Brak korelacji liniowej",
            result["description"],
        )
        self.assertIn(
            "nieliniowej",
            result["description"],
        )

    def test_06_perfect_positive(self):
        result = z.interpret_correlation(1.0)

        self.assertEqual(result["direction"], "Dodatnia")
        self.assertIn(
            "Idealna dodatnia",
            result["description"],
        )

    def test_07_perfect_negative(self):
        result = z.interpret_correlation(-1.0)

        self.assertEqual(result["direction"], "Ujemna")
        self.assertIn(
            "Idealna ujemna",
            result["description"],
        )

    def test_08_absolute_value(self):
        result = z.interpret_correlation(-0.75)

        self.assertEqual(result["correlation"], -0.75)
        self.assertEqual(
            result["absolute_correlation"],
            0.75,
        )

    def test_09_causality_warning(self):
        for value in (-1.0, -0.5, 0.0, 0.5, 1.0):
            with self.subTest(value=value):
                result = z.interpret_correlation(value)

                self.assertEqual(
                    result["causality_warning"],
                    "Korelacja nie oznacza przyczynowosci.",
                )

    def test_10_invalid_values(self):
        for value in (np.nan, np.inf, -1.5, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.interpret_correlation(value)


# ============================================================
# 33. TESTY PELNEJ ANALIZY NAJSILNIEJSZEJ KORELACJI
# ============================================================

class TestStrongestCorrelationAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.result = z.analyze_strongest_correlation(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

    def test_01_required_keys(self):
        self.assertTrue({
            "indices",
            "feature_1",
            "feature_2",
            "correlation",
            "absolute_correlation",
            "strength",
            "direction",
            "description",
            "causality_warning",
        }.issubset(self.result))

    def test_02_reference_pair(self):
        self.assertEqual(self.result["indices"], (2, 3))

        self.assertEqual(
            self.result["feature_1"],
            "petal_length",
        )

        self.assertEqual(
            self.result["feature_2"],
            "petal_width",
        )

    def test_03_reference_value(self):
        self.assertAlmostEqual(
            self.result["correlation"],
            0.937594287120,
            places=10,
        )

    def test_04_reference_classification(self):
        self.assertEqual(
            self.result["strength"],
            "Bardzo silna",
        )

        self.assertEqual(
            self.result["direction"],
            "Dodatnia",
        )

    def test_05_negative_correlation(self):
        matrix = np.array([
            [1.0, -0.95],
            [-0.95, 1.0],
        ])

        result = z.analyze_strongest_correlation(
            matrix,
            ["a", "b"],
        )

        self.assertEqual(result["indices"], (0, 1))
        self.assertEqual(result["strength"], "Bardzo silna")
        self.assertEqual(result["direction"], "Ujemna")

    def test_06_zero_correlation(self):
        result = z.analyze_strongest_correlation(
            np.eye(3),
            ["a", "b", "c"],
        )

        self.assertEqual(result["indices"], (0, 1))
        self.assertEqual(result["correlation"], 0.0)
        self.assertEqual(result["direction"], "Zerowa")

    def test_07_no_mutation(self):
        matrix = EXPECTED_CORRELATION.copy()
        names = list(z.FEATURE_NAMES)

        matrix_before = matrix.copy()
        names_before = names.copy()

        z.analyze_strongest_correlation(matrix, names)

        np.testing.assert_array_equal(
            matrix,
            matrix_before,
        )

        self.assertEqual(names, names_before)

    def test_08_generated_dataset_integration(self):
        X, _, names, _ = reference_flowers()

        correlation = z.calculate_correlation_matrix(X)

        result = z.analyze_strongest_correlation(
            correlation,
            names,
        )

        self.assertEqual(result["indices"], (2, 3))
        self.assertEqual(result["strength"], "Bardzo silna")
        self.assertEqual(result["direction"], "Dodatnia")

        self.assertAlmostEqual(
            result["correlation"],
            0.937594287120,
            places=10,
        )


# ============================================================
# 34. TESTY ANALIZY WSZYSTKICH PAR KORELACJI
# ============================================================

class TestCorrelationPairsAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pairs = z.analyze_correlation_pairs(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

    def test_01_return_list(self):
        self.assertIsInstance(self.pairs, list)

    def test_02_number_of_pairs(self):
        self.assertEqual(len(self.pairs), 6)

    def test_03_required_keys(self):
        required = {
            "indices",
            "feature_1",
            "feature_2",
            "correlation",
            "absolute_correlation",
            "strength",
            "direction",
            "description",
            "causality_warning",
            "rank",
        }

        for pair in self.pairs:
            self.assertTrue(required.issubset(pair))

    def test_04_unique_pairs(self):
        indices = [
            pair["indices"]
            for pair in self.pairs
        ]

        self.assertEqual(
            len(indices),
            len(set(indices)),
        )

    def test_05_upper_triangle_only(self):
        for pair in self.pairs:
            i, j = pair["indices"]
            self.assertLess(i, j)

    def test_06_all_expected_indices(self):
        expected = {
            (i, j)
            for i in range(4)
            for j in range(i + 1, 4)
        }

        actual = {
            pair["indices"]
            for pair in self.pairs
        }

        self.assertEqual(actual, expected)

    def test_07_rank_sequence(self):
        self.assertEqual(
            [pair["rank"] for pair in self.pairs],
            list(range(1, 7)),
        )

    def test_08_descending_absolute_values(self):
        values = [
            pair["absolute_correlation"]
            for pair in self.pairs
        ]

        self.assertEqual(
            values,
            sorted(values, reverse=True),
        )

    def test_09_reference_ranking(self):
        expected = [
            (2, 3),
            (0, 3),
            (0, 2),
            (1, 2),
            (1, 3),
            (0, 1),
        ]

        self.assertEqual(
            [pair["indices"] for pair in self.pairs],
            expected,
        )

    def test_10_reference_values(self):
        expected = [
            0.937594287120,
            0.860892320433,
            0.844824411228,
            -0.436560947447,
            -0.391267381742,
            -0.333789958714,
        ]

        np.testing.assert_allclose(
            [pair["correlation"] for pair in self.pairs],
            expected,
            atol=1e-10,
            rtol=0.0,
        )

    def test_11_feature_names(self):
        for pair in self.pairs:
            i, j = pair["indices"]

            self.assertEqual(
                pair["feature_1"],
                z.FEATURE_NAMES[i],
            )

            self.assertEqual(
                pair["feature_2"],
                z.FEATURE_NAMES[j],
            )

    def test_12_absolute_correlations(self):
        for pair in self.pairs:
            self.assertEqual(
                pair["absolute_correlation"],
                abs(pair["correlation"]),
            )

    def test_13_reference_directions(self):
        self.assertEqual(
            [pair["direction"] for pair in self.pairs],
            ["Dodatnia"] * 3 + ["Ujemna"] * 3,
        )

    def test_14_reference_strengths(self):
        self.assertEqual(
            [pair["strength"] for pair in self.pairs],
            [
                "Bardzo silna",
                "Bardzo silna",
                "Bardzo silna",
                "Umiarkowana",
                "Slaba",
                "Slaba",
            ],
        )

    def test_15_two_features(self):
        matrix = np.array([
            [1.0, -0.8],
            [-0.8, 1.0],
        ])

        pairs = z.analyze_correlation_pairs(
            matrix,
            ["a", "b"],
        )

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["indices"], (0, 1))
        self.assertEqual(pairs[0]["correlation"], -0.8)

    def test_16_identity_matrix(self):
        pairs = z.analyze_correlation_pairs(
            np.eye(4),
            z.FEATURE_NAMES,
        )

        self.assertEqual(len(pairs), 6)

        for pair in pairs:
            self.assertEqual(pair["correlation"], 0.0)
            self.assertEqual(pair["direction"], "Zerowa")

    def test_17_tie_order(self):
        matrix = np.full((4, 4), 0.5)
        np.fill_diagonal(matrix, 1.0)

        pairs = z.analyze_correlation_pairs(
            matrix,
            z.FEATURE_NAMES,
        )

        expected = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
        ]

        self.assertEqual(
            [pair["indices"] for pair in pairs],
            expected,
        )

    def test_18_invalid_matrix(self):
        for matrix in (
            np.ones((2, 3)),
            np.eye(1),
            np.array([[1.0, 2.0], [2.0, 1.0]]),
        ):
            with self.subTest(shape=matrix.shape):
                with self.assertRaises(ValueError):
                    z.analyze_correlation_pairs(
                        matrix,
                        ["a", "b"],
                    )

    def test_19_invalid_names(self):
        for names in (
            ["a"],
            ["a", "a", "b", "c"],
            ["a", "b", "c", ""],
        ):
            with self.subTest(names=names):
                with self.assertRaises(ValueError):
                    z.analyze_correlation_pairs(
                        EXPECTED_CORRELATION,
                        names,
                    )

    def test_20_no_mutation(self):
        matrix = EXPECTED_CORRELATION.copy()
        names = list(z.FEATURE_NAMES)

        before = matrix.copy()
        names_before = names.copy()

        z.analyze_correlation_pairs(matrix, names)

        np.testing.assert_array_equal(matrix, before)
        self.assertEqual(names, names_before)


# ============================================================
# 35. TESTY PODSUMOWANIA RANKINGU KORELACJI
# ============================================================

class TestCorrelationPairsSummary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.summary = z.summarize_correlation_pairs(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

        cls.values = np.array([
            EXPECTED_CORRELATION[i, j]
            for i in range(4)
            for j in range(i + 1, 4)
        ])

    def test_01_return_dictionary(self):
        self.assertIsInstance(self.summary, dict)

    def test_02_required_keys(self):
        required = {
            "n_features",
            "n_pairs",
            "pairs",
            "direction_counts",
            "strength_counts",
            "strongest_pair",
            "weakest_pair",
            "mean_correlation",
            "mean_absolute_correlation",
            "median_absolute_correlation",
            "min_correlation",
            "max_correlation",
        }

        self.assertTrue(
            required.issubset(self.summary)
        )

    def test_03_feature_count(self):
        self.assertEqual(
            self.summary["n_features"],
            4,
        )

    def test_04_pair_count(self):
        self.assertEqual(
            self.summary["n_pairs"],
            6,
        )

    def test_05_direction_counts(self):
        self.assertEqual(
            self.summary["direction_counts"],
            {
                "Dodatnia": 3,
                "Ujemna": 3,
                "Zerowa": 0,
            },
        )

    def test_06_strength_counts(self):
        self.assertEqual(
            self.summary["strength_counts"],
            {
                "Bardzo slaba": 0,
                "Slaba": 2,
                "Umiarkowana": 1,
                "Silna": 0,
                "Bardzo silna": 3,
            },
        )

    def test_07_count_consistency(self):
        self.assertEqual(
            sum(self.summary["direction_counts"].values()),
            self.summary["n_pairs"],
        )

        self.assertEqual(
            sum(self.summary["strength_counts"].values()),
            self.summary["n_pairs"],
        )

    def test_08_strongest_pair(self):
        self.assertEqual(
            self.summary["strongest_pair"]["indices"],
            (2, 3),
        )

        self.assertEqual(
            self.summary["strongest_pair"],
            self.summary["pairs"][0],
        )

    def test_09_weakest_pair(self):
        self.assertEqual(
            self.summary["weakest_pair"]["indices"],
            (0, 1),
        )

        self.assertEqual(
            self.summary["weakest_pair"],
            self.summary["pairs"][-1],
        )

    def test_10_mean_correlation(self):
        self.assertAlmostEqual(
            self.summary["mean_correlation"],
            float(np.mean(self.values)),
            places=12,
        )

    def test_11_mean_absolute_correlation(self):
        self.assertAlmostEqual(
            self.summary["mean_absolute_correlation"],
            float(np.mean(np.abs(self.values))),
            places=12,
        )

    def test_12_median_absolute_correlation(self):
        self.assertAlmostEqual(
            self.summary["median_absolute_correlation"],
            float(np.median(np.abs(self.values))),
            places=12,
        )

    def test_13_minimum_and_maximum(self):
        self.assertAlmostEqual(
            self.summary["min_correlation"],
            float(np.min(self.values)),
            places=12,
        )

        self.assertAlmostEqual(
            self.summary["max_correlation"],
            float(np.max(self.values)),
            places=12,
        )

    def test_14_zero_correlation_summary(self):
        result = z.summarize_correlation_pairs(
            np.eye(4),
            z.FEATURE_NAMES,
        )

        self.assertEqual(
            result["direction_counts"]["Zerowa"],
            6,
        )

        self.assertEqual(
            result["strength_counts"]["Bardzo slaba"],
            6,
        )

        for key in (
            "mean_correlation",
            "mean_absolute_correlation",
            "median_absolute_correlation",
            "min_correlation",
            "max_correlation",
        ):
            self.assertEqual(result[key], 0.0)

    def test_15_independent_pair_copies(self):
        result = z.summarize_correlation_pairs(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

        self.assertIsNot(
            result["strongest_pair"],
            result["pairs"][0],
        )

        self.assertIsNot(
            result["weakest_pair"],
            result["pairs"][-1],
        )

        result["strongest_pair"]["rank"] = 999

        self.assertEqual(
            result["pairs"][0]["rank"],
            1,
        )


# ============================================================
# 36. TESTY FORMATOWANIA RANKINGU KORELACJI
# ============================================================

class TestCorrelationRankingFormatting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.report = z.format_correlation_ranking(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

    def test_01_return_string(self):
        self.assertIsInstance(self.report, str)

    def test_02_report_title(self):
        self.assertIn(
            "RANKING WSZYSTKICH PAR KORELACJI",
            self.report,
        )

    def test_03_feature_names(self):
        for name in z.FEATURE_NAMES:
            self.assertIn(name, self.report)

    def test_04_all_reference_values(self):
        values = (
            "+0.937594",
            "+0.860892",
            "+0.844824",
            "-0.436561",
            "-0.391267",
            "-0.333790",
        )

        for value in values:
            with self.subTest(value=value):
                self.assertIn(value, self.report)

    def test_05_direction_summary(self):
        self.assertIn(
            "PODSUMOWANIE KIERUNKOW",
            self.report,
        )

    def test_06_strength_summary(self):
        self.assertIn(
            "PODSUMOWANIE SILY KORELACJI",
            self.report,
        )

    def test_07_statistics_section(self):
        self.assertIn(
            "STATYSTYKI KORELACJI",
            self.report,
        )

    def test_08_causality_warning(self):
        self.assertIn(
            "Korelacja nie oznacza przyczynowosci.",
            self.report,
        )

    def test_09_repeatability(self):
        self.assertEqual(
            self.report,
            z.format_correlation_ranking(
                EXPECTED_CORRELATION,
                z.FEATURE_NAMES,
            ),
        )

    def test_10_no_mutation(self):
        matrix = EXPECTED_CORRELATION.copy()
        before = matrix.copy()

        names = list(z.FEATURE_NAMES)
        names_before = names.copy()

        z.format_correlation_ranking(
            matrix,
            names,
        )

        np.testing.assert_array_equal(matrix, before)
        self.assertEqual(names, names_before)


# ============================================================
# 37. TESTY WYSWIETLANIA RANKINGU KORELACJI
# ============================================================

class TestCorrelationRankingPrinting(unittest.TestCase):

    def test_01_return_none(self):
        import io
        from contextlib import redirect_stdout

        with redirect_stdout(io.StringIO()):
            result = z.print_correlation_ranking(
                EXPECTED_CORRELATION,
                z.FEATURE_NAMES,
            )

        self.assertIsNone(result)

    def test_02_output_matches_formatter(self):
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            z.print_correlation_ranking(
                EXPECTED_CORRELATION,
                z.FEATURE_NAMES,
            )

        expected = z.format_correlation_ranking(
            EXPECTED_CORRELATION,
            z.FEATURE_NAMES,
        )

        self.assertEqual(
            output.getvalue(),
            expected + "\n",
        )

    def test_03_no_mutation(self):
        import io
        from contextlib import redirect_stdout

        matrix = EXPECTED_CORRELATION.copy()
        before = matrix.copy()

        with redirect_stdout(io.StringIO()):
            z.print_correlation_ranking(
                matrix,
                z.FEATURE_NAMES,
            )

        np.testing.assert_array_equal(matrix, before)

    def test_04_generated_dataset_integration(self):
        import io
        from contextlib import redirect_stdout

        X, _, names, _ = reference_flowers()

        correlation = z.calculate_correlation_matrix(X)

        output = io.StringIO()

        with redirect_stdout(output):
            z.print_correlation_ranking(
                correlation,
                names,
            )

        report = output.getvalue()

        self.assertIn("petal_length", report)
        self.assertIn("petal_width", report)
        self.assertIn("+0.937594", report)

    def test_05_invalid_input(self):
        import io
        from contextlib import redirect_stdout

        with redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                z.print_correlation_ranking(
                    np.ones((2, 3)),
                    ["a", "b"],
                )


# ============================================================
# 38. TESTY FORMATOWANIA TABEL MACIERZY
# ============================================================

class TestMatrixTableFormatting(unittest.TestCase):

    def setUp(self):
        self.matrix = np.array([
            [1.0, -0.5],
            [-0.5, 2.0],
        ])

        self.names = ["feature_a", "feature_b"]

    def test_01_return_string(self):
        result = z.format_matrix_table(
            self.matrix, self.names, "TEST"
        )
        self.assertIsInstance(result, str)

    def test_02_title(self):
        result = z.format_matrix_table(
            self.matrix, self.names, "TEST MATRIX"
        )
        self.assertIn("TEST MATRIX", result)

    def test_03_feature_names(self):
        result = z.format_matrix_table(
            self.matrix, self.names, "TEST"
        )
        for name in self.names:
            self.assertGreaterEqual(result.count(name), 2)

    def test_04_default_precision(self):
        result = z.format_matrix_table(
            self.matrix, self.names, "TEST"
        )
        self.assertIn("1.000000", result)
        self.assertIn("-0.500000", result)
        self.assertIn("2.000000", result)

    def test_05_custom_precision(self):
        result = z.format_matrix_table(
            self.matrix, self.names, "TEST", decimals=3
        )
        self.assertIn("-0.500", result)
        self.assertNotIn("-0.500000", result)

    def test_06_invalid_matrix_shape(self):
        with self.assertRaises(ValueError):
            z.format_matrix_table(
                np.ones((2, 3)), self.names, "TEST"
            )

    def test_07_invalid_name_count(self):
        with self.assertRaises(ValueError):
            z.format_matrix_table(
                self.matrix, ["a"], "TEST"
            )

    def test_08_duplicate_names(self):
        with self.assertRaises(ValueError):
            z.format_matrix_table(
                self.matrix, ["a", "a"], "TEST"
            )

    def test_09_invalid_precision(self):
        for decimals in (-1, 17):
            with self.subTest(decimals=decimals):
                with self.assertRaises(ValueError):
                    z.format_matrix_table(
                        self.matrix,
                        self.names,
                        "TEST",
                        decimals=decimals,
                    )

    def test_10_no_mutation(self):
        before = self.matrix.copy()
        names_before = self.names.copy()

        z.format_matrix_table(
            self.matrix, self.names, "TEST"
        )

        np.testing.assert_array_equal(
            self.matrix, before
        )
        self.assertEqual(self.names, names_before)


# ============================================================
# 39. TESTY RAPORTU KOWARIANCJI
# ============================================================

class TestCovarianceReportFormatting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, cls.names, _ = reference_flowers()
        cls.report = z.format_covariance_report(
            cls.X, cls.names
        )

    def test_01_return_string(self):
        self.assertIsInstance(self.report, str)

    def test_02_report_title(self):
        self.assertIn(
            "ANALIZA MACIERZY KOWARIANCJI",
            self.report,
        )

    def test_03_reference_values(self):
        for value in (
            "0.569072",
            "0.176168",
            "3.004024",
            "0.597162",
            "1.255777",
            "-0.317585",
        ):
            with self.subTest(value=value):
                self.assertIn(value, self.report)

    def test_04_feature_names_and_status(self):
        for name in self.names:
            self.assertIn(name, self.report)

        self.assertIn(
            "STATUS KOWARIANCJI: PASS",
            self.report,
        )

    def test_05_repeatability_and_no_mutation(self):
        X = self.X.copy()
        before = X.copy()

        result = z.format_covariance_report(
            X, self.names
        )

        self.assertEqual(result, self.report)
        np.testing.assert_array_equal(X, before)


# ============================================================
# 40. TESTY RAPORTU KORELACJI
# ============================================================

class TestCorrelationReportFormatting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, cls.names, _ = reference_flowers()
        cls.report = z.format_correlation_report(
            cls.X, cls.names
        )

    def test_01_return_string(self):
        self.assertIsInstance(self.report, str)

    def test_02_report_title(self):
        self.assertIn(
            "MACIERZ KORELACJI PEARSONA",
            self.report,
        )

    def test_03_reference_values(self):
        for value in (
            "1.000000",
            "0.937594",
            "0.860892",
            "0.844824",
            "-0.436561",
            "-0.391267",
            "-0.333790",
        ):
            with self.subTest(value=value):
                self.assertIn(value, self.report)

    def test_04_feature_names_and_status(self):
        for name in self.names:
            self.assertIn(name, self.report)

        self.assertIn(
            "STATUS KORELACJI: PASS",
            self.report,
        )

    def test_05_repeatability_and_no_mutation(self):
        X = self.X.copy()
        before = X.copy()

        result = z.format_correlation_report(
            X, self.names
        )

        self.assertEqual(result, self.report)
        np.testing.assert_array_equal(X, before)


# ============================================================
# 41. TESTY WALIDACJI ROZMIARU PODGLADU
# ============================================================

class TestPreviewSizeValidation(unittest.TestCase):

    def test_01_default_size(self):
        self.assertEqual(
            z.validate_preview_size(10, 150), 10
        )

    def test_02_single_observation(self):
        self.assertEqual(
            z.validate_preview_size(1, 150), 1
        )

    def test_03_full_dataset(self):
        self.assertEqual(
            z.validate_preview_size(150, 150), 150
        )

    def test_04_numpy_integer(self):
        result = z.validate_preview_size(
            np.int64(10), np.int64(150)
        )
        self.assertEqual(result, 10)
        self.assertIsInstance(result, int)

    def test_05_zero_size(self):
        with self.assertRaises(ValueError):
            z.validate_preview_size(0, 150)

    def test_06_negative_size(self):
        with self.assertRaises(ValueError):
            z.validate_preview_size(-1, 150)

    def test_07_excessive_size(self):
        with self.assertRaises(ValueError):
            z.validate_preview_size(151, 150)

    def test_08_invalid_sample_count(self):
        for count in (0, -1):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    z.validate_preview_size(1, count)

    def test_09_invalid_size_types(self):
        for value in (
            True, np.bool_(False), 10.0, "10", None
        ):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_preview_size(value, 150)

    def test_10_invalid_sample_count_types(self):
        for value in (True, 150.0, "150", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_preview_size(10, value)


# ============================================================
# 42. TESTY EKSTRAKCJI WARTOSCI PARY CECH
# ============================================================

class TestCorrelationPairExtraction(unittest.TestCase):

    def setUp(self):
        self.X, _, _, _ = reference_flowers()
        self.indices = (2, 3)

    def test_01_return_array(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )
        self.assertIsInstance(result, np.ndarray)

    def test_02_default_shape(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )
        self.assertEqual(result.shape, (10, 2))

    def test_03_dtype(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )
        self.assertEqual(result.dtype, np.float64)

    def test_04_exact_dataset_values(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )
        np.testing.assert_array_equal(
            result, self.X[:10, [2, 3]]
        )

    def test_05_independent_reference_values(self):
        expected = np.array([
            [1.837703038113, 0.435141179098],
            [1.557528181425, 0.120939351914],
            [1.895729088688, 0.394447983857],
            [1.710379204013, -0.014823115721],
            [1.895302635588, 0.187518522253],
            [2.050143602403, 0.161367629483],
            [1.739539133499, 0.291361016091],
            [2.463741420392, 0.098396245904],
            [1.777190740159, 0.482243073180],
            [1.128983452939, 0.362648196956],
        ])

        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )

        np.testing.assert_allclose(
            result, expected, atol=1e-10, rtol=0.0
        )

    def test_06_reverse_indices(self):
        result = z.extract_correlation_pair_values(
            self.X, (3, 2)
        )
        np.testing.assert_array_equal(
            result, self.X[:10, [3, 2]]
        )

    def test_07_single_observation(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices, 1
        )
        self.assertEqual(result.shape, (1, 2))

    def test_08_full_dataset(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices, 150
        )
        np.testing.assert_array_equal(
            result, self.X[:, [2, 3]]
        )

    def test_09_independent_memory(self):
        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )
        self.assertFalse(
            np.shares_memory(result, self.X)
        )

    def test_10_no_mutation(self):
        before = self.X.copy()

        result = z.extract_correlation_pair_values(
            self.X, self.indices
        )

        result[0, 0] = 999.0

        np.testing.assert_array_equal(self.X, before)

    def test_11_duplicate_indices(self):
        with self.assertRaises(ValueError):
            z.extract_correlation_pair_values(
                self.X, (2, 2)
            )

    def test_12_out_of_range_indices(self):
        for indices in ((-1, 2), (2, 4), (10, 11)):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    z.extract_correlation_pair_values(
                        self.X, indices
                    )

    def test_13_invalid_index_types(self):
        for indices in (
            (True, 2),
            (2.0, 3),
            ("2", 3),
            [2, 3],
        ):
            with self.subTest(indices=indices):
                with self.assertRaises(TypeError):
                    z.extract_correlation_pair_values(
                        self.X, indices
                    )

    def test_14_invalid_index_count(self):
        for indices in ((), (2,), (0, 1, 2)):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    z.extract_correlation_pair_values(
                        self.X, indices
                    )

    def test_15_invalid_preview_size(self):
        for size in (0, -1, 151):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    z.extract_correlation_pair_values(
                        self.X, self.indices, size
                    )


# ============================================================
# 43. TESTY FORMATOWANIA PODGLADU PARY CECH
# ============================================================

class TestCorrelationPairPreviewFormatting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, _, cls.names, _ = reference_flowers()

        cls.report = z.format_correlation_pair_preview(
            cls.X, cls.names
        )

    def test_01_return_string(self):
        self.assertIsInstance(self.report, str)

    def test_02_report_title(self):
        self.assertIn(
            "PODGLAD NAJSILNIEJ SKORELOWANYCH CECH",
            self.report,
        )

    def test_03_feature_names(self):
        self.assertIn("petal_length", self.report)
        self.assertIn("petal_width", self.report)

    def test_04_reference_correlation(self):
        self.assertIn("+0.937594", self.report)

    def test_05_strength_and_direction(self):
        self.assertIn("Bardzo silna", self.report)
        self.assertIn("Dodatnia", self.report)

    def test_06_all_preview_values(self):
        for first, second in self.X[:10, [2, 3]]:
            with self.subTest(first=first, second=second):
                self.assertIn(
                    f"{first:.6f}", self.report
                )
                self.assertIn(
                    f"{second:.6f}", self.report
                )

    def test_07_exact_table_rows(self):
        rows = []

        for line in self.report.splitlines():
            parts = line.split()

            if len(parts) == 3 and parts[0].isdigit():
                rows.append([
                    int(parts[0]),
                    float(parts[1]),
                    float(parts[2]),
                ])

        self.assertEqual(len(rows), 10)

        np.testing.assert_array_equal(
            np.array(rows)[:, 0],
            np.arange(1, 11),
        )

        np.testing.assert_allclose(
            np.array(rows)[:, 1:],
            self.X[:10, [2, 3]],
            atol=5.1e-7,
            rtol=0.0,
        )

    def test_08_custom_preview_size(self):
        report = z.format_correlation_pair_preview(
            self.X, self.names, 3
        )

        rows = [
            line for line in report.splitlines()
            if len(line.split()) == 3
            and line.split()[0].isdigit()
        ]

        self.assertEqual(len(rows), 3)

    def test_09_causality_warning(self):
        self.assertIn(
            "Korelacja nie oznacza przyczynowosci.",
            self.report,
        )

    def test_10_repeatability_and_no_mutation(self):
        X = self.X.copy()
        before = X.copy()

        result = z.format_correlation_pair_preview(
            X, self.names
        )

        self.assertEqual(result, self.report)
        np.testing.assert_array_equal(X, before)


# ============================================================
# 44. TESTY WYSWIETLANIA PODGLADU PARY CECH
# ============================================================

class TestCorrelationPairPreviewPrinting(unittest.TestCase):

    def setUp(self):
        self.X, _, self.names, _ = reference_flowers()

    def test_01_return_none(self):
        import io
        from contextlib import redirect_stdout

        with redirect_stdout(io.StringIO()):
            result = z.print_correlation_pair_preview(
                self.X, self.names
            )

        self.assertIsNone(result)

    def test_02_output_matches_formatter(self):
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            z.print_correlation_pair_preview(
                self.X, self.names
            )

        expected = z.format_correlation_pair_preview(
            self.X, self.names
        )

        self.assertEqual(
            output.getvalue(), expected + "\n"
        )

    def test_03_custom_preview_size(self):
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            z.print_correlation_pair_preview(
                self.X, self.names, 5
            )

        expected = z.format_correlation_pair_preview(
            self.X, self.names, 5
        )

        self.assertEqual(
            output.getvalue(), expected + "\n"
        )

    def test_04_no_mutation(self):
        import io
        from contextlib import redirect_stdout

        before = self.X.copy()

        with redirect_stdout(io.StringIO()):
            z.print_correlation_pair_preview(
                self.X, self.names
            )

        np.testing.assert_array_equal(
            self.X, before
        )

    def test_05_invalid_preview_size(self):
        import io
        from contextlib import redirect_stdout

        with redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                z.print_correlation_pair_preview(
                    self.X, self.names, 151
                )


# ============================================================
# 45. TESTY INTEGRACYJNE WYMAGAN ZADANIA
# ============================================================

class TestTaskRequirementsIntegration(unittest.TestCase):

    def setUp(self):
        self.X, self.y, self.names, self.targets = (
            reference_flowers()
        )

        self.result = z.verify_task_requirements(
            self.X,
            self.y,
            self.names,
            self.targets,
        )

    def test_01_return_dictionary(self):
        self.assertIsInstance(self.result, dict)

    def test_02_required_keys(self):
        required = {
            "checks",
            "passed",
            "failed",
            "total",
            "success_rate",
            "all_passed",
            "strongest",
            "covariance_max_error",
            "correlation_max_error",
        }

        self.assertTrue(
            required.issubset(self.result)
        )

    def test_03_all_requirements_pass(self):
        self.assertTrue(self.result["all_passed"])

        self.assertTrue(
            all(self.result["checks"].values())
        )

    def test_04_counter_consistency(self):
        checks = self.result["checks"]

        self.assertGreater(len(checks), 0)

        self.assertEqual(
            self.result["total"], len(checks)
        )

        self.assertEqual(
            self.result["passed"],
            sum(checks.values()),
        )

        self.assertEqual(
            self.result["passed"]
            + self.result["failed"],
            self.result["total"],
        )

    def test_05_success_rate(self):
        self.assertEqual(
            self.result["success_rate"], 100.0
        )

        self.assertEqual(
            self.result["failed"], 0
        )

    def test_06_strongest_pair(self):
        strongest = self.result["strongest"]

        self.assertEqual(
            strongest["indices"], (2, 3)
        )

        self.assertEqual(
            strongest["feature_1"], "petal_length"
        )

        self.assertEqual(
            strongest["feature_2"], "petal_width"
        )

        self.assertAlmostEqual(
            strongest["correlation"],
            0.937594287120,
            places=10,
        )

    def test_07_numerical_accuracy(self):
        for key in (
            "covariance_max_error",
            "correlation_max_error",
        ):
            with self.subTest(key=key):
                error = self.result[key]

                self.assertTrue(np.isfinite(error))
                self.assertGreaterEqual(error, 0.0)
                self.assertLessEqual(error, 1e-10)

    def test_08_invalid_dataset(self):
        X = self.X.copy()
        X[0, 0] = np.nan

        with self.assertRaises(ValueError):
            z.verify_task_requirements(
                X,
                self.y,
                self.names,
                self.targets,
            )

    def test_09_repeatability(self):
        result = z.verify_task_requirements(
            self.X,
            self.y,
            self.names,
            self.targets,
        )

        self.assertEqual(result, self.result)

    def test_10_no_mutation(self):
        X_before = self.X.copy()
        y_before = self.y.copy()
        names_before = self.names.copy()
        targets_before = self.targets.copy()

        z.verify_task_requirements(
            self.X,
            self.y,
            self.names,
            self.targets,
        )

        np.testing.assert_array_equal(
            self.X, X_before
        )

        np.testing.assert_array_equal(
            self.y, y_before
        )

        self.assertEqual(
            self.names, names_before
        )

        self.assertEqual(
            self.targets, targets_before
        )


# ============================================================
# 46. TESTY INTEGRACYJNE FUNKCJI MAIN
# ============================================================

class TestMainIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            cls.exit_code = z.main()

        cls.output = output.getvalue()

    def test_01_success_exit_code(self):
        self.assertEqual(self.exit_code, 0)

    def test_02_exit_code_type(self):
        self.assertIsInstance(self.exit_code, int)

    def test_03_covariance_report(self):
        self.assertIn(
            "ANALIZA MACIERZY KOWARIANCJI",
            self.output,
        )

        self.assertIn(
            "STATUS KOWARIANCJI: PASS",
            self.output,
        )

    def test_04_correlation_report(self):
        self.assertIn(
            "MACIERZ KORELACJI PEARSONA",
            self.output,
        )

        self.assertIn(
            "STATUS KORELACJI: PASS",
            self.output,
        )

    def test_05_correlation_ranking(self):
        self.assertIn(
            "RANKING WSZYSTKICH PAR KORELACJI",
            self.output,
        )

    def test_06_pair_preview(self):
        self.assertIn(
            "PODGLAD NAJSILNIEJ SKORELOWANYCH CECH",
            self.output,
        )

        self.assertIn(
            "PIERWSZE 10 WARTOSCI PARY CECH",
            self.output,
        )

    def test_07_final_summary(self):
        self.assertIn(
            "PODSUMOWANIE KONCOWE ZADANIA 11",
            self.output,
        )

        self.assertIn(
            "STATUS KONCOWY: PASS",
            self.output,
        )

    def test_08_section_order(self):
        sections = (
            "ANALIZA MACIERZY KOWARIANCJI",
            "ANALIZA MACIERZY KORELACJI",
            "RANKING WSZYSTKICH PAR KORELACJI",
            "PODGLAD NAJSILNIEJ SKORELOWANYCH CECH",
            "PODSUMOWANIE KONCOWE ZADANIA 11",
        )

        positions = [
            self.output.index(section)
            for section in sections
        ]

        self.assertEqual(
            positions, sorted(positions)
        )

        self.assertEqual(
            len(positions), len(set(positions))
        )

    def test_09_repeatable_execution(self):
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            result = z.main()

        self.assertEqual(result, 0)

        self.assertEqual(
            output.getvalue(), self.output
        )

    def test_10_failure_exit_code(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        X, y, names, targets = reference_flowers()

        result = z.verify_task_requirements(
            X, y, names, targets
        )

        checks = result["checks"].copy()

        first_check = next(iter(checks))
        checks[first_check] = False

        passed = sum(checks.values())
        total = len(checks)

        failed_result = {
            **result,
            "checks": checks,
            "passed": passed,
            "failed": total - passed,
            "total": total,
            "success_rate": 100.0 * passed / total,
            "all_passed": False,
        }

        output = io.StringIO()

        with patch.object(
            z,
            "verify_task_requirements",
            return_value=failed_result,
        ):
            with redirect_stdout(output):
                exit_code = z.main()

        self.assertEqual(exit_code, 1)

        self.assertIn(
            "STATUS KONCOWY: FAIL",
            output.getvalue(),
        )


# ============================================================
# 47. TESTY URUCHAMIANIA PROGRAMU
# ============================================================

class TestProgramExecutionIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import subprocess
        import sys
        from pathlib import Path

        cls.program = Path(z.__file__).resolve()

        cls.command = [
            sys.executable,
            "-W",
            "error",
            str(cls.program),
        ]

        cls.result = subprocess.run(
            cls.command,
            cwd=cls.program.parent,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_01_script_exit_code(self):
        self.assertEqual(
            self.result.returncode, 0
        )

    def test_02_no_standard_errors(self):
        self.assertEqual(
            self.result.stderr, ""
        )

    def test_03_nonempty_output(self):
        self.assertTrue(
            self.result.stdout.strip()
        )

    def test_04_covariance_status(self):
        self.assertIn(
            "STATUS KOWARIANCJI: PASS",
            self.result.stdout,
        )

    def test_05_correlation_status(self):
        self.assertIn(
            "STATUS KORELACJI: PASS",
            self.result.stdout,
        )

    def test_06_final_status(self):
        self.assertIn(
            "STATUS KONCOWY: PASS",
            self.result.stdout,
        )

    def test_07_reference_correlation(self):
        self.assertIn(
            "+0.937594287120",
            self.result.stdout,
        )

    def test_08_import_without_side_effects(self):
        import subprocess
        import sys

        result = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-c",
                "import zadanie11",
            ],
            cwd=self.program.parent,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")

    def test_09_repeatable_script_execution(self):
        import subprocess

        result = subprocess.run(
            self.command,
            cwd=self.program.parent,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")

        self.assertEqual(
            result.stdout, self.result.stdout
        )

    def test_10_main_and_script_consistency(self):
        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            result = z.main()

        self.assertEqual(result, 0)

        self.assertEqual(
            output.getvalue(),
            self.result.stdout,
        )
