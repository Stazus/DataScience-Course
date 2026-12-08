"""
Lekcja 15 - Zadanie 9
Standaryzacja datasetu od zera.

Testy jednostkowe i integracyjne.

Zakres:
1. Konfiguracja programu.
2. Generator datasetu syntetycznego.
3. Walidacja danych.
4. Statystyki opisowe.
5. Parametry standaryzacji.
6. Standaryzacja i transformacja odwrotna.
7. Analiza i prezentacja wynikow.
8. Testy integracyjne.

Uruchomienie:
    python -m unittest -v zadanie9_test

Autor: Stanislaw Flak
"""

import ast
import io
import subprocess
import sys
import unittest

from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import zadanie9 as z


# ============================================================
# 7A.1 - TESTY KONFIGURACJI
# ============================================================


class TestConfiguration(unittest.TestCase):
    """Testy stalych konfiguracyjnych programu."""

    def test_01_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_02_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 9)

    def test_03_task_title(self):
        self.assertEqual(
            z.TASK_TITLE,
            "Standaryzacja datasetu od zera",
        )

    def test_04_task_difficulty(self):
        self.assertEqual(z.TASK_DIFFICULTY, "Sredni")

    def test_05_random_seed(self):
        self.assertEqual(z.RANDOM_SEED, 42)

    def test_06_n_per_class(self):
        self.assertEqual(z.N_PER_CLASS, 50)

    def test_07_n_classes(self):
        self.assertEqual(z.N_CLASSES, 3)

    def test_08_n_features(self):
        self.assertEqual(z.N_FEATURES, 4)

    def test_09_n_samples(self):
        self.assertEqual(z.N_SAMPLES, 150)

    def test_10_samples_consistency(self):
        self.assertEqual(
            z.N_SAMPLES,
            z.N_CLASSES * z.N_PER_CLASS,
        )

    def test_11_dataset_shape(self):
        self.assertEqual(z.DATASET_SHAPE, (150, 4))

    def test_12_labels_shape(self):
        self.assertEqual(z.LABELS_SHAPE, (150,))

    def test_13_statistics_shape(self):
        self.assertEqual(z.STATISTICS_SHAPE, (4,))

    def test_14_data_dtype(self):
        self.assertEqual(z.DATA_DTYPE, np.float64)

    def test_15_statistics_axis(self):
        self.assertEqual(z.STATISTICS_AXIS, 0)

    def test_16_std_ddof(self):
        self.assertEqual(z.STD_DDOF, 0)

    def test_17_target_mean(self):
        self.assertEqual(z.TARGET_MEAN, 0.0)

    def test_18_target_std(self):
        self.assertEqual(z.TARGET_STD, 1.0)

    def test_19_target_variance(self):
        self.assertEqual(z.TARGET_VARIANCE, 1.0)

    def test_20_target_variance_consistency(self):
        self.assertEqual(
            z.TARGET_VARIANCE,
            z.TARGET_STD ** 2,
        )

    def test_21_feature_names(self):
        self.assertEqual(
            z.FEATURE_NAMES,
            (
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width",
            ),
        )

    def test_22_target_names(self):
        self.assertEqual(
            z.TARGET_NAMES,
            ("A", "B", "C"),
        )

    def test_23_feature_names_count(self):
        self.assertEqual(
            len(z.FEATURE_NAMES),
            z.N_FEATURES,
        )

    def test_24_target_names_count(self):
        self.assertEqual(
            len(z.TARGET_NAMES),
            z.N_CLASSES,
        )

    def test_25_class_centers(self):
        self.assertEqual(
            z.CLASS_CENTERS,
            (
                (5.0, 3.4, 1.5, 0.2),
                (5.9, 2.8, 4.3, 1.3),
                (6.6, 3.0, 5.6, 2.0),
            ),
        )

    def test_26_class_centers_shape(self):
        self.assertEqual(
            np.asarray(z.CLASS_CENTERS).shape,
            (3, 4),
        )

    def test_27_feature_stds(self):
        self.assertEqual(
            z.FEATURE_STDS,
            (0.35, 0.35, 0.45, 0.25),
        )

    def test_28_positive_feature_stds(self):
        self.assertTrue(
            np.all(np.asarray(z.FEATURE_STDS) > 0)
        )

    def test_29_standardization_atol(self):
        self.assertEqual(
            z.STANDARDIZATION_ATOL,
            1e-12,
        )

    def test_30_restoration_atol(self):
        self.assertEqual(
            z.RESTORATION_ATOL,
            1e-14,
        )

    def test_31_reference_atol(self):
        self.assertEqual(z.REFERENCE_ATOL, 1e-10)

    def test_32_float64_epsilon(self):
        self.assertEqual(
            z.FLOAT64_EPSILON,
            np.finfo(np.float64).eps,
        )

    def test_33_default_zero_std_policy(self):
        self.assertEqual(
            z.DEFAULT_ZERO_STD_POLICY,
            "unit_scale",
        )

    def test_34_supported_zero_std_policies(self):
        self.assertEqual(
            z.SUPPORTED_ZERO_STD_POLICIES,
            ("raise", "unit_scale"),
        )

    def test_35_default_policy_supported(self):
        self.assertIn(
            z.DEFAULT_ZERO_STD_POLICY,
            z.SUPPORTED_ZERO_STD_POLICIES,
        )

    def test_36_standardization_formula(self):
        self.assertEqual(
            z.STANDARDIZATION_FORMULA,
            "(X - mean) / std",
        )

    def test_37_inverse_formula(self):
        self.assertEqual(
            z.INVERSE_FORMULA,
            "X_std * std + mean",
        )

    def test_38_error_formula(self):
        self.assertEqual(
            z.ERROR_FORMULA,
            "np.abs(X_restored - X).max()",
        )

    def test_39_preview_rows(self):
        self.assertEqual(z.PREVIEW_ROWS, 5)

    def test_40_presentation_configuration(self):
        self.assertEqual(z.TABLE_WIDTH, 100)
        self.assertEqual(z.BAR_WIDTH, 40)
        self.assertEqual(z.DECIMAL_PLACES, 6)
        self.assertEqual(z.ERROR_DECIMAL_PLACES, 16)
        self.assertEqual(z.REFERENCE_DECIMAL_PLACES, 10)


# ============================================================
# 7A.2 - TESTY GENERATORA DATASETU
# ============================================================


class TestSyntheticFlowers(unittest.TestCase):
    """Testy generatora syntetycznych kwiatow."""

    @classmethod
    def setUpClass(cls):
        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.make_synthetic_flowers(seed=42)

    def test_01_matrix_type(self):
        self.assertIsInstance(self.X, np.ndarray)

    def test_02_labels_type(self):
        self.assertIsInstance(self.y, np.ndarray)

    def test_03_matrix_shape(self):
        self.assertEqual(self.X.shape, (150, 4))

    def test_04_labels_shape(self):
        self.assertEqual(self.y.shape, (150,))

    def test_05_matrix_dtype(self):
        self.assertEqual(self.X.dtype, np.float64)

    def test_06_labels_dtype(self):
        self.assertTrue(
            np.issubdtype(self.y.dtype, np.integer)
        )

    def test_07_matrix_finite(self):
        self.assertTrue(np.all(np.isfinite(self.X)))

    def test_08_labels_finite(self):
        self.assertTrue(np.all(np.isfinite(self.y)))

    def test_09_feature_names(self):
        self.assertEqual(
            self.features,
            [
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width",
            ],
        )

    def test_10_target_names(self):
        self.assertEqual(
            self.targets,
            ["A", "B", "C"],
        )

    def test_11_unique_labels(self):
        np.testing.assert_array_equal(
            np.unique(self.y),
            [0, 1, 2],
        )

    def test_12_balanced_classes(self):
        np.testing.assert_array_equal(
            np.bincount(self.y),
            [50, 50, 50],
        )

    def test_13_labels_order(self):
        np.testing.assert_array_equal(
            self.y,
            np.repeat([0, 1, 2], 50),
        )

    def test_14_reference_first_rows(self):
        expected = np.array([
            [5.1066509779, 3.0360055628,
             1.8377030381, 0.4351411791],
            [4.3171376840, 2.9442371726,
             1.5575281814, 0.1209393519],
            [4.9941195949, 3.1014346253,
             1.8957290887, 0.3944479839],
            [5.0231107441, 3.7945344224,
             1.7103792040, -0.0148231157],
            [5.1290627744, 3.0643910897,
             1.8953026356, 0.1875185223],
        ])

        np.testing.assert_allclose(
            self.X[:5],
            expected,
            atol=1e-10,
            rtol=0,
        )

    def test_15_same_seed_reproducibility(self):
        X2, y2, f2, t2 = (
            z.make_synthetic_flowers(seed=42)
        )

        np.testing.assert_array_equal(self.X, X2)
        np.testing.assert_array_equal(self.y, y2)

        self.assertEqual(self.features, f2)
        self.assertEqual(self.targets, t2)

    def test_16_different_seed(self):
        X2, y2, _, _ = (
            z.make_synthetic_flowers(seed=43)
        )

        self.assertFalse(np.array_equal(self.X, X2))

        np.testing.assert_array_equal(self.y, y2)

    def test_17_custom_sample_counts(self):
        for count in (1, 2, 5, 10, 25, 100):
            with self.subTest(n_per_class=count):

                X, y, features, targets = (
                    z.make_synthetic_flowers(
                        seed=42,
                        n_per_class=count,
                    )
                )

                self.assertEqual(
                    X.shape,
                    (3 * count, 4),
                )

                self.assertEqual(
                    y.shape,
                    (3 * count,),
                )

                np.testing.assert_array_equal(
                    np.bincount(y),
                    [count, count, count],
                )

                self.assertEqual(
                    features,
                    self.features,
                )

                self.assertEqual(
                    targets,
                    self.targets,
                )

    def test_18_independent_matrix_memory(self):
        X2, y2, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.assertFalse(
            np.shares_memory(self.X, X2)
        )

        self.assertFalse(
            np.shares_memory(self.y, y2)
        )

    def test_19_independent_names(self):
        _, _, f2, t2 = (
            z.make_synthetic_flowers(seed=42)
        )

        self.assertIsNot(self.features, f2)
        self.assertIsNot(self.targets, t2)

        f2[0] = "changed"
        t2[0] = "changed"

        self.assertEqual(
            self.features[0],
            "sepal_length",
        )

        self.assertEqual(self.targets[0], "A")

    def test_20_independent_numpy_reference(self):
        rng = np.random.default_rng(42)

        centers = [
            [5.0, 3.4, 1.5, 0.2],
            [5.9, 2.8, 4.3, 1.3],
            [6.6, 3.0, 5.6, 2.0],
        ]

        stds = [0.35, 0.35, 0.45, 0.25]

        expected = np.vstack([
            rng.normal(
                loc=center,
                scale=stds,
                size=(50, 4),
            )
            for center in centers
        ])

        np.testing.assert_array_equal(
            self.X,
            expected,
        )


class TestGenerateDataset(unittest.TestCase):
    """Testy funkcji generujacej dataset."""

    @classmethod
    def setUpClass(cls):
        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.generate_dataset()

    def test_01_default_matrix_shape(self):
        self.assertEqual(self.X.shape, (150, 4))

    def test_02_default_labels_shape(self):
        self.assertEqual(self.y.shape, (150,))

    def test_03_default_matrix_dtype(self):
        self.assertEqual(self.X.dtype, np.float64)

    def test_04_default_generator_equivalence(self):
        X2, y2, f2, t2 = (
            z.make_synthetic_flowers(seed=42)
        )

        np.testing.assert_array_equal(self.X, X2)
        np.testing.assert_array_equal(self.y, y2)

        self.assertEqual(self.features, f2)
        self.assertEqual(self.targets, t2)

    def test_05_custom_seed(self):
        X, y, features, targets = (
            z.generate_dataset(seed=123)
        )

        X2, y2, f2, t2 = (
            z.make_synthetic_flowers(seed=123)
        )

        np.testing.assert_array_equal(X, X2)
        np.testing.assert_array_equal(y, y2)

        self.assertEqual(features, f2)
        self.assertEqual(targets, t2)

    def test_06_custom_sample_count(self):
        X, y, _, _ = z.generate_dataset(
            seed=42,
            n_per_class=7,
        )

        self.assertEqual(X.shape, (21, 4))
        self.assertEqual(y.shape, (21,))

        np.testing.assert_array_equal(
            np.bincount(y),
            [7, 7, 7],
        )

    def test_07_reference_mean(self):
        expected = [
            5.8201159758,
            3.0528740331,
            3.7968987681,
            1.1615170531,
        ]

        np.testing.assert_allclose(
            np.mean(self.X, axis=0),
            expected,
            atol=1e-10,
            rtol=0,
        )

    def test_08_reference_std(self):
        expected = [
            0.7518498614,
            0.4183219814,
            1.7274249220,
            0.7701822314,
        ]

        np.testing.assert_allclose(
            np.std(self.X, axis=0, ddof=0),
            expected,
            atol=1e-10,
            rtol=0,
        )


class TestDatasetInfo(unittest.TestCase):
    """Testy metadanych datasetu."""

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

    def test_01_result_type(self):
        self.assertIsInstance(self.info, dict)

    def test_02_expected_keys(self):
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

    def test_03_dimensions(self):
        self.assertEqual(self.info["n_samples"], 150)
        self.assertEqual(self.info["n_features"], 4)
        self.assertEqual(self.info["n_classes"], 3)

    def test_04_shapes(self):
        self.assertEqual(
            self.info["matrix_shape"],
            (150, 4),
        )

        self.assertEqual(
            self.info["labels_shape"],
            (150,),
        )

    def test_05_dtypes(self):
        self.assertEqual(
            self.info["matrix_dtype"],
            str(self.X.dtype),
        )

        self.assertEqual(
            self.info["labels_dtype"],
            str(self.y.dtype),
        )

    def test_06_matrix_size(self):
        self.assertEqual(
            self.info["matrix_size"],
            600,
        )

    def test_07_memory_sizes(self):
        self.assertEqual(
            self.info["matrix_nbytes"],
            self.X.nbytes,
        )

        self.assertEqual(
            self.info["labels_nbytes"],
            self.y.nbytes,
        )

        self.assertEqual(
            self.info["total_nbytes"],
            self.X.nbytes + self.y.nbytes,
        )

    def test_08_feature_names(self):
        self.assertEqual(
            self.info["feature_names"],
            tuple(self.features),
        )

    def test_09_target_names(self):
        self.assertEqual(
            self.info["target_names"],
            tuple(self.targets),
        )

    def test_10_class_counts(self):
        self.assertEqual(
            self.info["class_counts"],
            {"A": 50, "B": 50, "C": 50},
        )

    def test_11_dataset_flags(self):
        self.assertTrue(self.info["balanced"])
        self.assertTrue(self.info["all_finite"])

    def test_12_custom_dataset_info(self):
        X, y, features, targets = (
            z.generate_dataset(n_per_class=7)
        )

        info = z.dataset_info(
            X,
            y,
            features,
            targets,
            n_per_class=7,
        )

        self.assertEqual(info["n_samples"], 21)
        self.assertEqual(info["n_features"], 4)
        self.assertEqual(info["n_classes"], 3)
        self.assertEqual(info["matrix_shape"], (21, 4))
        self.assertEqual(info["labels_shape"], (21,))
        self.assertEqual(info["matrix_size"], 84)

        self.assertEqual(
            info["class_counts"],
            {"A": 7, "B": 7, "C": 7},
        )

        self.assertEqual(
            info["total_nbytes"],
            X.nbytes + y.nbytes,
        )

        self.assertTrue(info["balanced"])
        self.assertTrue(info["all_finite"])


# ============================================================
# 7A.3 - TESTY WALIDACJI DANYCH
# ============================================================


class TestValidateSeed(unittest.TestCase):
    """Testy walidacji ziarna generatora."""

    def test_01_default_seed(self):
        z.validate_seed(42)

    def test_02_zero_seed(self):
        z.validate_seed(0)

    def test_03_positive_seeds(self):
        for seed in (1, 10, 100, 12345):
            with self.subTest(seed=seed):
                z.validate_seed(seed)

    def test_04_negative_seed(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_seed(-1)

    def test_05_float_seed(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_seed(42.5)

    def test_06_string_seed(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_seed("42")

    def test_07_boolean_seed(self):
        for seed in (True, False):
            with self.subTest(seed=seed):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_seed(seed)

    def test_08_none_seed(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_seed(None)


class TestValidateSampleCount(unittest.TestCase):
    """Testy walidacji liczebnosci klas."""

    def test_01_default_count(self):
        z.validate_sample_count(50)

    def test_02_minimum_count(self):
        z.validate_sample_count(1)

    def test_03_positive_counts(self):
        for count in (2, 5, 10, 100, 1000):
            with self.subTest(count=count):
                z.validate_sample_count(count)

    def test_04_zero_count(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_sample_count(0)

    def test_05_negative_count(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_sample_count(-10)

    def test_06_float_count(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_sample_count(50.5)

    def test_07_boolean_count(self):
        for count in (True, False):
            with self.subTest(count=count):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_sample_count(count)

    def test_08_invalid_count_types(self):
        for count in ("50", None, [], {}):
            with self.subTest(count=count):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_sample_count(count)


class TestValidateGeneratedDataset(unittest.TestCase):
    """Testy walidacji kompletnego datasetu."""

    def setUp(self):
        (
            self.X,
            self.y,
            self.features,
            self.targets,
        ) = z.generate_dataset()

    def validate(self, X=None, y=None,
                 features=None, targets=None,
                 n_per_class=50):

        z.validate_generated_dataset(
            self.X if X is None else X,
            self.y if y is None else y,
            self.features if features is None else features,
            self.targets if targets is None else targets,
            n_per_class=n_per_class,
        )

    def test_01_valid_default_dataset(self):
        self.validate()

    def test_02_valid_custom_dataset(self):
        for count in (1, 5, 10, 100):
            with self.subTest(count=count):

                X, y, features, targets = (
                    z.generate_dataset(
                        n_per_class=count
                    )
                )

                z.validate_generated_dataset(
                    X,
                    y,
                    features,
                    targets,
                    n_per_class=count,
                )

    def test_03_invalid_matrix_rows(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(X=self.X[:-1])

    def test_04_invalid_matrix_columns(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(X=self.X[:, :3])

    def test_05_invalid_labels_shape(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(y=self.y.reshape(-1, 1))

    def test_06_invalid_labels_length(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(y=self.y[:-1])

    def test_07_nan_in_matrix(self):
        X = self.X.copy()
        X[0, 0] = np.nan

        with self.assertRaises((TypeError, ValueError)):
            self.validate(X=X)

    def test_08_infinity_in_matrix(self):
        for value in (np.inf, -np.inf):
            with self.subTest(value=value):

                X = self.X.copy()
                X[0, 0] = value

                with self.assertRaises((TypeError, ValueError)):
                    self.validate(X=X)

    def test_09_invalid_class_label(self):
        y = self.y.copy()
        y[0] = 99

        with self.assertRaises((TypeError, ValueError)):
            self.validate(y=y)

    def test_10_unbalanced_classes(self):
        y = self.y.copy()
        y[0] = 1

        with self.assertRaises((TypeError, ValueError)):
            self.validate(y=y)

    def test_11_invalid_feature_names_count(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(features=self.features[:-1])

    def test_12_invalid_target_names_count(self):
        with self.assertRaises((TypeError, ValueError)):
            self.validate(targets=self.targets[:-1])


class TestValidateMatrix(unittest.TestCase):
    """Testy walidacji macierzy numerycznych."""

    def test_01_valid_float64_matrix(self):
        z.validate_matrix(
            np.array([[1.0, 2.0], [3.0, 4.0]])
        )

    def test_02_valid_integer_matrix(self):
        z.validate_matrix(
            np.array([[1, 2], [3, 4]])
        )

    def test_03_valid_float32_matrix(self):
        z.validate_matrix(
            np.ones((3, 4), dtype=np.float32)
        )

    def test_04_valid_single_row(self):
        z.validate_matrix(
            np.array([[1.0, 2.0, 3.0]])
        )

    def test_05_valid_single_column(self):
        z.validate_matrix(
            np.array([[1.0], [2.0], [3.0]])
        )

    def test_06_valid_single_value(self):
        z.validate_matrix(
            np.array([[7.0]])
        )

    def test_07_valid_negative_values(self):
        z.validate_matrix(
            np.array([[-1.0, -2.0], [-3.0, -4.0]])
        )

    def test_08_invalid_non_array(self):
        for X in (None, [[1, 2]], "matrix", 42):
            with self.subTest(X=X):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_matrix(X)

    def test_09_invalid_dimensions(self):
        arrays = (
            np.array(1.0),
            np.array([1.0, 2.0]),
            np.ones((2, 2, 2)),
        )

        for X in arrays:
            with self.subTest(shape=X.shape):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_matrix(X)

    def test_10_empty_matrix(self):
        for shape in ((0, 4), (4, 0), (0, 0)):
            with self.subTest(shape=shape):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_matrix(np.empty(shape))

    def test_11_nan_matrix(self):
        X = np.array([[1.0, np.nan]])

        with self.assertRaises((TypeError, ValueError)):
            z.validate_matrix(X)

    def test_12_infinite_matrix(self):
        for value in (np.inf, -np.inf):
            with self.subTest(value=value):

                X = np.array([[1.0, value]])

                with self.assertRaises((TypeError, ValueError)):
                    z.validate_matrix(X)

    def test_13_invalid_string_matrix(self):
        X = np.array([["a", "b"]])

        with self.assertRaises((TypeError, ValueError)):
            z.validate_matrix(X)

    def test_14_invalid_complex_matrix(self):
        X = np.array([[1 + 2j, 3 + 4j]])

        with self.assertRaises((TypeError, ValueError)):
            z.validate_matrix(X)


class TestToFloatMatrix(unittest.TestCase):
    """Testy bezpiecznej konwersji do float64."""

    def test_01_float64_output(self):
        X = np.array([[1.0, 2.0]])

        result = z.to_float_matrix(X)

        self.assertEqual(result.dtype, np.float64)

    def test_02_integer_conversion(self):
        X = np.array([[1, 2], [3, 4]])

        result = z.to_float_matrix(X)

        self.assertEqual(result.dtype, np.float64)

        np.testing.assert_array_equal(result, X)

    def test_03_float32_conversion(self):
        X = np.array(
            [[1.25, 2.5]],
            dtype=np.float32,
        )

        result = z.to_float_matrix(X)

        self.assertEqual(result.dtype, np.float64)

        np.testing.assert_array_equal(result, X)

    def test_04_supported_numeric_dtypes(self):
        dtypes = (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.float16,
            np.float32,
            np.float64,
        )

        for dtype in dtypes:
            with self.subTest(dtype=dtype):

                X = np.array(
                    [[1, 2], [3, 4]],
                    dtype=dtype,
                )

                result = z.to_float_matrix(X)

                self.assertEqual(
                    result.dtype,
                    np.float64,
                )

                np.testing.assert_array_equal(
                    result,
                    X,
                )

    def test_05_shape_preserved(self):
        for shape in ((1, 1), (1, 4), (4, 1), (150, 4)):
            with self.subTest(shape=shape):

                X = np.ones(shape)

                result = z.to_float_matrix(X)

                self.assertEqual(
                    result.shape,
                    X.shape,
                )

    def test_06_independent_memory(self):
        X = np.array([[1.0, 2.0]])

        result = z.to_float_matrix(X)

        self.assertIsNot(result, X)

        self.assertFalse(
            np.shares_memory(result, X)
        )

    def test_07_original_not_modified(self):
        X = np.array([[1.0, 2.0]])
        original = X.copy()

        result = z.to_float_matrix(X)

        result[0, 0] = 999.0

        np.testing.assert_array_equal(
            X,
            original,
        )

    def test_08_invalid_input_rejected(self):
        arrays = (
            None,
            [[1, 2]],
            np.array([1, 2]),
            np.empty((0, 2)),
            np.array([[np.nan]]),
            np.array([[np.inf]]),
            np.array([["invalid"]]),
            np.array([[1 + 2j]]),
        )

        for X in arrays:
            with self.subTest(X=X):
                with self.assertRaises((TypeError, ValueError)):
                    z.to_float_matrix(X)


# ============================================================
# 7B.1 - WALIDACJA PARAMETROW STATYSTYCZNYCH
# ============================================================


class TestValidateDDoF(unittest.TestCase):
    """Testy parametru stopni swobody."""

    def test_01_default_ddof(self):
        z.validate_ddof(
            ddof=0,
            n_samples=150,
        )

    def test_02_sample_ddof(self):
        z.validate_ddof(
            ddof=1,
            n_samples=150,
        )

    def test_03_single_observation(self):
        z.validate_ddof(
            ddof=0,
            n_samples=1,
        )

    def test_04_maximum_valid_ddof(self):
        for n in (2, 5, 10, 150):
            with self.subTest(n_samples=n):

                z.validate_ddof(
                    ddof=n - 1,
                    n_samples=n,
                )

    def test_05_negative_ddof(self):
        for ddof in (-1, -2, -100):
            with self.subTest(ddof=ddof):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_ddof(
                        ddof=ddof,
                        n_samples=150,
                    )

    def test_06_ddof_equal_to_sample_count(self):
        for n in (1, 2, 10, 150):
            with self.subTest(n_samples=n):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_ddof(
                        ddof=n,
                        n_samples=n,
                    )

    def test_07_ddof_above_sample_count(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_ddof(
                ddof=151,
                n_samples=150,
            )

    def test_08_float_ddof(self):
        for ddof in (0.0, 1.0, 0.5):
            with self.subTest(ddof=ddof):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_ddof(
                        ddof=ddof,
                        n_samples=150,
                    )

    def test_09_boolean_ddof(self):
        for ddof in (True, False):
            with self.subTest(ddof=ddof):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_ddof(
                        ddof=ddof,
                        n_samples=150,
                    )

    def test_10_invalid_ddof_types(self):
        for ddof in ("0", "1", None, [], {}):
            with self.subTest(ddof=ddof):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_ddof(
                        ddof=ddof,
                        n_samples=150,
                    )


class TestValidateStatistics(unittest.TestCase):
    """Testy walidacji sredniej i odchylenia."""

    def setUp(self):
        self.mean = np.array(
            [1.0, 2.0, 3.0, 4.0]
        )

        self.std = np.array(
            [0.5, 1.0, 1.5, 2.0]
        )

    def test_01_valid_statistics(self):
        z.validate_statistics(
            self.mean,
            self.std,
            n_features=4,
        )

    def test_02_zero_standard_deviation(self):
        std = np.zeros(4)

        z.validate_statistics(
            self.mean,
            std,
            n_features=4,
        )

    def test_03_negative_mean_values(self):
        mean = np.array(
            [-1.0, -2.0, -3.0, -4.0]
        )

        z.validate_statistics(
            mean,
            self.std,
            n_features=4,
        )

    def test_04_single_feature(self):
        z.validate_statistics(
            np.array([2.0]),
            np.array([0.5]),
            n_features=1,
        )

    def test_05_invalid_mean_shape(self):
        arrays = (
            np.ones(3),
            np.ones(5),
            np.ones((1, 4)),
            np.ones((4, 1)),
        )

        for mean in arrays:
            with self.subTest(shape=mean.shape):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_statistics(
                        mean,
                        self.std,
                        n_features=4,
                    )

    def test_06_invalid_std_shape(self):
        arrays = (
            np.ones(3),
            np.ones(5),
            np.ones((1, 4)),
            np.ones((4, 1)),
        )

        for std in arrays:
            with self.subTest(shape=std.shape):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_statistics(
                        self.mean,
                        std,
                        n_features=4,
                    )

    def test_07_negative_std(self):
        std = self.std.copy()
        std[0] = -1.0

        with self.assertRaises((TypeError, ValueError)):
            z.validate_statistics(
                self.mean,
                std,
                n_features=4,
            )

    def test_08_nonfinite_mean(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):

                mean = self.mean.copy()
                mean[0] = value

                with self.assertRaises((TypeError, ValueError)):
                    z.validate_statistics(
                        mean,
                        self.std,
                        n_features=4,
                    )

    def test_09_nonfinite_std(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):

                std = self.std.copy()
                std[0] = value

                with self.assertRaises((TypeError, ValueError)):
                    z.validate_statistics(
                        self.mean,
                        std,
                        n_features=4,
                    )

    def test_10_inputs_not_modified(self):
        mean_original = self.mean.copy()
        std_original = self.std.copy()

        z.validate_statistics(
            self.mean,
            self.std,
            n_features=4,
        )

        np.testing.assert_array_equal(
            self.mean,
            mean_original,
        )

        np.testing.assert_array_equal(
            self.std,
            std_original,
        )


# ============================================================
# 7B.2 - TESTY OBLICZANIA STATYSTYK
# ============================================================


class TestCalculateMean(unittest.TestCase):
    """Testy obliczania sredniej per kolumna."""

    def test_01_known_values(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        np.testing.assert_array_equal(
            z.calculate_mean(X),
            [3.0, 4.0],
        )

    def test_02_reference_dataset(self):
        X, _, _, _ = z.generate_dataset()

        expected = [
            5.8201159758,
            3.0528740331,
            3.7968987681,
            1.1615170531,
        ]

        np.testing.assert_allclose(
            z.calculate_mean(X),
            expected,
            atol=1e-10,
            rtol=0,
        )

    def test_03_numpy_equivalence(self):
        rng = np.random.default_rng(42)

        for shape in ((2, 2), (10, 3), (150, 4)):
            with self.subTest(shape=shape):

                X = rng.normal(size=shape)

                np.testing.assert_allclose(
                    z.calculate_mean(X),
                    np.mean(X, axis=0),
                    atol=1e-12,
                    rtol=0,
                )

    def test_04_zero_matrix(self):
        np.testing.assert_array_equal(
            z.calculate_mean(np.zeros((5, 4))),
            np.zeros(4),
        )

    def test_05_constant_matrix(self):
        np.testing.assert_array_equal(
            z.calculate_mean(np.full((5, 4), 7.0)),
            np.full(4, 7.0),
        )

    def test_06_negative_values(self):
        X = np.array([
            [-1.0, -2.0],
            [-3.0, -4.0],
        ])

        np.testing.assert_array_equal(
            z.calculate_mean(X),
            [-2.0, -3.0],
        )

    def test_07_single_row(self):
        X = np.array([[1.0, 2.0, 3.0]])

        np.testing.assert_array_equal(
            z.calculate_mean(X),
            [1.0, 2.0, 3.0],
        )

    def test_08_single_column(self):
        X = np.array([[1.0], [3.0], [5.0]])

        np.testing.assert_array_equal(
            z.calculate_mean(X),
            [3.0],
        )

    def test_09_dtype_and_input_integrity(self):
        X = np.array([[1, 2], [3, 4]])
        original = X.copy()

        result = z.calculate_mean(X)

        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, (2,))

        self.assertFalse(
            np.shares_memory(X, result)
        )

        np.testing.assert_array_equal(X, original)

    def test_10_invalid_inputs(self):
        arrays = (
            None,
            [[1, 2]],
            np.array([1.0, 2.0]),
            np.empty((0, 4)),
            np.array([[np.nan]]),
            np.array([[np.inf]]),
        )

        for X in arrays:
            with self.subTest(X=X):
                with self.assertRaises((TypeError, ValueError)):
                    z.calculate_mean(X)


class TestCalculateVariance(unittest.TestCase):
    """Testy wariancji populacyjnej i probkowej."""

    def test_01_population_variance(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        np.testing.assert_allclose(
            z.calculate_variance(X, ddof=0),
            [8.0 / 3.0, 8.0 / 3.0],
            atol=1e-12,
            rtol=0,
        )

    def test_02_sample_variance(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        np.testing.assert_allclose(
            z.calculate_variance(X, ddof=1),
            [4.0, 4.0],
            atol=1e-12,
            rtol=0,
        )

    def test_03_reference_dataset(self):
        X, _, _, _ = z.generate_dataset()

        np.testing.assert_allclose(
            z.calculate_variance(X, ddof=0),
            np.var(X, axis=0, ddof=0),
            atol=1e-12,
            rtol=0,
        )

    def test_04_numpy_equivalence(self):
        rng = np.random.default_rng(42)

        for shape in ((2, 2), (10, 3), (150, 4)):
            X = rng.normal(size=shape)

            for ddof in (0, 1):
                with self.subTest(shape=shape, ddof=ddof):

                    np.testing.assert_allclose(
                        z.calculate_variance(X, ddof=ddof),
                        np.var(X, axis=0, ddof=ddof),
                        atol=1e-12,
                        rtol=0,
                    )

    def test_05_constant_matrix(self):
        X = np.full((5, 4), 7.0)

        for ddof in (0, 1):
            with self.subTest(ddof=ddof):

                np.testing.assert_array_equal(
                    z.calculate_variance(X, ddof=ddof),
                    np.zeros(4),
                )

    def test_06_single_observation(self):
        X = np.array([[1.0, 2.0, 3.0]])

        np.testing.assert_array_equal(
            z.calculate_variance(X, ddof=0),
            np.zeros(3),
        )

    def test_07_translation_invariance(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        np.testing.assert_allclose(
            z.calculate_variance(X + 100.0),
            z.calculate_variance(X),
            atol=1e-12,
            rtol=0,
        )

    def test_08_scaling_property(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        np.testing.assert_allclose(
            z.calculate_variance(X * 3.0),
            z.calculate_variance(X) * 9.0,
            atol=1e-12,
            rtol=0,
        )

    def test_09_nonnegative_and_input_integrity(self):
        X, _, _, _ = z.generate_dataset()
        original = X.copy()

        result = z.calculate_variance(X)

        self.assertTrue(np.all(result >= 0))
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, (4,))

        np.testing.assert_array_equal(X, original)

    def test_10_invalid_ddof(self):
        X = np.ones((3, 2))

        for ddof in (-1, 3, 4, 0.5, True, None):
            with self.subTest(ddof=ddof):
                with self.assertRaises((TypeError, ValueError)):
                    z.calculate_variance(X, ddof=ddof)


class TestCalculateStd(unittest.TestCase):
    """Testy odchylenia standardowego."""

    def test_01_known_population_std(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        expected = np.sqrt(8.0 / 3.0)

        np.testing.assert_allclose(
            z.calculate_std(X, ddof=0),
            [expected, expected],
            atol=1e-12,
            rtol=0,
        )

    def test_02_known_sample_std(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        np.testing.assert_allclose(
            z.calculate_std(X, ddof=1),
            [2.0, 2.0],
            atol=1e-12,
            rtol=0,
        )

    def test_03_reference_dataset(self):
        X, _, _, _ = z.generate_dataset()

        expected = [
            0.7518498614,
            0.4183219814,
            1.7274249220,
            0.7701822314,
        ]

        np.testing.assert_allclose(
            z.calculate_std(X, ddof=0),
            expected,
            atol=1e-10,
            rtol=0,
        )

    def test_04_numpy_equivalence(self):
        rng = np.random.default_rng(42)

        for shape in ((2, 2), (10, 3), (150, 4)):
            X = rng.normal(size=shape)

            for ddof in (0, 1):
                with self.subTest(shape=shape, ddof=ddof):

                    np.testing.assert_allclose(
                        z.calculate_std(X, ddof=ddof),
                        np.std(X, axis=0, ddof=ddof),
                        atol=1e-12,
                        rtol=0,
                    )

    def test_05_constant_matrix(self):
        np.testing.assert_array_equal(
            z.calculate_std(np.full((5, 4), 7.0)),
            np.zeros(4),
        )

    def test_06_variance_relationship(self):
        X, _, _, _ = z.generate_dataset()

        for ddof in (0, 1):
            with self.subTest(ddof=ddof):

                np.testing.assert_allclose(
                    z.calculate_std(X, ddof=ddof) ** 2,
                    z.calculate_variance(X, ddof=ddof),
                    atol=1e-12,
                    rtol=0,
                )

    def test_07_translation_invariance(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
        ])

        np.testing.assert_allclose(
            z.calculate_std(X + 100.0),
            z.calculate_std(X),
            atol=1e-12,
            rtol=0,
        )

    def test_08_scaling_property(self):
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
        ])

        for factor in (-3.0, 0.0, 2.0):
            with self.subTest(factor=factor):

                np.testing.assert_allclose(
                    z.calculate_std(X * factor),
                    z.calculate_std(X) * abs(factor),
                    atol=1e-12,
                    rtol=0,
                )

    def test_09_dtype_and_input_integrity(self):
        X = np.array([[1, 2], [3, 4]])
        original = X.copy()

        result = z.calculate_std(X)

        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, (2,))
        self.assertTrue(np.all(result >= 0))

        np.testing.assert_array_equal(X, original)

    def test_10_invalid_ddof(self):
        X = np.ones((3, 2))

        for ddof in (-1, 3, 4, 0.5, True, None):
            with self.subTest(ddof=ddof):
                with self.assertRaises((TypeError, ValueError)):
                    z.calculate_std(X, ddof=ddof)


class TestCalculateStatistics(unittest.TestCase):
    """Testy kompletnego zestawu statystyk."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

    def test_01_result_type(self):
        result = z.calculate_statistics(self.X)

        self.assertIsInstance(result, dict)

    def test_02_required_keys(self):
        result = z.calculate_statistics(self.X)

        self.assertTrue(
            {"mean", "variance", "std"}.issubset(result)
        )

    def test_03_mean_equivalence(self):
        result = z.calculate_statistics(self.X)

        np.testing.assert_allclose(
            result["mean"],
            np.mean(self.X, axis=0),
            atol=1e-12,
            rtol=0,
        )

    def test_04_variance_equivalence(self):
        result = z.calculate_statistics(self.X)

        np.testing.assert_allclose(
            result["variance"],
            np.var(self.X, axis=0, ddof=0),
            atol=1e-12,
            rtol=0,
        )

    def test_05_std_equivalence(self):
        result = z.calculate_statistics(self.X)

        np.testing.assert_allclose(
            result["std"],
            np.std(self.X, axis=0, ddof=0),
            atol=1e-12,
            rtol=0,
        )

    def test_06_sample_statistics(self):
        result = z.calculate_statistics(
            self.X,
            ddof=1,
        )

        np.testing.assert_allclose(
            result["variance"],
            np.var(self.X, axis=0, ddof=1),
            atol=1e-12,
            rtol=0,
        )

        np.testing.assert_allclose(
            result["std"],
            np.std(self.X, axis=0, ddof=1),
            atol=1e-12,
            rtol=0,
        )

    def test_07_shapes_and_dtypes(self):
        result = z.calculate_statistics(self.X)

        for key in ("mean", "variance", "std"):
            with self.subTest(key=key):

                self.assertEqual(
                    result[key].shape,
                    (4,),
                )

                self.assertEqual(
                    result[key].dtype,
                    np.float64,
                )

                self.assertTrue(
                    np.all(np.isfinite(result[key]))
                )

    def test_08_constant_and_variable_features(self):
        X = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        result = z.calculate_statistics(X)

        np.testing.assert_allclose(
            result["mean"],
            [7.0, 3.0],
            atol=1e-12,
            rtol=0,
        )

        np.testing.assert_allclose(
            result["variance"],
            [0.0, 8.0 / 3.0],
            atol=1e-12,
            rtol=0,
        )

        np.testing.assert_allclose(
            result["std"],
            [0.0, np.sqrt(8.0 / 3.0)],
            atol=1e-12,
            rtol=0,
        )

    def test_09_independent_memory(self):
        original = self.X.copy()

        result = z.calculate_statistics(self.X)

        for key in ("mean", "variance", "std"):
            with self.subTest(key=key):

                self.assertFalse(
                    np.shares_memory(self.X, result[key])
                )

                result[key][0] = 999.0

        np.testing.assert_array_equal(
            self.X,
            original,
        )

    def test_10_invalid_inputs(self):
        arrays = (
            None,
            [[1, 2]],
            np.array([1.0, 2.0]),
            np.empty((0, 4)),
            np.array([[np.nan]]),
            np.array([[np.inf]]),
        )

        for X in arrays:
            with self.subTest(X=X):
                with self.assertRaises((TypeError, ValueError)):
                    z.calculate_statistics(X)


# ============================================================
# 7B.3 - TESTY PARAMETROW STANDARYZACJI
# ============================================================


class TestValidateZeroStdPolicy(unittest.TestCase):
    """Testy strategii obslugi zerowego odchylenia."""

    def test_01_unit_scale_policy(self):
        self.assertIsNone(
            z.validate_zero_std_policy("unit_scale")
        )

    def test_02_raise_policy(self):
        self.assertIsNone(
            z.validate_zero_std_policy("raise")
        )

    def test_03_default_policy(self):
        self.assertIsNone(
            z.validate_zero_std_policy(
                z.DEFAULT_ZERO_STD_POLICY
            )
        )

    def test_04_all_supported_policies(self):
        for policy in z.SUPPORTED_ZERO_STD_POLICIES:
            with self.subTest(policy=policy):
                self.assertIsNone(
                    z.validate_zero_std_policy(policy)
                )

    def test_05_unknown_policy(self):
        for policy in ("ignore", "skip", "zero", "invalid"):
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    z.validate_zero_std_policy(policy)

    def test_06_empty_policy(self):
        with self.assertRaises(ValueError):
            z.validate_zero_std_policy("")

    def test_07_case_sensitivity(self):
        for policy in ("RAISE", "UNIT_SCALE", "Raise"):
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    z.validate_zero_std_policy(policy)

    def test_08_invalid_policy_types(self):
        for policy in (None, 1, 0.5, True, [], {}):
            with self.subTest(policy=policy):
                with self.assertRaises(TypeError):
                    z.validate_zero_std_policy(policy)


class TestPrepareScale(unittest.TestCase):
    """Testy bezpiecznego wektora skalowania."""

    def test_01_positive_standard_deviations(self):
        std = np.array([0.5, 1.0, 2.0, 3.0])

        np.testing.assert_array_equal(
            z.prepare_scale(std),
            std,
        )

    def test_02_single_zero(self):
        std = np.array([0.0, 2.0, 3.0])

        np.testing.assert_array_equal(
            z.prepare_scale(std),
            [1.0, 2.0, 3.0],
        )

    def test_03_multiple_zeros(self):
        std = np.array([0.0, 2.0, 0.0, 4.0])

        np.testing.assert_array_equal(
            z.prepare_scale(std),
            [1.0, 2.0, 1.0, 4.0],
        )

    def test_04_all_zeros(self):
        np.testing.assert_array_equal(
            z.prepare_scale(np.zeros(4)),
            np.ones(4),
        )

    def test_05_raise_policy_positive_std(self):
        std = np.array([0.5, 2.0])

        np.testing.assert_array_equal(
            z.prepare_scale(std, policy="raise"),
            std,
        )

    def test_06_raise_policy_zero_std(self):
        std = np.array([0.0, 2.0])

        with self.assertRaises(ValueError):
            z.prepare_scale(std, policy="raise")

    def test_07_dtype_and_shape(self):
        for dtype in (np.int32, np.int64, np.float32, np.float64):
            with self.subTest(dtype=dtype):

                std = np.array([0, 2, 3], dtype=dtype)

                scale = z.prepare_scale(std)

                self.assertEqual(scale.dtype, np.float64)
                self.assertEqual(scale.shape, (3,))
                self.assertTrue(np.all(scale > 0))

    def test_08_independent_memory(self):
        std = np.array([0.0, 2.0, 3.0])
        original = std.copy()

        scale = z.prepare_scale(std)

        self.assertFalse(
            np.shares_memory(std, scale)
        )

        scale[0] = 999.0

        np.testing.assert_array_equal(
            std,
            original,
        )

    def test_09_invalid_standard_deviations(self):
        arrays = (
            np.array([-1.0, 2.0]),
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
            np.array([]),
            np.ones((2, 2)),
            np.array(1.0),
        )

        for std in arrays:
            with self.subTest(std=std):
                with self.assertRaises((TypeError, ValueError)):
                    z.prepare_scale(std)

    def test_10_invalid_types_and_policy(self):
        for std in (None, [1.0, 2.0], "invalid", 1.0):
            with self.subTest(std=std):
                with self.assertRaises(TypeError):
                    z.prepare_scale(std)

        with self.assertRaises(ValueError):
            z.prepare_scale(
                np.ones(3),
                policy="invalid",
            )


class TestFitStandardizer(unittest.TestCase):
    """Testy dopasowania parametrow standardyzatora."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

    def test_01_result_type(self):
        self.assertIsInstance(
            z.fit_standardizer(self.X),
            dict,
        )

    def test_02_exact_parameter_keys(self):
        params = z.fit_standardizer(self.X)

        expected = {
            "mean",
            "std",
            "scale",
            "zero_std_mask",
            "constant_mask",
            "n_features",
            "n_samples",
            "ddof",
            "policy",
        }

        self.assertEqual(set(params), expected)

    def test_03_mean_equivalence(self):
        params = z.fit_standardizer(self.X)

        np.testing.assert_allclose(
            params["mean"],
            np.mean(self.X, axis=0),
            atol=1e-12,
            rtol=0,
        )

    def test_04_std_equivalence(self):
        params = z.fit_standardizer(self.X)

        np.testing.assert_allclose(
            params["std"],
            np.std(self.X, axis=0, ddof=0),
            atol=1e-12,
            rtol=0,
        )

    def test_05_scale_equivalence(self):
        params = z.fit_standardizer(self.X)

        np.testing.assert_array_equal(
            params["scale"],
            params["std"],
        )

        self.assertTrue(
            np.all(params["scale"] > 0)
        )

    def test_06_reference_masks(self):
        params = z.fit_standardizer(self.X)

        for key in ("zero_std_mask", "constant_mask"):
            with self.subTest(key=key):

                np.testing.assert_array_equal(
                    params[key],
                    np.zeros(4, dtype=bool),
                )

                self.assertEqual(
                    params[key].dtype,
                    np.dtype(bool),
                )

    def test_07_metadata(self):
        params = z.fit_standardizer(self.X)

        self.assertEqual(params["n_samples"], 150)
        self.assertEqual(params["n_features"], 4)
        self.assertEqual(params["ddof"], 0)
        self.assertEqual(params["policy"], "unit_scale")

    def test_08_sample_standard_deviation(self):
        params = z.fit_standardizer(
            self.X,
            ddof=1,
        )

        self.assertEqual(params["ddof"], 1)

        np.testing.assert_allclose(
            params["std"],
            np.std(self.X, axis=0, ddof=1),
            atol=1e-12,
            rtol=0,
        )

    def test_09_constant_feature(self):
        X = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        params = z.fit_standardizer(X)

        np.testing.assert_array_equal(
            params["mean"],
            [7.0, 3.0],
        )

        np.testing.assert_allclose(
            params["std"],
            [0.0, np.sqrt(8.0 / 3.0)],
            atol=1e-12,
            rtol=0,
        )

        np.testing.assert_allclose(
            params["scale"],
            [1.0, np.sqrt(8.0 / 3.0)],
            atol=1e-12,
            rtol=0,
        )

        for key in ("zero_std_mask", "constant_mask"):
            np.testing.assert_array_equal(
                params[key],
                [True, False],
            )

    def test_10_all_constant_features(self):
        X = np.full((5, 4), 7.0)

        params = z.fit_standardizer(X)

        np.testing.assert_array_equal(
            params["mean"],
            np.full(4, 7.0),
        )

        np.testing.assert_array_equal(
            params["std"],
            np.zeros(4),
        )

        np.testing.assert_array_equal(
            params["scale"],
            np.ones(4),
        )

        np.testing.assert_array_equal(
            params["zero_std_mask"],
            np.ones(4, dtype=bool),
        )

    def test_11_raise_policy(self):
        params = z.fit_standardizer(
            self.X,
            policy="raise",
        )

        self.assertEqual(params["policy"], "raise")

        with self.assertRaises(ValueError):
            z.fit_standardizer(
                np.ones((5, 4)),
                policy="raise",
            )

    def test_12_independent_memory(self):
        original = self.X.copy()

        params1 = z.fit_standardizer(self.X)
        params2 = z.fit_standardizer(self.X)

        keys = (
            "mean",
            "std",
            "scale",
            "zero_std_mask",
            "constant_mask",
        )

        for key in keys:
            with self.subTest(key=key):

                self.assertFalse(
                    np.shares_memory(
                        self.X,
                        params1[key],
                    )
                )

                self.assertFalse(
                    np.shares_memory(
                        params1[key],
                        params2[key],
                    )
                )

        self.assertFalse(
            np.shares_memory(
                params1["std"],
                params1["scale"],
            )
        )

        params1["mean"][0] = 999.0

        np.testing.assert_array_equal(
            self.X,
            original,
        )

        self.assertNotEqual(
            params2["mean"][0],
            999.0,
        )


class TestValidateStandardizer(unittest.TestCase):
    """Testy walidacji dopasowanych parametrow."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

        self.params = z.fit_standardizer(self.X)

    def test_01_valid_reference_parameters(self):
        self.assertIsNone(
            z.validate_standardizer(
                self.params,
                n_features=4,
            )
        )

    def test_02_valid_constant_feature_parameters(self):
        X = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        params = z.fit_standardizer(X)

        self.assertIsNone(
            z.validate_standardizer(
                params,
                n_features=2,
            )
        )

    def test_03_invalid_parameter_types(self):
        for params in (None, [], (), 1, "invalid"):
            with self.subTest(params=params):
                with self.assertRaises(TypeError):
                    z.validate_standardizer(
                        params,
                        n_features=4,
                    )

    def test_04_missing_required_keys(self):
        for key in self.params:
            with self.subTest(key=key):

                params = self.params.copy()
                del params[key]

                with self.assertRaises(ValueError):
                    z.validate_standardizer(
                        params,
                        n_features=4,
                    )

    def test_05_invalid_feature_count(self):
        for n_features in (0, -1, 1, 3, 5, True, 4.5):
            with self.subTest(n_features=n_features):
                with self.assertRaises((TypeError, ValueError)):
                    z.validate_standardizer(
                        self.params,
                        n_features=n_features,
                    )

    def test_06_invalid_metadata(self):
        cases = (
            ("n_features", 3),
            ("n_samples", 0),
            ("ddof", -1),
            ("ddof", 150),
            ("ddof", True),
            ("policy", "invalid"),
        )

        for key, value in cases:
            with self.subTest(key=key, value=value):

                params = self.params.copy()
                params[key] = value

                with self.assertRaises((TypeError, ValueError)):
                    z.validate_standardizer(
                        params,
                        n_features=4,
                    )

    def test_07_invalid_statistics(self):
        cases = (
            ("mean", np.zeros(3)),
            ("mean", np.full(4, np.nan)),
            ("std", np.zeros(3)),
            ("std", np.full(4, -1.0)),
            ("std", np.full(4, np.inf)),
        )

        for key, value in cases:
            with self.subTest(key=key):

                params = self.params.copy()
                params[key] = value

                with self.assertRaises((TypeError, ValueError)):
                    z.validate_standardizer(
                        params,
                        n_features=4,
                    )

    def test_08_invalid_scale(self):
        scales = (
            np.zeros(4),
            np.full(4, -1.0),
            np.full(4, np.nan),
            np.full(4, np.inf),
            np.ones(3),
            self.params["scale"] * 2.0,
        )

        for scale in scales:
            with self.subTest(scale=scale):

                params = self.params.copy()
                params["scale"] = scale

                with self.assertRaises((TypeError, ValueError)):
                    z.validate_standardizer(
                        params,
                        n_features=4,
                    )

    def test_09_invalid_masks(self):
        masks = (
            [False, False, False, False],
            np.zeros(4, dtype=int),
            np.zeros(3, dtype=bool),
            np.zeros((2, 2), dtype=bool),
        )

        for key in ("zero_std_mask", "constant_mask"):
            for mask in masks:
                with self.subTest(key=key, mask=mask):

                    params = self.params.copy()
                    params[key] = mask

                    with self.assertRaises((TypeError, ValueError)):
                        z.validate_standardizer(
                            params,
                            n_features=4,
                        )

        params = self.params.copy()
        params["zero_std_mask"] = np.ones(4, dtype=bool)

        with self.assertRaises(ValueError):
            z.validate_standardizer(
                params,
                n_features=4,
            )

    def test_10_parameters_not_modified(self):
        original = {
            key: value.copy()
            if isinstance(value, np.ndarray)
            else value
            for key, value in self.params.items()
        }

        z.validate_standardizer(
            self.params,
            n_features=4,
        )

        for key, value in original.items():
            with self.subTest(key=key):

                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(
                        self.params[key],
                        value,
                    )
                else:
                    self.assertEqual(
                        self.params[key],
                        value,
                    )


# ============================================================
# 7C.2 - TESTY TRANSFORMACJI
# ============================================================


class TestTransform(unittest.TestCase):
    """Testy standaryzacji przy zapisanych parametrach."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

        self.params = z.fit_standardizer(self.X)

    def test_01_result_type(self):
        result = z.transform(
            self.X,
            self.params,
        )

        self.assertIsInstance(
            result,
            np.ndarray,
        )

    def test_02_shape_preserved(self):
        result = z.transform(
            self.X,
            self.params,
        )

        self.assertEqual(
            result.shape,
            self.X.shape,
        )

        self.assertEqual(
            result.shape,
            (150, 4),
        )

    def test_03_float64_output(self):
        result = z.transform(
            self.X,
            self.params,
        )

        self.assertEqual(
            result.dtype,
            np.float64,
        )

        self.assertTrue(
            np.isfinite(result).all()
        )

    def test_04_known_mathematical_values(self):
        X = np.array([
            [1.0, 10.0],
            [3.0, 20.0],
            [5.0, 30.0],
        ])

        params = z.fit_standardizer(X)

        result = z.transform(X, params)

        factor = np.sqrt(1.5)

        expected = np.array([
            [-factor, -factor],
            [0.0, 0.0],
            [factor, factor],
        ])

        np.testing.assert_allclose(
            result,
            expected,
            atol=1e-12,
            rtol=0,
        )

    def test_05_numpy_equivalence(self):
        expected = (
            self.X - np.mean(self.X, axis=0)
        ) / np.std(
            self.X,
            axis=0,
            ddof=0,
        )

        result = z.transform(
            self.X,
            self.params,
        )

        np.testing.assert_allclose(
            result,
            expected,
            atol=1e-12,
            rtol=0,
        )

    def test_06_reference_first_rows(self):
        result = z.transform(
            self.X,
            self.params,
        )

        expected = np.array(
            z.EXPECTED_STANDARDIZED_FIRST_ROWS,
            dtype=np.float64,
        )

        np.testing.assert_allclose(
            result[:5],
            expected,
            atol=z.REFERENCE_ATOL,
            rtol=0,
        )

    def test_07_zero_mean(self):
        result = z.transform(
            self.X,
            self.params,
        )

        np.testing.assert_allclose(
            np.mean(result, axis=0),
            np.zeros(4),
            atol=1e-12,
            rtol=0,
        )

    def test_08_unit_standard_deviation(self):
        for ddof in (0, 1):
            with self.subTest(ddof=ddof):

                params = z.fit_standardizer(
                    self.X,
                    ddof=ddof,
                )

                result = z.transform(
                    self.X,
                    params,
                )

                np.testing.assert_allclose(
                    np.std(
                        result,
                        axis=0,
                        ddof=ddof,
                    ),
                    np.ones(4),
                    atol=1e-12,
                    rtol=0,
                )

    def test_09_constant_feature(self):
        X = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        params = z.fit_standardizer(X)

        result = z.transform(X, params)

        np.testing.assert_array_equal(
            result[:, 0],
            np.zeros(3),
        )

        np.testing.assert_allclose(
            result[:, 1],
            [-np.sqrt(1.5), 0.0, np.sqrt(1.5)],
            atol=1e-12,
            rtol=0,
        )

        np.testing.assert_allclose(
            np.std(result, axis=0),
            [0.0, 1.0],
            atol=1e-12,
            rtol=0,
        )

    def test_10_all_constant_features(self):
        for value in (0.0, 1.0, 7.0, -5.0):
            with self.subTest(value=value):

                X = np.full(
                    (5, 4),
                    value,
                )

                params = z.fit_standardizer(X)

                result = z.transform(X, params)

                np.testing.assert_array_equal(
                    result,
                    np.zeros((5, 4)),
                )

    def test_11_new_observations(self):
        X_train = np.array([
            [1.0, 10.0],
            [3.0, 20.0],
            [5.0, 30.0],
        ])

        X_test = np.array([
            [7.0, 40.0],
            [9.0, 50.0],
        ])

        params = z.fit_standardizer(X_train)

        result = z.transform(
            X_test,
            params,
        )

        expected = (
            X_test - np.mean(X_train, axis=0)
        ) / np.std(
            X_train,
            axis=0,
        )

        self.assertEqual(
            result.shape,
            (2, 2),
        )

        np.testing.assert_allclose(
            result,
            expected,
            atol=1e-12,
            rtol=0,
        )

        self.assertFalse(
            np.allclose(
                np.mean(result, axis=0),
                0.0,
            )
        )

    def test_12_supported_numeric_dtypes(self):
        dtypes = (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.float16,
            np.float32,
            np.float64,
        )

        for dtype in dtypes:
            with self.subTest(dtype=dtype):

                X = np.array([
                    [1, 2],
                    [3, 4],
                    [5, 6],
                ], dtype=dtype)

                params = z.fit_standardizer(X)

                result = z.transform(
                    X,
                    params,
                )

                reference = X.astype(
                    np.float64
                )

                expected = (
                    reference
                    - reference.mean(axis=0)
                ) / reference.std(axis=0)

                self.assertEqual(
                    result.dtype,
                    np.float64,
                )

                np.testing.assert_allclose(
                    result,
                    expected,
                    atol=1e-12,
                    rtol=0,
                )

    def test_13_memory_and_input_integrity(self):
        original = self.X.copy()

        original_params = {
            key: value.copy()
            if isinstance(value, np.ndarray)
            else value
            for key, value in self.params.items()
        }

        result1 = z.transform(
            self.X,
            self.params,
        )

        result2 = z.transform(
            self.X,
            self.params,
        )

        self.assertFalse(
            np.shares_memory(
                self.X,
                result1,
            )
        )

        self.assertFalse(
            np.shares_memory(
                result1,
                result2,
            )
        )

        result1[0, 0] = 999.0

        self.assertNotEqual(
            result2[0, 0],
            999.0,
        )

        np.testing.assert_array_equal(
            self.X,
            original,
        )

        for key, value in original_params.items():
            with self.subTest(key=key):

                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(
                        self.params[key],
                        value,
                    )
                else:
                    self.assertEqual(
                        self.params[key],
                        value,
                    )

    def test_14_invalid_inputs(self):
        invalid_matrices = (
            None,
            [],
            "invalid",
            np.array([1.0, 2.0]),
            np.empty((0, 4)),
            np.empty((3, 0)),
            np.ones((3, 2)),
            np.ones((3, 5)),
            np.full((3, 4), np.nan),
            np.full((3, 4), np.inf),
            np.full((3, 4), -np.inf),
            np.ones((3, 4), dtype=complex),
        )

        for X in invalid_matrices:
            with self.subTest(X=X):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.transform(
                        X,
                        self.params,
                    )

        for params in (None, {}, [], "invalid"):
            with self.subTest(params=params):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.transform(
                        self.X,
                        params,
                    )

    def test_15_numerical_overflow(self):
        limit = np.finfo(np.float64).max

        params = z.fit_standardizer(
            np.array([
                [-0.5],
                [0.5],
            ])
        )

        X = np.array([
            [limit],
        ])

        with self.assertRaises(OverflowError):
            z.transform(X, params)

        params = z.fit_standardizer(
            np.zeros((2, 1))
        )

        params["mean"][0] = -limit

        with self.assertRaises(OverflowError):
            z.transform(X, params)


# ============================================================
# 7C.3 - TESTY TRANSFORMACJI ODWROTNEJ
# ============================================================


class TestInverseTransform(unittest.TestCase):
    """Testy odtwarzania danych w oryginalnej skali."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

        self.params = z.fit_standardizer(self.X)

        self.X_std = z.transform(
            self.X,
            self.params,
        )

    def test_01_result_type(self):
        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        self.assertIsInstance(
            result,
            np.ndarray,
        )

    def test_02_shape_preserved(self):
        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        self.assertEqual(
            result.shape,
            self.X.shape,
        )

        self.assertEqual(
            result.shape,
            (150, 4),
        )

    def test_03_float64_output(self):
        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        self.assertEqual(
            result.dtype,
            np.dtype(np.float64),
        )

    def test_04_known_mathematical_values(self):
        X = np.array([
            [1.0, 10.0],
            [3.0, 30.0],
        ])

        params = z.fit_standardizer(X)

        X_std = np.array([
            [-1.0, -1.0],
            [1.0, 1.0],
        ])

        result = z.inverse_transform(
            X_std,
            params,
        )

        np.testing.assert_array_equal(
            result,
            X,
        )

    def test_05_numpy_equivalence(self):
        expected = (
            self.X_std
            * self.params["scale"]
            + self.params["mean"]
        )

        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        np.testing.assert_array_equal(
            result,
            expected,
        )

    def test_06_reference_dataset_restoration(self):
        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        np.testing.assert_allclose(
            result,
            self.X,
            rtol=0,
            atol=1e-14,
        )

        self.assertTrue(
            np.isfinite(result).all()
        )

    def test_07_maximum_reconstruction_error(self):
        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        max_error = np.abs(
            result - self.X
        ).max()

        self.assertLessEqual(
            max_error,
            1e-14,
        )

    def test_08_reference_first_rows(self):
        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        expected = np.array(
            z.EXPECTED_FIRST_ROWS,
            dtype=np.float64,
        )

        np.testing.assert_allclose(
            result[:5],
            expected,
            rtol=0,
            atol=1e-10,
        )

    def test_09_constant_feature(self):
        X = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        X_std, params = z.fit_transform(X)

        result = z.inverse_transform(
            X_std,
            params,
        )

        np.testing.assert_array_equal(
            result[:, 0],
            np.full(3, 7.0),
        )

        np.testing.assert_allclose(
            result,
            X,
            rtol=0,
            atol=1e-14,
        )

    def test_10_all_constant_features(self):
        for value in (0.0, 1.0, 7.0, -5.0):

            with self.subTest(value=value):

                X = np.full(
                    (5, 4),
                    value,
                )

                X_std, params = z.fit_transform(X)

                result = z.inverse_transform(
                    X_std,
                    params,
                )

                np.testing.assert_array_equal(
                    X_std,
                    np.zeros((5, 4)),
                )

                np.testing.assert_array_equal(
                    result,
                    X,
                )

    def test_11_new_observations(self):
        X_train = np.array([
            [1.0, 10.0],
            [3.0, 30.0],
        ])

        X_new = np.array([
            [5.0, 50.0],
            [-1.0, -10.0],
            [2.0, 20.0],
        ])

        params = z.fit_standardizer(
            X_train
        )

        X_new_std = z.transform(
            X_new,
            params,
        )

        result = z.inverse_transform(
            X_new_std,
            params,
        )

        np.testing.assert_allclose(
            result,
            X_new,
            rtol=0,
            atol=1e-14,
        )

        self.assertEqual(
            result.shape,
            (3, 2),
        )

    def test_12_supported_numeric_dtypes(self):
        dtypes = (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.float16,
            np.float32,
            np.float64,
        )

        for dtype in dtypes:

            with self.subTest(dtype=dtype):

                X_std = np.array([
                    [0, 1, 2, 3],
                    [1, 2, 3, 4],
                ], dtype=dtype)

                expected = (
                    X_std.astype(np.float64)
                    * self.params["scale"]
                    + self.params["mean"]
                )

                result = z.inverse_transform(
                    X_std,
                    self.params,
                )

                self.assertEqual(
                    result.dtype,
                    np.dtype(np.float64),
                )

                np.testing.assert_array_equal(
                    result,
                    expected,
                )

    def test_13_memory_and_input_integrity(self):
        X_std_before = self.X_std.copy()

        params_before = {
            key: (
                value.copy()
                if isinstance(value, np.ndarray)
                else value
            )
            for key, value in self.params.items()
        }

        result = z.inverse_transform(
            self.X_std,
            self.params,
        )

        self.assertFalse(
            np.shares_memory(
                result,
                self.X_std,
            )
        )

        np.testing.assert_array_equal(
            self.X_std,
            X_std_before,
        )

        for key, value in self.params.items():

            with self.subTest(parameter=key):

                if isinstance(value, np.ndarray):

                    np.testing.assert_array_equal(
                        value,
                        params_before[key],
                    )

                    self.assertFalse(
                        np.shares_memory(
                            result,
                            value,
                        )
                    )

                else:

                    self.assertEqual(
                        value,
                        params_before[key],
                    )

    def test_14_invalid_inputs(self):
        invalid_matrices = (
            None,
            [[1, 2, 3, 4]],
            np.array([1, 2, 3, 4]),
            np.empty((0, 4)),
            np.ones((3, 2)),
            np.full((2, 4), np.nan),
            np.full((2, 4), np.inf),
            np.full((2, 4), "abc"),
            np.full((2, 4), 1 + 2j),
        )

        for matrix in invalid_matrices:

            with self.subTest(matrix=matrix):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.inverse_transform(
                        matrix,
                        self.params,
                    )

        for params in (None, {}, "invalid"):

            with self.subTest(params=params):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.inverse_transform(
                        self.X_std,
                        params,
                    )

    def test_15_numerical_overflow(self):
        X = np.array([
            [-2.0],
            [2.0],
        ])

        params = z.fit_standardizer(X)

        X_std = np.array([
            [np.finfo(np.float64).max],
        ])

        with self.assertRaises(OverflowError):

            z.inverse_transform(
                X_std,
                params,
            )



# ============================================================
# 7C.4 - TESTY FIT_TRANSFORM
# ============================================================


class TestFitTransform(unittest.TestCase):
    """Testy lacznego dopasowania i standaryzacji danych."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

    def test_01_result_structure(self):
        result = z.fit_transform(self.X)

        self.assertIsInstance(
            result,
            tuple,
        )

        self.assertEqual(
            len(result),
            2,
        )

        self.assertIsInstance(
            result[0],
            np.ndarray,
        )

        self.assertIsInstance(
            result[1],
            dict,
        )

    def test_02_shape_and_dtype(self):
        X_std, params = z.fit_transform(
            self.X
        )

        self.assertEqual(
            X_std.shape,
            (150, 4),
        )

        self.assertEqual(
            X_std.dtype,
            np.dtype(np.float64),
        )

        self.assertTrue(
            np.isfinite(X_std).all()
        )

    def test_03_parameter_keys(self):
        _, params = z.fit_transform(
            self.X
        )

        expected_keys = {
            "mean",
            "std",
            "scale",
            "zero_std_mask",
            "constant_mask",
            "n_features",
            "n_samples",
            "ddof",
            "policy",
        }

        self.assertEqual(
            set(params),
            expected_keys,
        )

        self.assertEqual(
            params["n_features"],
            4,
        )

        self.assertEqual(
            params["n_samples"],
            150,
        )

        self.assertEqual(
            params["ddof"],
            0,
        )

        self.assertEqual(
            params["policy"],
            "unit_scale",
        )

    def test_04_separate_fit_and_transform(self):
        expected_params = z.fit_standardizer(
            self.X
        )

        expected_X_std = z.transform(
            self.X,
            expected_params,
        )

        X_std, params = z.fit_transform(
            self.X
        )

        np.testing.assert_array_equal(
            X_std,
            expected_X_std,
        )

        for key in expected_params:

            with self.subTest(parameter=key):

                expected = expected_params[key]

                if isinstance(expected, np.ndarray):

                    np.testing.assert_array_equal(
                        params[key],
                        expected,
                    )

                else:

                    self.assertEqual(
                        params[key],
                        expected,
                    )

    def test_05_reference_dataset(self):
        X_std, params = z.fit_transform(
            self.X
        )

        expected = (
            self.X
            - np.mean(self.X, axis=0)
        ) / np.std(
            self.X,
            axis=0,
            ddof=0,
        )

        np.testing.assert_allclose(
            X_std,
            expected,
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            X_std.mean(axis=0),
            np.zeros(4),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            X_std.std(axis=0),
            np.ones(4),
            rtol=0,
            atol=1e-12,
        )

        restored = z.inverse_transform(
            X_std,
            params,
        )

        np.testing.assert_allclose(
            restored,
            self.X,
            rtol=0,
            atol=1e-14,
        )

    def test_06_sample_standardization(self):
        X_std, params = z.fit_transform(
            self.X,
            ddof=1,
        )

        self.assertEqual(
            params["ddof"],
            1,
        )

        np.testing.assert_allclose(
            params["std"],
            np.std(self.X, axis=0, ddof=1),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            X_std.mean(axis=0),
            np.zeros(4),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            X_std.std(axis=0, ddof=1),
            np.ones(4),
            rtol=0,
            atol=1e-12,
        )

    def test_07_constant_features(self):
        X = np.array([
            [7.0, 1.0, 5.0],
            [7.0, 3.0, 5.0],
            [7.0, 5.0, 5.0],
        ])

        X_std, params = z.fit_transform(
            X,
            policy="unit_scale",
        )

        np.testing.assert_array_equal(
            params["zero_std_mask"],
            [True, False, True],
        )

        np.testing.assert_array_equal(
            params["constant_mask"],
            [True, False, True],
        )

        np.testing.assert_array_equal(
            X_std[:, [0, 2]],
            np.zeros((3, 2)),
        )

        np.testing.assert_allclose(
            X_std.std(axis=0),
            [0.0, 1.0, 0.0],
            rtol=0,
            atol=1e-12,
        )

        restored = z.inverse_transform(
            X_std,
            params,
        )

        np.testing.assert_allclose(
            restored,
            X,
            rtol=0,
            atol=1e-14,
        )

    def test_08_raise_policy(self):
        X_std, params = z.fit_transform(
            self.X,
            policy="raise",
        )

        self.assertEqual(
            params["policy"],
            "raise",
        )

        self.assertTrue(
            np.isfinite(X_std).all()
        )

        X_constant = np.ones((5, 4))

        with self.assertRaises(
            (ValueError, ZeroDivisionError)
        ):
            z.fit_transform(
                X_constant,
                policy="raise",
            )

    def test_09_memory_and_input_integrity(self):
        original = self.X.copy()

        X_std, params = z.fit_transform(
            self.X
        )

        np.testing.assert_array_equal(
            self.X,
            original,
        )

        self.assertFalse(
            np.shares_memory(
                self.X,
                X_std,
            )
        )

        for key, value in params.items():

            if isinstance(value, np.ndarray):

                with self.subTest(parameter=key):

                    self.assertFalse(
                        np.shares_memory(
                            self.X,
                            value,
                        )
                    )

                    self.assertFalse(
                        np.shares_memory(
                            X_std,
                            value,
                        )
                    )

        X_std[0, 0] = 999.0

        np.testing.assert_array_equal(
            self.X,
            original,
        )

    def test_10_invalid_inputs(self):
        invalid_matrices = (
            None,
            [[1, 2], [3, 4]],
            np.array([1, 2, 3]),
            np.empty((0, 4)),
            np.full((2, 4), np.nan),
            np.full((2, 4), np.inf),
            np.full((2, 4), "abc"),
            np.full((2, 4), 1 + 2j),
        )

        for matrix in invalid_matrices:

            with self.subTest(matrix=matrix):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.fit_transform(matrix)

        for ddof in (-1, 150, 151, 0.5, True, None):

            with self.subTest(ddof=ddof):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.fit_transform(
                        self.X,
                        ddof=ddof,
                    )

        for policy in ("invalid", "", None, True):

            with self.subTest(policy=policy):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.fit_transform(
                        self.X,
                        policy=policy,
                    )



# ============================================================
# 7C.5 - TESTY BLEDU REKONSTRUKCJI
# ============================================================


class TestReconstructionError(unittest.TestCase):
    """Testy dokladnosci odtwarzania danych."""

    def setUp(self):
        self.X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
        ])

        self.restored = np.array([
            [1.0, 3.0],
            [1.0, 4.0],
        ])

    def test_01_result_structure(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        self.assertIsInstance(
            result,
            dict,
        )

        self.assertEqual(
            set(result),
            {
                "absolute_errors",
                "max_error",
                "mean_error",
                "rmse",
                "max_error_per_feature",
                "exact_match_count",
                "total_values",
            },
        )

    def test_02_identical_matrices(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.X.copy(),
        )

        np.testing.assert_array_equal(
            result["absolute_errors"],
            np.zeros_like(self.X),
        )

        self.assertEqual(result["max_error"], 0.0)
        self.assertEqual(result["mean_error"], 0.0)
        self.assertEqual(result["rmse"], 0.0)

        np.testing.assert_array_equal(
            result["max_error_per_feature"],
            [0.0, 0.0],
        )

        self.assertEqual(
            result["exact_match_count"],
            self.X.size,
        )

    def test_03_absolute_errors(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        expected = np.array([
            [0.0, 1.0],
            [2.0, 0.0],
        ])

        np.testing.assert_array_equal(
            result["absolute_errors"],
            expected,
        )

        self.assertEqual(
            result["absolute_errors"].shape,
            self.X.shape,
        )

        self.assertEqual(
            result["absolute_errors"].dtype,
            np.dtype(np.float64),
        )

    def test_04_maximum_error(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        self.assertAlmostEqual(
            result["max_error"],
            2.0,
            places=14,
        )

        self.assertEqual(
            result["max_error"],
            np.abs(
                self.restored - self.X
            ).max(),
        )

    def test_05_mean_error(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        self.assertAlmostEqual(
            result["mean_error"],
            0.75,
            places=14,
        )

    def test_06_root_mean_squared_error(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        expected = np.sqrt(5.0 / 4.0)

        self.assertAlmostEqual(
            result["rmse"],
            expected,
            places=14,
        )

        self.assertGreaterEqual(
            result["rmse"],
            result["mean_error"],
        )

        self.assertLessEqual(
            result["rmse"],
            result["max_error"],
        )

    def test_07_errors_per_feature(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        np.testing.assert_array_equal(
            result["max_error_per_feature"],
            [2.0, 1.0],
        )

        self.assertEqual(
            result["max_error_per_feature"].shape,
            (2,),
        )

        self.assertEqual(
            result["max_error_per_feature"].dtype,
            np.dtype(np.float64),
        )

    def test_08_exact_match_count(self):
        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        self.assertEqual(
            result["exact_match_count"],
            2,
        )

        self.assertEqual(
            result["total_values"],
            4,
        )

        X = np.zeros((3, 4))
        restored = np.ones((3, 4))

        result = z.calculate_reconstruction_error(
            X,
            restored,
        )

        self.assertEqual(
            result["exact_match_count"],
            0,
        )

        self.assertEqual(
            result["total_values"],
            12,
        )

    def test_09_reference_dataset(self):
        X, _, _, _ = z.generate_dataset()

        X_std, params = z.fit_transform(X)

        restored = z.inverse_transform(
            X_std,
            params,
        )

        result = z.calculate_reconstruction_error(
            X,
            restored,
        )

        np.testing.assert_allclose(
            result["max_error"],
            2.2204460492503131e-16,
            rtol=0,
            atol=1e-18,
        )

        np.testing.assert_allclose(
            result["mean_error"],
            1.4178473210317104e-17,
            rtol=0,
            atol=1e-19,
        )

        np.testing.assert_allclose(
            result["rmse"],
            5.0366365017559625e-17,
            rtol=0,
            atol=1e-19,
        )

        np.testing.assert_allclose(
            result["max_error_per_feature"],
            [
                0.0,
                0.0,
                2.2204460492503131e-16,
                2.2204460492503131e-16,
            ],
            rtol=0,
            atol=1e-18,
        )

        self.assertEqual(
            result["exact_match_count"],
            537,
        )

        self.assertEqual(
            result["total_values"],
            600,
        )

        self.assertLessEqual(
            result["max_error"],
            1e-14,
        )

        self.assertEqual(
            np.count_nonzero(
                result["absolute_errors"] <= 1e-14
            ),
            600,
        )

    def test_10_numpy_equivalence(self):
        rng = np.random.default_rng(42)

        shapes = (
            (1, 1),
            (1, 4),
            (5, 1),
            (10, 3),
            (150, 4),
        )

        for shape in shapes:

            with self.subTest(shape=shape):

                X = rng.normal(size=shape)

                restored = X + rng.normal(
                    scale=0.01,
                    size=shape,
                )

                result = z.calculate_reconstruction_error(
                    X,
                    restored,
                )

                expected = np.abs(restored - X)

                np.testing.assert_array_equal(
                    result["absolute_errors"],
                    expected,
                )

                self.assertAlmostEqual(
                    result["max_error"],
                    expected.max(),
                    places=14,
                )

                self.assertAlmostEqual(
                    result["mean_error"],
                    expected.mean(),
                    places=14,
                )

                self.assertAlmostEqual(
                    result["rmse"],
                    np.sqrt(
                        np.mean(expected ** 2)
                    ),
                    places=14,
                )

                np.testing.assert_array_equal(
                    result["max_error_per_feature"],
                    expected.max(axis=0),
                )

                self.assertEqual(
                    result["exact_match_count"],
                    np.count_nonzero(X == restored),
                )

                self.assertEqual(
                    result["total_values"],
                    X.size,
                )

    def test_11_memory_and_input_integrity(self):
        original_X = self.X.copy()
        original_restored = self.restored.copy()

        result = z.calculate_reconstruction_error(
            self.X,
            self.restored,
        )

        np.testing.assert_array_equal(
            self.X,
            original_X,
        )

        np.testing.assert_array_equal(
            self.restored,
            original_restored,
        )

        for key in (
            "absolute_errors",
            "max_error_per_feature",
        ):

            with self.subTest(key=key):

                self.assertFalse(
                    np.shares_memory(
                        result[key],
                        self.X,
                    )
                )

                self.assertFalse(
                    np.shares_memory(
                        result[key],
                        self.restored,
                    )
                )

        result["absolute_errors"][0, 0] = 999.0

        np.testing.assert_array_equal(
            self.X,
            original_X,
        )

        np.testing.assert_array_equal(
            self.restored,
            original_restored,
        )

    def test_12_invalid_inputs(self):
        invalid_matrices = (
            None,
            [[1, 2], [3, 4]],
            np.array([1.0, 2.0]),
            np.empty((0, 2)),
            np.ones((3, 2)),
            np.ones((2, 3)),
            np.full((2, 2), np.nan),
            np.full((2, 2), np.inf),
            np.full((2, 2), "abc"),
            np.full((2, 2), 1 + 2j),
        )

        for matrix in invalid_matrices:

            with self.subTest(matrix=matrix):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.calculate_reconstruction_error(
                        self.X,
                        matrix,
                    )

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.calculate_reconstruction_error(
                        matrix,
                        self.restored,
                    )



# ============================================================
# 7C.6 - TESTY WERYFIKACJI STANDARYZACJI
# ============================================================


class TestVerifyStandardization(unittest.TestCase):
    """Testy weryfikacji poprawnosci standaryzacji."""

    def setUp(self):
        self.X, _, _, _ = z.generate_dataset()

        self.X_std, self.params = z.fit_transform(
            self.X
        )

    def verify(self, X_std=None, params=None, **kwargs):
        return z.verify_standardization(
            self.X_std if X_std is None else X_std,
            self.params if params is None else params,
            **kwargs,
        )

    def test_01_result_structure(self):
        result = self.verify()

        self.assertIsInstance(result, dict)

        self.assertEqual(
            set(result),
            {
                "mean",
                "std",
                "expected_std",
                "mean_ok",
                "std_ok",
                "all_mean_ok",
                "all_std_ok",
                "passed",
            },
        )

    def test_02_reference_dataset(self):
        result = self.verify()

        self.assertTrue(result["passed"])
        self.assertTrue(result["all_mean_ok"])
        self.assertTrue(result["all_std_ok"])

    def test_03_mean_equivalence(self):
        result = self.verify()

        np.testing.assert_allclose(
            result["mean"],
            np.mean(self.X_std, axis=0),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            result["mean"],
            np.zeros(4),
            rtol=0,
            atol=1e-12,
        )

    def test_04_std_equivalence(self):
        result = self.verify()

        np.testing.assert_allclose(
            result["std"],
            np.std(self.X_std, axis=0, ddof=0),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            result["std"],
            np.ones(4),
            rtol=0,
            atol=1e-12,
        )

    def test_05_expected_standard_deviations(self):
        result = self.verify()

        np.testing.assert_array_equal(
            result["expected_std"],
            np.ones(4),
        )

    def test_06_shapes_and_dtypes(self):
        result = self.verify()

        for key in ("mean", "std", "expected_std"):

            with self.subTest(key=key):

                self.assertEqual(
                    result[key].shape,
                    (4,),
                )

                self.assertEqual(
                    result[key].dtype,
                    np.dtype(np.float64),
                )

        for key in ("mean_ok", "std_ok"):

            with self.subTest(key=key):

                self.assertEqual(
                    result[key].shape,
                    (4,),
                )

                self.assertEqual(
                    result[key].dtype,
                    np.dtype(bool),
                )

    def test_07_shifted_standardized_data(self):
        shifted = self.X_std + 2.0

        result = self.verify(shifted)

        self.assertFalse(result["passed"])
        self.assertFalse(result["all_mean_ok"])
        self.assertTrue(result["all_std_ok"])

        np.testing.assert_array_equal(
            result["mean_ok"],
            np.zeros(4, dtype=bool),
        )

    def test_08_incorrect_standard_deviation(self):
        scaled = self.X_std * 2.0

        result = self.verify(scaled)

        self.assertFalse(result["passed"])
        self.assertTrue(result["all_mean_ok"])
        self.assertFalse(result["all_std_ok"])

        np.testing.assert_array_equal(
            result["std_ok"],
            np.zeros(4, dtype=bool),
        )

    def test_09_single_incorrect_feature(self):
        modified = self.X_std.copy()

        modified[:, 1] += 3.0
        modified[:, 2] *= 2.0

        result = self.verify(modified)

        self.assertFalse(result["passed"])

        np.testing.assert_array_equal(
            result["mean_ok"],
            [True, False, True, True],
        )

        np.testing.assert_array_equal(
            result["std_ok"],
            [True, True, False, True],
        )

    def test_10_constant_features(self):
        X = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        X_std, params = z.fit_transform(X)

        result = self.verify(X_std, params)

        self.assertTrue(result["passed"])

        np.testing.assert_array_equal(
            result["expected_std"],
            [0.0, 1.0],
        )

        np.testing.assert_allclose(
            result["std"],
            [0.0, 1.0],
            rtol=0,
            atol=1e-12,
        )

        X = np.full((5, 4), 7.0)

        X_std, params = z.fit_transform(X)

        result = self.verify(X_std, params)

        self.assertTrue(result["passed"])

        np.testing.assert_array_equal(
            result["expected_std"],
            np.zeros(4),
        )

    def test_11_sample_standardization(self):
        X_std, params = z.fit_transform(
            self.X,
            ddof=1,
        )

        result = self.verify(X_std, params)

        self.assertTrue(result["passed"])

        np.testing.assert_allclose(
            result["std"],
            np.std(X_std, axis=0, ddof=1),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            result["std"],
            np.ones(4),
            rtol=0,
            atol=1e-12,
        )

    def test_12_tolerance(self):
        modified = self.X_std + 1e-5

        strict = self.verify(
            modified,
            atol=1e-8,
        )

        relaxed = self.verify(
            modified,
            atol=1e-4,
        )

        self.assertFalse(strict["passed"])
        self.assertTrue(relaxed["passed"])

    def test_13_invalid_inputs_and_integrity(self):
        original = self.X_std.copy()

        params_before = {
            key: value.copy()
            if isinstance(value, np.ndarray)
            else value
            for key, value in self.params.items()
        }

        result = self.verify()

        np.testing.assert_array_equal(
            self.X_std,
            original,
        )

        for key, expected in params_before.items():

            with self.subTest(key=key):

                if isinstance(expected, np.ndarray):

                    np.testing.assert_array_equal(
                        self.params[key],
                        expected,
                    )

                else:
                    self.assertEqual(
                        self.params[key],
                        expected,
                    )

        for key in ("mean", "std", "expected_std"):

            self.assertFalse(
                np.shares_memory(
                    result[key],
                    self.X_std,
                )
            )

        invalid_matrices = (
            None,
            [1.0, 2.0],
            np.ones(4),
            np.empty((0, 4)),
            np.ones((150, 3)),
            np.full((150, 4), np.nan),
            np.full((150, 4), np.inf),
        )

        for matrix in invalid_matrices:

            with self.subTest(matrix=matrix):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.verify_standardization(
                        matrix,
                        self.params,
                    )

        for params in (None, {}, [], "invalid"):

            with self.subTest(params=params):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.verify_standardization(
                        self.X_std,
                        params,
                    )



# ============================================================
# 7C.7 - TESTY PRZYPADKOW BRZEGOWYCH
# ============================================================


class TestStandardizationEdgeCases(unittest.TestCase):
    """Testy przypadkow brzegowych i zastosowan ML."""

    def check_roundtrip(self, X, ddof=0):
        original = X.copy()

        X_std, params = z.fit_transform(
            X,
            ddof=ddof,
        )

        restored = z.inverse_transform(
            X_std,
            params,
        )

        self.assertEqual(X_std.shape, X.shape)
        self.assertEqual(restored.shape, X.shape)

        self.assertEqual(
            X_std.dtype,
            np.dtype(np.float64),
        )

        self.assertTrue(np.isfinite(X_std).all())
        self.assertTrue(np.isfinite(restored).all())

        np.testing.assert_allclose(
            restored,
            original.astype(np.float64),
            rtol=1e-12,
            atol=1e-12,
        )

        np.testing.assert_array_equal(
            X,
            original,
        )

        verification = z.verify_standardization(
            X_std,
            params,
        )

        self.assertTrue(verification["passed"])

        return X_std, params, restored

    def test_01_single_value(self):
        X = np.array([[7.0]])

        X_std, params, restored = self.check_roundtrip(X)

        np.testing.assert_array_equal(
            X_std,
            [[0.0]],
        )

        np.testing.assert_array_equal(
            params["scale"],
            [1.0],
        )

        np.testing.assert_array_equal(
            restored,
            X,
        )

    def test_02_single_observation(self):
        X = np.array([
            [1.0, -2.0, 3.0, 0.0]
        ])

        X_std, _, _ = self.check_roundtrip(X)

        np.testing.assert_array_equal(
            X_std,
            np.zeros((1, 4)),
        )

    def test_03_single_feature(self):
        X = np.array([
            [-3.0],
            [-1.0],
            [1.0],
            [3.0],
        ])

        self.check_roundtrip(X)

    def test_04_zero_matrix(self):
        X = np.zeros((10, 4))

        X_std, _, restored = self.check_roundtrip(X)

        np.testing.assert_array_equal(
            X_std,
            X,
        )

        np.testing.assert_array_equal(
            restored,
            X,
        )

    def test_05_negative_constant_matrix(self):
        X = np.full((10, 4), -7.0)

        X_std, _, restored = self.check_roundtrip(X)

        np.testing.assert_array_equal(
            X_std,
            np.zeros_like(X),
        )

        np.testing.assert_array_equal(
            restored,
            X,
        )

    def test_06_negative_values(self):
        X = np.array([
            [-10.0, -20.0],
            [-30.0, -40.0],
            [-50.0, -60.0],
        ])

        self.check_roundtrip(X)

    def test_07_mixed_constant_features(self):
        X = np.array([
            [7.0, 1.0, -5.0, 10.0],
            [7.0, 2.0, -5.0, 20.0],
            [7.0, 3.0, -5.0, 30.0],
        ])

        X_std, params, _ = self.check_roundtrip(X)

        np.testing.assert_array_equal(
            params["zero_std_mask"],
            [True, False, True, False],
        )

        np.testing.assert_array_equal(
            X_std[:, [0, 2]],
            np.zeros((3, 2)),
        )

    def test_08_large_values(self):
        X = np.array([
            [1e100, -1e100],
            [2e100, -2e100],
            [3e100, -3e100],
        ])

        self.check_roundtrip(X)

    def test_09_small_values(self):
        X = np.array([
            [1e-100, -1e-100],
            [2e-100, -2e-100],
            [3e-100, -3e-100],
        ])

        _, _, restored = self.check_roundtrip(X)

        np.testing.assert_allclose(
            restored,
            X,
            rtol=1e-12,
            atol=0,
        )

    def test_10_different_matrix_shapes(self):
        rng = np.random.default_rng(42)

        shapes = (
            (2, 2),
            (5, 1),
            (10, 3),
            (50, 8),
            (150, 4),
            (1000, 10),
        )

        for shape in shapes:

            with self.subTest(shape=shape):

                X = rng.normal(size=shape)

                self.check_roundtrip(X)

    def test_11_numeric_dtypes(self):
        dtypes = (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.float16,
            np.float32,
            np.float64,
        )

        for dtype in dtypes:

            with self.subTest(dtype=dtype):

                X = np.array([
                    [1, 2],
                    [3, 4],
                    [5, 6],
                ], dtype=dtype)

                self.check_roundtrip(X)

    def test_12_sample_standardization(self):
        rng = np.random.default_rng(42)

        X = rng.normal(size=(20, 4))

        for ddof in (0, 1, 2, 5, 19):

            with self.subTest(ddof=ddof):

                X_std, _, _ = self.check_roundtrip(
                    X,
                    ddof=ddof,
                )

                np.testing.assert_allclose(
                    np.std(
                        X_std,
                        axis=0,
                        ddof=ddof,
                    ),
                    np.ones(4),
                    rtol=0,
                    atol=1e-12,
                )

    def test_13_training_and_test_split(self):
        X, _, _, _ = z.generate_dataset()

        rng = np.random.default_rng(42)

        indices = rng.permutation(len(X))

        X_train = X[indices[:120]]
        X_test = X[indices[120:]]

        params = z.fit_standardizer(X_train)

        train_std = z.transform(
            X_train,
            params,
        )

        test_std = z.transform(
            X_test,
            params,
        )

        self.assertEqual(
            train_std.shape,
            (120, 4),
        )

        self.assertEqual(
            test_std.shape,
            (30, 4),
        )

        np.testing.assert_allclose(
            np.mean(train_std, axis=0),
            np.zeros(4),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            np.std(train_std, axis=0),
            np.ones(4),
            rtol=0,
            atol=1e-12,
        )

        expected_test = (
            X_test - np.mean(X_train, axis=0)
        ) / np.std(X_train, axis=0)

        np.testing.assert_allclose(
            test_std,
            expected_test,
            rtol=0,
            atol=1e-12,
        )

        restored = z.inverse_transform(
            test_std,
            params,
        )

        np.testing.assert_allclose(
            restored,
            X_test,
            rtol=0,
            atol=1e-14,
        )

    def test_14_data_leakage_prevention(self):
        X_train = np.array([
            [1.0, 10.0],
            [3.0, 30.0],
            [5.0, 50.0],
        ])

        X_test = np.array([
            [100.0, 1000.0],
            [200.0, 2000.0],
        ])

        params = z.fit_standardizer(X_train)

        mean_before = params["mean"].copy()
        std_before = params["std"].copy()

        test_std = z.transform(
            X_test,
            params,
        )

        np.testing.assert_array_equal(
            params["mean"],
            mean_before,
        )

        np.testing.assert_array_equal(
            params["std"],
            std_before,
        )

        np.testing.assert_allclose(
            test_std,
            (X_test - mean_before) / std_before,
            rtol=0,
            atol=1e-12,
        )

        combined = np.vstack([
            X_train,
            X_test,
        ])

        leaked_params = z.fit_standardizer(
            combined
        )

        self.assertFalse(
            np.allclose(
                params["mean"],
                leaked_params["mean"],
            )
        )

        self.assertFalse(
            np.allclose(
                params["std"],
                leaked_params["std"],
            )
        )

    def test_15_new_values_in_constant_feature(self):
        X_train = np.array([
            [7.0, 1.0],
            [7.0, 3.0],
            [7.0, 5.0],
        ])

        X_test = np.array([
            [9.0, 7.0],
            [5.0, 9.0],
        ])

        params = z.fit_standardizer(X_train)

        X_std = z.transform(
            X_test,
            params,
        )

        np.testing.assert_array_equal(
            X_std[:, 0],
            [2.0, -2.0],
        )

        restored = z.inverse_transform(
            X_std,
            params,
        )

        np.testing.assert_allclose(
            restored,
            X_test,
            rtol=0,
            atol=1e-12,
        )



# ============================================================
# 7D.1 - TESTY KOMPLETNEJ ANALIZY STANDARYZACJI
# ============================================================


class TestAnalyzeStandardization(unittest.TestCase):
    """Testy kompletnego procesu analizy standaryzacji."""

    def setUp(self):
        self.X, self.y, self.features, self.targets = (
            z.generate_dataset()
        )

        self.analysis = z.analyze_standardization(
            self.X
        )

    def test_01_result_structure(self):
        self.assertIsInstance(
            self.analysis,
            dict,
        )

        self.assertEqual(
            set(self.analysis),
            {
                "original",
                "standardized",
                "restored",
                "params",
                "before",
                "after",
                "errors",
                "verification",
            },
        )

    def test_02_matrix_shapes_and_dtypes(self):
        for key in (
            "original",
            "standardized",
            "restored",
        ):

            with self.subTest(key=key):

                matrix = self.analysis[key]

                self.assertIsInstance(
                    matrix,
                    np.ndarray,
                )

                self.assertEqual(
                    matrix.shape,
                    (150, 4),
                )

                self.assertEqual(
                    matrix.dtype,
                    np.dtype(np.float64),
                )

                self.assertTrue(
                    np.isfinite(matrix).all()
                )

    def test_03_original_matrix(self):
        np.testing.assert_array_equal(
            self.analysis["original"],
            self.X,
        )

        self.assertFalse(
            np.shares_memory(
                self.analysis["original"],
                self.X,
            )
        )

    def test_04_standardization_formula(self):
        mean = np.mean(
            self.X,
            axis=0,
        )

        std = np.std(
            self.X,
            axis=0,
        )

        expected = (
            self.X - mean
        ) / std

        np.testing.assert_allclose(
            self.analysis["standardized"],
            expected,
            rtol=0,
            atol=1e-12,
        )

    def test_05_inverse_transformation(self):
        params = self.analysis["params"]

        expected = (
            self.analysis["standardized"]
            * params["scale"]
            + params["mean"]
        )

        np.testing.assert_array_equal(
            self.analysis["restored"],
            expected,
        )

        np.testing.assert_allclose(
            self.analysis["restored"],
            self.X,
            rtol=0,
            atol=1e-14,
        )

    def test_06_statistics_before(self):
        before = self.analysis["before"]

        expected = {
            "mean": np.mean(self.X, axis=0),
            "variance": np.var(self.X, axis=0),
            "std": np.std(self.X, axis=0),
            "minimum": np.min(self.X, axis=0),
            "maximum": np.max(self.X, axis=0),
            "range": np.ptp(self.X, axis=0),
        }

        for key, values in expected.items():

            with self.subTest(key=key):

                np.testing.assert_allclose(
                    before[key],
                    values,
                    rtol=0,
                    atol=1e-12,
                )

        self.assertEqual(
            before["n_samples"],
            150,
        )

        self.assertEqual(
            before["n_features"],
            4,
        )

        self.assertEqual(
            before["ddof"],
            0,
        )

    def test_07_statistics_after(self):
        after = self.analysis["after"]

        X_std = self.analysis["standardized"]

        expected = {
            "mean": np.mean(X_std, axis=0),
            "variance": np.var(X_std, axis=0),
            "std": np.std(X_std, axis=0),
            "minimum": np.min(X_std, axis=0),
            "maximum": np.max(X_std, axis=0),
            "range": np.ptp(X_std, axis=0),
        }

        for key, values in expected.items():

            with self.subTest(key=key):

                np.testing.assert_allclose(
                    after[key],
                    values,
                    rtol=0,
                    atol=1e-12,
                )

        np.testing.assert_allclose(
            after["mean"],
            np.zeros(4),
            rtol=0,
            atol=1e-12,
        )

        for key in ("std", "variance"):

            np.testing.assert_allclose(
                after[key],
                np.ones(4),
                rtol=0,
                atol=1e-12,
            )

    def test_08_parameter_consistency(self):
        params = self.analysis["params"]

        before = self.analysis["before"]

        for key in ("mean", "std"):

            with self.subTest(key=key):

                np.testing.assert_array_equal(
                    params[key],
                    before[key],
                )

        np.testing.assert_array_equal(
            params["scale"],
            params["std"],
        )

        np.testing.assert_array_equal(
            params["zero_std_mask"],
            np.zeros(4, dtype=bool),
        )

        self.assertEqual(
            params["n_samples"],
            150,
        )

        self.assertEqual(
            params["n_features"],
            4,
        )

        self.assertEqual(
            params["policy"],
            "unit_scale",
        )

    def test_09_reconstruction_errors(self):
        errors = self.analysis["errors"]

        expected = np.abs(
            self.analysis["restored"] - self.X
        )

        np.testing.assert_array_equal(
            errors["absolute_errors"],
            expected,
        )

        self.assertEqual(
            errors["max_error"],
            float(expected.max()),
        )

        self.assertLessEqual(
            errors["max_error"],
            1e-14,
        )

        np.testing.assert_allclose(
            errors["mean_error"],
            np.mean(expected),
            rtol=1e-12,
            atol=0,
        )

        np.testing.assert_allclose(
            errors["rmse"],
            np.sqrt(np.mean(expected ** 2)),
            rtol=1e-12,
            atol=0,
        )

        np.testing.assert_array_equal(
            errors["max_error_per_feature"],
            expected.max(axis=0),
        )

        self.assertEqual(
            errors["total_values"],
            600,
        )

        self.assertEqual(
            errors["exact_match_count"],
            int(np.count_nonzero(expected == 0)),
        )

    def test_10_verification_consistency(self):
        verification = self.analysis["verification"]

        after = self.analysis["after"]

        self.assertTrue(
            verification["passed"]
        )

        self.assertTrue(
            verification["all_mean_ok"]
        )

        self.assertTrue(
            verification["all_std_ok"]
        )

        for key in ("mean", "std"):

            np.testing.assert_array_equal(
                verification[key],
                after[key],
            )

        for key in ("mean_ok", "std_ok"):

            np.testing.assert_array_equal(
                verification[key],
                np.ones(4, dtype=bool),
            )

    def test_11_sample_standardization(self):
        result = z.analyze_standardization(
            self.X,
            ddof=1,
        )

        self.assertEqual(
            result["params"]["ddof"],
            1,
        )

        self.assertEqual(
            result["before"]["ddof"],
            1,
        )

        self.assertEqual(
            result["after"]["ddof"],
            1,
        )

        np.testing.assert_allclose(
            result["before"]["std"],
            np.std(self.X, axis=0, ddof=1),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            result["after"]["std"],
            np.ones(4),
            rtol=0,
            atol=1e-12,
        )

        self.assertTrue(
            result["verification"]["passed"]
        )

    def test_12_constant_features(self):
        X = np.array([
            [7.0, 1.0, -5.0],
            [7.0, 3.0, -5.0],
            [7.0, 5.0, -5.0],
        ])

        result = z.analyze_standardization(X)

        np.testing.assert_array_equal(
            result["params"]["zero_std_mask"],
            [True, False, True],
        )

        np.testing.assert_array_equal(
            result["standardized"][:, [0, 2]],
            np.zeros((3, 2)),
        )

        np.testing.assert_allclose(
            result["after"]["std"],
            [0.0, 1.0, 0.0],
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            result["restored"],
            X,
            rtol=0,
            atol=1e-14,
        )

        self.assertTrue(
            result["verification"]["passed"]
        )

    def test_13_raise_policy(self):
        result = z.analyze_standardization(
            self.X,
            policy="raise",
        )

        self.assertEqual(
            result["params"]["policy"],
            "raise",
        )

        self.assertTrue(
            result["verification"]["passed"]
        )

        with self.assertRaises(ValueError):

            z.analyze_standardization(
                np.ones((5, 4)),
                policy="raise",
            )

    def test_14_memory_and_input_integrity(self):
        X = self.X.copy()

        original = X.copy()

        result = z.analyze_standardization(X)

        np.testing.assert_array_equal(
            X,
            original,
        )

        matrices = [
            X,
            result["original"],
            result["standardized"],
            result["restored"],
            result["errors"]["absolute_errors"],
        ]

        for i in range(len(matrices)):

            for j in range(i + 1, len(matrices)):

                with self.subTest(i=i, j=j):

                    self.assertFalse(
                        np.shares_memory(
                            matrices[i],
                            matrices[j],
                        )
                    )

        for key in ("mean", "std"):

            self.assertFalse(
                np.shares_memory(
                    result["params"][key],
                    result["before"][key],
                )
            )

    def test_15_invalid_inputs(self):
        invalid_matrices = (
            None,
            [1.0, 2.0],
            np.ones(4),
            np.empty((0, 4)),
            np.empty((4, 0)),
            np.full((5, 4), np.nan),
            np.full((5, 4), np.inf),
            np.array([["a", "b"]]),
            np.array([[1 + 2j]]),
        )

        for matrix in invalid_matrices:

            with self.subTest(matrix=matrix):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.analyze_standardization(
                        matrix
                    )

        for ddof in (-1, 150, 151, 0.5, True):

            with self.subTest(ddof=ddof):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.analyze_standardization(
                        self.X,
                        ddof=ddof,
                    )

        for policy in (
            None,
            "",
            "invalid",
            "UNIT_SCALE",
        ):

            with self.subTest(policy=policy):

                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    z.analyze_standardization(
                        self.X,
                        policy=policy,
                    )



# ============================================================
# 7D.2 - TESTY PREZENTACJI WYNIKOW
# ============================================================


class TestPresentation(unittest.TestCase):
    """Testy prezentacji tekstowej i histogramow ASCII."""

    @classmethod
    def setUpClass(cls):
        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.generate_dataset()

        cls.analysis = z.analyze_standardization(
            cls.X
        )

    def capture(self, function, *args, **kwargs):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = function(*args, **kwargs)

        self.assertIsNone(result)

        output = buffer.getvalue()

        self.assertTrue(output.strip())

        return output

    # --------------------------------------------------------
    # NAGLOWEK - 2 TESTY
    # --------------------------------------------------------

    def test_01_header_identity(self):
        output = self.capture(z.print_header)

        self.assertIn(
            "LEKCJA 15 - ZADANIE 9",
            output,
        )

        self.assertIn(
            "STANDARYZACJA DATASETU OD ZERA",
            output,
        )

        self.assertIn(
            "Poziom trudnosci: Sredni",
            output,
        )

    def test_02_header_configuration(self):
        output = self.capture(z.print_header)

        expected = (
            "Seed generatora: 42",
            "Liczba obserwacji: 150",
            "Liczba cech: 4",
            "Liczba klas: 3",
            "Ksztalt datasetu: (150, 4)",
            "Ksztalt etykiet: (150,)",
            "Typ danych: float64",
            "Os statystyk: 0",
            "DDOF: 0",
            "Docelowa srednia: 0.0",
            "Docelowe odchylenie: 1.0",
            "Obsluga zerowego odchylenia: unit_scale",
            "Wzor standaryzacji: (X - mean) / std",
            "Transformacja odwrotna: X_std * std + mean",
            "Tolerancja standaryzacji: 1.00e-12",
            "Tolerancja odwracalnosci: 1.00e-14",
        )

        for value in expected:
            with self.subTest(value=value):
                self.assertIn(value, output)

    # --------------------------------------------------------
    # CHARAKTERYSTYKA DATASETU - 3 TESTY
    # --------------------------------------------------------

    def test_03_dataset_dimensions(self):
        output = self.capture(
            z.print_dataset_summary,
            self.X,
            self.y,
            self.features,
            self.targets,
        )

        expected = (
            "CHARAKTERYSTYKA DATASETU",
            "Ksztalt X: (150, 4)",
            "Ksztalt y: (150,)",
            "Typ danych: float64",
            "Liczba obserwacji: 150",
            "Liczba cech: 4",
            "Liczba wartosci: 600",
        )

        for value in expected:
            with self.subTest(value=value):
                self.assertIn(value, output)

    def test_04_dataset_feature_names(self):
        output = self.capture(
            z.print_dataset_summary,
            self.X,
            self.y,
            self.features,
            self.targets,
        )

        self.assertIn("CECHY:", output)

        for index, name in enumerate(
            self.features,
            start=1,
        ):
            with self.subTest(feature=name):
                self.assertIn(
                    f"{index}. {name}",
                    output,
                )

    def test_05_dataset_class_counts(self):
        output = self.capture(
            z.print_dataset_summary,
            self.X,
            self.y,
            self.features,
            self.targets,
        )

        self.assertIn("KLASY:", output)

        for index, name in enumerate(self.targets):
            expected_count = np.count_nonzero(
                self.y == index
            )

            with self.subTest(target=name):
                self.assertIn(
                    f"{name}: {expected_count} obserwacji",
                    output,
                )

        self.assertEqual(
            output.count("50 obserwacji"),
            3,
        )

    # --------------------------------------------------------
    # STATYSTYKI - 3 TESTY
    # --------------------------------------------------------

    def check_statistics_section(
        self,
        title,
        expected_before,
        expected_after,
    ):
        output = self.capture(
            z.print_statistics_table,
            self.features,
            self.analysis,
        )

        self.assertIn(
            "STATYSTYKI PRZED I PO STANDARYZACJI",
            output,
        )

        lines = output.splitlines()

        start = lines.index(title)

        header = lines[start + 1].split()

        self.assertEqual(
            header,
            ["Cecha", "Przed", "Po"],
        )

        rows = lines[
            start + 3:
            start + 3 + len(self.features)
        ]

        self.assertEqual(
            len(rows),
            len(self.features),
        )

        for index, row in enumerate(rows):
            parts = row.split()

            with self.subTest(
                statistic=title,
                feature=self.features[index],
            ):
                self.assertEqual(len(parts), 3)

                self.assertEqual(
                    parts[0],
                    self.features[index],
                )

                np.testing.assert_allclose(
                    float(parts[1]),
                    expected_before[index],
                    rtol=0,
                    atol=1e-10,
                )

                np.testing.assert_allclose(
                    float(parts[2]),
                    expected_after[index],
                    rtol=0,
                    atol=1e-10,
                )

    def test_06_mean_table(self):
        self.check_statistics_section(
            "SREDNIA",
            np.mean(self.X, axis=0),
            np.mean(
                self.analysis["standardized"],
                axis=0,
            ),
        )

    def test_07_standard_deviation_table(self):
        self.check_statistics_section(
            "ODCHYLENIE STANDARDOWE",
            np.std(self.X, axis=0),
            np.std(
                self.analysis["standardized"],
                axis=0,
            ),
        )

    def test_08_variance_table(self):
        self.check_statistics_section(
            "WARIANCJA",
            np.var(self.X, axis=0),
            np.var(
                self.analysis["standardized"],
                axis=0,
            ),
        )

    # --------------------------------------------------------
    # OBSERWACJE - 4 TESTY
    # --------------------------------------------------------

    def test_09_observation_sections(self):
        output = self.capture(
            z.print_observations,
            self.features,
            self.analysis,
        )

        expected = (
            "POROWNANIE OBSERWACJI",
            "DANE ORYGINALNE",
            "DANE STANDARYZOWANE",
            "DANE ODTWORZONE",
        )

        for title in expected:
            with self.subTest(title=title):
                self.assertIn(title, output)

        self.assertEqual(
            output.count("Indeks"),
            3,
        )

    def test_10_observation_row_count(self):
        for count in (1, 3, 5, 10, 150, 200):
            with self.subTest(count=count):
                output = self.capture(
                    z.print_observations,
                    self.features,
                    self.analysis,
                    count=count,
                )

                rows = [
                    line
                    for line in output.splitlines()
                    if line.split()
                    and line.split()[0].isdigit()
                ]

                self.assertEqual(
                    len(rows),
                    3 * min(count, len(self.X)),
                )

    def test_11_observation_values(self):
        output = self.capture(
            z.print_observations,
            self.features,
            self.analysis,
            count=3,
        )

        lines = output.splitlines()

        sections = (
            ("DANE ORYGINALNE", "original"),
            ("DANE STANDARYZOWANE", "standardized"),
            ("DANE ODTWORZONE", "restored"),
        )

        for title, key in sections:
            start = lines.index(title)

            rows = lines[start + 3:start + 6]

            self.assertEqual(len(rows), 3)

            for index, row in enumerate(rows):
                parts = row.split()

                with self.subTest(
                    section=title,
                    row=index,
                ):
                    self.assertEqual(
                        int(parts[0]),
                        index,
                    )

                    actual = np.array(
                        parts[1:],
                        dtype=np.float64,
                    )

                    np.testing.assert_allclose(
                        actual,
                        self.analysis[key][index],
                        rtol=0,
                        atol=1e-8,
                    )

    def test_12_invalid_observation_count(self):
        for count in (0, -1, 1.5, True, None, "3"):
            with self.subTest(count=count):
                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    with redirect_stdout(io.StringIO()):
                        z.print_observations(
                            self.features,
                            self.analysis,
                            count=count,
                        )

    # --------------------------------------------------------
    # RAPORT REKONSTRUKCJI - 3 TESTY
    # --------------------------------------------------------

    def test_13_reconstruction_error_metrics(self):
        output = self.capture(
            z.print_reconstruction_report,
            self.features,
            self.analysis,
        )

        errors = self.analysis["errors"]

        self.assertIn(
            "DOKLADNOSC TRANSFORMACJI ODWROTNEJ",
            output,
        )

        for label, key in (
            ("Max error", "max_error"),
            ("Mean error", "mean_error"),
            ("RMSE", "rmse"),
        ):
            with self.subTest(metric=key):
                self.assertIn(
                    f"{label}: {errors[key]:.16e}",
                    output,
                )

    def test_14_reconstruction_exact_matches(self):
        output = self.capture(
            z.print_reconstruction_report,
            self.features,
            self.analysis,
        )

        exact = np.count_nonzero(
            self.X == self.analysis["restored"]
        )

        total = self.X.size

        percentage = 100.0 * exact / total

        self.assertIn(
            f"Dokladnie odtworzone wartosci: "
            f"{exact} / {total}",
            output,
        )

        self.assertIn(
            f"Dokladna zgodnosc: {percentage:.2f}%",
            output,
        )

    def test_15_reconstruction_feature_errors(self):
        output = self.capture(
            z.print_reconstruction_report,
            self.features,
            self.analysis,
        )

        expected = np.abs(
            self.analysis["restored"] - self.X
        ).max(axis=0)

        self.assertIn(
            "MAKSYMALNY BLAD DLA POSZCZEGOLNYCH CECH",
            output,
        )

        for name, error in zip(
            self.features,
            expected,
        ):
            with self.subTest(feature=name):
                self.assertIn(
                    f"{name:<22}: {error:.16e}",
                    output,
                )

    # --------------------------------------------------------
    # HISTOGRAMY ASCII - 5 TESTOW
    # --------------------------------------------------------

    def histogram_sections(self, output):
        sections = {}

        current = None

        for line in output.splitlines():
            if line.startswith("CECHA: "):
                current = line.split(": ", 1)[1]

                sections[current] = []

            elif current is not None:
                sections[current].append(line)

        return sections

    def test_16_histogram_sections(self):
        output = self.capture(
            z.print_ascii_histograms,
            self.features,
            self.analysis["standardized"],
        )

        self.assertIn(
            "HISTOGRAMY ASCII - DANE STANDARYZOWANE",
            output,
        )

        sections = self.histogram_sections(output)

        self.assertEqual(
            list(sections),
            list(self.features),
        )

        self.assertEqual(
            output.count("Suma obserwacji: 150"),
            4,
        )

    def test_17_histogram_numpy_counts(self):
        X_std = self.analysis["standardized"]

        for bins in (1, 5, 10, 20):
            output = self.capture(
                z.print_ascii_histograms,
                self.features,
                X_std,
                bins=bins,
            )

            sections = self.histogram_sections(
                output
            )

            for index, name in enumerate(
                self.features
            ):
                with self.subTest(
                    bins=bins,
                    feature=name,
                ):
                    rows = [
                        line
                        for line in sections[name]
                        if line.startswith("[")
                    ]

                    self.assertEqual(
                        len(rows),
                        bins,
                    )

                    actual = np.array([
                        int(row.split()[-1])
                        for row in rows
                    ])

                    expected, _ = np.histogram(
                        X_std[:, index],
                        bins=bins,
                    )

                    np.testing.assert_array_equal(
                        actual,
                        expected,
                    )

                    self.assertEqual(
                        int(actual.sum()),
                        len(X_std),
                    )

    def test_18_histogram_edges_and_intervals(self):
        X_std = self.analysis["standardized"]

        bins = 5

        output = self.capture(
            z.print_ascii_histograms,
            self.features,
            X_std,
            bins=bins,
            width=20,
        )

        sections = self.histogram_sections(output)

        for index, name in enumerate(self.features):
            _, edges = np.histogram(
                X_std[:, index],
                bins=bins,
            )

            rows = [
                line
                for line in sections[name]
                if line.startswith("[")
            ]

            self.assertEqual(len(rows), bins)

            for j, row in enumerate(rows):
                closing = (
                    "]" if j == bins - 1 else ")"
                )

                expected = (
                    f"[{edges[j]:>8.3f}, "
                    f"{edges[j + 1]:>8.3f}"
                    f"{closing}"
                )

                with self.subTest(
                    feature=name,
                    interval=j,
                ):
                    self.assertTrue(
                        row.startswith(expected)
                    )

    def test_19_histogram_bar_scaling(self):
        cases = (
            (
                self.analysis["standardized"],
                self.features,
            ),
            (
                np.zeros((10, 1)),
                ["constant"],
            ),
        )

        for matrix, features in cases:
            for width in (1, 5, 20, 40):
                output = self.capture(
                    z.print_ascii_histograms,
                    features,
                    matrix,
                    bins=10,
                    width=width,
                )

                sections = self.histogram_sections(
                    output
                )

                for index, name in enumerate(
                    features
                ):
                    counts, _ = np.histogram(
                        matrix[:, index],
                        bins=10,
                    )

                    maximum = int(counts.max())

                    rows = [
                        line
                        for line in sections[name]
                        if line.startswith("[")
                    ]

                    self.assertEqual(
                        len(rows),
                        10,
                    )

                    for row, count in zip(
                        rows,
                        counts,
                    ):
                        expected = round(
                            int(count)
                            / maximum
                            * width
                        )

                        if count > 0:
                            expected = max(
                                1,
                                expected,
                            )

                        actual = row.count("#")

                        with self.subTest(
                            feature=name,
                            width=width,
                            count=int(count),
                        ):
                            self.assertEqual(
                                actual,
                                expected,
                            )

                            self.assertLessEqual(
                                actual,
                                width,
                            )

    def test_20_invalid_histogram_inputs(self):
        X_std = self.analysis["standardized"]

        cases = (
            (self.features, X_std, 0, 40),
            (self.features, X_std, -1, 40),
            (self.features, X_std, 1.5, 40),
            (self.features, X_std, True, 40),
            (self.features, X_std, 10, 0),
            (self.features, X_std, 10, -1),
            (self.features, X_std, 10, 1.5),
            (self.features, X_std, 10, True),
            (["wrong"], X_std, 10, 40),
            (self.features, None, 10, 40),
            (
                self.features,
                np.array([[np.nan] * 4]),
                10,
                40,
            ),
        )

        for features, matrix, bins, width in cases:
            with self.subTest(
                bins=bins,
                width=width,
                features=features,
            ):
                with self.assertRaises(
                    (TypeError, ValueError)
                ):
                    with redirect_stdout(io.StringIO()):
                        z.print_ascii_histograms(
                            features,
                            matrix,
                            bins=bins,
                            width=width,
                        )



# ============================================================
# 7D.3 - TESTY AUTOMATYCZNEJ WERYFIKACJI
# ============================================================


class TestResultVerification(unittest.TestCase):
    """Testy automatycznej weryfikacji wynikow zadania."""

    def setUp(self):
        (
            self.X,
            self.y,
            self.features,
            self.targets,
        ) = z.generate_dataset()

        self.analysis = z.analyze_standardization(
            self.X
        )

    def verify(self):
        return z.verify_results(
            self.X,
            self.y,
            self.analysis,
        )

    def capture(self, checks):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.print_verification(checks)

        self.assertIsNone(result)

        return buffer.getvalue()

    def test_01_result_structure(self):
        """Weryfikacja zwraca slownik 48 warunkow."""

        results = self.verify()

        self.assertIsInstance(results, dict)
        self.assertEqual(len(results), 48)

        self.assertTrue(
            all(
                isinstance(name, str)
                for name in results
            )
        )

    def test_02_all_reference_checks_pass(self):
        """Wszystkie warunki datasetu referencyjnego."""

        results = self.verify()

        self.assertEqual(
            sum(results.values()),
            48,
        )

        self.assertTrue(all(results.values()))

    def test_03_numbering_and_boolean_types(self):
        """Numeracja 01-48 oraz typ bool."""

        results = self.verify()

        for index, (name, value) in enumerate(
            results.items(),
            start=1,
        ):
            with self.subTest(index=index):
                self.assertTrue(
                    name.startswith(f"{index:02d}. ")
                )

                self.assertIs(type(value), bool)

    def test_04_invalid_class_labels(self):
        """Wykrywanie niepoprawnego rozkladu klas."""

        self.y[0] = 3

        results = self.verify()

        self.assertFalse(
            results["05. Trzy klasy"]
        )

        self.assertFalse(
            results["06. Po 50 obserwacji w klasie"]
        )

        self.assertTrue(
            results["01. Ksztalt X"]
        )

        self.assertTrue(
            results["02. Ksztalt y"]
        )

    def test_05_invalid_standardizer_parameters(self):
        """Wykrywanie blednych parametrow."""

        params = self.analysis["params"]

        params["mean"][0] += 1.0
        params["std"][1] *= 2.0
        params["scale"][2] = 0.0
        params["ddof"] = 1

        results = self.verify()

        expected_failures = (
            "10. Srednie zgodne z NumPy",
            "11. Odchylenia zgodne z NumPy",
            "13. Skala zgodna ze std",
            "14. Dodatnia skala",
            "17. DDOF rowne zero",
        )

        for name in expected_failures:
            with self.subTest(check=name):
                self.assertFalse(results[name])

    def test_06_invalid_standardization(self):
        """Wykrywanie blednej standaryzacji."""

        self.analysis["standardized"] += 2.0

        params = self.analysis["params"]

        self.analysis["after"] = (
            z.calculate_statistics(
                self.analysis["standardized"]
            )
        )

        self.analysis["verification"] = (
            z.verify_standardization(
                self.analysis["standardized"],
                params,
            )
        )

        results = self.verify()

        expected_failures = (
            "24. Zgodnosc wzoru standaryzacji",
            "25. Srednie po standaryzacji",
            "28. Weryfikacja srednich",
            "30. Weryfikacja standaryzacji",
        )

        for name in expected_failures:
            with self.subTest(check=name):
                self.assertFalse(results[name])

        self.assertTrue(
            results["26. Odchylenia po standaryzacji"]
        )

        self.assertTrue(
            results["29. Weryfikacja odchylen"]
        )

    def test_07_invalid_reconstruction(self):
        """Wykrywanie blednej transformacji odwrotnej."""

        self.analysis["restored"][0, 0] += 1.0

        self.analysis["errors"] = (
            z.calculate_reconstruction_error(
                self.X,
                self.analysis["restored"],
            )
        )

        results = self.verify()

        expected_failures = (
            "34. Zgodnosc transformacji odwrotnej",
            "35. Odwracalnosc transformacji",
            "36. Maksymalny blad",
        )

        for name in expected_failures:
            with self.subTest(check=name):
                self.assertFalse(results[name])

        self.assertTrue(
            results["40. Zgodnosc macierzy bledow"]
        )

        self.assertTrue(
            results["43. Bledy poszczegolnych cech"]
        )

    def test_08_success_report(self):
        """Raport wszystkich poprawnych warunkow."""

        results = self.verify()

        output = self.capture(results)

        self.assertIn(
            "AUTOMATYCZNA WERYFIKACJA",
            output,
        )

        self.assertIn("WYNIK: 48/48", output)
        self.assertIn("STATUS: PASS", output)
        self.assertNotIn("FAIL", output)

        for name in results:
            with self.subTest(check=name):
                self.assertIn(
                    f"{name:<70} PASS",
                    output,
                )

    def test_09_mixed_report(self):
        """Raport zawierajacy PASS i FAIL."""

        checks = {
            "Warunek A": True,
            "Warunek B": False,
            "Warunek C": True,
        }

        output = self.capture(checks)

        self.assertIn(
            f"{'Warunek A':<70} PASS",
            output,
        )

        self.assertIn(
            f"{'Warunek B':<70} FAIL",
            output,
        )

        self.assertIn(
            f"{'Warunek C':<70} PASS",
            output,
        )

        self.assertIn("WYNIK: 2/3", output)
        self.assertIn("STATUS: FAIL", output)
        self.assertNotIn("STATUS: PASS", output)

    def test_10_failure_report(self):
        """Raport wszystkich niepoprawnych warunkow."""

        checks = {
            "Warunek A": False,
            "Warunek B": False,
        }

        output = self.capture(checks)

        self.assertIn("WYNIK: 0/2", output)
        self.assertIn("STATUS: FAIL", output)
        self.assertNotIn("PASS", output)

        for name in checks:
            with self.subTest(check=name):
                self.assertIn(
                    f"{name:<70} FAIL",
                    output,
                )


# ============================================================
# 7D.4 - TESTY INTEGRACYJNE
# ============================================================


class TestIntegration(unittest.TestCase):
    """Testy integracyjne kompletnego programu."""

    @classmethod
    def setUpClass(cls):
        cls.directory = Path(__file__).resolve().parent

        (
            cls.X,
            cls.y,
            cls.features,
            cls.targets,
        ) = z.generate_dataset()

        cls.analysis = z.analyze_standardization(
            cls.X
        )

    def run_python(self, *args):
        return subprocess.run(
            [sys.executable, "-W", "error", *args],
            cwd=self.directory,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def assert_successful_execution(self, result):
        self.assertEqual(
            result.returncode,
            0,
            msg=result.stderr,
        )

        self.assertEqual(result.stderr, "")

        self.assertIn(
            "LEKCJA 15 - ZADANIE 9",
            result.stdout,
        )

        self.assertIn(
            "WYNIK: 50/50",
            result.stdout,
        )

        self.assertIn(
            "STATUS: PASS",
            result.stdout,
        )

        self.assertNotIn(
            "STATUS: FAIL",
            result.stdout,
        )

    def test_01_complete_pipeline(self):
        """Generator, analiza i automatyczna weryfikacja."""

        X, y, features, targets = z.generate_dataset()

        analysis = z.analyze_standardization(X)

        checks = z.verify_results(X, y, analysis)

        self.assertEqual(X.shape, (150, 4))
        self.assertEqual(y.shape, (150,))
        self.assertEqual(len(features), 4)
        self.assertEqual(len(targets), 3)
        self.assertEqual(len(checks), 48)
        self.assertTrue(all(checks.values()))

    def test_02_reproducibility(self):
        """Powtarzalnosc calego procesu obliczeniowego."""

        X1, y1, _, _ = z.generate_dataset(seed=42)
        X2, y2, _, _ = z.generate_dataset(seed=42)

        a1 = z.analyze_standardization(X1)
        a2 = z.analyze_standardization(X2)

        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

        for key in (
            "original",
            "standardized",
            "restored",
        ):
            with self.subTest(key=key):
                np.testing.assert_array_equal(
                    a1[key],
                    a2[key],
                )

        self.assertEqual(
            a1["errors"]["max_error"],
            a2["errors"]["max_error"],
        )

    def test_03_independent_numpy_pipeline(self):
        """Porownanie z niezaleznymi obliczeniami NumPy."""

        mean = np.mean(self.X, axis=0)
        std = np.std(self.X, axis=0, ddof=0)

        expected = (self.X - mean) / std

        restored = expected * std + mean

        np.testing.assert_array_equal(
            self.analysis["standardized"],
            expected,
        )

        np.testing.assert_array_equal(
            self.analysis["restored"],
            restored,
        )

    def test_04_complete_reconstruction(self):
        """Odtworzenie wszystkich 600 wartosci."""

        restored = self.analysis["restored"]

        differences = np.abs(
            restored - self.X
        )

        self.assertEqual(differences.size, 600)

        self.assertTrue(
            np.all(
                differences <= z.RESTORATION_ATOL
            )
        )

        self.assertEqual(
            np.count_nonzero(differences == 0),
            537,
        )

        self.assertEqual(
            differences.max(),
            z.REFERENCE_MAX_RESTORATION_ERROR,
        )

    def test_05_statistics_consistency(self):
        """Spojnosc statystyk przed i po transformacji."""

        for section, matrix in (
            ("before", self.X),
            (
                "after",
                self.analysis["standardized"],
            ),
        ):
            statistics = self.analysis[section]

            for key, function in (
                ("mean", np.mean),
                ("std", np.std),
                ("variance", np.var),
                ("minimum", np.min),
                ("maximum", np.max),
            ):
                with self.subTest(
                    section=section,
                    statistic=key,
                ):
                    np.testing.assert_array_equal(
                        statistics[key],
                        function(matrix, axis=0),
                    )

            np.testing.assert_array_equal(
                statistics["range"],
                np.ptp(matrix, axis=0),
            )

    def test_06_parameter_consistency(self):
        """Spojnosc parametrow i statystyk datasetu."""

        params = self.analysis["params"]
        before = self.analysis["before"]

        for key in (
            "mean",
            "std",
            "constant_mask",
            "zero_std_mask",
        ):
            with self.subTest(key=key):
                np.testing.assert_array_equal(
                    params[key],
                    before[key],
                )

        np.testing.assert_array_equal(
            params["scale"],
            params["std"],
        )

        self.assertEqual(
            params["n_samples"],
            self.X.shape[0],
        )

        self.assertEqual(
            params["n_features"],
            self.X.shape[1],
        )

        self.assertEqual(params["ddof"], 0)

    def test_07_error_consistency(self):
        """Spojnosc raportu bledow rekonstrukcji."""

        errors = self.analysis["errors"]

        expected = np.abs(
            self.analysis["restored"] - self.X
        )

        np.testing.assert_array_equal(
            errors["absolute_errors"],
            expected,
        )

        self.assertEqual(
            errors["max_error"],
            float(expected.max()),
        )

        np.testing.assert_allclose(
            errors["mean_error"],
            expected.mean(),
            rtol=1e-12,
            atol=0,
        )

        np.testing.assert_allclose(
            errors["rmse"],
            np.sqrt(np.mean(expected ** 2)),
            rtol=1e-12,
            atol=0,
        )

        np.testing.assert_array_equal(
            errors["max_error_per_feature"],
            expected.max(axis=0),
        )

        self.assertEqual(
            errors["exact_match_count"],
            np.count_nonzero(expected == 0),
        )

        self.assertEqual(
            errors["total_values"],
            expected.size,
        )

    def test_08_input_integrity(self):
        """Pelny proces nie zmienia danych wejsciowych."""

        X, y, _, _ = z.generate_dataset()

        X_copy = X.copy()
        y_copy = y.copy()

        analysis = z.analyze_standardization(X)

        z.verify_results(X, y, analysis)

        np.testing.assert_array_equal(X, X_copy)
        np.testing.assert_array_equal(y, y_copy)

    def test_09_memory_independence(self):
        """Niezaleznosc pamieci macierzy."""

        matrices = {
            "input": self.X,
            "original": self.analysis["original"],
            "standardized": self.analysis["standardized"],
            "restored": self.analysis["restored"],
        }

        names = list(matrices)

        for i, first in enumerate(names):
            for second in names[i + 1:]:
                with self.subTest(
                    first=first,
                    second=second,
                ):
                    self.assertFalse(
                        np.shares_memory(
                            matrices[first],
                            matrices[second],
                        )
                    )

    def test_10_presentation_pipeline(self):
        """Wspolpraca wszystkich funkcji prezentacyjnych."""

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            z.print_header()

            z.print_dataset_summary(
                self.X,
                self.y,
                self.features,
                self.targets,
            )

            z.print_statistics_table(
                self.features,
                self.analysis,
            )

            z.print_observations(
                self.features,
                self.analysis,
            )

            z.print_reconstruction_report(
                self.features,
                self.analysis,
            )

            z.print_ascii_histograms(
                self.features,
                self.analysis["standardized"],
            )

            z.print_verification(
                z.verify_results(
                    self.X,
                    self.y,
                    self.analysis,
                )
            )

        output = buffer.getvalue()

        sections = (
            "LEKCJA 15 - ZADANIE 9",
            "CHARAKTERYSTYKA DATASETU",
            "STATYSTYKI PRZED I PO STANDARYZACJI",
            "POROWNANIE OBSERWACJI",
            "DOKLADNOSC TRANSFORMACJI ODWROTNEJ",
            "HISTOGRAMY ASCII - DANE STANDARYZOWANE",
            "AUTOMATYCZNA WERYFIKACJA",
        )

        positions = []

        for section in sections:
            with self.subTest(section=section):
                self.assertIn(section, output)
                positions.append(output.index(section))

        self.assertEqual(
            positions,
            sorted(positions),
        )

        self.assertIn("WYNIK: 48/48", output)
        self.assertIn("STATUS: PASS", output)

    def test_11_safe_module_import(self):
        """Import modulu bez uruchamiania programu."""

        result = self.run_python(
            "-c",
            "import zadanie9",
        )

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")

    def test_12_direct_script_execution(self):
        """Bezposrednie uruchomienie pliku programu."""

        result = self.run_python("zadanie9.py")

        self.assert_successful_execution(result)

    def test_13_module_execution(self):
        """Uruchomienie programu jako modulu."""

        result = self.run_python(
            "-m",
            "zadanie9",
        )

        self.assert_successful_execution(result)

    def test_14_main_function_execution(self):
        """Bezposrednie wywolanie funkcji main."""

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.main()

        output = buffer.getvalue()

        self.assertEqual(result, 0)
        self.assertIn("WYNIK: 50/50", output)
        self.assertIn("STATUS: PASS", output)
        self.assertIn(
            "WNIOSKI I ZASTOSOWANIA",
            output,
        )

    def test_15_execution_reproducibility(self):
        """Identyczne raporty roznych metod uruchomienia."""

        direct = self.run_python("zadanie9.py")

        module = self.run_python(
            "-m",
            "zadanie9",
        )

        main = self.run_python(
            "-c",
            "import zadanie9; "
            "raise SystemExit(zadanie9.main())",
        )

        for result in (direct, module, main):
            self.assert_successful_execution(result)

        self.assertEqual(
            direct.stdout,
            module.stdout,
        )

        self.assertEqual(
            direct.stdout,
            main.stdout,
        )


# ============================================================
# PUNKT WEJSCIA PROGRAMU TESTOWEGO
# ============================================================


if __name__ == "__main__":
    unittest.main(verbosity=2)
