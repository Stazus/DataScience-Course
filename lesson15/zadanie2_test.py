"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS
Zadanie 2 - Testy jednostkowe normalizacji Min-Max.

Uruchomienie:
    python -m unittest -v zadanie2_test
"""

from __future__ import annotations

import io
import unittest

from contextlib import redirect_stdout

import numpy as np

import zadanie2 as z


# ============================================================
# 1. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 2)

    def test_task_title(self):
        self.assertEqual(
            z.TASK_TITLE,
            "Normalizacja Min-Max wektorow"
        )

    def test_random_seed(self):
        self.assertEqual(z.RANDOM_SEED, 42)

    def test_feature_index(self):
        self.assertEqual(z.FEATURE_INDEX, 2)

    def test_feature_name(self):
        self.assertEqual(
            z.FEATURE_NAME, "petal_length"
        )

    def test_preview_count(self):
        self.assertEqual(z.N_PREVIEW, 10)

    def test_table_width(self):
        self.assertEqual(z.TABLE_WIDTH, 70)

    def test_decimal_places(self):
        self.assertEqual(z.DECIMAL_PLACES, 6)

    def test_header(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            z.print_header()

        output = buffer.getvalue()

        self.assertIn("LEKCJA 15 - ZADANIE 2", output)
        self.assertIn("NORMALIZACJA MIN-MAX", output)
        self.assertIn("Seed: 42", output)
        self.assertIn("petal_length", output)


# ============================================================
# 2. TESTY GENERATORA DANYCH
# ============================================================

class TestSyntheticFlowers(unittest.TestCase):

    def setUp(self):
        (
            self.X,
            self.y,
            self.feature_names,
            self.target_names
        ) = z.make_synthetic_flowers(seed=42)

    def test_X_type(self):
        self.assertIsInstance(self.X, np.ndarray)

    def test_y_type(self):
        self.assertIsInstance(self.y, np.ndarray)

    def test_X_shape(self):
        self.assertEqual(self.X.shape, (150, 4))

    def test_y_shape(self):
        self.assertEqual(self.y.shape, (150,))

    def test_X_dtype(self):
        self.assertEqual(self.X.dtype, np.float64)

    def test_finite_values(self):
        self.assertTrue(
            np.all(np.isfinite(self.X))
        )

    def test_feature_names(self):
        self.assertEqual(
            self.feature_names,
            [
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width"
            ]
        )

    def test_target_names(self):
        self.assertEqual(
            self.target_names,
            ["A", "B", "C"]
        )

    def test_class_labels(self):
        np.testing.assert_array_equal(
            np.unique(self.y),
            [0, 1, 2]
        )

    def test_class_counts(self):
        np.testing.assert_array_equal(
            np.bincount(self.y),
            [50, 50, 50]
        )

    def test_class_order(self):
        np.testing.assert_array_equal(
            self.y,
            np.repeat([0, 1, 2], 50)
        )

    def test_reproducibility(self):
        X2, y2, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        np.testing.assert_array_equal(self.X, X2)
        np.testing.assert_array_equal(self.y, y2)

    def test_different_seed(self):
        X2, _, _, _ = (
            z.make_synthetic_flowers(seed=43)
        )

        self.assertFalse(
            np.array_equal(self.X, X2)
        )

    def test_default_seed(self):
        X2, y2, _, _ = z.make_synthetic_flowers()

        np.testing.assert_array_equal(self.X, X2)
        np.testing.assert_array_equal(self.y, y2)

    def test_independent_arrays(self):
        X2, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.assertFalse(
            np.shares_memory(self.X, X2)
        )


# ============================================================
# 3. TESTY WALIDACJI WEKTORA
# ============================================================

class TestVectorValidation(unittest.TestCase):

    def test_valid_integer_vector(self):
        z.validate_vector(np.array([1, 2, 3]))

    def test_valid_float_vector(self):
        z.validate_vector(np.array([1.5, 2.5]))

    def test_single_element(self):
        z.validate_vector(np.array([42]))

    def test_list(self):
        with self.assertRaises(TypeError):
            z.validate_vector([1, 2, 3])

    def test_tuple(self):
        with self.assertRaises(TypeError):
            z.validate_vector((1, 2, 3))

    def test_none(self):
        with self.assertRaises(TypeError):
            z.validate_vector(None)

    def test_empty_vector(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([]))

    def test_scalar(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array(5))

    def test_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.zeros((2, 2)))

    def test_three_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.zeros((2, 2, 2)))

    def test_strings(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array(["a", "b"]))

    def test_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_vector(
                np.array([True, False])
            )

    def test_complex(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([1 + 2j]))

    def test_object_dtype(self):
        with self.assertRaises(TypeError):
            z.validate_vector(
                np.array([1, 2], dtype=object)
            )

    def test_nan(self):
        with self.assertRaises(ValueError):
            z.validate_vector(
                np.array([1.0, np.nan])
            )

    def test_positive_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_vector(
                np.array([1.0, np.inf])
            )

    def test_negative_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_vector(
                np.array([1.0, -np.inf])
            )


# ============================================================
# 4. TESTY WYBORU CECHY
# ============================================================

class TestFeatureExtraction(unittest.TestCase):

    def setUp(self):
        self.X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.x = z.extract_petal_length(self.X)

    def test_vector_shape(self):
        self.assertEqual(self.x.shape, (150,))

    def test_correct_column(self):
        np.testing.assert_array_equal(
            self.x, self.X[:, 2]
        )

    def test_dtype(self):
        self.assertEqual(self.x.dtype, np.float64)

    def test_independent_memory(self):
        self.assertFalse(
            np.shares_memory(self.x, self.X)
        )

    def test_original_matrix_unchanged(self):
        original = self.X.copy()

        result = z.extract_petal_length(self.X)
        result[0] = 999

        np.testing.assert_array_equal(
            self.X, original
        )

    def test_custom_matrix(self):
        X = np.array([
            [1, 2, 3, 4],
            [5, 6, 7, 8]
        ])

        np.testing.assert_array_equal(
            z.extract_petal_length(X),
            [3, 7]
        )

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            z.extract_petal_length([[1, 2, 3]])

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            z.extract_petal_length(
                np.array([1, 2, 3])
            )

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            z.extract_petal_length(
                np.zeros((5, 2))
            )

    def test_empty_matrix(self):
        with self.assertRaises(ValueError):
            z.extract_petal_length(
                np.empty((0, 4))
            )

    def test_text_matrix(self):
        with self.assertRaises(TypeError):
            z.extract_petal_length(
                np.array([["a", "b", "c"]])
            )


# ============================================================
# 5. TESTY MINIMUM I MAKSIMUM
# ============================================================

class TestMinMax(unittest.TestCase):

    def test_positive_vector(self):
        self.assertEqual(
            z.calculate_min_max(
                np.array([2, 4, 6, 8])
            ),
            (2.0, 8.0)
        )

    def test_negative_vector(self):
        self.assertEqual(
            z.calculate_min_max(
                np.array([-10, -5, -2])
            ),
            (-10.0, -2.0)
        )

    def test_mixed_vector(self):
        self.assertEqual(
            z.calculate_min_max(
                np.array([-5, 0, 5])
            ),
            (-5.0, 5.0)
        )

    def test_constant_vector(self):
        self.assertEqual(
            z.calculate_min_max(
                np.array([7, 7, 7])
            ),
            (7.0, 7.0)
        )

    def test_single_element(self):
        self.assertEqual(
            z.calculate_min_max(np.array([42])),
            (42.0, 42.0)
        )

    def test_return_types(self):
        minimum, maximum = z.calculate_min_max(
            np.array([1, 2, 3])
        )

        self.assertIsInstance(minimum, float)
        self.assertIsInstance(maximum, float)

    def test_dataset_min_max(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        x = z.extract_petal_length(X)

        minimum, maximum = z.calculate_min_max(x)

        self.assertAlmostEqual(
            minimum, 0.540579, places=6
        )

        self.assertAlmostEqual(
            maximum, 6.689187, places=6
        )

    def test_invalid_vector(self):
        with self.assertRaises(ValueError):
            z.calculate_min_max(np.array([]))


# ============================================================
# 6. TESTY NORMALIZACJI MIN-MAX
# ============================================================

class TestMinMaxNormalization(unittest.TestCase):

    def setUp(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.x = z.extract_petal_length(X)
        self.result = z.min_max_normalize(self.x)

    def test_positive_vector(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([2, 4, 6, 8, 10])
            ),
            [0, 0.25, 0.5, 0.75, 1]
        )

    def test_negative_vector(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([-10, -5, 0])
            ),
            [0, 0.5, 1]
        )

    def test_mixed_vector(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([-5, 0, 5])
            ),
            [0, 0.5, 1]
        )

    def test_descending_vector(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([10, 5, 0])
            ),
            [1, 0.5, 0]
        )

    def test_unsorted_vector(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([5, 10, 0])
            ),
            [0.5, 1, 0]
        )

    def test_two_elements(self):
        np.testing.assert_array_equal(
            z.min_max_normalize(
                np.array([3, 9])
            ),
            [0, 1]
        )

    def test_repeated_minimum(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([1, 1, 2, 3])
            ),
            [0, 0, 0.5, 1]
        )

    def test_repeated_maximum(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([1, 2, 3, 3])
            ),
            [0, 0.5, 1, 1]
        )

    def test_constant_positive(self):
        np.testing.assert_array_equal(
            z.min_max_normalize(
                np.array([7, 7, 7])
            ),
            [0, 0, 0]
        )

    def test_constant_negative(self):
        np.testing.assert_array_equal(
            z.min_max_normalize(
                np.array([-7, -7, -7])
            ),
            [0, 0, 0]
        )

    def test_zero_vector(self):
        np.testing.assert_array_equal(
            z.min_max_normalize(np.zeros(5)),
            np.zeros(5)
        )

    def test_single_element(self):
        np.testing.assert_array_equal(
            z.min_max_normalize(np.array([42])),
            [0]
        )

    def test_already_normalized(self):
        x = np.array([0, 0.25, 0.5, 1])

        np.testing.assert_allclose(
            z.min_max_normalize(x), x
        )

    def test_result_type(self):
        self.assertIsInstance(
            self.result, np.ndarray
        )

    def test_result_dtype(self):
        self.assertEqual(
            self.result.dtype, np.float64
        )

    def test_result_shape(self):
        self.assertEqual(
            self.result.shape, self.x.shape
        )

    def test_result_size(self):
        self.assertEqual(self.result.size, 150)

    def test_minimum_zero(self):
        self.assertEqual(self.result.min(), 0.0)

    def test_maximum_one(self):
        self.assertEqual(self.result.max(), 1.0)

    def test_all_values_in_range(self):
        self.assertTrue(
            np.all(
                (self.result >= 0)
                & (self.result <= 1)
            )
        )

    def test_finite_values(self):
        self.assertTrue(
            np.all(np.isfinite(self.result))
        )

    def test_formula(self):
        expected = (
            (self.x - self.x.min())
            / (self.x.max() - self.x.min())
        )

        np.testing.assert_array_equal(
            self.result, expected
        )

    def test_original_unchanged(self):
        original = self.x.copy()

        z.min_max_normalize(self.x)

        np.testing.assert_array_equal(
            self.x, original
        )

    def test_independent_memory(self):
        self.assertFalse(
            np.shares_memory(self.x, self.result)
        )

    def test_minimum_index(self):
        self.assertEqual(
            np.argmin(self.x),
            np.argmin(self.result)
        )

    def test_maximum_index(self):
        self.assertEqual(
            np.argmax(self.x),
            np.argmax(self.result)
        )

    def test_order_preserved(self):
        np.testing.assert_array_equal(
            np.argsort(self.x),
            np.argsort(self.result)
        )

    def test_inverse_transformation(self):
        restored = (
            self.result
            * (self.x.max() - self.x.min())
            + self.x.min()
        )

        np.testing.assert_allclose(
            restored, self.x
        )

    def test_mean_transformation(self):
        expected = (
            (self.x.mean() - self.x.min())
            / (self.x.max() - self.x.min())
        )

        self.assertAlmostEqual(
            self.result.mean(), expected
        )

    def test_std_transformation(self):
        expected = (
            self.x.std()
            / (self.x.max() - self.x.min())
        )

        self.assertAlmostEqual(
            self.result.std(), expected
        )

    def test_reproducibility(self):
        np.testing.assert_array_equal(
            self.result,
            z.min_max_normalize(self.x)
        )

    def test_idempotence(self):
        np.testing.assert_allclose(
            z.min_max_normalize(self.result),
            self.result
        )

    def test_small_values(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([1e-12, 2e-12, 3e-12])
            ),
            [0, 0.5, 1]
        )

    def test_large_values(self):
        np.testing.assert_allclose(
            z.min_max_normalize(
                np.array([1e12, 2e12, 3e12])
            ),
            [0, 0.5, 1]
        )

    def test_first_ten_values(self):
        expected = np.array([
            0.210962,
            0.165395,
            0.220399,
            0.190254,
            0.220330,
            0.245513,
            0.194997,
            0.312780,
            0.201121,
            0.095697
        ])

        np.testing.assert_allclose(
            self.result[:10],
            expected,
            rtol=0,
            atol=0.0000005
        )


# ============================================================
# 7. TESTY WALIDACJI NORMALIZACJI
# ============================================================

class TestNormalizationValidation(unittest.TestCase):

    def test_invalid_list(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize([1, 2, 3])

    def test_invalid_tuple(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize((1, 2, 3))

    def test_invalid_none(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize(None)

    def test_empty_vector(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(np.array([]))

    def test_scalar(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(np.array(5))

    def test_matrix(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(np.zeros((2, 2)))

    def test_three_dimensions(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(
                np.zeros((2, 2, 2))
            )

    def test_string_vector(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize(
                np.array(["a", "b"])
            )

    def test_boolean_vector(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize(
                np.array([True, False])
            )

    def test_complex_vector(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize(
                np.array([1 + 2j, 3 + 4j])
            )

    def test_object_vector(self):
        with self.assertRaises(TypeError):
            z.min_max_normalize(
                np.array([1, 2], dtype=object)
            )

    def test_nan(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(
                np.array([1.0, np.nan])
            )

    def test_positive_infinity(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(
                np.array([1.0, np.inf])
            )

    def test_negative_infinity(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(
                np.array([1.0, -np.inf])
            )

    def test_float64_range_overflow(self):
        with self.assertRaises(ValueError):
            z.min_max_normalize(
                np.array([-1e308, 1e308])
            )


# ============================================================
# 8. TESTY TABELI POROWNAWCZEJ
# ============================================================

class TestComparisonTable(unittest.TestCase):

    def setUp(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.x = z.extract_petal_length(X)
        self.result = z.min_max_normalize(self.x)

    def render_table(self, n=10):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.print_comparison_table(
                self.x, self.result, n
            )

        return result, buffer.getvalue()

    def test_return_type(self):
        result, _ = self.render_table()

        self.assertIsInstance(result, str)

    def test_printed_output(self):
        result, output = self.render_table()

        self.assertEqual(output, result + "\n")

    def test_header(self):
        result, _ = self.render_table()

        self.assertIn(
            "POROWNANIE WARTOSCI", result
        )

    def test_column_names(self):
        result, _ = self.render_table()

        self.assertIn("Indeks", result)
        self.assertIn("Przed normalizacja", result)
        self.assertIn("Po normalizacji", result)

    def test_default_preview(self):
        result, _ = self.render_table()

        self.assertIn(
            "Wyswietlono 10 z 150", result
        )

    def test_custom_preview(self):
        result, _ = self.render_table(n=3)

        self.assertIn(
            "Wyswietlono 3 z 150", result
        )

    def test_preview_limit(self):
        result, _ = self.render_table(n=200)

        self.assertIn(
            "Wyswietlono 150 z 150", result
        )

    def test_first_ten_rows(self):
        result, _ = self.render_table()

        for i in range(10):
            with self.subTest(index=i):
                expected = (
                    f"{i:>10}"
                    f"{self.x[i]:>30.6f}"
                    f"{self.result[i]:>30.6f}"
                )

                self.assertIn(expected, result)

    def test_input_unchanged(self):
        original = self.x.copy()
        normalized = self.result.copy()

        self.render_table()

        np.testing.assert_array_equal(
            self.x, original
        )

        np.testing.assert_array_equal(
            self.result, normalized
        )

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            z.print_comparison_table(
                self.x, np.array([0, 1])
            )

    def test_zero_preview(self):
        with self.assertRaises(ValueError):
            self.render_table(n=0)

    def test_negative_preview(self):
        with self.assertRaises(ValueError):
            self.render_table(n=-1)

    def test_float_preview(self):
        with self.assertRaises(TypeError):
            self.render_table(n=2.5)

    def test_string_preview(self):
        with self.assertRaises(TypeError):
            self.render_table(n="2")

    def test_boolean_preview(self):
        with self.assertRaises(TypeError):
            self.render_table(n=True)

    def test_empty_vector(self):
        with self.assertRaises(ValueError):
            z.print_comparison_table(
                np.array([]), self.result
            )


# ============================================================
# 9. TESTY TABELI STATYSTYK
# ============================================================

class TestStatisticsTable(unittest.TestCase):

    def setUp(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.x = z.extract_petal_length(X)
        self.result = z.min_max_normalize(self.x)

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            self.table = z.print_statistics_table(
                self.x, self.result
            )

        self.output = buffer.getvalue()

    def test_return_type(self):
        self.assertIsInstance(self.table, str)

    def test_printed_output(self):
        self.assertEqual(
            self.output, self.table + "\n"
        )

    def test_header(self):
        self.assertIn(
            "POROWNANIE STATYSTYK", self.table
        )

    def test_statistic_names(self):
        for name in [
            "Minimum",
            "Maksimum",
            "Rozstep",
            "Srednia",
            "Mediana",
            "Odch. standardowe",
            "Liczba obserwacji"
        ]:
            with self.subTest(statistic=name):
                self.assertIn(name, self.table)

    def test_minimum(self):
        expected = (
            f"{'Minimum':<24}"
            f"{self.x.min():>23.6f}"
            f"{self.result.min():>23.6f}"
        )

        self.assertIn(expected, self.table)

    def test_maximum(self):
        expected = (
            f"{'Maksimum':<24}"
            f"{self.x.max():>23.6f}"
            f"{self.result.max():>23.6f}"
        )

        self.assertIn(expected, self.table)

    def test_range(self):
        expected = (
            f"{'Rozstep':<24}"
            f"{np.ptp(self.x):>23.6f}"
            f"{np.ptp(self.result):>23.6f}"
        )

        self.assertIn(expected, self.table)

    def test_mean(self):
        expected = (
            f"{'Srednia':<24}"
            f"{self.x.mean():>23.6f}"
            f"{self.result.mean():>23.6f}"
        )

        self.assertIn(expected, self.table)

    def test_median(self):
        expected = (
            f"{'Mediana':<24}"
            f"{np.median(self.x):>23.6f}"
            f"{np.median(self.result):>23.6f}"
        )

        self.assertIn(expected, self.table)

    def test_standard_deviation(self):
        expected = (
            f"{'Odch. standardowe':<24}"
            f"{self.x.std():>23.6f}"
            f"{self.result.std():>23.6f}"
        )

        self.assertIn(expected, self.table)

    def test_observation_count(self):
        expected = (
            f"{'Liczba obserwacji':<24}"
            f"{150:>23}"
            f"{150:>23}"
        )

        self.assertIn(expected, self.table)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            z.print_statistics_table(
                self.x, np.array([0, 1])
            )

    def test_invalid_dtype(self):
        with self.assertRaises(TypeError):
            z.print_statistics_table(
                np.array(["a", "b"]),
                np.array([0, 1])
            )


# ============================================================
# 10. TESTY WERYFIKACJI NORMALIZACJI
# ============================================================

class TestNormalizationVerification(unittest.TestCase):

    def setUp(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        self.x = z.extract_petal_length(X)
        self.result = z.min_max_normalize(self.x)

    def test_return_type(self):
        checks = z.verify_normalization(
            self.x, self.result
        )

        self.assertIsInstance(checks, dict)

    def test_check_count(self):
        checks = z.verify_normalization(
            self.x, self.result
        )

        self.assertEqual(len(checks), 8)

    def test_boolean_results(self):
        checks = z.verify_normalization(
            self.x, self.result
        )

        self.assertTrue(
            all(
                isinstance(value, bool)
                for value in checks.values()
            )
        )

    def test_correct_normalization(self):
        checks = z.verify_normalization(
            self.x, self.result
        )

        self.assertTrue(all(checks.values()))

    def test_constant_vector(self):
        checks = z.verify_normalization(
            np.array([7, 7, 7]),
            np.zeros(3)
        )

        self.assertTrue(all(checks.values()))

    def test_single_element(self):
        checks = z.verify_normalization(
            np.array([42]),
            np.array([0])
        )

        self.assertTrue(all(checks.values()))

    def test_outside_range(self):
        incorrect = self.result.copy()
        incorrect[0] = 2.0

        checks = z.verify_normalization(
            self.x, incorrect
        )

        self.assertFalse(
            checks["Wszystkie wartosci w [0, 1]"]
        )

    def test_incorrect_maximum(self):
        incorrect = self.result * 0.5

        checks = z.verify_normalization(
            self.x, incorrect
        )

        self.assertFalse(
            checks["Poprawne maksimum"]
        )

    def test_incorrect_minimum(self):
        incorrect = self.result * 0.5 + 0.5

        checks = z.verify_normalization(
            self.x, incorrect
        )

        self.assertFalse(
            checks["Minimum wynosi 0"]
        )

    def test_incorrect_formula(self):
        incorrect = self.result.copy()
        incorrect[0] = 0.9

        checks = z.verify_normalization(
            self.x, incorrect
        )

        self.assertFalse(
            checks["Zgodnosc ze wzorem Min-Max"]
        )

    def test_reversed_order(self):
        checks = z.verify_normalization(
            self.x, 1 - self.result
        )

        self.assertFalse(
            checks["Zachowanie kolejnosci wartosci"]
        )

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            z.verify_normalization(
                self.x, np.array([0, 1])
            )

    def test_nan(self):
        incorrect = self.result.copy()
        incorrect[0] = np.nan

        with self.assertRaises(ValueError):
            z.verify_normalization(
                self.x, incorrect
            )

    def test_infinity(self):
        incorrect = self.result.copy()
        incorrect[0] = np.inf

        with self.assertRaises(ValueError):
            z.verify_normalization(
                self.x, incorrect
            )

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            z.verify_normalization(
                [1, 2, 3],
                np.array([0, 0.5, 1])
            )


# ============================================================
# 11. TESTY INTEGRACYJNE
# ============================================================

class TestIntegration(unittest.TestCase):

    def test_complete_pipeline(self):
        X, y, feature_names, target_names = (
            z.make_synthetic_flowers(seed=42)
        )

        original_X = X.copy()

        x = z.extract_petal_length(X)

        minimum, maximum = z.calculate_min_max(x)

        normalized = z.min_max_normalize(x)

        self.assertEqual(X.shape, (150, 4))
        self.assertEqual(y.shape, (150,))
        self.assertEqual(
            feature_names[2], "petal_length"
        )
        self.assertEqual(
            target_names, ["A", "B", "C"]
        )

        self.assertLess(minimum, maximum)

        self.assertEqual(normalized.min(), 0.0)
        self.assertEqual(normalized.max(), 1.0)

        self.assertTrue(
            all(
                z.verify_normalization(
                    x, normalized
                ).values()
            )
        )

        np.testing.assert_array_equal(
            X, original_X
        )

    def test_complete_output(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        x = z.extract_petal_length(X)
        normalized = z.min_max_normalize(x)

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            z.print_header()
            z.print_comparison_table(x, normalized)
            z.print_statistics_table(x, normalized)

        output = buffer.getvalue()

        self.assertIn(
            "LEKCJA 15 - ZADANIE 2", output
        )

        self.assertIn(
            "POROWNANIE WARTOSCI", output
        )

        self.assertIn(
            "POROWNANIE STATYSTYK", output
        )

        self.assertIn(
            "Wyswietlono 10 z 150", output
        )

    def test_multiple_seeds(self):
        for seed in [0, 1, 42, 43, 100]:
            with self.subTest(seed=seed):
                X, _, _, _ = (
                    z.make_synthetic_flowers(
                        seed=seed
                    )
                )

                x = z.extract_petal_length(X)
                result = z.min_max_normalize(x)

                self.assertTrue(
                    all(
                        z.verify_normalization(
                            x, result
                        ).values()
                    )
                )

    def test_reference_statistics(self):
        X, _, _, _ = (
            z.make_synthetic_flowers(seed=42)
        )

        x = z.extract_petal_length(X)
        result = z.min_max_normalize(x)

        self.assertAlmostEqual(
            result.mean(), 0.529603, places=6
        )

        self.assertAlmostEqual(
            np.median(result),
            0.617377,
            places=6
        )

        self.assertAlmostEqual(
            result.std(), 0.280946, places=6
        )


# ============================================================
# 12. URUCHOMIENIE TESTOW
# ============================================================


class TestMain(unittest.TestCase):

    def setUp(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            self.exit_code = z.main()

        self.output = buffer.getvalue()

    def test_exit_code(self):
        self.assertEqual(self.exit_code, 0)

    def test_header(self):
        self.assertIn(
            "LEKCJA 15 - ZADANIE 2",
            self.output
        )

    def test_dataset_shape(self):
        self.assertIn(
            "Ksztalt macierzy X: (150, 4)",
            self.output
        )

    def test_feature_name(self):
        self.assertIn(
            "Nazwa cechy: petal_length",
            self.output
        )

    def test_formula(self):
        self.assertIn(
            "x_normalized = (x - x_min) / (x_max - x_min)",
            self.output
        )

    def test_comparison_table(self):
        self.assertIn(
            "Wyswietlono 10 z 150",
            self.output
        )

    def test_statistics_table(self):
        self.assertIn(
            "POROWNANIE STATYSTYK",
            self.output
        )

    def test_verification(self):
        self.assertIn(
            "Kontrole zakonczone pomyslnie: 10/10",
            self.output
        )

    def test_final_status(self):
        self.assertIn(
            "STATUS KONCOWY: PASS",
            self.output
        )

    def test_minimum_and_maximum(self):
        self.assertIn(
            "Minimum: 0.000000",
            self.output
        )

        self.assertIn(
            "Maksimum: 1.000000",
            self.output
        )

    def test_failed_verification(self):
        from unittest.mock import patch

        buffer = io.StringIO()

        with patch.object(
            z,
            "verify_normalization",
            return_value={"Test kontrolny": False}
        ):
            with redirect_stdout(buffer):
                exit_code = z.main()

        self.assertEqual(exit_code, 1)

        self.assertIn(
            "STATUS KONCOWY: FAIL",
            buffer.getvalue()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
