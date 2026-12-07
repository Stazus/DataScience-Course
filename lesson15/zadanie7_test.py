"""
Lekcja 15 - Zadanie 7
Odleglosc miedzy obserwacjami.

Testy jednostkowe, matematyczne, regresyjne
i integracyjne programu zadanie7.py.

Uruchomienie:
    python -m unittest -v zadanie7_test
    python -W error -m unittest -v zadanie7_test
"""

import ast
import io
import subprocess
import sys
import unittest

from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import zadanie7 as z


# ============================================================
# 1. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_01_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_02_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 7)

    def test_03_random_seed(self):
        self.assertEqual(z.RANDOM_SEED, 42)

    def test_04_expected_l1(self):
        self.assertAlmostEqual(
            z.EXPECTED_DISTANCE_L1,
            6.551710107282638,
            places=10
        )

    def test_05_expected_l2(self):
        self.assertAlmostEqual(
            z.EXPECTED_DISTANCE_L2,
            4.245313627165798,
            places=10
        )

    def test_06_expected_distance_order(self):
        self.assertGreater(
            z.EXPECTED_DISTANCE_L1,
            z.EXPECTED_DISTANCE_L2
        )

    def test_07_positive_rtol(self):
        self.assertGreater(z.RTOL, 0)

    def test_08_positive_atol(self):
        self.assertGreater(z.ATOL, 0)

    def test_09_rtol_smaller_than_one(self):
        self.assertLess(z.RTOL, 1)

    def test_10_atol_smaller_than_one(self):
        self.assertLess(z.ATOL, 1)

    def test_11_program_exists(self):
        self.assertTrue(
            Path(z.__file__).is_file()
        )

    def test_12_program_syntax(self):
        source = Path(z.__file__).read_text(
            encoding="utf-8"
        )
        self.assertIsInstance(
            ast.parse(source),
            ast.Module
        )

    def test_13_function_count(self):
        tree = ast.parse(
            Path(z.__file__).read_text(
                encoding="utf-8"
            )
        )

        functions = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        self.assertEqual(len(functions), 32)

    def test_14_no_duplicate_functions(self):
        tree = ast.parse(
            Path(z.__file__).read_text(
                encoding="utf-8"
            )
        )

        functions = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        self.assertEqual(
            len(functions),
            len(set(functions))
        )

    def test_15_header(self):
        output = io.StringIO()

        with redirect_stdout(output):
            z.print_header()

        self.assertIn(
            "LEKCJA 15 - ZADANIE 7",
            output.getvalue()
        )

    def test_16_header_numpy(self):
        output = io.StringIO()

        with redirect_stdout(output):
            z.print_header()

        self.assertIn(
            np.__version__,
            output.getvalue()
        )


# ============================================================
# 2. TESTY ZIARNA LOSOWEGO
# ============================================================

class TestValidateSeed(unittest.TestCase):

    def test_01_default_seed(self):
        z.validate_seed(42)

    def test_02_zero_seed(self):
        z.validate_seed(0)

    def test_03_positive_seed(self):
        z.validate_seed(123)

    def test_04_numpy_int32(self):
        z.validate_seed(np.int32(42))

    def test_05_numpy_int64(self):
        z.validate_seed(np.int64(42))

    def test_06_numpy_uint64(self):
        z.validate_seed(np.uint64(42))

    def test_07_negative_seed(self):
        with self.assertRaises(ValueError):
            z.validate_seed(-1)

    def test_08_negative_numpy_seed(self):
        with self.assertRaises(ValueError):
            z.validate_seed(np.int64(-1))

    def test_09_boolean_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(True)

    def test_10_numpy_boolean_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(np.bool_(False))

    def test_11_float_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(42.0)

    def test_12_string_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed("42")

    def test_13_none_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(None)

    def test_14_complex_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(42 + 0j)

    def test_15_list_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed([42])

    def test_16_nan_seed(self):
        with self.assertRaises(TypeError):
            z.validate_seed(float("nan"))


# ============================================================
# 3. TESTY GENERATORA DANYCH
# ============================================================

class TestSyntheticFlowers(unittest.TestCase):

    def setUp(self):
        self.X, self.y, self.features, self.targets = (
            z.make_synthetic_flowers(seed=42)
        )

    def test_01_dataset_type(self):
        self.assertIsInstance(self.X, np.ndarray)

    def test_02_labels_type(self):
        self.assertIsInstance(self.y, np.ndarray)

    def test_03_dataset_shape(self):
        self.assertEqual(self.X.shape, (150, 4))

    def test_04_labels_shape(self):
        self.assertEqual(self.y.shape, (150,))

    def test_05_dataset_dtype(self):
        self.assertEqual(self.X.dtype, np.float64)

    def test_06_labels_integer_dtype(self):
        self.assertTrue(
            np.issubdtype(self.y.dtype, np.integer)
        )

    def test_07_finite_dataset(self):
        self.assertTrue(
            np.all(np.isfinite(self.X))
        )

    def test_08_feature_count(self):
        self.assertEqual(len(self.features), 4)

    def test_09_target_count(self):
        self.assertEqual(len(self.targets), 3)

    def test_10_feature_names(self):
        self.assertEqual(
            list(self.features),
            [
                "sepal_length",
                "sepal_width",
                "petal_length",
                "petal_width"
            ]
        )

    def test_11_target_names(self):
        self.assertEqual(
            list(self.targets),
            ["A", "B", "C"]
        )

    def test_12_unique_labels(self):
        np.testing.assert_array_equal(
            np.unique(self.y),
            [0, 1, 2]
        )

    def test_13_class_counts(self):
        np.testing.assert_array_equal(
            np.bincount(self.y),
            [50, 50, 50]
        )

    def test_14_class_a(self):
        np.testing.assert_array_equal(
            self.y[:50],
            np.zeros(50, dtype=int)
        )

    def test_15_class_b(self):
        np.testing.assert_array_equal(
            self.y[50:100],
            np.ones(50, dtype=int)
        )

    def test_16_class_c(self):
        np.testing.assert_array_equal(
            self.y[100:],
            np.full(50, 2, dtype=int)
        )

    def test_17_first_observation(self):
        np.testing.assert_allclose(
            self.X[0],
            [
                5.10665098,
                3.03600556,
                1.83770304,
                0.43514118
            ],
            rtol=1e-7,
            atol=1e-8
        )

    def test_18_last_observation(self):
        np.testing.assert_allclose(
            self.X[-1],
            [
                6.41779406,
                3.28441045,
                5.70874687,
                1.55625949
            ],
            rtol=1e-7,
            atol=1e-8
        )

    def test_19_first_label(self):
        self.assertEqual(self.y[0], 0)

    def test_20_last_label(self):
        self.assertEqual(self.y[-1], 2)

    def test_21_reproducible_dataset(self):
        X, _, _, _ = z.make_synthetic_flowers(42)

        np.testing.assert_array_equal(
            self.X, X
        )

    def test_22_reproducible_labels(self):
        _, y, _, _ = z.make_synthetic_flowers(42)

        np.testing.assert_array_equal(
            self.y, y
        )

    def test_23_different_seed(self):
        X, _, _, _ = z.make_synthetic_flowers(123)

        self.assertFalse(
            np.array_equal(self.X, X)
        )

    def test_24_default_seed(self):
        X, y, _, _ = z.make_synthetic_flowers()

        np.testing.assert_array_equal(self.X, X)
        np.testing.assert_array_equal(self.y, y)

    def test_25_independent_dataset(self):
        X, _, _, _ = z.make_synthetic_flowers(42)

        self.assertFalse(
            np.shares_memory(self.X, X)
        )

    def test_26_independent_labels(self):
        _, y, _, _ = z.make_synthetic_flowers(42)

        self.assertFalse(
            np.shares_memory(self.y, y)
        )

    def test_27_invalid_negative_seed(self):
        with self.assertRaises(ValueError):
            z.make_synthetic_flowers(-1)

    def test_28_invalid_boolean_seed(self):
        with self.assertRaises(TypeError):
            z.make_synthetic_flowers(True)

    def test_29_invalid_string_seed(self):
        with self.assertRaises(TypeError):
            z.make_synthetic_flowers("42")

    def test_30_numpy_seed(self):
        X, y, _, _ = z.make_synthetic_flowers(
            np.int64(42)
        )

        np.testing.assert_array_equal(self.X, X)
        np.testing.assert_array_equal(self.y, y)


# ============================================================
# 4. TESTY WALIDACJI DATASETU
# ============================================================

class TestValidateDataset(unittest.TestCase):

    def test_01_valid_dataset(self):
        X, _, _, _ = z.make_synthetic_flowers()

        z.validate_dataset(X)

    def test_02_float_matrix(self):
        z.validate_dataset(
            np.ones((3, 4), dtype=np.float64)
        )

    def test_03_integer_matrix(self):
        z.validate_dataset(
            np.arange(12).reshape(3, 4)
        )

    def test_04_negative_values(self):
        z.validate_dataset(
            np.full((3, 4), -2.0)
        )

    def test_05_zero_values(self):
        z.validate_dataset(
            np.zeros((3, 4))
        )

    def test_06_float32_matrix(self):
        z.validate_dataset(
            np.ones((3, 4), dtype=np.float32)
        )

    def test_07_list_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_dataset([[1, 2], [3, 4]])

    def test_08_none_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_dataset(None)

    def test_09_scalar_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(np.array(5))

    def test_10_vector_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(np.ones(4))

    def test_11_three_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(
                np.ones((2, 3, 4))
            )

    def test_12_empty_rows_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(
                np.empty((0, 4))
            )

    def test_13_empty_columns_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(
                np.empty((3, 0))
            )

    def test_14_nan_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(
                np.array([[1.0, np.nan]])
            )

    def test_15_positive_infinity_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(
                np.array([[1.0, np.inf]])
            )

    def test_16_negative_infinity_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_dataset(
                np.array([[1.0, -np.inf]])
            )

    def test_17_boolean_matrix_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_dataset(
                np.ones((3, 4), dtype=bool)
            )

    def test_18_complex_matrix_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_dataset(
                np.ones((3, 4), dtype=complex)
            )

    def test_19_string_matrix_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_dataset(
                np.array([["1", "2"]])
            )

    def test_20_object_matrix_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_dataset(
                np.ones((3, 4), dtype=object)
            )

    def test_21_input_not_modified(self):
        X, _, _, _ = z.make_synthetic_flowers()

        original = X.copy()

        z.validate_dataset(X)

        np.testing.assert_array_equal(
            X, original
        )


# ============================================================
# 5. TESTY WYBORU OBSERWACJI
# ============================================================

class TestSelectObservations(unittest.TestCase):

    def setUp(self):
        self.X, _, _, _ = (
            z.make_synthetic_flowers()
        )

    def test_01_first_observation(self):
        a, _ = z.select_observations(self.X)

        np.testing.assert_array_equal(
            a, self.X[0]
        )

    def test_02_last_observation(self):
        _, b = z.select_observations(self.X)

        np.testing.assert_array_equal(
            b, self.X[-1]
        )

    def test_03_first_shape(self):
        a, _ = z.select_observations(self.X)

        self.assertEqual(a.shape, (4,))

    def test_04_last_shape(self):
        _, b = z.select_observations(self.X)

        self.assertEqual(b.shape, (4,))

    def test_05_first_dtype(self):
        a, _ = z.select_observations(self.X)

        self.assertEqual(a.dtype, np.float64)

    def test_06_last_dtype(self):
        _, b = z.select_observations(self.X)

        self.assertEqual(b.dtype, np.float64)

    def test_07_select_first_index(self):
        result = z.select_observation(self.X, 0)

        np.testing.assert_array_equal(
            result, self.X[0]
        )

    def test_08_select_last_index(self):
        result = z.select_observation(self.X, -1)

        np.testing.assert_array_equal(
            result, self.X[-1]
        )

    def test_09_select_middle_index(self):
        result = z.select_observation(self.X, 75)

        np.testing.assert_array_equal(
            result, self.X[75]
        )

    def test_10_select_negative_index(self):
        result = z.select_observation(self.X, -2)

        np.testing.assert_array_equal(
            result, self.X[-2]
        )

    def test_11_numpy_index(self):
        result = z.select_observation(
            self.X, np.int64(42)
        )

        np.testing.assert_array_equal(
            result, self.X[42]
        )

    def test_12_positive_index_out_of_range(self):
        with self.assertRaises(IndexError):
            z.select_observation(self.X, 150)

    def test_13_negative_index_out_of_range(self):
        with self.assertRaises(IndexError):
            z.select_observation(self.X, -151)

    def test_14_boolean_index_rejected(self):
        with self.assertRaises(TypeError):
            z.select_observation(self.X, True)

    def test_15_float_index_rejected(self):
        with self.assertRaises(TypeError):
            z.select_observation(self.X, 1.0)

    def test_16_string_index_rejected(self):
        with self.assertRaises(TypeError):
            z.select_observation(self.X, "1")

    def test_17_none_index_rejected(self):
        with self.assertRaises(TypeError):
            z.select_observation(self.X, None)

    def test_18_first_observation_independent(self):
        a, _ = z.select_observations(self.X)

        self.assertFalse(
            np.shares_memory(a, self.X)
        )

    def test_19_last_observation_independent(self):
        _, b = z.select_observations(self.X)

        self.assertFalse(
            np.shares_memory(b, self.X)
        )

    def test_20_observations_independent(self):
        a, b = z.select_observations(self.X)

        self.assertFalse(
            np.shares_memory(a, b)
        )

    def test_21_modification_does_not_change_dataset(self):
        original = self.X.copy()

        a, b = z.select_observations(self.X)

        a[:] = 0
        b[:] = 0

        np.testing.assert_array_equal(
            self.X, original
        )

    def test_22_repeated_selection(self):
        a1, b1 = z.select_observations(self.X)
        a2, b2 = z.select_observations(self.X)

        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)

    def test_23_invalid_dataset(self):
        with self.assertRaises(ValueError):
            z.select_observations(
                np.array([1, 2, 3])
            )

    def test_24_empty_dataset(self):
        with self.assertRaises(ValueError):
            z.select_observations(
                np.empty((0, 4))
            )


# ============================================================
# 6. TESTY WALIDACJI WEKTOROW
# ============================================================

class TestValidateVector(unittest.TestCase):

    def test_01_float_vector(self):
        z.validate_vector(np.array([1.0, 2.0]))

    def test_02_integer_vector(self):
        z.validate_vector(np.array([1, 2, 3]))

    def test_03_negative_vector(self):
        z.validate_vector(np.array([-1, -2]))

    def test_04_zero_vector(self):
        z.validate_vector(np.zeros(4))

    def test_05_single_element(self):
        z.validate_vector(np.array([5]))

    def test_06_float32(self):
        z.validate_vector(
            np.array([1, 2], dtype=np.float32)
        )

    def test_07_unsigned_integer(self):
        z.validate_vector(
            np.array([1, 2], dtype=np.uint64)
        )

    def test_08_readonly_vector(self):
        vector = np.array([1.0, 2.0])
        vector.flags.writeable = False
        z.validate_vector(vector)

    def test_09_noncontiguous_vector(self):
        z.validate_vector(np.arange(10)[::2])

    def test_10_list_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector([1, 2])

    def test_11_tuple_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector((1, 2))

    def test_12_none_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(None)

    def test_13_scalar_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array(5))

    def test_14_empty_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([]))

    def test_15_matrix_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.ones((2, 2)))

    def test_16_three_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.ones((2, 2, 2)))

    def test_17_nan_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([1, np.nan]))

    def test_18_positive_inf_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([1, np.inf]))

    def test_19_negative_inf_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([1, -np.inf]))

    def test_20_boolean_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([True, False]))

    def test_21_complex_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([1 + 2j]))

    def test_22_string_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array(["1", "2"]))

    def test_23_object_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(
                np.array([1, 2], dtype=object)
            )

    def test_24_input_unchanged(self):
        vector = np.array([1, -2, 3])
        original = vector.copy()

        z.validate_vector(vector)

        np.testing.assert_array_equal(vector, original)


# ============================================================
# 7. TESTY KONWERSJI FLOAT64
# ============================================================

class TestFloatConversion(unittest.TestCase):

    def test_01_integer_conversion(self):
        result = z.to_float_vector(np.array([1, 2]))
        self.assertEqual(result.dtype, np.float64)

    def test_02_float32_conversion(self):
        result = z.to_float_vector(
            np.array([1, 2], dtype=np.float32)
        )
        self.assertEqual(result.dtype, np.float64)

    def test_03_float64_conversion(self):
        result = z.to_float_vector(
            np.array([1, 2], dtype=np.float64)
        )
        self.assertEqual(result.dtype, np.float64)

    def test_04_values_preserved(self):
        np.testing.assert_array_equal(
            z.to_float_vector(np.array([-3, 0, 5])),
            [-3.0, 0.0, 5.0]
        )

    def test_05_shape_preserved(self):
        result = z.to_float_vector(np.arange(4))
        self.assertEqual(result.shape, (4,))

    def test_06_independent_memory(self):
        vector = np.array([1.0, 2.0])
        result = z.to_float_vector(vector)

        self.assertFalse(
            np.shares_memory(vector, result)
        )

    def test_07_input_unchanged(self):
        vector = np.array([1.0, 2.0])
        result = z.to_float_vector(vector)

        result[:] = 0

        np.testing.assert_array_equal(vector, [1, 2])

    def test_08_invalid_list(self):
        with self.assertRaises(TypeError):
            z.to_float_vector([1, 2])

    def test_09_invalid_nan(self):
        with self.assertRaises(ValueError):
            z.to_float_vector(np.array([np.nan]))

    def test_10_invalid_empty(self):
        with self.assertRaises(ValueError):
            z.to_float_vector(np.array([]))


# ============================================================
# 8. TESTY PAR WEKTOROW
# ============================================================

class TestValidateVectorPair(unittest.TestCase):

    def test_01_matching_dimensions(self):
        z.validate_vector_pair(
            np.ones(4), np.zeros(4)
        )

    def test_02_single_elements(self):
        z.validate_vector_pair(
            np.array([1]), np.array([2])
        )

    def test_03_different_dtypes(self):
        z.validate_vector_pair(
            np.array([1, 2]),
            np.array([1.5, 2.5])
        )

    def test_04_mismatched_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_vector_pair(
                np.ones(3), np.ones(4)
            )

    def test_05_broadcasting_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector_pair(
                np.ones(1), np.ones(4)
            )

    def test_06_invalid_first_vector(self):
        with self.assertRaises(TypeError):
            z.validate_vector_pair(
                [1, 2], np.ones(2)
            )

    def test_07_invalid_second_vector(self):
        with self.assertRaises(TypeError):
            z.validate_vector_pair(
                np.ones(2), [1, 2]
            )

    def test_08_nan_first_vector(self):
        with self.assertRaises(ValueError):
            z.validate_vector_pair(
                np.array([np.nan]), np.ones(1)
            )

    def test_09_inf_second_vector(self):
        with self.assertRaises(ValueError):
            z.validate_vector_pair(
                np.ones(1), np.array([np.inf])
            )

    def test_10_inputs_unchanged(self):
        a = np.array([1, 2])
        b = np.array([3, 4])

        z.validate_vector_pair(a, b)

        np.testing.assert_array_equal(a, [1, 2])
        np.testing.assert_array_equal(b, [3, 4])


# ============================================================
# 9. TESTY ROZNIC WEKTOROW
# ============================================================

class TestVectorDifferences(unittest.TestCase):

    def setUp(self):
        self.a = np.array([3, -4, 12, 0])
        self.b = np.array([1, 2, 5, -3])
        self.expected = np.array([2, -6, 7, 3])

    def test_01_difference(self):
        np.testing.assert_array_equal(
            z.calculate_difference(self.a, self.b),
            self.expected
        )

    def test_02_manual_difference(self):
        np.testing.assert_array_equal(
            z.calculate_difference_manual(self.a, self.b),
            self.expected
        )

    def test_03_methods_agree(self):
        np.testing.assert_array_equal(
            z.calculate_difference(self.a, self.b),
            z.calculate_difference_manual(self.a, self.b)
        )

    def test_04_absolute_difference(self):
        np.testing.assert_array_equal(
            z.calculate_absolute_difference(self.a, self.b),
            [2, 6, 7, 3]
        )

    def test_05_squared_difference(self):
        np.testing.assert_array_equal(
            z.calculate_squared_difference(self.a, self.b),
            [4, 36, 49, 9]
        )

    def test_06_identical_vectors(self):
        np.testing.assert_array_equal(
            z.calculate_difference(self.a, self.a),
            np.zeros(4)
        )

    def test_07_reverse_difference(self):
        np.testing.assert_array_equal(
            z.calculate_difference(self.b, self.a),
            -self.expected
        )

    def test_08_absolute_symmetry(self):
        np.testing.assert_array_equal(
            z.calculate_absolute_difference(self.a, self.b),
            z.calculate_absolute_difference(self.b, self.a)
        )

    def test_09_squared_symmetry(self):
        np.testing.assert_array_equal(
            z.calculate_squared_difference(self.a, self.b),
            z.calculate_squared_difference(self.b, self.a)
        )

    def test_10_float64_result(self):
        result = z.calculate_difference(self.a, self.b)
        self.assertEqual(result.dtype, np.float64)

    def test_11_result_shape(self):
        result = z.calculate_difference(self.a, self.b)
        self.assertEqual(result.shape, (4,))

    def test_12_single_element(self):
        np.testing.assert_array_equal(
            z.calculate_difference(
                np.array([3]), np.array([7])
            ),
            [-4]
        )

    def test_13_unsigned_subtraction(self):
        np.testing.assert_array_equal(
            z.calculate_difference(
                np.array([1], dtype=np.uint8),
                np.array([5], dtype=np.uint8)
            ),
            [-4]
        )

    def test_14_independent_first_vector(self):
        result = z.calculate_difference(self.a, self.b)

        self.assertFalse(
            np.shares_memory(result, self.a)
        )

    def test_15_independent_second_vector(self):
        result = z.calculate_difference(self.a, self.b)

        self.assertFalse(
            np.shares_memory(result, self.b)
        )

    def test_16_inputs_unchanged(self):
        a = self.a.copy()
        b = self.b.copy()

        z.calculate_difference(self.a, self.b)
        z.calculate_difference_manual(self.a, self.b)
        z.calculate_absolute_difference(self.a, self.b)
        z.calculate_squared_difference(self.a, self.b)

        np.testing.assert_array_equal(self.a, a)
        np.testing.assert_array_equal(self.b, b)

    def test_17_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_difference(
                np.ones(3), np.ones(4)
            )

    def test_18_invalid_manual_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_difference_manual(
                np.ones(3), np.ones(4)
            )

    def test_19_invalid_absolute_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_absolute_difference(
                np.ones(3), np.ones(4)
            )

    def test_20_invalid_squared_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_squared_difference(
                np.ones(3), np.ones(4)
            )

    def test_21_dataset_difference(self):
        X, _, _, _ = z.make_synthetic_flowers()
        a, b = z.select_observations(X)

        np.testing.assert_allclose(
            z.calculate_difference(a, b),
            [
                -1.31114308,
                -0.24840489,
                -3.87104384,
                -1.12111831
            ],
            rtol=1e-7,
            atol=1e-8
        )

    def test_22_absolute_nonnegative(self):
        result = z.calculate_absolute_difference(
            self.a, self.b
        )

        self.assertTrue(np.all(result >= 0))

    def test_23_squared_nonnegative(self):
        result = z.calculate_squared_difference(
            self.a, self.b
        )

        self.assertTrue(np.all(result >= 0))

    def test_24_squared_sum(self):
        result = z.calculate_squared_difference(
            self.a, self.b
        )

        self.assertEqual(np.sum(result), 98)


# ============================================================
# 10. TESTY PARAMETRU ORD
# ============================================================

class TestValidateOrder(unittest.TestCase):

    def test_01_order_l1(self):
        z.validate_order(1)

    def test_02_order_l2(self):
        z.validate_order(2)

    def test_03_numpy_order_l1(self):
        z.validate_order(np.int64(1))

    def test_04_numpy_order_l2(self):
        z.validate_order(np.int64(2))

    def test_05_zero_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(0)

    def test_06_negative_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(-1)

    def test_07_order_three_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(3)

    def test_08_infinity_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(np.inf)

    def test_09_boolean_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(True)

    def test_10_string_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order("2")

    def test_11_none_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(None)

    def test_12_nan_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            z.validate_order(np.nan)


# ============================================================
# 11. TESTY ODLEGLOSCI L1 I L2
# ============================================================

class TestDistances(unittest.TestCase):

    def setUp(self):
        self.a = np.array([3, 4])
        self.b = np.zeros(2)

    def test_01_distance_l1(self):
        self.assertAlmostEqual(
            z.calculate_distance(self.a, self.b, 1),
            7.0
        )

    def test_02_distance_l2(self):
        self.assertAlmostEqual(
            z.calculate_distance(self.a, self.b, 2),
            5.0
        )

    def test_03_manual_l1(self):
        self.assertAlmostEqual(
            z.calculate_distance_manual(self.a, self.b, 1),
            7.0
        )

    def test_04_manual_l2(self):
        self.assertAlmostEqual(
            z.calculate_distance_manual(self.a, self.b, 2),
            5.0
        )

    def test_05_euclidean_wrapper(self):
        self.assertAlmostEqual(
            z.euclidean_distance(self.a, self.b),
            5.0
        )

    def test_06_manhattan_wrapper(self):
        self.assertAlmostEqual(
            z.manhattan_distance(self.a, self.b),
            7.0
        )

    def test_07_zero_l1(self):
        self.assertEqual(
            z.manhattan_distance(self.a, self.a),
            0.0
        )

    def test_08_zero_l2(self):
        self.assertEqual(
            z.euclidean_distance(self.a, self.a),
            0.0
        )

    def test_09_negative_coordinates_l1(self):
        self.assertAlmostEqual(
            z.manhattan_distance(-self.a, self.b),
            7.0
        )

    def test_10_negative_coordinates_l2(self):
        self.assertAlmostEqual(
            z.euclidean_distance(-self.a, self.b),
            5.0
        )

    def test_11_single_element_l1(self):
        self.assertAlmostEqual(
            z.manhattan_distance(
                np.array([3]), np.array([-4])
            ),
            7.0
        )

    def test_12_single_element_l2(self):
        self.assertAlmostEqual(
            z.euclidean_distance(
                np.array([3]), np.array([-4])
            ),
            7.0
        )

    def test_13_four_dimensions_l1(self):
        self.assertAlmostEqual(
            z.manhattan_distance(
                np.ones(4), np.zeros(4)
            ),
            4.0
        )

    def test_14_four_dimensions_l2(self):
        self.assertAlmostEqual(
            z.euclidean_distance(
                np.ones(4), np.zeros(4)
            ),
            2.0
        )

    def test_15_symmetry_l1(self):
        self.assertAlmostEqual(
            z.manhattan_distance(self.a, self.b),
            z.manhattan_distance(self.b, self.a)
        )

    def test_16_symmetry_l2(self):
        self.assertAlmostEqual(
            z.euclidean_distance(self.a, self.b),
            z.euclidean_distance(self.b, self.a)
        )

    def test_17_all_distances(self):
        result = z.calculate_all_distances(
            self.a, self.b
        )

        self.assertEqual(set(result), {"L1", "L2"})
        self.assertAlmostEqual(result["L1"], 7.0)
        self.assertAlmostEqual(result["L2"], 5.0)

    def test_18_all_manual_distances(self):
        result = z.calculate_all_distances_manual(
            self.a, self.b
        )

        self.assertEqual(set(result), {"L1", "L2"})
        self.assertAlmostEqual(result["L1"], 7.0)
        self.assertAlmostEqual(result["L2"], 5.0)

    def test_19_dataset_l1(self):
        X, _, _, _ = z.make_synthetic_flowers()

        self.assertAlmostEqual(
            z.manhattan_distance(X[0], X[-1]),
            6.551710107282638,
            places=10
        )

    def test_20_dataset_l2(self):
        X, _, _, _ = z.make_synthetic_flowers()

        self.assertAlmostEqual(
            z.euclidean_distance(X[0], X[-1]),
            4.245313627165798,
            places=10
        )

    def test_21_numpy_agreement_l1(self):
        X, _, _, _ = z.make_synthetic_flowers()

        self.assertAlmostEqual(
            z.manhattan_distance(X[0], X[-1]),
            np.linalg.norm(X[0] - X[-1], ord=1)
        )

    def test_22_numpy_agreement_l2(self):
        X, _, _, _ = z.make_synthetic_flowers()

        self.assertAlmostEqual(
            z.euclidean_distance(X[0], X[-1]),
            np.linalg.norm(X[0] - X[-1])
        )

    def test_23_invalid_order(self):
        with self.assertRaises((TypeError, ValueError)):
            z.calculate_distance(self.a, self.b, 3)

    def test_24_invalid_manual_order(self):
        with self.assertRaises((TypeError, ValueError)):
            z.calculate_distance_manual(self.a, self.b, 3)

    def test_25_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            z.euclidean_distance(
                np.ones(3), np.ones(4)
            )

    def test_26_invalid_manual_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_distance_manual(
                np.ones(3), np.ones(4), 1
            )

    def test_27_invalid_nan(self):
        with self.assertRaises(ValueError):
            z.manhattan_distance(
                np.array([np.nan]), np.zeros(1)
            )

    def test_28_invalid_infinity(self):
        with self.assertRaises(ValueError):
            z.euclidean_distance(
                np.array([np.inf]), np.zeros(1)
            )

    def test_29_inputs_unchanged(self):
        a = self.a.copy()
        b = self.b.copy()

        z.calculate_all_distances(self.a, self.b)
        z.calculate_all_distances_manual(self.a, self.b)

        np.testing.assert_array_equal(self.a, a)
        np.testing.assert_array_equal(self.b, b)

    def test_30_distance_order(self):
        distances = z.calculate_all_distances(
            self.a, self.b
        )

        self.assertGreaterEqual(
            distances["L1"],
            distances["L2"]
        )


# ============================================================
# 12. TESTY WLASCIWOSCI METRYK
# ============================================================

class TestMetricProperties(unittest.TestCase):

    def setUp(self):
        self.a = np.array([3.0, -4.0, 12.0, 0.0])
        self.b = np.array([1.0, 2.0, 5.0, -3.0])
        self.c = np.array([-2.0, 7.0, 1.0, 4.0])

    def test_01_l1_nonnegative(self):
        self.assertGreaterEqual(
            z.manhattan_distance(self.a, self.b), 0
        )

    def test_02_l2_nonnegative(self):
        self.assertGreaterEqual(
            z.euclidean_distance(self.a, self.b), 0
        )

    def test_03_l1_identity(self):
        self.assertEqual(
            z.manhattan_distance(self.a, self.a), 0
        )

    def test_04_l2_identity(self):
        self.assertEqual(
            z.euclidean_distance(self.a, self.a), 0
        )

    def test_05_l1_distinct_vectors(self):
        self.assertGreater(
            z.manhattan_distance(self.a, self.b), 0
        )

    def test_06_l2_distinct_vectors(self):
        self.assertGreater(
            z.euclidean_distance(self.a, self.b), 0
        )

    def test_07_l1_symmetry(self):
        self.assertAlmostEqual(
            z.manhattan_distance(self.a, self.b),
            z.manhattan_distance(self.b, self.a)
        )

    def test_08_l2_symmetry(self):
        self.assertAlmostEqual(
            z.euclidean_distance(self.a, self.b),
            z.euclidean_distance(self.b, self.a)
        )

    def test_09_l1_triangle_inequality(self):
        self.assertLessEqual(
            z.manhattan_distance(self.a, self.c),
            z.manhattan_distance(self.a, self.b)
            + z.manhattan_distance(self.b, self.c)
            + z.ATOL
        )

    def test_10_l2_triangle_inequality(self):
        self.assertLessEqual(
            z.euclidean_distance(self.a, self.c),
            z.euclidean_distance(self.a, self.b)
            + z.euclidean_distance(self.b, self.c)
            + z.ATOL
        )

    def test_11_l1_translation_invariance(self):
        shift = np.array([10.0, -5.0, 2.0, 8.0])

        self.assertAlmostEqual(
            z.manhattan_distance(
                self.a + shift, self.b + shift
            ),
            z.manhattan_distance(self.a, self.b)
        )

    def test_12_l2_translation_invariance(self):
        shift = np.array([10.0, -5.0, 2.0, 8.0])

        self.assertAlmostEqual(
            z.euclidean_distance(
                self.a + shift, self.b + shift
            ),
            z.euclidean_distance(self.a, self.b)
        )

    def test_13_l1_positive_scaling(self):
        self.assertAlmostEqual(
            z.manhattan_distance(
                3 * self.a, 3 * self.b
            ),
            3 * z.manhattan_distance(self.a, self.b)
        )

    def test_14_l2_positive_scaling(self):
        self.assertAlmostEqual(
            z.euclidean_distance(
                3 * self.a, 3 * self.b
            ),
            3 * z.euclidean_distance(self.a, self.b)
        )

    def test_15_l1_negative_scaling(self):
        self.assertAlmostEqual(
            z.manhattan_distance(
                -2 * self.a, -2 * self.b
            ),
            2 * z.manhattan_distance(self.a, self.b)
        )

    def test_16_l2_negative_scaling(self):
        self.assertAlmostEqual(
            z.euclidean_distance(
                -2 * self.a, -2 * self.b
            ),
            2 * z.euclidean_distance(self.a, self.b)
        )

    def test_17_l1_permutation_invariance(self):
        permutation = [2, 0, 3, 1]

        self.assertAlmostEqual(
            z.manhattan_distance(
                self.a[permutation],
                self.b[permutation]
            ),
            z.manhattan_distance(self.a, self.b)
        )

    def test_18_l2_permutation_invariance(self):
        permutation = [2, 0, 3, 1]

        self.assertAlmostEqual(
            z.euclidean_distance(
                self.a[permutation],
                self.b[permutation]
            ),
            z.euclidean_distance(self.a, self.b)
        )

    def test_19_l1_lower_bound(self):
        self.assertGreaterEqual(
            z.manhattan_distance(self.a, self.b),
            z.euclidean_distance(self.a, self.b)
        )

    def test_20_l1_upper_bound(self):
        self.assertLessEqual(
            z.manhattan_distance(self.a, self.b),
            np.sqrt(self.a.size)
            * z.euclidean_distance(self.a, self.b)
            + z.ATOL
        )


# ============================================================
# 13. TESTY STABILNOSCI NUMERYCZNEJ
# ============================================================

class TestNumericalStability(unittest.TestCase):

    def assert_relative_close(self, actual, expected):
        self.assertTrue(np.isfinite(actual))

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-12,
            atol=0.0
        )

    def test_01_large_l1(self):
        a = np.array([3e200, 4e200])

        self.assert_relative_close(
            z.manhattan_distance(a, np.zeros(2)),
            7e200
        )

    def test_02_large_l2(self):
        a = np.array([3e200, 4e200])

        self.assert_relative_close(
            z.euclidean_distance(a, np.zeros(2)),
            5e200
        )

    def test_03_large_manual_l1(self):
        a = np.array([3e200, 4e200])

        self.assert_relative_close(
            z.calculate_distance_manual(
                a, np.zeros(2), 1
            ),
            7e200
        )

    def test_04_large_manual_l2(self):
        a = np.array([3e200, 4e200])

        self.assert_relative_close(
            z.calculate_distance_manual(
                a, np.zeros(2), 2
            ),
            5e200
        )

    def test_05_small_l1(self):
        a = np.array([3e-200, 4e-200])

        self.assert_relative_close(
            z.manhattan_distance(a, np.zeros(2)),
            7e-200
        )

    def test_06_small_l2(self):
        a = np.array([3e-200, 4e-200])

        self.assert_relative_close(
            z.euclidean_distance(a, np.zeros(2)),
            5e-200
        )

    def test_07_small_manual_l1(self):
        a = np.array([3e-200, 4e-200])

        self.assert_relative_close(
            z.calculate_distance_manual(
                a, np.zeros(2), 1
            ),
            7e-200
        )

    def test_08_small_manual_l2(self):
        a = np.array([3e-200, 4e-200])

        self.assert_relative_close(
            z.calculate_distance_manual(
                a, np.zeros(2), 2
            ),
            5e-200
        )

    def test_09_mixed_scale_l1(self):
        a = np.array([1e150, 1e-150])

        self.assert_relative_close(
            z.manhattan_distance(a, np.zeros(2)),
            1e150
        )

    def test_10_mixed_scale_l2(self):
        a = np.array([1e150, 1e-150])

        self.assert_relative_close(
            z.euclidean_distance(a, np.zeros(2)),
            1e150
        )

    def test_11_nearby_large_coordinates(self):
        a = np.array([1e12 + 3, 1e12 + 4])
        b = np.array([1e12, 1e12])

        self.assertAlmostEqual(
            z.euclidean_distance(a, b), 5
        )

    def test_12_nearby_large_coordinates_l1(self):
        a = np.array([1e12 + 3, 1e12 + 4])
        b = np.array([1e12, 1e12])

        self.assertAlmostEqual(
            z.manhattan_distance(a, b), 7
        )

    def test_13_int32_subtraction(self):
        a = np.array(
            [np.iinfo(np.int32).max],
            dtype=np.int32
        )

        b = np.array(
            [np.iinfo(np.int32).min],
            dtype=np.int32
        )

        self.assertEqual(
            z.euclidean_distance(a, b),
            4294967295.0
        )

    def test_14_unsigned_subtraction(self):
        a = np.array([0], dtype=np.uint32)
        b = np.array([100], dtype=np.uint32)

        self.assertEqual(
            z.manhattan_distance(a, b), 100
        )

    def test_15_large_identical_vectors(self):
        a = np.array([1e300, -1e300])

        self.assertEqual(
            z.euclidean_distance(a, a), 0
        )

    def test_16_small_identical_vectors(self):
        a = np.array([1e-300, -1e-300])

        self.assertEqual(
            z.manhattan_distance(a, a), 0
        )

    def test_17_high_dimension_l1(self):
        a = np.ones(10000)

        self.assertAlmostEqual(
            z.manhattan_distance(a, np.zeros_like(a)),
            10000
        )

    def test_18_high_dimension_l2(self):
        a = np.ones(10000)

        self.assertAlmostEqual(
            z.euclidean_distance(a, np.zeros_like(a)),
            100
        )

    def test_19_large_methods_agree(self):
        a = np.array([3e200, -4e200])
        b = np.zeros(2)

        for order in (1, 2):
            with self.subTest(order=order):
                self.assert_relative_close(
                    z.calculate_distance(a, b, order),
                    z.calculate_distance_manual(
                        a, b, order
                    )
                )

    def test_20_small_methods_agree(self):
        a = np.array([3e-200, -4e-200])
        b = np.zeros(2)

        for order in (1, 2):
            with self.subTest(order=order):
                self.assert_relative_close(
                    z.calculate_distance(a, b, order),
                    z.calculate_distance_manual(
                        a, b, order
                    )
                )


# ============================================================
# 14. TESTY LOSOWE I MATEMATYCZNE
# ============================================================

class TestRandomizedDistances(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_01_random_l1_numpy_agreement(self):
        for size in (1, 2, 4, 10, 100):
            for iteration in range(10):
                with self.subTest(
                    size=size, iteration=iteration
                ):
                    a = self.rng.normal(size=size)
                    b = self.rng.normal(size=size)

                    np.testing.assert_allclose(
                        z.manhattan_distance(a, b),
                        np.linalg.norm(a - b, ord=1),
                        rtol=z.RTOL,
                        atol=z.ATOL
                    )

    def test_02_random_l2_numpy_agreement(self):
        for size in (1, 2, 4, 10, 100):
            for iteration in range(10):
                with self.subTest(
                    size=size, iteration=iteration
                ):
                    a = self.rng.normal(size=size)
                    b = self.rng.normal(size=size)

                    np.testing.assert_allclose(
                        z.euclidean_distance(a, b),
                        np.linalg.norm(a - b),
                        rtol=z.RTOL,
                        atol=z.ATOL
                    )

    def test_03_random_manual_l1(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a = self.rng.normal(size=4)
                b = self.rng.normal(size=4)

                self.assertAlmostEqual(
                    z.calculate_distance_manual(a, b, 1),
                    z.manhattan_distance(a, b)
                )

    def test_04_random_manual_l2(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a = self.rng.normal(size=4)
                b = self.rng.normal(size=4)

                self.assertAlmostEqual(
                    z.calculate_distance_manual(a, b, 2),
                    z.euclidean_distance(a, b)
                )

    def test_05_random_l1_symmetry(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a = self.rng.normal(size=4)
                b = self.rng.normal(size=4)

                self.assertAlmostEqual(
                    z.manhattan_distance(a, b),
                    z.manhattan_distance(b, a)
                )

    def test_06_random_l2_symmetry(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a = self.rng.normal(size=4)
                b = self.rng.normal(size=4)

                self.assertAlmostEqual(
                    z.euclidean_distance(a, b),
                    z.euclidean_distance(b, a)
                )

    def test_07_random_l1_triangle(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a, b, c = self.rng.normal(size=(3, 4))

                self.assertLessEqual(
                    z.manhattan_distance(a, c),
                    z.manhattan_distance(a, b)
                    + z.manhattan_distance(b, c)
                    + z.ATOL
                )

    def test_08_random_l2_triangle(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a, b, c = self.rng.normal(size=(3, 4))

                self.assertLessEqual(
                    z.euclidean_distance(a, c),
                    z.euclidean_distance(a, b)
                    + z.euclidean_distance(b, c)
                    + z.ATOL
                )

    def test_09_random_distance_lower_bound(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a, b = self.rng.normal(size=(2, 4))

                self.assertGreaterEqual(
                    z.manhattan_distance(a, b) + z.ATOL,
                    z.euclidean_distance(a, b)
                )

    def test_10_random_distance_upper_bound(self):
        for size in (1, 2, 4, 10, 100):
            for iteration in range(10):
                with self.subTest(
                    size=size, iteration=iteration
                ):
                    a, b = self.rng.normal(size=(2, size))

                    self.assertLessEqual(
                        z.manhattan_distance(a, b),
                        np.sqrt(size)
                        * z.euclidean_distance(a, b)
                        + z.ATOL
                    )

    def test_11_random_l1_scaling(self):
        for factor in (-10, -1, 0, 0.5, 1, 10):
            with self.subTest(factor=factor):
                a, b = self.rng.normal(size=(2, 4))

                self.assertAlmostEqual(
                    z.manhattan_distance(
                        factor * a, factor * b
                    ),
                    abs(factor)
                    * z.manhattan_distance(a, b)
                )

    def test_12_random_l2_scaling(self):
        for factor in (-10, -1, 0, 0.5, 1, 10):
            with self.subTest(factor=factor):
                a, b = self.rng.normal(size=(2, 4))

                self.assertAlmostEqual(
                    z.euclidean_distance(
                        factor * a, factor * b
                    ),
                    abs(factor)
                    * z.euclidean_distance(a, b)
                )

    def test_13_random_l1_translation(self):
        for iteration in range(20):
            with self.subTest(iteration=iteration):
                a, b, shift = self.rng.normal(
                    size=(3, 4)
                )

                self.assertAlmostEqual(
                    z.manhattan_distance(
                        a + shift, b + shift
                    ),
                    z.manhattan_distance(a, b)
                )

    def test_14_random_l2_translation(self):
        for iteration in range(20):
            with self.subTest(iteration=iteration):
                a, b, shift = self.rng.normal(
                    size=(3, 4)
                )

                self.assertAlmostEqual(
                    z.euclidean_distance(
                        a + shift, b + shift
                    ),
                    z.euclidean_distance(a, b)
                )

    def test_15_random_difference_agreement(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a, b = self.rng.normal(size=(2, 4))

                np.testing.assert_allclose(
                    z.calculate_difference(a, b),
                    z.calculate_difference_manual(a, b)
                )

    def test_16_random_absolute_difference(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a, b = self.rng.normal(size=(2, 4))

                np.testing.assert_allclose(
                    z.calculate_absolute_difference(a, b),
                    np.abs(a - b)
                )

    def test_17_random_squared_difference(self):
        for iteration in range(50):
            with self.subTest(iteration=iteration):
                a, b = self.rng.normal(size=(2, 4))

                np.testing.assert_allclose(
                    z.calculate_squared_difference(a, b),
                    (a - b) ** 2
                )

    def test_18_dataset_pairs_l1(self):
        X, _, _, _ = z.make_synthetic_flowers()

        for i in range(0, len(X), 5):
            with self.subTest(index=i):
                self.assertAlmostEqual(
                    z.manhattan_distance(X[0], X[i]),
                    np.sum(np.abs(X[0] - X[i]))
                )

    def test_19_dataset_pairs_l2(self):
        X, _, _, _ = z.make_synthetic_flowers()

        for i in range(0, len(X), 5):
            with self.subTest(index=i):
                self.assertAlmostEqual(
                    z.euclidean_distance(X[0], X[i]),
                    np.sqrt(np.sum((X[0] - X[i]) ** 2))
                )

    def test_20_dataset_self_distances(self):
        X, _, _, _ = z.make_synthetic_flowers()

        for i, observation in enumerate(X):
            with self.subTest(index=i):
                self.assertEqual(
                    z.manhattan_distance(
                        observation, observation
                    ),
                    0
                )

                self.assertEqual(
                    z.euclidean_distance(
                        observation, observation
                    ),
                    0
                )


# ============================================================
# 15. TESTY REGRESJI DANYCH I WYNIKOW
# ============================================================

class TestRegression(unittest.TestCase):

    def setUp(self):
        self.X, self.y, self.features, self.targets = (
            z.make_synthetic_flowers(seed=42)
        )

        self.a, self.b = z.select_observations(self.X)

    def test_01_generator_matches_task2(self):
        import zadanie2 as task2

        X, y, features, targets = (
            task2.make_synthetic_flowers(seed=42)
        )

        np.testing.assert_array_equal(self.X, X)
        np.testing.assert_array_equal(self.y, y)
        self.assertEqual(self.features, list(features))
        self.assertEqual(self.targets, list(targets))

    def test_02_multiple_seeds_match_task2(self):
        import zadanie2 as task2

        for seed in (0, 1, 7, 42, 100, 999):
            with self.subTest(seed=seed):
                X1, y1, f1, t1 = (
                    z.make_synthetic_flowers(seed)
                )

                X2, y2, f2, t2 = (
                    task2.make_synthetic_flowers(seed)
                )

                np.testing.assert_array_equal(X1, X2)
                np.testing.assert_array_equal(y1, y2)
                self.assertEqual(list(f1), list(f2))
                self.assertEqual(list(t1), list(t2))

    def test_03_reference_first_observation(self):
        np.testing.assert_allclose(
            self.a,
            z.EXPECTED_FIRST_OBSERVATION,
            rtol=0,
            atol=z.REFERENCE_ATOL
        )

    def test_04_reference_last_observation(self):
        np.testing.assert_allclose(
            self.b,
            z.EXPECTED_LAST_OBSERVATION,
            rtol=0,
            atol=z.REFERENCE_ATOL
        )

    def test_05_reference_difference(self):
        np.testing.assert_allclose(
            z.calculate_difference(self.a, self.b),
            z.EXPECTED_DIFFERENCE,
            rtol=0,
            atol=z.REFERENCE_ATOL
        )

    def test_06_reference_l1(self):
        self.assertAlmostEqual(
            z.manhattan_distance(self.a, self.b),
            6.551710107282638,
            places=11
        )

    def test_07_reference_l2(self):
        self.assertAlmostEqual(
            z.euclidean_distance(self.a, self.b),
            4.245313627165798,
            places=11
        )

    def test_08_reference_classes(self):
        self.assertEqual(self.y[0], 0)
        self.assertEqual(self.y[-1], 2)
        self.assertEqual(self.targets[self.y[0]], "A")
        self.assertEqual(self.targets[self.y[-1]], "C")

    def test_09_largest_difference_feature(self):
        difference = z.calculate_absolute_difference(
            self.a, self.b
        )

        index = int(np.argmax(difference))

        self.assertEqual(index, 2)
        self.assertEqual(
            self.features[index],
            "petal_length"
        )

    def test_10_reference_distance_relationship(self):
        l1 = z.manhattan_distance(self.a, self.b)
        l2 = z.euclidean_distance(self.a, self.b)

        self.assertGreater(l1, l2)

        self.assertLessEqual(
            l1,
            np.sqrt(self.a.size) * l2 + z.ATOL
        )


# ============================================================
# 16. TESTY INTEGRACJI OBLICZEN
# ============================================================

class TestCalculationIntegration(unittest.TestCase):

    def setUp(self):
        self.X, self.y, _, _ = (
            z.make_synthetic_flowers()
        )

        self.a, self.b = z.select_observations(self.X)

    def test_01_complete_pipeline_l1(self):
        z.validate_dataset(self.X)
        z.validate_labels(self.X, self.y)

        difference = z.calculate_difference(
            self.a, self.b
        )

        self.assertAlmostEqual(
            z.manhattan_distance(self.a, self.b),
            np.linalg.norm(difference, ord=1)
        )

    def test_02_complete_pipeline_l2(self):
        z.validate_dataset(self.X)
        z.validate_labels(self.X, self.y)

        difference = z.calculate_difference(
            self.a, self.b
        )

        self.assertAlmostEqual(
            z.euclidean_distance(self.a, self.b),
            np.linalg.norm(difference)
        )

    def test_03_manual_pipeline(self):
        difference = z.calculate_difference_manual(
            self.a, self.b
        )

        for order in (1, 2):
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_distance_manual(
                        self.a, self.b, order
                    ),
                    np.linalg.norm(
                        difference, ord=order
                    )
                )

    def test_04_absolute_difference_sum(self):
        absolute = z.calculate_absolute_difference(
            self.a, self.b
        )

        self.assertAlmostEqual(
            float(np.sum(absolute)),
            z.manhattan_distance(self.a, self.b)
        )

    def test_05_squared_difference_sum(self):
        squared = z.calculate_squared_difference(
            self.a, self.b
        )

        self.assertAlmostEqual(
            float(np.sum(squared)),
            z.euclidean_distance(self.a, self.b) ** 2
        )

    def test_06_dataset_unchanged(self):
        original = self.X.copy()

        for order in (1, 2):
            z.calculate_distance(
                self.a, self.b, order
            )

            z.calculate_distance_manual(
                self.a, self.b, order
            )

        np.testing.assert_array_equal(
            self.X, original
        )

    def test_07_observations_unchanged(self):
        original_a = self.a.copy()
        original_b = self.b.copy()

        z.calculate_difference(self.a, self.b)
        z.calculate_absolute_difference(self.a, self.b)
        z.calculate_squared_difference(self.a, self.b)
        z.manhattan_distance(self.a, self.b)
        z.euclidean_distance(self.a, self.b)

        np.testing.assert_array_equal(
            self.a, original_a
        )

        np.testing.assert_array_equal(
            self.b, original_b
        )

    def test_08_multiple_seeds_pipeline(self):
        for seed in (0, 1, 7, 42, 100, 999):
            with self.subTest(seed=seed):
                X, y, _, _ = (
                    z.make_synthetic_flowers(seed)
                )

                z.validate_labels(X, y)

                a, b = z.select_observations(X)

                for order in (1, 2):
                    self.assertAlmostEqual(
                        z.calculate_distance(
                            a, b, order
                        ),
                        np.linalg.norm(
                            X[0] - X[-1],
                            ord=order
                        )
                    )

    def test_09_readonly_dataset_pipeline(self):
        self.X.setflags(write=False)

        a, b = z.select_observations(self.X)

        self.assertTrue(a.flags.writeable)
        self.assertTrue(b.flags.writeable)

        self.assertAlmostEqual(
            z.euclidean_distance(a, b),
            z.EXPECTED_DISTANCE_L2
        )

    def test_10_single_observation_pipeline(self):
        X = np.array([[1.0, 2.0, 3.0, 4.0]])

        a, b = z.select_observations(X)

        self.assertFalse(np.shares_memory(a, b))
        self.assertEqual(z.manhattan_distance(a, b), 0)
        self.assertEqual(z.euclidean_distance(a, b), 0)


# ============================================================
# 17. TESTY URUCHOMIENIA PROGRAMU
# ============================================================

class TestProgramIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import subprocess
        import sys
        from pathlib import Path

        cls.directory = Path(z.__file__).resolve().parent

        cls.result = subprocess.run(
            [sys.executable, "-W", "error", "zadanie7.py"],
            cwd=cls.directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30
        )

        cls.import_result = subprocess.run(
            [sys.executable, "-W", "error", "-c",
             "import zadanie7"],
            cwd=cls.directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30
        )

        cls.module_result = subprocess.run(
            [sys.executable, "-W", "error",
             "-m", "zadanie7"],
            cwd=cls.directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30
        )

    def test_01_script_exit_code(self):
        self.assertEqual(
            self.result.returncode,
            0,
            self.result.stderr
        )

    def test_02_script_stderr_empty(self):
        self.assertEqual(self.result.stderr, "")

    def test_03_script_stdout_not_empty(self):
        self.assertTrue(self.result.stdout.strip())

    def test_04_script_contains_l1(self):
        self.assertIn(
            f"{z.EXPECTED_DISTANCE_L1:.12f}",
            self.result.stdout
        )

    def test_05_script_contains_l2(self):
        self.assertIn(
            f"{z.EXPECTED_DISTANCE_L2:.12f}",
            self.result.stdout
        )

    def test_06_import_exit_code(self):
        self.assertEqual(
            self.import_result.returncode, 0
        )

    def test_07_import_stdout_empty(self):
        self.assertEqual(
            self.import_result.stdout, ""
        )

    def test_08_import_stderr_empty(self):
        self.assertEqual(
            self.import_result.stderr, ""
        )

    def test_09_module_exit_code(self):
        self.assertEqual(
            self.module_result.returncode, 0
        )

        self.assertEqual(
            self.module_result.stderr, ""
        )

    def test_10_module_matches_script(self):
        self.assertEqual(
            self.module_result.stdout,
            self.result.stdout
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
