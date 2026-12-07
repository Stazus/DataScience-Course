"""
Lekcja 15 - Algebra liniowa w praktyce Data Science.

Zadanie 8 - Mnozenie macierzy i wektora.

Testy jednostkowe i integracyjne programu zadanie8.py.

Uruchomienie:
    python -m unittest -v zadanie8_test
    python -W error -m unittest -v zadanie8_test
"""

import ast
import io
import subprocess
import sys
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import zadanie8 as z


RTOL = 1e-9
ATOL = 1e-12

METHODS = (
    z.multiply_matrix_vector,
    z.multiply_numpy,
    z.multiply_manual,
    z.multiply_broadcasting,
)


# ============================================================
# TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_01_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_02_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 8)

    def test_03_task_title(self):
        self.assertIn("Mnozenie", z.TASK_TITLE)

    def test_04_reference_atol(self):
        self.assertGreater(z.REFERENCE_ATOL, 0)

    def test_05_expected_result_shape(self):
        self.assertEqual(
            np.asarray(z.EXPECTED_RESULT).shape,
            (4,),
        )

    def test_06_expected_result_finite(self):
        self.assertTrue(
            np.all(np.isfinite(z.EXPECTED_RESULT))
        )

    def test_07_function_count(self):
        tree = ast.parse(
            Path(z.__file__).read_text(encoding="utf-8")
        )

        functions = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        self.assertEqual(len(functions), 30)

    def test_08_unique_functions(self):
        tree = ast.parse(
            Path(z.__file__).read_text(encoding="utf-8")
        )

        functions = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        ]

        self.assertEqual(
            len(functions),
            len(set(functions)),
        )

    def test_09_main_callable(self):
        self.assertTrue(callable(z.main))

    def test_10_methods_callable(self):
        for method in METHODS:
            with self.subTest(method=method.__name__):
                self.assertTrue(callable(method))


# ============================================================
# TESTY WALIDACJI SEED
# ============================================================

class TestValidateSeed(unittest.TestCase):

    def test_01_zero(self):
        z.validate_seed(0)

    def test_02_positive(self):
        z.validate_seed(42)

    def test_03_numpy_integer(self):
        z.validate_seed(np.int64(42))

    def test_04_large_integer(self):
        z.validate_seed(2**64)

    def test_05_negative(self):
        with self.assertRaises(ValueError):
            z.validate_seed(-1)

    def test_06_float(self):
        with self.assertRaises(TypeError):
            z.validate_seed(1.5)

    def test_07_string(self):
        with self.assertRaises(TypeError):
            z.validate_seed("42")

    def test_08_none(self):
        with self.assertRaises(TypeError):
            z.validate_seed(None)

    def test_09_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_seed(True)

    def test_10_numpy_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_seed(np.bool_(False))


# ============================================================
# TESTY WALIDACJI WYMIAROW
# ============================================================

class TestValidateDimension(unittest.TestCase):

    def test_01_one(self):
        z.validate_dimension(1)

    def test_02_positive(self):
        z.validate_dimension(100)

    def test_03_numpy_integer(self):
        z.validate_dimension(np.int64(3))

    def test_04_zero(self):
        with self.assertRaises(ValueError):
            z.validate_dimension(0)

    def test_05_negative(self):
        with self.assertRaises(ValueError):
            z.validate_dimension(-3)

    def test_06_float(self):
        with self.assertRaises(TypeError):
            z.validate_dimension(3.0)

    def test_07_string(self):
        with self.assertRaises(TypeError):
            z.validate_dimension("3")

    def test_08_none(self):
        with self.assertRaises(TypeError):
            z.validate_dimension(None)

    def test_09_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_dimension(True)

    def test_10_numpy_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_dimension(np.bool_(True))


# ============================================================
# TESTY KSZTALTU MACIERZY
# ============================================================

class TestValidateMatrixShape(unittest.TestCase):

    def test_01_default_shape(self):
        z.validate_matrix_shape((4, 3))

    def test_02_square(self):
        z.validate_matrix_shape((5, 5))

    def test_03_single_element(self):
        z.validate_matrix_shape((1, 1))

    def test_04_single_row(self):
        z.validate_matrix_shape((1, 5))

    def test_05_single_column(self):
        z.validate_matrix_shape((5, 1))

    def test_06_zero_rows(self):
        with self.assertRaises(ValueError):
            z.validate_matrix_shape((0, 3))

    def test_07_zero_columns(self):
        with self.assertRaises(ValueError):
            z.validate_matrix_shape((4, 0))

    def test_08_negative(self):
        with self.assertRaises(ValueError):
            z.validate_matrix_shape((-1, 3))

    def test_09_one_dimension(self):
        with self.assertRaises(ValueError):
            z.validate_matrix_shape((3,))

    def test_10_three_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_matrix_shape((2, 3, 4))

    def test_11_list(self):
        with self.assertRaises(TypeError):
            z.validate_matrix_shape([4, 3])

    def test_12_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_matrix_shape((True, 3))


# ============================================================
# TESTY GENERATORA
# ============================================================

class TestGenerateData(unittest.TestCase):

    def setUp(self):
        self.A, self.w = z.generate_data()

    def test_01_matrix_type(self):
        self.assertIsInstance(self.A, np.ndarray)

    def test_02_vector_type(self):
        self.assertIsInstance(self.w, np.ndarray)

    def test_03_matrix_shape(self):
        self.assertEqual(self.A.shape, (4, 3))

    def test_04_vector_shape(self):
        self.assertEqual(self.w.shape, (3,))

    def test_05_matrix_dtype(self):
        self.assertEqual(self.A.dtype, np.float64)

    def test_06_vector_dtype(self):
        self.assertEqual(self.w.dtype, np.float64)

    def test_07_matrix_finite(self):
        self.assertTrue(np.all(np.isfinite(self.A)))

    def test_08_vector_finite(self):
        self.assertTrue(np.all(np.isfinite(self.w)))

    def test_09_reference_matrix(self):
        rng = np.random.default_rng(0)

        np.testing.assert_array_equal(
            self.A,
            rng.standard_normal((4, 3)),
        )

    def test_10_reference_vector(self):
        rng = np.random.default_rng(0)

        rng.standard_normal((4, 3))

        np.testing.assert_array_equal(
            self.w,
            rng.standard_normal(3),
        )

    def test_11_repeatable_matrix(self):
        A2, _ = z.generate_data()

        np.testing.assert_array_equal(self.A, A2)

    def test_12_repeatable_vector(self):
        _, w2 = z.generate_data()

        np.testing.assert_array_equal(self.w, w2)

    def test_13_independent_matrix_memory(self):
        A2, _ = z.generate_data()

        self.assertFalse(
            np.shares_memory(self.A, A2)
        )

    def test_14_independent_vector_memory(self):
        _, w2 = z.generate_data()

        self.assertFalse(
            np.shares_memory(self.w, w2)
        )

    def test_15_matrix_vector_independent(self):
        self.assertFalse(
            np.shares_memory(self.A, self.w)
        )

    def test_16_result_shape(self):
        self.assertEqual(
            (self.A @ self.w).shape,
            (4,),
        )

    def test_17_result_reference(self):
        np.testing.assert_allclose(
            self.A @ self.w,
            z.EXPECTED_RESULT,
            rtol=0,
            atol=z.REFERENCE_ATOL,
        )

    def test_18_matrix_size(self):
        self.assertEqual(self.A.size, 12)

    def test_19_vector_size(self):
        self.assertEqual(self.w.size, 3)

    def test_20_compatible_dimensions(self):
        self.assertEqual(
            self.A.shape[1],
            self.w.shape[0],
        )


# ============================================================
# TESTY WALIDACJI MACIERZY
# ============================================================

class TestValidateMatrix(unittest.TestCase):

    def test_01_float64(self):
        z.validate_matrix(np.ones((4, 3)))

    def test_02_float32(self):
        z.validate_matrix(
            np.ones((4, 3), dtype=np.float32)
        )

    def test_03_integer(self):
        z.validate_matrix(
            np.ones((4, 3), dtype=np.int64)
        )

    def test_04_single_element(self):
        z.validate_matrix(np.array([[1.0]]))

    def test_05_single_row(self):
        z.validate_matrix(np.ones((1, 5)))

    def test_06_single_column(self):
        z.validate_matrix(np.ones((5, 1)))

    def test_07_zero_matrix(self):
        z.validate_matrix(np.zeros((4, 3)))

    def test_08_negative_matrix(self):
        z.validate_matrix(-np.ones((4, 3)))

    def test_09_list(self):
        with self.assertRaises(TypeError):
            z.validate_matrix([[1, 2]])

    def test_10_none(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(None)

    def test_11_scalar(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array(1.0))

    def test_12_one_dimension(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones(3))

    def test_13_three_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones((2, 3, 4)))

    def test_14_empty_rows(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((0, 3)))

    def test_15_empty_columns(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((4, 0)))

    def test_16_nan(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.full((4, 3), np.nan))

    def test_17_positive_inf(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.full((4, 3), np.inf))

    def test_18_negative_inf(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.full((4, 3), -np.inf))

    def test_19_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(
                np.ones((4, 3), dtype=bool)
            )

    def test_20_complex(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(
                np.ones((4, 3), dtype=complex)
            )

    def test_21_text(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(np.array([["a", "b"]]))

    def test_22_object(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(
                np.ones((4, 3), dtype=object)
            )

    def test_23_readonly(self):
        A = np.ones((4, 3))
        A.flags.writeable = False

        z.validate_matrix(A)

    def test_24_noncontiguous(self):
        A = np.arange(24.).reshape(4, 6)[:, ::2]

        z.validate_matrix(A)


# ============================================================
# TESTY WALIDACJI WEKTORA
# ============================================================

class TestValidateVector(unittest.TestCase):

    def test_01_float64(self):
        z.validate_vector(np.ones(3))

    def test_02_float32(self):
        z.validate_vector(
            np.ones(3, dtype=np.float32)
        )

    def test_03_integer(self):
        z.validate_vector(
            np.ones(3, dtype=np.int64)
        )

    def test_04_single_element(self):
        z.validate_vector(np.array([1.0]))

    def test_05_zero_vector(self):
        z.validate_vector(np.zeros(3))

    def test_06_negative_vector(self):
        z.validate_vector(-np.ones(3))

    def test_07_list(self):
        with self.assertRaises(TypeError):
            z.validate_vector([1, 2, 3])

    def test_08_none(self):
        with self.assertRaises(TypeError):
            z.validate_vector(None)

    def test_09_scalar(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array(1.0))

    def test_10_column_vector(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.ones((3, 1)))

    def test_11_row_vector(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.ones((1, 3)))

    def test_12_empty(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([]))

    def test_13_nan(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([1., np.nan]))

    def test_14_positive_inf(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([1., np.inf]))

    def test_15_negative_inf(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([1., -np.inf]))

    def test_16_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([True, False]))

    def test_17_complex(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([1 + 2j]))

    def test_18_text(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array(["a", "b"]))

    def test_19_object(self):
        with self.assertRaises(TypeError):
            z.validate_vector(
                np.ones(3, dtype=object)
            )

    def test_20_readonly(self):
        w = np.ones(3)
        w.flags.writeable = False

        z.validate_vector(w)

    def test_21_noncontiguous(self):
        w = np.arange(6.)[::2]

        z.validate_vector(w)

    def test_22_reversed(self):
        z.validate_vector(np.arange(3.)[::-1])


# ============================================================
# TESTY ZGODNOSCI WYMIAROW
# ============================================================

class TestValidateCompatibility(unittest.TestCase):

    def test_01_default(self):
        z.validate_compatibility(
            np.ones((4, 3)),
            np.ones(3),
        )

    def test_02_square(self):
        z.validate_compatibility(
            np.eye(5),
            np.ones(5),
        )

    def test_03_single_element(self):
        z.validate_compatibility(
            np.ones((1, 1)),
            np.ones(1),
        )

    def test_04_single_row(self):
        z.validate_compatibility(
            np.ones((1, 5)),
            np.ones(5),
        )

    def test_05_single_column(self):
        z.validate_compatibility(
            np.ones((5, 1)),
            np.ones(1),
        )

    def test_06_short_vector(self):
        with self.assertRaises(ValueError):
            z.validate_compatibility(
                np.ones((4, 3)),
                np.ones(2),
            )

    def test_07_long_vector(self):
        with self.assertRaises(ValueError):
            z.validate_compatibility(
                np.ones((4, 3)),
                np.ones(4),
            )

    def test_08_invalid_matrix(self):
        with self.assertRaises(TypeError):
            z.validate_compatibility(
                None,
                np.ones(3),
            )

    def test_09_invalid_vector(self):
        with self.assertRaises(TypeError):
            z.validate_compatibility(
                np.ones((4, 3)),
                None,
            )

    def test_10_empty_vector(self):
        with self.assertRaises(ValueError):
            z.validate_compatibility(
                np.ones((4, 3)),
                np.array([]),
            )


# ============================================================
# TESTY KONWERSJI FLOAT64
# ============================================================

class TestFloatConversion(unittest.TestCase):

    def test_01_matrix_integer(self):
        A = np.arange(12).reshape(4, 3)

        result = z.to_float_matrix(A)

        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, A)

    def test_02_vector_integer(self):
        w = np.array([1, 2, 3])

        result = z.to_float_vector(w)

        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, w)

    def test_03_matrix_float32(self):
        A = np.ones((4, 3), dtype=np.float32)

        self.assertEqual(
            z.to_float_matrix(A).dtype,
            np.float64,
        )

    def test_04_vector_float32(self):
        w = np.ones(3, dtype=np.float32)

        self.assertEqual(
            z.to_float_vector(w).dtype,
            np.float64,
        )

    def test_05_matrix_independent(self):
        A = np.ones((4, 3))

        self.assertFalse(
            np.shares_memory(
                A,
                z.to_float_matrix(A),
            )
        )

    def test_06_vector_independent(self):
        w = np.ones(3)

        self.assertFalse(
            np.shares_memory(
                w,
                z.to_float_vector(w),
            )
        )

    def test_07_matrix_unchanged(self):
        A = np.arange(12.).reshape(4, 3)
        original = A.copy()

        result = z.to_float_matrix(A)
        result[:] = 0

        np.testing.assert_array_equal(A, original)

    def test_08_vector_unchanged(self):
        w = np.arange(3.)
        original = w.copy()

        result = z.to_float_vector(w)
        result[:] = 0

        np.testing.assert_array_equal(w, original)

    def test_09_prepare_shapes(self):
        A, w = z.prepare_inputs(
            np.ones((4, 3)),
            np.ones(3),
        )

        self.assertEqual(A.shape, (4, 3))
        self.assertEqual(w.shape, (3,))

    def test_10_prepare_dtypes(self):
        A, w = z.prepare_inputs(
            np.ones((4, 3), dtype=np.int64),
            np.ones(3, dtype=np.float32),
        )

        self.assertEqual(A.dtype, np.float64)
        self.assertEqual(w.dtype, np.float64)

    def test_11_prepare_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            z.prepare_inputs(
                np.ones((4, 3)),
                np.ones(2),
            )

    def test_12_prepare_invalid_type(self):
        with self.assertRaises(TypeError):
            z.prepare_inputs(
                [[1, 2, 3]],
                np.ones(3),
            )



# ============================================================
# TESTY WALIDACJI WYNIKU
# ============================================================

class TestValidateResult(unittest.TestCase):

    def test_01_valid_result(self):
        z.validate_result(np.ones(4), 4)

    def test_02_single_element(self):
        z.validate_result(np.ones(1), 1)

    def test_03_zero_result(self):
        z.validate_result(np.zeros(4), 4)

    def test_04_negative_result(self):
        z.validate_result(-np.ones(4), 4)

    def test_05_list(self):
        with self.assertRaises(TypeError):
            z.validate_result([1., 2.], 2)

    def test_06_none(self):
        with self.assertRaises(TypeError):
            z.validate_result(None, 4)

    def test_07_wrong_length(self):
        with self.assertRaises(ValueError):
            z.validate_result(np.ones(3), 4)

    def test_08_two_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_result(np.ones((4, 1)), 4)

    def test_09_empty(self):
        with self.assertRaises(ValueError):
            z.validate_result(np.array([]), 4)

    def test_10_integer(self):
        with self.assertRaises(TypeError):
            z.validate_result(
                np.ones(4, dtype=np.int64), 4
            )

    def test_11_float32(self):
        with self.assertRaises(TypeError):
            z.validate_result(
                np.ones(4, dtype=np.float32), 4
            )

    def test_12_complex(self):
        with self.assertRaises(TypeError):
            z.validate_result(
                np.ones(4, dtype=complex), 4
            )

    def test_13_nan(self):
        with self.assertRaises(OverflowError):
            z.validate_result(np.full(4, np.nan), 4)

    def test_14_positive_inf(self):
        with self.assertRaises(OverflowError):
            z.validate_result(np.full(4, np.inf), 4)

    def test_15_negative_inf(self):
        with self.assertRaises(OverflowError):
            z.validate_result(np.full(4, -np.inf), 4)

    def test_16_zero_rows(self):
        with self.assertRaises(ValueError):
            z.validate_result(np.ones(4), 0)

    def test_17_negative_rows(self):
        with self.assertRaises(ValueError):
            z.validate_result(np.ones(4), -1)

    def test_18_boolean_rows(self):
        with self.assertRaises(TypeError):
            z.validate_result(np.ones(4), True)


# ============================================================
# TESTY METOD MNOZENIA
# ============================================================

class TestMultiplicationMethods(unittest.TestCase):

    def check_methods(self, A, w, expected):

        for method in METHODS:
            with self.subTest(method=method.__name__):

                result = method(A, w)

                self.assertIsInstance(result, np.ndarray)
                self.assertEqual(result.shape, (A.shape[0],))
                self.assertEqual(result.dtype, np.float64)

                np.testing.assert_allclose(
                    result, expected,
                    rtol=RTOL, atol=ATOL,
                )

    def test_01_reference(self):
        A, w = z.generate_data()

        self.check_methods(A, w, A @ w)

    def test_02_expected_result(self):
        A, w = z.generate_data()

        for method in METHODS:
            with self.subTest(method=method.__name__):
                np.testing.assert_allclose(
                    method(A, w),
                    z.EXPECTED_RESULT,
                    rtol=0,
                    atol=z.REFERENCE_ATOL,
                )

    def test_03_simple_matrix(self):
        A = np.array([[1., 2.], [3., 4.]])
        w = np.array([5., 6.])

        self.check_methods(A, w, [17., 39.])

    def test_04_single_element(self):
        self.check_methods(
            np.array([[5.]]),
            np.array([3.]),
            [15.],
        )

    def test_05_single_row(self):
        self.check_methods(
            np.array([[1., 2., 3.]]),
            np.array([4., 5., 6.]),
            [32.],
        )

    def test_06_single_column(self):
        self.check_methods(
            np.array([[1.], [2.], [3.]]),
            np.array([4.]),
            [4., 8., 12.],
        )

    def test_07_zero_matrix(self):
        self.check_methods(
            np.zeros((4, 3)),
            np.ones(3),
            np.zeros(4),
        )

    def test_08_zero_vector(self):
        self.check_methods(
            np.ones((4, 3)),
            np.zeros(3),
            np.zeros(4),
        )

    def test_09_identity(self):
        w = np.array([1., -2., 3.])

        self.check_methods(np.eye(3), w, w)

    def test_10_diagonal(self):
        self.check_methods(
            np.diag([2., 3., 4.]),
            np.array([1., 2., 3.]),
            [2., 6., 12.],
        )

    def test_11_negative_matrix(self):
        self.check_methods(
            -np.ones((4, 3)),
            np.ones(3),
            np.full(4, -3.),
        )

    def test_12_negative_vector(self):
        self.check_methods(
            np.ones((4, 3)),
            -np.ones(3),
            np.full(4, -3.),
        )

    def test_13_mixed_signs(self):
        self.check_methods(
            np.array([[1., -2.], [-3., 4.]]),
            np.array([2., -1.]),
            [4., -10.],
        )

    def test_14_integer_inputs(self):
        self.check_methods(
            np.array([[1, 2], [3, 4]]),
            np.array([5, 6]),
            [17., 39.],
        )

    def test_15_float32_inputs(self):
        self.check_methods(
            np.ones((4, 3), dtype=np.float32),
            np.ones(3, dtype=np.float32),
            np.full(4, 3.),
        )

    def test_16_mixed_dtypes(self):
        self.check_methods(
            np.ones((4, 3), dtype=np.int64),
            np.ones(3, dtype=np.float32),
            np.full(4, 3.),
        )

    def test_17_rectangular_matrix(self):
        A = np.arange(15.).reshape(3, 5)
        w = np.arange(5.)

        self.check_methods(A, w, A @ w)

    def test_18_tall_matrix(self):
        A = np.arange(20.).reshape(10, 2)
        w = np.array([2., 3.])

        self.check_methods(A, w, A @ w)

    def test_19_wide_matrix(self):
        A = np.arange(20.).reshape(2, 10)
        w = np.arange(10.)

        self.check_methods(A, w, A @ w)

    def test_20_noncontiguous_matrix(self):
        A = np.arange(24.).reshape(4, 6)[:, ::2]
        w = np.ones(3)

        self.check_methods(A, w, A @ w)

    def test_21_noncontiguous_vector(self):
        A = np.ones((4, 3))
        w = np.arange(6.)[::2]

        self.check_methods(A, w, A @ w)

    def test_22_transposed_matrix(self):
        A = np.arange(12.).reshape(3, 4).T
        w = np.ones(3)

        self.check_methods(A, w, A @ w)

    def test_23_readonly_matrix(self):
        A = np.ones((4, 3))
        A.flags.writeable = False

        self.check_methods(
            A, np.ones(3), np.full(4, 3.)
        )

    def test_24_readonly_vector(self):
        w = np.ones(3)
        w.flags.writeable = False

        self.check_methods(
            np.ones((4, 3)), w, np.full(4, 3.)
        )

    def test_25_matrix_unchanged(self):
        A, w = z.generate_data()
        original = A.copy()

        for method in METHODS:
            method(A, w)
            np.testing.assert_array_equal(A, original)

    def test_26_vector_unchanged(self):
        A, w = z.generate_data()
        original = w.copy()

        for method in METHODS:
            method(A, w)
            np.testing.assert_array_equal(w, original)

    def test_27_result_independent_of_matrix(self):
        A, w = z.generate_data()

        for method in METHODS:
            self.assertFalse(
                np.shares_memory(method(A, w), A)
            )

    def test_28_result_independent_of_vector(self):
        A, w = z.generate_data()

        for method in METHODS:
            self.assertFalse(
                np.shares_memory(method(A, w), w)
            )

    def test_29_repeatable_results(self):
        A, w = z.generate_data()

        for method in METHODS:
            np.testing.assert_array_equal(
                method(A, w), method(A, w)
            )

    def test_30_independent_results(self):
        A, w = z.generate_data()

        for method in METHODS:
            self.assertFalse(
                np.shares_memory(
                    method(A, w), method(A, w)
                )
            )


# ============================================================
# TESTY ILOCZYNOW ELEMENTOWYCH
# ============================================================

class TestElementwiseProducts(unittest.TestCase):

    def setUp(self):
        self.A, self.w = z.generate_data()

    def test_01_shape(self):
        result = z.calculate_elementwise_products(
            self.A, self.w
        )

        self.assertEqual(result.shape, (4, 3))

    def test_02_dtype(self):
        result = z.calculate_elementwise_products(
            self.A, self.w
        )

        self.assertEqual(result.dtype, np.float64)

    def test_03_reference(self):
        np.testing.assert_allclose(
            z.calculate_elementwise_products(
                self.A, self.w
            ),
            self.A * self.w,
        )

    def test_04_row_sums(self):
        products = z.calculate_elementwise_products(
            self.A, self.w
        )

        np.testing.assert_allclose(
            products.sum(axis=1),
            self.A @ self.w,
        )

    def test_05_zero_matrix(self):
        np.testing.assert_array_equal(
            z.calculate_elementwise_products(
                np.zeros((4, 3)), np.ones(3)
            ),
            np.zeros((4, 3)),
        )

    def test_06_zero_vector(self):
        np.testing.assert_array_equal(
            z.calculate_elementwise_products(
                np.ones((4, 3)), np.zeros(3)
            ),
            np.zeros((4, 3)),
        )

    def test_07_independent_matrix_memory(self):
        products = z.calculate_elementwise_products(
            self.A, self.w
        )

        self.assertFalse(
            np.shares_memory(products, self.A)
        )

    def test_08_independent_vector_memory(self):
        products = z.calculate_elementwise_products(
            self.A, self.w
        )

        self.assertFalse(
            np.shares_memory(products, self.w)
        )

    def test_09_known_products(self):
        A = np.array([[1., 2.], [3., 4.]])
        w = np.array([5., 6.])

        np.testing.assert_array_equal(
            z.calculate_elementwise_products(A, w),
            [[5., 12.], [15., 24.]],
        )

    def test_10_incompatible_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_elementwise_products(
                self.A, np.ones(2)
            )

    def test_11_invalid_matrix(self):
        with self.assertRaises(TypeError):
            z.calculate_elementwise_products(
                None, self.w
            )

    def test_12_invalid_vector(self):
        with self.assertRaises(TypeError):
            z.calculate_elementwise_products(
                self.A, None
            )


# ============================================================
# TESTY WSZYSTKICH METOD
# ============================================================

class TestAllProducts(unittest.TestCase):

    def setUp(self):
        self.A, self.w = z.generate_data()

        self.results = z.calculate_all_products(
            self.A, self.w
        )

    def test_01_dictionary(self):
        self.assertIsInstance(self.results, dict)

    def test_02_number_of_methods(self):
        self.assertEqual(len(self.results), 4)

    def test_03_method_names(self):
        self.assertEqual(
            set(self.results),
            {
                "operator",
                "numpy",
                "manual",
                "broadcasting",
            },
        )

    def test_04_all_shapes(self):
        for result in self.results.values():
            self.assertEqual(result.shape, (4,))

    def test_05_all_dtypes(self):
        for result in self.results.values():
            self.assertEqual(result.dtype, np.float64)

    def test_06_all_finite(self):
        for result in self.results.values():
            self.assertTrue(np.all(np.isfinite(result)))

    def test_07_reference(self):
        expected = self.A @ self.w

        for result in self.results.values():
            np.testing.assert_allclose(
                result, expected,
                rtol=RTOL, atol=ATOL,
            )

    def test_08_independent_memory(self):
        results = list(self.results.values())

        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                self.assertFalse(
                    np.shares_memory(
                        results[i], results[j]
                    )
                )

    def test_09_zero_vector(self):
        results = z.calculate_all_products(
            self.A, np.zeros(3)
        )

        for result in results.values():
            np.testing.assert_array_equal(
                result, np.zeros(4)
            )

    def test_10_incompatible_dimensions(self):
        with self.assertRaises(ValueError):
            z.calculate_all_products(
                self.A, np.ones(2)
            )


# ============================================================
# TESTY WLASCIWOSCI MATEMATYCZNYCH
# ============================================================

class TestMathematicalProperties(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        self.A = rng.standard_normal((4, 3))
        self.B = rng.standard_normal((4, 3))
        self.u = rng.standard_normal(3)
        self.v = rng.standard_normal(3)

    def test_01_vector_additivity(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, self.u + self.v),
                method(self.A, self.u)
                + method(self.A, self.v),
                rtol=RTOL, atol=ATOL,
            )

    def test_02_vector_homogeneity(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, 3 * self.u),
                3 * method(self.A, self.u),
                rtol=RTOL, atol=ATOL,
            )

    def test_03_negative_scalar(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, -self.u),
                -method(self.A, self.u),
                rtol=RTOL, atol=ATOL,
            )

    def test_04_zero_scalar(self):
        for method in METHODS:
            np.testing.assert_array_equal(
                method(self.A, 0 * self.u),
                np.zeros(4),
            )

    def test_05_matrix_additivity(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A + self.B, self.u),
                method(self.A, self.u)
                + method(self.B, self.u),
                rtol=RTOL, atol=ATOL,
            )

    def test_06_matrix_homogeneity(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(2 * self.A, self.u),
                2 * method(self.A, self.u),
                rtol=RTOL, atol=ATOL,
            )

    def test_07_linear_combination(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(
                    self.A, 2 * self.u - 3 * self.v
                ),
                2 * method(self.A, self.u)
                - 3 * method(self.A, self.v),
                rtol=RTOL, atol=ATOL,
            )

    def test_08_identity(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(np.eye(3), self.u),
                self.u,
            )

    def test_09_first_basis_vector(self):
        e = np.array([1., 0., 0.])

        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, e),
                self.A[:, 0],
            )

    def test_10_second_basis_vector(self):
        e = np.array([0., 1., 0.])

        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, e),
                self.A[:, 1],
            )

    def test_11_third_basis_vector(self):
        e = np.array([0., 0., 1.])

        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, e),
                self.A[:, 2],
            )

    def test_12_row_permutation(self):
        order = [3, 1, 0, 2]

        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A[order], self.u),
                method(self.A, self.u)[order],
                rtol=RTOL, atol=ATOL,
            )

    def test_13_column_permutation(self):
        order = [2, 0, 1]

        for method in METHODS:
            np.testing.assert_allclose(
                method(
                    self.A[:, order],
                    self.u[order],
                ),
                method(self.A, self.u),
                rtol=RTOL, atol=ATOL,
            )

    def test_14_row_dot_products(self):
        expected = np.array([
            np.dot(row, self.u)
            for row in self.A
        ])

        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, self.u),
                expected,
                rtol=RTOL, atol=ATOL,
            )

    def test_15_column_linear_combination(self):
        expected = sum(
            self.A[:, j] * self.u[j]
            for j in range(3)
        )

        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, self.u),
                expected,
                rtol=RTOL, atol=ATOL,
            )

    def test_16_matrix_composition(self):
        C = np.arange(8.).reshape(2, 4)

        for method in METHODS:
            np.testing.assert_allclose(
                method(C @ self.A, self.u),
                method(C, method(self.A, self.u)),
                rtol=RTOL, atol=ATOL,
            )

    def test_17_row_sums(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, np.ones(3)),
                self.A.sum(axis=1),
                rtol=RTOL, atol=ATOL,
            )

    def test_18_zero_matrix(self):
        for method in METHODS:
            np.testing.assert_array_equal(
                method(np.zeros((4, 3)), self.u),
                np.zeros(4),
            )

    def test_19_zero_vector(self):
        for method in METHODS:
            np.testing.assert_array_equal(
                method(self.A, np.zeros(3)),
                np.zeros(4),
            )

    def test_20_subtraction(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, self.u - self.v),
                method(self.A, self.u)
                - method(self.A, self.v),
                rtol=RTOL, atol=ATOL,
            )


# ============================================================
# TESTY NIEPOPRAWNYCH DANYCH
# ============================================================

class TestInvalidMultiplication(unittest.TestCase):

    def setUp(self):
        self.A = np.ones((4, 3))
        self.w = np.ones(3)

    def check_invalid(self, A, w, error):
        functions = METHODS + (
            z.calculate_elementwise_products,
            z.calculate_all_products,
        )

        for method in functions:
            with self.subTest(method=method.__name__):
                with self.assertRaises(error):
                    method(A, w)

    def test_01_matrix_list(self):
        self.check_invalid(
            [[1, 2, 3]], self.w, TypeError
        )

    def test_02_vector_list(self):
        self.check_invalid(
            self.A, [1, 2, 3], TypeError
        )

    def test_03_matrix_none(self):
        self.check_invalid(None, self.w, TypeError)

    def test_04_vector_none(self):
        self.check_invalid(self.A, None, TypeError)

    def test_05_matrix_1d(self):
        self.check_invalid(
            np.ones(3), self.w, ValueError
        )

    def test_06_matrix_3d(self):
        self.check_invalid(
            np.ones((2, 3, 4)), self.w, ValueError
        )

    def test_07_vector_2d(self):
        self.check_invalid(
            self.A, np.ones((3, 1)), ValueError
        )

    def test_08_empty_matrix(self):
        self.check_invalid(
            np.empty((0, 3)), self.w, ValueError
        )

    def test_09_empty_vector(self):
        self.check_invalid(
            self.A, np.array([]), ValueError
        )

    def test_10_incompatible_dimensions(self):
        self.check_invalid(
            self.A, np.ones(2), ValueError
        )

    def test_11_matrix_nan(self):
        self.check_invalid(
            np.full((4, 3), np.nan),
            self.w, ValueError,
        )

    def test_12_vector_inf(self):
        self.check_invalid(
            self.A, np.full(3, np.inf), ValueError
        )

    def test_13_boolean_matrix(self):
        self.check_invalid(
            np.ones((4, 3), dtype=bool),
            self.w, TypeError,
        )

    def test_14_complex_vector(self):
        self.check_invalid(
            self.A,
            np.ones(3, dtype=complex),
            TypeError,
        )

    def test_15_text_matrix(self):
        self.check_invalid(
            np.array([["a", "b", "c"]]),
            self.w, TypeError,
        )

    def test_16_object_vector(self):
        self.check_invalid(
            self.A,
            np.ones(3, dtype=object),
            TypeError,
        )



# ============================================================
# TESTY ANALIZY MNOZENIA
# ============================================================

class TestMultiplicationAnalysis(unittest.TestCase):

    def setUp(self):
        self.A, self.w = z.generate_data()

        self.analysis = z.analyze_multiplication(
            self.A, self.w
        )

    def test_01_dictionary(self):
        self.assertIsInstance(self.analysis, dict)

    def test_02_number_of_fields(self):
        self.assertEqual(len(self.analysis), 21)

    def test_03_matrix_shape(self):
        self.assertEqual(
            self.analysis["matrix_shape"], (4, 3)
        )

    def test_04_vector_shape(self):
        self.assertEqual(
            self.analysis["vector_shape"], (3,)
        )

    def test_05_result_shape(self):
        self.assertEqual(
            self.analysis["result_shape"], (4,)
        )

    def test_06_matrix_dtype(self):
        self.assertEqual(
            self.analysis["matrix_dtype"], "float64"
        )

    def test_07_vector_dtype(self):
        self.assertEqual(
            self.analysis["vector_dtype"], "float64"
        )

    def test_08_result_dtype(self):
        self.assertEqual(
            self.analysis["result_dtype"], "float64"
        )

    def test_09_result(self):
        np.testing.assert_allclose(
            self.analysis["result"],
            self.A @ self.w,
            rtol=RTOL, atol=ATOL,
        )

    def test_10_elementwise_products(self):
        np.testing.assert_allclose(
            self.analysis["products"],
            self.A * self.w,
            rtol=RTOL, atol=ATOL,
        )

    def test_11_row_sums(self):
        np.testing.assert_allclose(
            self.analysis["row_sums"],
            self.A @ self.w,
            rtol=RTOL, atol=ATOL,
        )

    def test_12_four_methods(self):
        self.assertEqual(
            len(self.analysis["results"]), 4
        )

    def test_13_four_errors(self):
        self.assertEqual(
            len(self.analysis["errors"]), 4
        )

    def test_14_methods_agree(self):
        self.assertTrue(
            self.analysis["all_methods_agree"]
        )

    def test_15_operator_error(self):
        self.assertEqual(
            self.analysis["errors"]["operator"], 0
        )

    def test_16_small_errors(self):
        for error in self.analysis["errors"].values():
            self.assertLessEqual(error, 1e-12)

    def test_17_result_memory(self):
        self.assertFalse(
            np.shares_memory(
                self.analysis["result"], self.A
            )
        )

        self.assertFalse(
            np.shares_memory(
                self.analysis["result"], self.w
            )
        )

    def test_18_products_memory(self):
        self.assertFalse(
            np.shares_memory(
                self.analysis["products"], self.A
            )
        )

        self.assertFalse(
            np.shares_memory(
                self.analysis["products"], self.w
            )
        )

    def test_19_zero_matrix(self):
        analysis = z.analyze_multiplication(
            np.zeros((4, 3)), np.ones(3)
        )

        np.testing.assert_array_equal(
            analysis["result"], np.zeros(4)
        )

        self.assertTrue(
            analysis["all_methods_agree"]
        )

    def test_20_single_element(self):
        analysis = z.analyze_multiplication(
            np.array([[5.]]),
            np.array([3.]),
        )

        np.testing.assert_array_equal(
            analysis["result"], [15.]
        )

        self.assertEqual(
            analysis["result_shape"], (1,)
        )


# ============================================================
# TESTY STABILNOSCI NUMERYCZNEJ
# ============================================================

class TestNumericalStability(unittest.TestCase):

    def check_methods(self, A, w, expected, atol=0):

        for method in METHODS:
            with self.subTest(method=method.__name__):

                result = method(A, w)

                self.assertTrue(
                    np.all(np.isfinite(result))
                )

                np.testing.assert_allclose(
                    result, expected,
                    rtol=1e-12,
                    atol=atol,
                )

    def test_01_large_matrix(self):
        self.check_methods(
            np.full((2, 3), 1e100),
            np.ones(3),
            np.full(2, 3e100),
        )

    def test_02_large_vector(self):
        self.check_methods(
            np.ones((2, 3)),
            np.full(3, 1e100),
            np.full(2, 3e100),
        )

    def test_03_small_matrix(self):
        self.check_methods(
            np.full((2, 3), 1e-100),
            np.ones(3),
            np.full(2, 3e-100),
        )

    def test_04_small_vector(self):
        self.check_methods(
            np.ones((2, 3)),
            np.full(3, 1e-100),
            np.full(2, 3e-100),
        )

    def test_05_large_products(self):
        self.check_methods(
            np.full((2, 3), 1e100),
            np.full(3, 1e100),
            np.full(2, 3e200),
        )

    def test_06_small_products(self):
        self.check_methods(
            np.full((2, 3), 1e-100),
            np.full(3, 1e-100),
            np.full(2, 3e-200),
        )

    def test_07_balanced_large_small(self):
        self.check_methods(
            np.full((2, 3), 1e150),
            np.full(3, 1e-150),
            np.full(2, 3.),
        )

    def test_08_balanced_small_large(self):
        self.check_methods(
            np.full((2, 3), 1e-150),
            np.full(3, 1e150),
            np.full(2, 3.),
        )

    def test_09_exact_cancellation(self):
        self.check_methods(
            np.array([[1e100, -1e100]]),
            np.ones(2),
            [0.],
        )

    def test_10_negative_large_values(self):
        self.check_methods(
            np.full((2, 3), -1e100),
            np.ones(3),
            np.full(2, -3e100),
        )

    def test_11_negative_small_values(self):
        self.check_methods(
            np.full((2, 3), -1e-100),
            np.ones(3),
            np.full(2, -3e-100),
        )

    def test_12_large_values_times_zero(self):
        self.check_methods(
            np.full((2, 3), 1e300),
            np.zeros(3),
            np.zeros(2),
        )

    def test_13_zero_times_large_values(self):
        self.check_methods(
            np.zeros((2, 3)),
            np.full(3, 1e300),
            np.zeros(2),
        )

    def test_14_large_integer_values(self):
        A = np.full(
            (2, 3), 10**12, dtype=np.int64
        )

        w = np.full(
            3, 10**12, dtype=np.int64
        )

        self.check_methods(
            A, w, np.full(2, 3e24)
        )

    def test_15_fractional_values(self):
        self.check_methods(
            np.full((2, 3), 0.1),
            np.full(3, 0.2),
            np.full(2, 0.06),
        )

    def test_16_mixed_magnitudes(self):
        self.check_methods(
            np.array([[1e100, 1e-100]]),
            np.array([1e-100, 1e100]),
            [2.],
        )

    def test_17_large_negative_products(self):
        self.check_methods(
            np.full((2, 3), -1e100),
            np.full(3, 1e100),
            np.full(2, -3e200),
        )

    def test_18_small_negative_products(self):
        self.check_methods(
            np.full((2, 3), -1e-100),
            np.full(3, 1e-100),
            np.full(2, -3e-200),
        )

    def test_19_float32_conversion(self):
        self.check_methods(
            np.full((2, 3), 1e20, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            np.full(2, 3 * float(np.float32(1e20))),
        )

    def test_20_float64_output(self):
        A = np.ones((2, 3), dtype=np.int16)
        w = np.ones(3, dtype=np.int16)

        for method in METHODS:
            self.assertEqual(
                method(A, w).dtype, np.float64
            )


# ============================================================
# TESTY LOSOWYCH MACIERZY I WEKTOROW
# ============================================================

class TestRandomizedMultiplication(unittest.TestCase):

    def check_case(self, seed, shape):

        rng = np.random.default_rng(seed)

        A = rng.standard_normal(shape)
        w = rng.standard_normal(shape[1])

        expected = A @ w

        for method in METHODS:
            with self.subTest(
                method=method.__name__,
                seed=seed,
                shape=shape,
            ):

                result = method(A, w)

                self.assertEqual(
                    result.shape, (shape[0],)
                )

                self.assertEqual(
                    result.dtype, np.float64
                )

                np.testing.assert_allclose(
                    result, expected,
                    rtol=RTOL, atol=ATOL,
                )

    def test_01_default(self):
        self.check_case(0, (4, 3))

    def test_02_single_element(self):
        self.check_case(1, (1, 1))

    def test_03_single_row(self):
        self.check_case(42, (1, 20))

    def test_04_single_column(self):
        self.check_case(42, (20, 1))

    def test_05_square(self):
        self.check_case(123, (10, 10))

    def test_06_tall_matrix(self):
        self.check_case(123, (100, 5))

    def test_07_wide_matrix(self):
        self.check_case(2026, (5, 100))

    def test_08_medium_matrix(self):
        self.check_case(2026, (50, 50))

    def test_09_multiple_seeds(self):
        for seed in range(10):
            self.check_case(seed, (8, 6))

    def test_10_multiple_shapes(self):
        for shape in [
            (1, 1),
            (2, 3),
            (3, 2),
            (10, 20),
            (20, 10),
        ]:
            self.check_case(42, shape)


# ============================================================
# TESTY REGRESJI
# ============================================================

class TestMultiplicationRegression(unittest.TestCase):

    def setUp(self):
        self.A, self.w = z.generate_data()

    def test_01_reference_matrix(self):
        np.testing.assert_allclose(
            self.A,
            z.EXPECTED_MATRIX,
            rtol=0,
            atol=z.REFERENCE_ATOL,
        )

    def test_02_reference_vector(self):
        np.testing.assert_allclose(
            self.w,
            z.EXPECTED_VECTOR,
            rtol=0,
            atol=z.REFERENCE_ATOL,
        )

    def test_03_reference_result(self):
        np.testing.assert_allclose(
            z.multiply_matrix_vector(self.A, self.w),
            z.EXPECTED_RESULT,
            rtol=0,
            atol=z.REFERENCE_ATOL,
        )

    def test_04_reference_products(self):
        np.testing.assert_allclose(
            z.calculate_elementwise_products(
                self.A, self.w
            ),
            z.EXPECTED_PRODUCTS,
            rtol=0,
            atol=z.REFERENCE_ATOL,
        )

    def test_05_direct_numpy_generator(self):
        rng = np.random.default_rng(0)

        A = rng.standard_normal((4, 3))
        w = rng.standard_normal(3)

        np.testing.assert_array_equal(self.A, A)
        np.testing.assert_array_equal(self.w, w)

    def test_06_result_signs(self):
        result = z.multiply_matrix_vector(
            self.A, self.w
        )

        np.testing.assert_array_equal(
            np.sign(result),
            [-1., -1., -1., 1.],
        )

    def test_07_all_reference_methods(self):
        for method in METHODS:
            np.testing.assert_allclose(
                method(self.A, self.w),
                z.EXPECTED_RESULT,
                rtol=0,
                atol=z.REFERENCE_ATOL,
            )

    def test_08_verification_count(self):
        analysis = z.analyze_multiplication(
            self.A, self.w
        )

        checks = z.verify_results(
            self.A, self.w, analysis
        )

        self.assertEqual(len(checks), 40)

    def test_09_all_verification_checks(self):
        analysis = z.analyze_multiplication(
            self.A, self.w
        )

        checks = z.verify_results(
            self.A, self.w, analysis
        )

        self.assertTrue(all(checks.values()))

    def test_10_repeatable_analysis(self):
        first = z.analyze_multiplication(
            self.A, self.w
        )

        second = z.analyze_multiplication(
            self.A, self.w
        )

        np.testing.assert_array_equal(
            first["result"],
            second["result"],
        )

        np.testing.assert_array_equal(
            first["products"],
            second["products"],
        )


# ============================================================
# TESTY PREZENTACJI I INTEGRACJI
# ============================================================

import io
import subprocess
import sys
import unittest

from contextlib import redirect_stdout
from pathlib import Path

import zadanie8 as z


class TestProgramPresentation(unittest.TestCase):
    """Testy prezentacji wynikow programu."""

    @classmethod
    def setUpClass(cls):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            cls.exit_code = z.main()

        cls.output = buffer.getvalue()

    def test_01_exit_code(self):
        self.assertEqual(self.exit_code, 0)

    def test_02_lesson_header(self):
        self.assertIn("LEKCJA 15 - ZADANIE 8", self.output)

    def test_03_task_title(self):
        self.assertIn(
            "MNOZENIE MACIERZY I WEKTORA",
            self.output,
        )

    def test_04_matrix_shape(self):
        self.assertIn(
            "Ksztalt macierzy A: (4, 3)",
            self.output,
        )

    def test_05_vector_shape(self):
        self.assertIn(
            "Ksztalt wektora w: (3,)",
            self.output,
        )

    def test_06_result_shape(self):
        self.assertIn(
            "Ksztalt wyniku y: (4,)",
            self.output,
        )

    def test_07_dimension_rule(self):
        self.assertIn(
            "(m, k) @ (k,) -> (m,)",
            self.output,
        )

    def test_08_seed(self):
        self.assertIn(
            "Seed generatora: 0",
            self.output,
        )

    def test_09_method_names(self):
        self.assertIn(
            "Metody mnozenia: operator, numpy, manual, broadcasting",
            self.output,
        )

    def test_10_input_section(self):
        self.assertIn(
            "DANE WEJSCIOWE",
            self.output,
        )

    def test_11_calculation_section(self):
        self.assertIn(
            "SZCZEGOLOWE OBLICZENIA",
            self.output,
        )

    def test_12_all_rows(self):
        for row in range(1, 5):
            with self.subTest(row=row):
                self.assertIn(
                    f"Wiersz {row}:",
                    self.output,
                )

    def test_13_result_values(self):
        for value in z.EXPECTED_RESULT:
            with self.subTest(value=value):
                self.assertIn(
                    f"{value:.6f}",
                    self.output,
                )

    def test_14_method_agreement(self):
        self.assertIn(
            "Zgodnosc czterech metod: PASS",
            self.output,
        )

    def test_15_analysis_section(self):
        self.assertIn(
            "ANALIZA WLASCIWOSCI WYNIKU",
            self.output,
        )

    def test_16_ascii_section(self):
        self.assertIn(
            "WIZUALIZACJA ASCII WEKTORA WYNIKOWEGO",
            self.output,
        )

    def test_17_verification(self):
        self.assertIn("WYNIK: 42/42", self.output)
        self.assertIn("STATUS: PASS", self.output)
        self.assertNotIn("FAIL", self.output)

    def test_18_applications(self):
        for phrase in (
            "Regresja liniowa",
            "Sieci neuronowe",
            "PCA",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.output)


class TestProgramIntegration(unittest.TestCase):
    """Testy programu uruchamianego w osobnym procesie."""

    @classmethod
    def setUpClass(cls):
        directory = Path(z.__file__).resolve().parent

        cls.script = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                str(directory / "zadanie8.py"),
            ],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
        )

        cls.import_result = subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                "-c",
                "import zadanie8",
            ],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_01_script_exit_code(self):
        self.assertEqual(self.script.returncode, 0)

    def test_02_script_stderr(self):
        self.assertEqual(self.script.stderr, "")

    def test_03_script_verification(self):
        self.assertIn(
            "WYNIK: 42/42",
            self.script.stdout,
        )
        self.assertIn(
            "STATUS: PASS",
            self.script.stdout,
        )

    def test_04_script_matches_main(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            code = z.main()

        self.assertEqual(code, 0)
        self.assertEqual(
            self.script.stdout,
            buffer.getvalue(),
        )

    def test_05_import_exit_code(self):
        self.assertEqual(
            self.import_result.returncode,
            0,
        )

    def test_06_quiet_import(self):
        self.assertEqual(
            self.import_result.stdout,
            "",
        )
        self.assertEqual(
            self.import_result.stderr,
            "",
        )
