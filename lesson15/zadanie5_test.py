"""
LearnIT - Data Scientist
Lekcja 15 - Zadanie 5

Testy jednostkowe:
Macierz identycznosci i diagonalna.
"""

import contextlib
import io
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

import zadanie5 as z


# ============================================================
# 1. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_01_matrix_size(self):
        self.assertEqual(z.MATRIX_SIZE, 5)

    def test_02_matrix_shape(self):
        self.assertEqual(z.MATRIX_SHAPE, (5, 5))

    def test_03_matrix_dtype(self):
        self.assertEqual(
            np.dtype(z.MATRIX_DTYPE),
            np.dtype(np.int64)
        )

    def test_04_expected_identity(self):
        np.testing.assert_array_equal(
            z.EXPECTED_IDENTITY,
            np.eye(5, dtype=np.int64)
        )

    def test_05_expected_diagonal(self):
        np.testing.assert_array_equal(
            z.EXPECTED_DIAGONAL,
            np.diag([1, 2, 3, 4, 5])
        )

    def test_06_expected_test_matrix(self):
        np.testing.assert_array_equal(
            z.EXPECTED_TEST_MATRIX,
            np.arange(1, 26).reshape(5, 5)
        )

    def test_07_required_functions(self):

        names = (
            "create_identity_matrix",
            "create_diagonal_matrix",
            "create_test_matrix",
            "multiply_matrices",
            "matrix_info",
            "verify_results",
            "main"
        )

        for name in names:
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(z, name)))

    def test_08_number_of_functions(self):

        import inspect

        functions = [
            function
            for _, function in inspect.getmembers(
                z, inspect.isfunction
            )
            if function.__module__ == z.__name__
        ]

        self.assertEqual(len(functions), 28)

    def test_09_header(self):

        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            z.print_header()

        output = buffer.getvalue()

        self.assertIn("LEARNIT", output)
        self.assertIn("ZADANIE 5", output)

    def test_10_quiet_import(self):

        result = subprocess.run(
            [
                sys.executable,
                "-W", "error",
                "-c", "import zadanie5"
            ],
            capture_output=True,
            text=True,
            timeout=30
        )

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


# ============================================================
# 2. TESTY WALIDACJI ROZMIARU
# ============================================================

class TestValidateSize(unittest.TestCase):

    def test_01_size_one(self):
        self.assertIsNone(z.validate_size(1))

    def test_02_size_five(self):
        self.assertIsNone(z.validate_size(5))

    def test_03_large_size(self):
        self.assertIsNone(z.validate_size(1000))

    def test_04_numpy_int32(self):
        self.assertIsNone(z.validate_size(np.int32(5)))

    def test_05_numpy_int64(self):
        self.assertIsNone(z.validate_size(np.int64(5)))

    def test_06_zero(self):
        with self.assertRaises(ValueError):
            z.validate_size(0)

    def test_07_negative(self):
        with self.assertRaises(ValueError):
            z.validate_size(-5)

    def test_08_numpy_negative(self):
        with self.assertRaises(ValueError):
            z.validate_size(np.int64(-1))

    def test_09_float(self):
        with self.assertRaises(TypeError):
            z.validate_size(5.0)

    def test_10_fractional_float(self):
        with self.assertRaises(TypeError):
            z.validate_size(2.5)

    def test_11_string(self):
        with self.assertRaises(TypeError):
            z.validate_size("5")

    def test_12_none(self):
        with self.assertRaises(TypeError):
            z.validate_size(None)

    def test_13_true(self):
        with self.assertRaises(TypeError):
            z.validate_size(True)

    def test_14_false(self):
        with self.assertRaises(TypeError):
            z.validate_size(False)

    def test_15_numpy_bool(self):
        with self.assertRaises(TypeError):
            z.validate_size(np.bool_(True))

    def test_16_list(self):
        with self.assertRaises(TypeError):
            z.validate_size([5])

    def test_17_tuple(self):
        with self.assertRaises(TypeError):
            z.validate_size((5,))

    def test_18_array(self):
        with self.assertRaises(TypeError):
            z.validate_size(np.array([5]))

    def test_19_complex(self):
        with self.assertRaises(TypeError):
            z.validate_size(5 + 0j)

    def test_20_numpy_float(self):
        with self.assertRaises(TypeError):
            z.validate_size(np.float64(5))


# ============================================================
# 3. TESTY WALIDACJI MACIERZY
# ============================================================

class TestValidateMatrix(unittest.TestCase):

    def test_01_identity(self):
        self.assertIsNone(z.validate_matrix(np.eye(5)))

    def test_02_diagonal(self):
        self.assertIsNone(
            z.validate_matrix(np.diag([1, 2, 3]))
        )

    def test_03_rectangular(self):
        self.assertIsNone(
            z.validate_matrix(np.ones((2, 3)))
        )

    def test_04_single_element(self):
        self.assertIsNone(
            z.validate_matrix(np.array([[7]]))
        )

    def test_05_row_matrix(self):
        self.assertIsNone(
            z.validate_matrix(np.array([[1, 2, 3]]))
        )

    def test_06_column_matrix(self):
        self.assertIsNone(
            z.validate_matrix(np.array([[1], [2]]))
        )

    def test_07_zero_matrix(self):
        self.assertIsNone(
            z.validate_matrix(np.zeros((3, 3)))
        )

    def test_08_negative_values(self):
        self.assertIsNone(
            z.validate_matrix(np.array([[-1, -2]]))
        )

    def test_09_int32(self):
        self.assertIsNone(
            z.validate_matrix(np.eye(3, dtype=np.int32))
        )

    def test_10_int64(self):
        self.assertIsNone(
            z.validate_matrix(np.eye(3, dtype=np.int64))
        )

    def test_11_float32(self):
        self.assertIsNone(
            z.validate_matrix(np.eye(3, dtype=np.float32))
        )

    def test_12_float64(self):
        self.assertIsNone(
            z.validate_matrix(np.eye(3, dtype=np.float64))
        )

    def test_13_transposed(self):
        self.assertIsNone(
            z.validate_matrix(
                np.arange(12).reshape(3, 4).T
            )
        )

    def test_14_noncontiguous(self):

        matrix = np.arange(36).reshape(6, 6)[::2, ::2]

        self.assertFalse(matrix.flags.c_contiguous)
        self.assertIsNone(z.validate_matrix(matrix))

    def test_15_readonly(self):

        matrix = np.eye(3)
        matrix.flags.writeable = False

        self.assertIsNone(z.validate_matrix(matrix))

    def test_16_list(self):
        with self.assertRaises(TypeError):
            z.validate_matrix([[1, 2], [3, 4]])

    def test_17_tuple(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(((1, 2), (3, 4)))

    def test_18_none(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(None)

    def test_19_scalar(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array(5))

    def test_20_vector(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([1, 2, 3]))

    def test_21_three_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones((2, 2, 2)))

    def test_22_empty_rows(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((0, 3)))

    def test_23_empty_columns(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((3, 0)))

    def test_24_empty_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((0, 0)))

    def test_25_strings(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(np.array([["1", "2"]]))

    def test_26_objects(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(
                np.array([[1, 2]], dtype=object)
            )

    def test_27_complex(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(np.array([[1 + 2j]]))

    def test_28_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(
                np.array([[True, False]])
            )

    def test_29_nan(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([[np.nan]]))

    def test_30_positive_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([[np.inf]]))

    def test_31_negative_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([[-np.inf]]))

    def test_32_input_unchanged(self):

        matrix = np.arange(12).reshape(3, 4)
        original = matrix.copy()

        z.validate_matrix(matrix)

        np.testing.assert_array_equal(matrix, original)


# ============================================================
# 4. TESTY WALIDACJI MACIERZY KWADRATOWEJ
# ============================================================

class TestValidateSquareMatrix(unittest.TestCase):

    def test_01_identity(self):
        self.assertIsNone(
            z.validate_square_matrix(np.eye(5))
        )

    def test_02_diagonal(self):
        self.assertIsNone(
            z.validate_square_matrix(
                np.diag([1, 2, 3])
            )
        )

    def test_03_single_element(self):
        self.assertIsNone(
            z.validate_square_matrix(np.array([[7]]))
        )

    def test_04_zero_matrix(self):
        self.assertIsNone(
            z.validate_square_matrix(np.zeros((3, 3)))
        )

    def test_05_nonsymmetric(self):
        self.assertIsNone(
            z.validate_square_matrix(
                np.array([[1, 2], [3, 4]])
            )
        )

    def test_06_wide_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_square_matrix(np.ones((2, 3)))

    def test_07_tall_matrix(self):
        with self.assertRaises(ValueError):
            z.validate_square_matrix(np.ones((3, 2)))

    def test_08_vector(self):
        with self.assertRaises(ValueError):
            z.validate_square_matrix(np.ones(3))

    def test_09_empty(self):
        with self.assertRaises(ValueError):
            z.validate_square_matrix(np.empty((0, 0)))

    def test_10_list(self):
        with self.assertRaises(TypeError):
            z.validate_square_matrix([[1]])

    def test_11_nan(self):
        with self.assertRaises(ValueError):
            z.validate_square_matrix(
                np.array([[np.nan]])
            )

    def test_12_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_square_matrix(
                np.array([[np.inf]])
            )

    def test_13_complex(self):
        with self.assertRaises(TypeError):
            z.validate_square_matrix(
                np.array([[1 + 2j]])
            )

    def test_14_noncontiguous(self):

        matrix = np.arange(36).reshape(6, 6)[::2, ::2]

        self.assertIsNone(
            z.validate_square_matrix(matrix)
        )

    def test_15_input_unchanged(self):

        matrix = np.arange(25).reshape(5, 5)
        original = matrix.copy()

        z.validate_square_matrix(matrix)

        np.testing.assert_array_equal(matrix, original)


# ============================================================
# 5. TESTY MACIERZY IDENTYCZNOSCI
# ============================================================

class TestIdentityMatrix(unittest.TestCase):

    def test_01_default_identity(self):
        np.testing.assert_array_equal(
            z.create_identity_matrix(),
            z.EXPECTED_IDENTITY
        )

    def test_02_default_shape(self):
        self.assertEqual(
            z.create_identity_matrix().shape,
            (5, 5)
        )

    def test_03_default_dtype(self):
        self.assertEqual(
            z.create_identity_matrix().dtype,
            np.dtype(np.int64)
        )

    def test_04_size_one(self):
        np.testing.assert_array_equal(
            z.create_identity_matrix(1),
            [[1]]
        )

    def test_05_size_two(self):
        np.testing.assert_array_equal(
            z.create_identity_matrix(2),
            [[1, 0], [0, 1]]
        )

    def test_06_size_three(self):
        np.testing.assert_array_equal(
            z.create_identity_matrix(3),
            np.eye(3, dtype=np.int64)
        )

    def test_07_size_ten(self):
        self.assertEqual(
            z.create_identity_matrix(10).shape,
            (10, 10)
        )

    def test_08_numpy_integer(self):
        np.testing.assert_array_equal(
            z.create_identity_matrix(np.int64(4)),
            np.eye(4, dtype=np.int64)
        )

    def test_09_diagonal_ones(self):
        matrix = z.create_identity_matrix()

        np.testing.assert_array_equal(
            np.diag(matrix),
            np.ones(5, dtype=np.int64)
        )

    def test_10_off_diagonal_zeros(self):
        matrix = z.create_identity_matrix()

        mask = ~np.eye(5, dtype=bool)

        self.assertTrue(np.all(matrix[mask] == 0))

    def test_11_nonzero_count(self):
        self.assertEqual(
            np.count_nonzero(z.create_identity_matrix()),
            5
        )

    def test_12_zero_count(self):
        matrix = z.create_identity_matrix()

        self.assertEqual(
            matrix.size - np.count_nonzero(matrix),
            20
        )

    def test_13_sum(self):
        self.assertEqual(
            z.create_identity_matrix().sum(),
            5
        )

    def test_14_trace(self):
        self.assertEqual(
            np.trace(z.create_identity_matrix()),
            5
        )

    def test_15_determinant(self):
        self.assertAlmostEqual(
            np.linalg.det(z.create_identity_matrix()),
            1.0
        )

    def test_16_rank(self):
        self.assertEqual(
            np.linalg.matrix_rank(
                z.create_identity_matrix()
            ),
            5
        )

    def test_17_symmetric(self):
        matrix = z.create_identity_matrix()

        np.testing.assert_array_equal(
            matrix,
            matrix.T
        )

    def test_18_numpy_method(self):
        np.testing.assert_array_equal(
            z.create_identity_numpy(),
            z.EXPECTED_IDENTITY
        )

    def test_19_manual_method(self):
        np.testing.assert_array_equal(
            z.create_identity_manual(),
            z.EXPECTED_IDENTITY
        )

    def test_20_methods_equivalent(self):

        for size in (1, 2, 3, 5, 10, 20):
            with self.subTest(size=size):

                expected = np.eye(
                    size,
                    dtype=np.int64
                )

                for function in (
                    z.create_identity_matrix,
                    z.create_identity_numpy,
                    z.create_identity_manual
                ):
                    result = function(size)

                    np.testing.assert_array_equal(
                        result,
                        expected
                    )

                    self.assertEqual(
                        result.dtype,
                        np.dtype(np.int64)
                    )

    def test_21_independent_arrays(self):
        first = z.create_identity_matrix()
        second = z.create_identity_matrix()

        self.assertFalse(
            np.shares_memory(first, second)
        )

        first[0, 0] = 99

        self.assertEqual(second[0, 0], 1)

    def test_22_independent_methods(self):
        first = z.create_identity_matrix()
        second = z.create_identity_numpy()
        third = z.create_identity_manual()

        self.assertFalse(
            np.shares_memory(first, second)
        )

        self.assertFalse(
            np.shares_memory(first, third)
        )

        self.assertFalse(
            np.shares_memory(second, third)
        )

    def test_23_zero_size(self):
        with self.assertRaises(ValueError):
            z.create_identity_matrix(0)

    def test_24_negative_size(self):
        with self.assertRaises(ValueError):
            z.create_identity_matrix(-3)

    def test_25_float_size(self):
        with self.assertRaises(TypeError):
            z.create_identity_matrix(5.0)

    def test_26_boolean_size(self):
        with self.assertRaises(TypeError):
            z.create_identity_matrix(True)

    def test_27_invalid_sizes_all_methods(self):

        for function in (
            z.create_identity_matrix,
            z.create_identity_numpy,
            z.create_identity_manual
        ):
            for size, error in (
                (0, ValueError),
                (-1, ValueError),
                (2.5, TypeError),
                ("5", TypeError),
                (True, TypeError),
                (None, TypeError)
            ):
                with self.subTest(
                    method=function.__name__,
                    size=size
                ):
                    with self.assertRaises(error):
                        function(size)

    def test_28_identity_detection(self):
        self.assertTrue(
            z.is_identity_matrix(np.eye(5))
        )

    def test_29_nonidentity_diagonal(self):
        self.assertFalse(
            z.is_identity_matrix(
                np.diag([1, 2, 3])
            )
        )

    def test_30_nonidentity_zero(self):
        self.assertFalse(
            z.is_identity_matrix(
                np.zeros((3, 3))
            )
        )

    def test_31_nonidentity_off_diagonal(self):
        matrix = np.eye(3)
        matrix[0, 1] = 1

        self.assertFalse(
            z.is_identity_matrix(matrix)
        )

    def test_32_identity_single_element(self):
        self.assertTrue(
            z.is_identity_matrix(np.array([[1]]))
        )


# ============================================================
# 6. TESTY WARTOSCI DIAGONALNYCH
# ============================================================

class TestDiagonalValues(unittest.TestCase):

    def test_01_default_values(self):
        result = z.validate_diagonal_values(
            z.DIAGONAL_VALUES
        )

        np.testing.assert_array_equal(
            result,
            [1, 2, 3, 4, 5]
        )

    def test_02_list(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values([1, 2, 3]),
            [1, 2, 3]
        )

    def test_03_tuple(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values((1, 2, 3)),
            [1, 2, 3]
        )

    def test_04_numpy_array(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values(
                np.array([1, 2, 3])
            ),
            [1, 2, 3]
        )

    def test_05_single_value(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values([7]),
            [7]
        )

    def test_06_negative_values(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values([-1, -2, -3]),
            [-1, -2, -3]
        )

    def test_07_zero_values(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values([0, 0, 0]),
            [0, 0, 0]
        )

    def test_08_mixed_signs(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values([-3, 0, 5]),
            [-3, 0, 5]
        )

    def test_09_repeated_values(self):
        np.testing.assert_array_equal(
            z.validate_diagonal_values([2, 2, 2]),
            [2, 2, 2]
        )

    def test_10_empty_list(self):
        with self.assertRaises(ValueError):
            z.validate_diagonal_values([])

    def test_11_empty_array(self):
        with self.assertRaises(ValueError):
            z.validate_diagonal_values(np.array([]))

    def test_12_two_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_diagonal_values(
                np.array([[1, 2], [3, 4]])
            )

    def test_13_input_unchanged(self):
        values = np.array([1, 2, 3])
        original = values.copy()

        z.validate_diagonal_values(values)

        np.testing.assert_array_equal(
            values,
            original
        )

    def test_14_returns_array(self):
        self.assertIsInstance(
            z.validate_diagonal_values([1, 2, 3]),
            np.ndarray
        )


# ============================================================
# 7. TESTY MACIERZY DIAGONALNEJ
# ============================================================

class TestDiagonalMatrix(unittest.TestCase):

    def test_01_default_diagonal(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix(),
            z.EXPECTED_DIAGONAL
        )

    def test_02_default_shape(self):
        self.assertEqual(
            z.create_diagonal_matrix().shape,
            (5, 5)
        )

    def test_03_default_dtype(self):
        self.assertEqual(
            z.create_diagonal_matrix().dtype,
            np.dtype(np.int64)
        )

    def test_04_single_element(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix([7]),
            [[7]]
        )

    def test_05_two_elements(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix([2, 3]),
            [[2, 0], [0, 3]]
        )

    def test_06_negative_values(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix([-1, -2, -3]),
            np.diag([-1, -2, -3])
        )

    def test_07_zero_values(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix([0, 0, 0]),
            np.zeros((3, 3), dtype=np.int64)
        )

    def test_08_mixed_values(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix([-2, 0, 5]),
            np.diag([-2, 0, 5])
        )

    def test_09_repeated_values(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix([4, 4, 4]),
            4 * np.eye(3, dtype=np.int64)
        )

    def test_10_tuple_values(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix((2, 4, 6)),
            np.diag([2, 4, 6])
        )

    def test_11_numpy_values(self):
        np.testing.assert_array_equal(
            z.create_diagonal_matrix(
                np.array([2, 4, 6])
            ),
            np.diag([2, 4, 6])
        )

    def test_12_diagonal_values(self):
        np.testing.assert_array_equal(
            np.diag(z.create_diagonal_matrix()),
            [1, 2, 3, 4, 5]
        )

    def test_13_off_diagonal_zeros(self):
        matrix = z.create_diagonal_matrix()

        mask = ~np.eye(5, dtype=bool)

        self.assertTrue(np.all(matrix[mask] == 0))

    def test_14_nonzero_count(self):
        self.assertEqual(
            np.count_nonzero(
                z.create_diagonal_matrix()
            ),
            5
        )

    def test_15_zero_count(self):
        matrix = z.create_diagonal_matrix()

        self.assertEqual(
            matrix.size - np.count_nonzero(matrix),
            20
        )

    def test_16_sum(self):
        self.assertEqual(
            z.create_diagonal_matrix().sum(),
            15
        )

    def test_17_trace(self):
        self.assertEqual(
            np.trace(z.create_diagonal_matrix()),
            15
        )

    def test_18_determinant(self):
        self.assertAlmostEqual(
            np.linalg.det(
                z.create_diagonal_matrix()
            ),
            120.0
        )

    def test_19_rank(self):
        self.assertEqual(
            np.linalg.matrix_rank(
                z.create_diagonal_matrix()
            ),
            5
        )

    def test_20_symmetric(self):
        matrix = z.create_diagonal_matrix()

        np.testing.assert_array_equal(
            matrix,
            matrix.T
        )

    def test_21_numpy_method(self):
        np.testing.assert_array_equal(
            z.create_diagonal_numpy(),
            z.EXPECTED_DIAGONAL
        )

    def test_22_manual_method(self):
        np.testing.assert_array_equal(
            z.create_diagonal_manual(),
            z.EXPECTED_DIAGONAL
        )

    def test_23_methods_equivalent(self):

        for values in (
            [1],
            [1, 2],
            [1, 2, 3, 4, 5],
            [-3, 0, 5],
            [0, 0, 0],
            [7, 7, 7]
        ):
            with self.subTest(values=values):

                expected = np.diag(values)

                for function in (
                    z.create_diagonal_matrix,
                    z.create_diagonal_numpy,
                    z.create_diagonal_manual
                ):
                    np.testing.assert_array_equal(
                        function(values),
                        expected
                    )

    def test_24_independent_arrays(self):
        first = z.create_diagonal_matrix()
        second = z.create_diagonal_matrix()

        self.assertFalse(
            np.shares_memory(first, second)
        )

        first[0, 0] = 99

        self.assertEqual(second[0, 0], 1)

    def test_25_input_unchanged(self):
        values = np.array([1, 2, 3])
        original = values.copy()

        z.create_diagonal_matrix(values)

        np.testing.assert_array_equal(
            values,
            original
        )

    def test_26_empty_values(self):
        with self.assertRaises(ValueError):
            z.create_diagonal_matrix([])

    def test_27_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            z.create_diagonal_matrix(
                np.ones((2, 2))
            )

    def test_28_extract_default_diagonal(self):
        np.testing.assert_array_equal(
            z.extract_diagonal(
                z.create_diagonal_matrix()
            ),
            [1, 2, 3, 4, 5]
        )

    def test_29_extract_identity_diagonal(self):
        np.testing.assert_array_equal(
            z.extract_diagonal(np.eye(3)),
            [1, 1, 1]
        )

    def test_30_extract_general_diagonal(self):
        matrix = np.arange(1, 10).reshape(3, 3)

        np.testing.assert_array_equal(
            z.extract_diagonal(matrix),
            [1, 5, 9]
        )

    def test_31_detect_diagonal(self):
        self.assertTrue(
            z.is_diagonal_matrix(
                z.create_diagonal_matrix()
            )
        )

    def test_32_identity_is_diagonal(self):
        self.assertTrue(
            z.is_diagonal_matrix(np.eye(5))
        )

    def test_33_zero_matrix_is_diagonal(self):
        self.assertTrue(
            z.is_diagonal_matrix(
                np.zeros((3, 3))
            )
        )

    def test_34_negative_diagonal(self):
        self.assertTrue(
            z.is_diagonal_matrix(
                np.diag([-1, -2, -3])
            )
        )

    def test_35_detect_non_diagonal(self):
        self.assertFalse(
            z.is_diagonal_matrix(
                np.array([[1, 2], [0, 3]])
            )
        )

    def test_36_single_element_is_diagonal(self):
        self.assertTrue(
            z.is_diagonal_matrix(
                np.array([[7]])
            )
        )

    def test_37_singular_diagonal(self):
        matrix = z.create_diagonal_matrix(
            [1, 0, 3]
        )

        self.assertTrue(
            z.is_diagonal_matrix(matrix)
        )

        self.assertEqual(
            np.linalg.matrix_rank(matrix),
            2
        )

        self.assertAlmostEqual(
            np.linalg.det(matrix),
            0.0
        )

    def test_38_diagonal_squared(self):
        matrix = z.create_diagonal_matrix()

        np.testing.assert_array_equal(
            matrix @ matrix,
            np.diag([1, 4, 9, 16, 25])
        )


# ============================================================
# 8. TESTY MACIERZY TESTOWEJ A
# ============================================================

class TestCreateTestMatrix(unittest.TestCase):

    def test_01_values(self):
        np.testing.assert_array_equal(
            z.create_test_matrix(),
            z.EXPECTED_TEST_MATRIX
        )

    def test_02_shape(self):
        self.assertEqual(
            z.create_test_matrix().shape,
            (5, 5)
        )

    def test_03_dtype(self):
        self.assertEqual(
            z.create_test_matrix().dtype,
            np.dtype(np.int64)
        )

    def test_04_size(self):
        self.assertEqual(
            z.create_test_matrix().size,
            25
        )

    def test_05_sum(self):
        self.assertEqual(
            z.create_test_matrix().sum(),
            325
        )

    def test_06_trace(self):
        self.assertEqual(
            np.trace(z.create_test_matrix()),
            65
        )

    def test_07_rank(self):
        self.assertEqual(
            np.linalg.matrix_rank(
                z.create_test_matrix()
            ),
            2
        )

    def test_08_independence(self):
        first = z.create_test_matrix()
        second = z.create_test_matrix()

        self.assertFalse(
            np.shares_memory(first, second)
        )

        first[0, 0] = 999

        self.assertEqual(second[0, 0], 1)


# ============================================================
# 9. WALIDACJA MNOZENIA MACIERZY
# ============================================================

class TestValidateMultiplication(unittest.TestCase):

    def test_01_square(self):
        self.assertIsNone(
            z.validate_multiplication(
                np.eye(5),
                np.eye(5)
            )
        )

    def test_02_rectangular(self):
        self.assertIsNone(
            z.validate_multiplication(
                np.ones((2, 3)),
                np.ones((3, 4))
            )
        )

    def test_03_single_element(self):
        self.assertIsNone(
            z.validate_multiplication(
                np.array([[2]]),
                np.array([[3]])
            )
        )

    def test_04_row_column(self):
        self.assertIsNone(
            z.validate_multiplication(
                np.ones((1, 3)),
                np.ones((3, 1))
            )
        )

    def test_05_incompatible_shapes(self):
        with self.assertRaises(ValueError):
            z.validate_multiplication(
                np.ones((2, 3)),
                np.ones((2, 4))
            )

    def test_06_first_not_array(self):
        with self.assertRaises(TypeError):
            z.validate_multiplication(
                [[1, 2]],
                np.eye(2)
            )

    def test_07_second_not_array(self):
        with self.assertRaises(TypeError):
            z.validate_multiplication(
                np.eye(2),
                [[1, 2]]
            )

    def test_08_vector(self):
        with self.assertRaises(ValueError):
            z.validate_multiplication(
                np.array([1, 2]),
                np.eye(2)
            )

    def test_09_empty(self):
        with self.assertRaises(ValueError):
            z.validate_multiplication(
                np.empty((0, 2)),
                np.eye(2)
            )

    def test_10_nan(self):
        with self.assertRaises(ValueError):
            z.validate_multiplication(
                np.array([[np.nan]]),
                np.eye(1)
            )

    def test_11_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_multiplication(
                np.eye(1),
                np.array([[np.inf]])
            )

    def test_12_complex(self):
        with self.assertRaises(TypeError):
            z.validate_multiplication(
                np.array([[1 + 2j]]),
                np.eye(1)
            )


# ============================================================
# 10. TESTY TRZECH METOD MNOZENIA
# ============================================================

class TestMatrixMultiplication(unittest.TestCase):

    def setUp(self):
        self.A = z.create_test_matrix()
        self.I = z.create_identity_matrix()
        self.D = z.create_diagonal_matrix()

        self.methods = (
            z.multiply_matrices,
            z.multiply_numpy,
            z.multiply_manual
        )

    def assert_products(self, first, second, expected):
        for method in self.methods:
            with self.subTest(method=method.__name__):

                result = method(first, second)

                self.assertIsInstance(
                    result,
                    np.ndarray
                )

                np.testing.assert_array_equal(
                    result,
                    expected
                )

    def test_01_right_identity(self):
        self.assert_products(
            self.A, self.I, self.A
        )

    def test_02_left_identity(self):
        self.assert_products(
            self.I, self.A, self.A
        )

    def test_03_diagonal_right_identity(self):
        self.assert_products(
            self.D, self.I, self.D
        )

    def test_04_diagonal_left_identity(self):
        self.assert_products(
            self.I, self.D, self.D
        )

    def test_05_identity_squared(self):
        self.assert_products(
            self.I, self.I, self.I
        )

    def test_06_diagonal_squared(self):
        self.assert_products(
            self.D,
            self.D,
            np.diag([1, 4, 9, 16, 25])
        )

    def test_07_single_element(self):
        self.assert_products(
            np.array([[6]]),
            np.array([[7]]),
            [[42]]
        )

    def test_08_two_by_two(self):
        self.assert_products(
            np.array([[1, 2], [3, 4]]),
            np.array([[5, 6], [7, 8]]),
            [[19, 22], [43, 50]]
        )

    def test_09_rectangular(self):
        self.assert_products(
            np.array([[1, 2, 3], [4, 5, 6]]),
            np.array([[7, 8], [9, 10], [11, 12]]),
            [[58, 64], [139, 154]]
        )

    def test_10_row_column(self):
        self.assert_products(
            np.array([[1, 2, 3]]),
            np.array([[4], [5], [6]]),
            [[32]]
        )

    def test_11_column_row(self):
        self.assert_products(
            np.array([[1], [2], [3]]),
            np.array([[4, 5]]),
            [[4, 5], [8, 10], [12, 15]]
        )

    def test_12_zero_right(self):
        zero = np.zeros((5, 5), dtype=np.int64)

        self.assert_products(
            self.A, zero, zero
        )

    def test_13_zero_left(self):
        zero = np.zeros((5, 5), dtype=np.int64)

        self.assert_products(
            zero, self.A, zero
        )

    def test_14_negative_values(self):
        self.assert_products(
            np.array([[-1, 2], [3, -4]]),
            np.array([[2, 0], [0, -3]]),
            [[-2, -6], [6, 12]]
        )

    def test_15_float64(self):
        first = np.array([
            [0.1, 0.2],
            [0.3, 0.4]
        ])

        second = np.array([
            [0.5, 0.6],
            [0.7, 0.8]
        ])

        expected = np.array([
            [0.19, 0.22],
            [0.43, 0.50]
        ])

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_allclose(
                    method(first, second),
                    expected,
                    rtol=1e-12,
                    atol=1e-12
                )

    def test_16_float32(self):
        first = np.array(
            [[1.5, 2.5], [3.5, 4.5]],
            dtype=np.float32
        )

        second = np.eye(2, dtype=np.float32)

        for method in self.methods:
            with self.subTest(method=method.__name__):

                result = method(first, second)

                self.assertEqual(
                    result.dtype,
                    np.dtype(np.float32)
                )

                np.testing.assert_array_equal(
                    result,
                    first
                )

    def test_17_mixed_dtype(self):
        first = np.array(
            [[1, 2], [3, 4]],
            dtype=np.int32
        )

        second = np.eye(2, dtype=np.float64)

        for method in self.methods:
            with self.subTest(method=method.__name__):

                result = method(first, second)

                self.assertEqual(
                    result.dtype,
                    np.result_type(
                        first.dtype,
                        second.dtype
                    )
                )

                np.testing.assert_array_equal(
                    result,
                    first
                )

    def test_18_noncontiguous(self):
        first = np.arange(24).reshape(4, 6)[:, ::2]
        second = np.arange(6).reshape(3, 2)

        self.assert_products(
            first,
            second,
            np.matmul(first, second)
        )

    def test_19_transposed(self):
        self.assert_products(
            self.A.T,
            self.I,
            self.A.T
        )

    def test_20_readonly(self):
        self.A.setflags(write=False)
        self.I.setflags(write=False)

        self.assert_products(
            self.A, self.I, self.A
        )

    def test_21_inputs_unchanged(self):
        original_a = self.A.copy()
        original_d = self.D.copy()

        for method in self.methods:
            with self.subTest(method=method.__name__):

                method(self.A, self.D)

                np.testing.assert_array_equal(
                    self.A,
                    original_a
                )

                np.testing.assert_array_equal(
                    self.D,
                    original_d
                )

    def test_22_independent_result(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):

                result = method(self.A, self.I)

                self.assertFalse(
                    np.shares_memory(result, self.A)
                )

                self.assertFalse(
                    np.shares_memory(result, self.I)
                )

                result[0, 0] = 999

                self.assertEqual(self.A[0, 0], 1)
                self.assertEqual(self.I[0, 0], 1)

    def test_23_invalid_shapes(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(
                        np.ones((2, 3)),
                        np.ones((2, 4))
                    )

    def test_24_invalid_inputs(self):
        for method in self.methods:
            for first, second, error in (
                (None, np.eye(2), TypeError),
                (np.eye(2), None, TypeError),
                (
                    np.array([1, 2]),
                    np.eye(2),
                    ValueError
                ),
                (
                    np.array([[np.nan]]),
                    np.eye(1),
                    ValueError
                ),
                (
                    np.array([[True]]),
                    np.eye(1),
                    TypeError
                )
            ):
                with self.subTest(
                    method=method.__name__,
                    error=error.__name__
                ):
                    with self.assertRaises(error):
                        method(first, second)


# ============================================================
# 11. WLASCIWOSCI ALGEBRAICZNE
# ============================================================

class TestAlgebraicProperties(unittest.TestCase):

    def setUp(self):
        self.A = z.create_test_matrix()
        self.I = z.create_identity_matrix()
        self.D = z.create_diagonal_matrix()

        self.B = np.arange(
            25, 0, -1,
            dtype=np.int64
        ).reshape(5, 5)

        self.Z = np.zeros(
            (5, 5),
            dtype=np.int64
        )

        self.R = np.arange(
            1, 13,
            dtype=np.int64
        ).reshape(3, 4)

        self.methods = (
            z.multiply_matrices,
            z.multiply_numpy,
            z.multiply_manual
        )

    def test_01_right_identity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.A, self.I),
                self.A
            )

    def test_02_left_identity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.I, self.A),
                self.A
            )

    def test_03_diagonal_right_identity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.D, self.I),
                self.D
            )

    def test_04_diagonal_left_identity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.I, self.D),
                self.D
            )

    def test_05_identity_squared(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.I, self.I),
                self.I
            )

    def test_06_diagonal_squared(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.D, self.D),
                np.diag([1, 4, 9, 16, 25])
            )

    def test_07_zero_right(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.A, self.Z),
                self.Z
            )

    def test_08_zero_left(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.Z, self.A),
                self.Z
            )

    def test_09_associativity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(m(self.A, self.B), self.D),
                m(self.A, m(self.B, self.D))
            )

    def test_10_left_distributivity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.A, self.B + self.D),
                m(self.A, self.B) + m(self.A, self.D)
            )

    def test_11_right_distributivity(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.A + self.B, self.D),
                m(self.A, self.D) + m(self.B, self.D)
            )

    def test_12_noncommutativity(self):
        for m in self.methods:
            self.assertFalse(
                np.array_equal(
                    m(self.A, self.D),
                    m(self.D, self.A)
                )
            )

    def test_13_transpose_product(self):
        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.A, self.B).T,
                m(self.B.T, self.A.T)
            )

    def test_14_row_scaling(self):
        expected = (
            np.arange(1, 6)[:, None] * self.A
        )

        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.D, self.A),
                expected
            )

    def test_15_column_scaling(self):
        expected = (
            self.A * np.arange(1, 6)[None, :]
        )

        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.A, self.D),
                expected
            )

    def test_16_rectangular_right_identity(self):
        identity = np.eye(4, dtype=np.int64)

        for m in self.methods:
            np.testing.assert_array_equal(
                m(self.R, identity),
                self.R
            )

    def test_17_rectangular_left_identity(self):
        identity = np.eye(3, dtype=np.int64)

        for m in self.methods:
            np.testing.assert_array_equal(
                m(identity, self.R),
                self.R
            )


# ============================================================
# 12. TESTY ZESTAWU ILOCZYNOW
# ============================================================

class TestCreateProducts(unittest.TestCase):

    def setUp(self):
        self.I = z.create_identity_matrix()
        self.D = z.create_diagonal_matrix()
        self.A = z.create_test_matrix()

        self.products = z.create_products(
            self.I,
            self.D,
            self.A
        )

    def test_01_dictionary(self):
        self.assertIsInstance(
            self.products,
            dict
        )

    def test_02_keys(self):
        self.assertEqual(
            set(self.products),
            {
                "A @ I",
                "I @ A",
                "D @ I",
                "I @ D",
                "I @ I",
                "A @ D",
                "D @ A",
                "D @ D"
            }
        )

    def test_03_a_i(self):
        np.testing.assert_array_equal(
            self.products["A @ I"],
            self.A
        )

    def test_04_i_a(self):
        np.testing.assert_array_equal(
            self.products["I @ A"],
            self.A
        )

    def test_05_d_i(self):
        np.testing.assert_array_equal(
            self.products["D @ I"],
            self.D
        )

    def test_06_i_d(self):
        np.testing.assert_array_equal(
            self.products["I @ D"],
            self.D
        )

    def test_07_i_i(self):
        np.testing.assert_array_equal(
            self.products["I @ I"],
            self.I
        )

    def test_08_a_d(self):
        np.testing.assert_array_equal(
            self.products["A @ D"],
            self.A * np.arange(1, 6)
        )

    def test_09_d_a(self):
        np.testing.assert_array_equal(
            self.products["D @ A"],
            self.A * np.arange(1, 6)[:, None]
        )

    def test_10_d_d(self):
        np.testing.assert_array_equal(
            self.products["D @ D"],
            np.diag([1, 4, 9, 16, 25])
        )

    def test_11_shapes_and_dtypes(self):
        for name, result in self.products.items():
            with self.subTest(product=name):

                self.assertEqual(
                    result.shape,
                    (5, 5)
                )

                self.assertEqual(
                    result.dtype,
                    np.dtype(np.int64)
                )

    def test_12_independent_products(self):
        products = list(self.products.values())

        for index, first in enumerate(products):

            for source in (self.A, self.I, self.D):
                self.assertFalse(
                    np.shares_memory(first, source)
                )

            for second in products[index + 1:]:
                self.assertFalse(
                    np.shares_memory(first, second)
                )


# ============================================================
# 13. TESTY ANALIZY WLASCIWOSCI MACIERZY
# ============================================================

class TestMatrixInfo(unittest.TestCase):

    def setUp(self):
        self.identity = z.create_identity_matrix()
        self.diagonal = z.create_diagonal_matrix()
        self.matrix = z.create_test_matrix()

    def test_01_dictionary(self):
        self.assertIsInstance(
            z.matrix_info(self.identity),
            dict
        )

    def test_02_keys(self):
        expected = {
            "shape", "ndim", "size", "dtype",
            "nbytes", "nonzero", "zeros",
            "sum", "mean", "trace",
            "determinant", "rank", "symmetric",
            "diagonal", "identity", "invertible"
        }

        self.assertEqual(
            set(z.matrix_info(self.identity)),
            expected
        )

    def test_03_shape(self):
        for matrix in (
            self.identity,
            self.diagonal,
            self.matrix
        ):
            with self.subTest(matrix=matrix):
                self.assertEqual(
                    z.matrix_info(matrix)["shape"],
                    (5, 5)
                )

    def test_04_dimensions(self):
        self.assertEqual(
            z.matrix_info(self.identity)["ndim"],
            2
        )

    def test_05_size(self):
        self.assertEqual(
            z.matrix_info(self.identity)["size"],
            25
        )

    def test_06_dtype(self):
        self.assertEqual(
            z.matrix_info(self.identity)["dtype"],
            "int64"
        )

    def test_07_nbytes(self):
        self.assertEqual(
            z.matrix_info(self.identity)["nbytes"],
            200
        )

    def test_08_nonzero(self):
        for matrix, expected in (
            (self.identity, 5),
            (self.diagonal, 5),
            (self.matrix, 25)
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    z.matrix_info(matrix)["nonzero"],
                    expected
                )

    def test_09_zeros(self):
        for matrix, expected in (
            (self.identity, 20),
            (self.diagonal, 20),
            (self.matrix, 0)
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    z.matrix_info(matrix)["zeros"],
                    expected
                )

    def test_10_sum(self):
        for matrix, expected in (
            (self.identity, 5),
            (self.diagonal, 15),
            (self.matrix, 325)
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    z.matrix_info(matrix)["sum"],
                    expected
                )

    def test_11_mean(self):
        for matrix, expected in (
            (self.identity, 0.2),
            (self.diagonal, 0.6),
            (self.matrix, 13.0)
        ):
            with self.subTest(expected=expected):
                self.assertAlmostEqual(
                    z.matrix_info(matrix)["mean"],
                    expected
                )

    def test_12_trace(self):
        for matrix, expected in (
            (self.identity, 5),
            (self.diagonal, 15),
            (self.matrix, 65)
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    z.matrix_info(matrix)["trace"],
                    expected
                )

    def test_13_determinant(self):
        for matrix, expected in (
            (self.identity, 1),
            (self.diagonal, 120),
            (self.matrix, 0)
        ):
            with self.subTest(expected=expected):
                self.assertAlmostEqual(
                    z.matrix_info(matrix)["determinant"],
                    expected,
                    places=9
                )

    def test_14_rank(self):
        for matrix, expected in (
            (self.identity, 5),
            (self.diagonal, 5),
            (self.matrix, 2)
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    z.matrix_info(matrix)["rank"],
                    expected
                )

    def test_15_symmetry(self):
        self.assertTrue(
            z.matrix_info(self.identity)["symmetric"]
        )
        self.assertTrue(
            z.matrix_info(self.diagonal)["symmetric"]
        )
        self.assertFalse(
            z.matrix_info(self.matrix)["symmetric"]
        )

    def test_16_diagonal_property(self):
        self.assertTrue(
            z.matrix_info(self.identity)["diagonal"]
        )
        self.assertTrue(
            z.matrix_info(self.diagonal)["diagonal"]
        )
        self.assertFalse(
            z.matrix_info(self.matrix)["diagonal"]
        )

    def test_17_identity_property(self):
        self.assertTrue(
            z.matrix_info(self.identity)["identity"]
        )
        self.assertFalse(
            z.matrix_info(self.diagonal)["identity"]
        )
        self.assertFalse(
            z.matrix_info(self.matrix)["identity"]
        )

    def test_18_invertibility(self):
        self.assertTrue(
            z.matrix_info(self.identity)["invertible"]
        )
        self.assertTrue(
            z.matrix_info(self.diagonal)["invertible"]
        )
        self.assertFalse(
            z.matrix_info(self.matrix)["invertible"]
        )

    def test_19_invalid_matrices(self):
        cases = (
            (np.ones((2, 3)), ValueError),
            (np.array([]), ValueError),
            (np.array([[np.nan]]), ValueError),
            (np.array([[np.inf]]), ValueError),
            (np.array([[1 + 2j]]), TypeError),
            ([[1, 0], [0, 1]], TypeError)
        )

        for matrix, error in cases:
            with self.subTest(matrix=matrix):
                with self.assertRaises(error):
                    z.matrix_info(matrix)

    def test_20_input_unchanged(self):
        for matrix in (
            self.identity,
            self.diagonal,
            self.matrix
        ):
            original = matrix.copy()

            z.matrix_info(matrix)

            np.testing.assert_array_equal(
                matrix,
                original
            )


# ============================================================
# 14. TESTY WERYFIKACJI WYNIKOW
# ============================================================

class TestVerification(unittest.TestCase):

    def setUp(self):
        self.I = z.create_identity_matrix()
        self.D = z.create_diagonal_matrix()
        self.A = z.create_test_matrix()

        self.products = z.create_products(
            self.I, self.D, self.A
        )

    def verify(self):
        return z.verify_results(
            self.I,
            self.D,
            self.A,
            self.products
        )

    def test_01_dictionary(self):
        self.assertIsInstance(self.verify(), dict)

    def test_02_number_of_checks(self):
        self.assertEqual(len(self.verify()), 40)

    def test_03_all_checks_pass(self):
        self.assertTrue(all(self.verify().values()))

    def test_04_native_boolean_results(self):
        for name, result in self.verify().items():
            with self.subTest(check=name):
                self.assertIs(type(result), bool)

    def test_05_modified_identity(self):
        self.I[0, 0] = 2

        results = self.verify()

        self.assertFalse(results["Wartosci macierzy I"])
        self.assertFalse(results["Identycznosc I"])

    def test_06_modified_diagonal(self):
        self.D[0, 0] = 99

        results = self.verify()

        self.assertFalse(results["Wartosci macierzy D"])
        self.assertFalse(results["Slad D"])

    def test_07_modified_test_matrix(self):
        self.A[0, 0] = 99

        results = self.verify()

        self.assertFalse(results["Wartosci macierzy A"])
        self.assertFalse(results["Slad A"])

    def test_08_missing_product(self):
        del self.products["A @ I"]

        results = self.verify()

        self.assertFalse(results["Kompletnosc iloczynow"])
        self.assertFalse(results["Iloczyn A @ I"])

    def test_09_extra_product(self):
        self.products["EXTRA"] = self.I.copy()

        self.assertFalse(
            self.verify()["Kompletnosc iloczynow"]
        )

    def test_10_incorrect_products(self):
        for name in tuple(self.products):
            with self.subTest(product=name):
                original = self.products[name].copy()

                try:
                    self.products[name][0, 0] += 1

                    self.assertFalse(
                        self.verify()[f"Iloczyn {name}"]
                    )
                finally:
                    self.products[name] = original

    def test_11_non_diagonal_product(self):
        self.products["D @ D"][0, 1] = 99

        results = self.verify()

        self.assertFalse(results["Iloczyn D @ D"])
        self.assertFalse(results["Diagonalnosc D @ D"])

    def test_12_inputs_unchanged(self):
        matrices = (self.I, self.D, self.A)
        originals = [matrix.copy() for matrix in matrices]

        products_before = {
            name: value.copy()
            for name, value in self.products.items()
        }

        self.verify()

        for matrix, original in zip(matrices, originals):
            np.testing.assert_array_equal(matrix, original)

        self.assertEqual(
            set(self.products),
            set(products_before)
        )

        for name, original in products_before.items():
            np.testing.assert_array_equal(
                self.products[name],
                original
            )


# ============================================================
# 15. TESTY PREZENTACJI WYNIKOW
# ============================================================

class TestPresentation(unittest.TestCase):

    def setUp(self):
        self.I = z.create_identity_matrix()
        self.D = z.create_diagonal_matrix()
        self.A = z.create_test_matrix()

        self.products = z.create_products(
            self.I, self.D, self.A
        )

    def capture(self, function, *args):
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            result = function(*args)

        return result, buffer.getvalue()

    def test_01_print_header(self):
        result, output = self.capture(z.print_header)

        self.assertIsNone(result)
        self.assertIn("LEARNIT - DATA SCIENTIST", output)
        self.assertIn("LEKCJA 15 - ZADANIE 5", output)

    def test_02_print_matrix_name(self):
        result, output = self.capture(
            z.print_matrix,
            "MACIERZ TESTOWA",
            self.A
        )

        self.assertIsNone(result)
        self.assertIn("MACIERZ TESTOWA", output)

    def test_03_print_matrix_parameters(self):
        _, output = self.capture(
            z.print_matrix,
            "MACIERZ I",
            self.I
        )

        self.assertIn("Ksztalt: (5, 5)", output)
        self.assertIn("Typ danych: int64", output)
        self.assertIn("Liczba elementow: 25", output)

    def test_04_print_matrix_values(self):
        _, output = self.capture(
            z.print_matrix,
            "MACIERZ D",
            self.D
        )

        self.assertIn(str(self.D), output)

    def test_05_properties_table(self):
        result, output = self.capture(
            z.print_properties_table,
            self.I,
            self.D,
            self.A
        )

        self.assertIsNone(result)

        self.assertIn(
            "POROWNANIE WLASCIWOSCI MACIERZY",
            output
        )

        self.assertIn("TAK", output)
        self.assertIn("NIE", output)

    def test_06_print_products(self):
        result, output = self.capture(
            z.print_products,
            self.products
        )

        self.assertIsNone(result)

        self.assertIn(
            "WYNIKI MNOZENIA MACIERZY",
            output
        )

        for name in self.products:
            with self.subTest(product=name):
                self.assertIn(name, output)

    def test_07_verification_pass(self):
        result, output = self.capture(
            z.print_verification,
            {"Kontrola A": True, "Kontrola B": True}
        )

        self.assertIs(result, True)
        self.assertIn("2/2", output)
        self.assertIn("STATUS KONCOWY: PASS", output)

    def test_08_verification_fail(self):
        result, output = self.capture(
            z.print_verification,
            {"Kontrola A": True, "Kontrola B": False}
        )

        self.assertIs(result, False)
        self.assertIn("1/2", output)
        self.assertIn("STATUS KONCOWY: FAIL", output)

    def test_09_empty_verification(self):
        result, output = self.capture(
            z.print_verification,
            {}
        )

        self.assertIs(result, False)
        self.assertIn("0/0", output)
        self.assertIn("STATUS KONCOWY: FAIL", output)

    def test_10_conclusions(self):
        result, output = self.capture(
            z.print_conclusions
        )

        self.assertIsNone(result)

        for fragment in (
            "WNIOSKI",
            "A @ I = I @ A = A.",
            "D @ I = I @ D = D.",
            "A @ D skaluje kolumny",
            "D @ A skaluje wiersze"
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, output)


# ============================================================
# 16. TESTY INTEGRACYJNE I FUNKCJI MAIN
# ============================================================

class TestMain(unittest.TestCase):

    def capture_main(self):
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            result = z.main()

        return result, buffer.getvalue()

    def run_program(self, strict=False):
        from pathlib import Path

        command = [sys.executable]

        if strict:
            command.extend(["-W", "error"])

        command.append(str(Path(z.__file__).resolve()))

        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30
        )

    def test_01_main_returns_zero(self):
        result, _ = self.capture_main()

        self.assertEqual(result, 0)

    def test_02_main_all_checks_pass(self):
        _, output = self.capture_main()

        self.assertIn("40/40", output)
        self.assertIn("STATUS KONCOWY: PASS", output)

    def test_03_main_displays_matrices(self):
        _, output = self.capture_main()

        for name in (
            "MACIERZ IDENTYCZNOSCI I",
            "MACIERZ DIAGONALNA D",
            "MACIERZ TESTOWA A"
        ):
            with self.subTest(matrix=name):
                self.assertIn(name, output)

    def test_04_main_displays_sections(self):
        _, output = self.capture_main()

        for section in (
            "POROWNANIE WLASCIWOSCI MACIERZY",
            "WYNIKI MNOZENIA MACIERZY",
            "WERYFIKACJA KONCOWA",
            "WNIOSKI"
        ):
            with self.subTest(section=section):
                self.assertIn(section, output)

    def test_05_main_failed_verification(self):
        with patch.object(
            z,
            "verify_results",
            return_value={"Kontrola testowa": False}
        ):
            result, output = self.capture_main()

        self.assertEqual(result, 1)
        self.assertIn("STATUS KONCOWY: FAIL", output)

    def test_06_main_empty_verification(self):
        with patch.object(
            z,
            "verify_results",
            return_value={}
        ):
            result, output = self.capture_main()

        self.assertEqual(result, 1)
        self.assertIn("STATUS KONCOWY: FAIL", output)

    def test_07_subprocess_exit_code(self):
        process = self.run_program()

        self.assertEqual(process.returncode, 0)

    def test_08_subprocess_stderr(self):
        process = self.run_program()

        self.assertEqual(process.stderr, "")

    def test_09_subprocess_strict(self):
        process = self.run_program(strict=True)

        self.assertEqual(process.returncode, 0)
        self.assertEqual(process.stderr, "")
        self.assertIn("40/40", process.stdout)
        self.assertIn(
            "STATUS KONCOWY: PASS",
            process.stdout
        )

    def test_10_repeatable_output(self):
        first_result, first_output = self.capture_main()
        second_result, second_output = self.capture_main()

        self.assertEqual(first_result, 0)
        self.assertEqual(second_result, 0)
        self.assertEqual(first_output, second_output)


# ============================================================
# 17. URUCHOMIENIE TESTOW
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
