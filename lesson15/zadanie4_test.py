"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS
Zadanie 4 - Transpozycja i reshape

Testy jednostkowe programu zadanie4.py.

Uruchomienie:
    python -m unittest -v zadanie4_test
    python -W error -m unittest -v zadanie4_test
"""

from __future__ import annotations

import io
import unittest

from contextlib import redirect_stdout

import numpy as np

import zadanie4 as z


# ============================================================
# 1. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 4)

    def test_task_title(self):
        self.assertEqual(z.TASK_TITLE, "Transpozycja i reshape")

    def test_original_shape(self):
        self.assertEqual(z.ORIGINAL_SHAPE, (3, 4))

    def test_transposed_shape(self):
        self.assertEqual(z.TRANSPOSED_SHAPE, (4, 3))

    def test_reshape_2x6(self):
        self.assertEqual(z.RESHAPE_2X6, (2, 6))

    def test_reshape_6x2(self):
        self.assertEqual(z.RESHAPE_6X2, (6, 2))

    def test_expected_size(self):
        self.assertEqual(z.EXPECTED_SIZE, 12)

    def test_expected_sum(self):
        self.assertEqual(z.EXPECTED_SUM, 78)

    def test_expected_values(self):
        self.assertEqual(
            z.EXPECTED_VALUES,
            tuple(range(1, 13))
        )


# ============================================================
# 2. TESTY TWORZENIA MACIERZY
# ============================================================

class TestCreateMatrix(unittest.TestCase):

    def setUp(self):
        self.matrix = z.create_matrix()

    def test_ndarray(self):
        self.assertIsInstance(self.matrix, np.ndarray)

    def test_shape(self):
        self.assertEqual(self.matrix.shape, (3, 4))

    def test_ndim(self):
        self.assertEqual(self.matrix.ndim, 2)

    def test_size(self):
        self.assertEqual(self.matrix.size, 12)

    def test_dtype(self):
        self.assertEqual(self.matrix.dtype, np.dtype(np.int64))

    def test_exact_values(self):
        expected = np.array([
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [9, 10, 11, 12],
        ])

        np.testing.assert_array_equal(
            self.matrix,
            expected
        )

    def test_flattened_values(self):
        np.testing.assert_array_equal(
            self.matrix.ravel(),
            np.arange(1, 13)
        )

    def test_sum(self):
        self.assertEqual(self.matrix.sum(), 78)

    def test_mean(self):
        self.assertAlmostEqual(self.matrix.mean(), 6.5)

    def test_minimum(self):
        self.assertEqual(self.matrix.min(), 1)

    def test_maximum(self):
        self.assertEqual(self.matrix.max(), 12)

    def test_nbytes(self):
        self.assertEqual(self.matrix.nbytes, 96)

    def test_strides(self):
        self.assertEqual(self.matrix.strides, (32, 8))

    def test_c_contiguous(self):
        self.assertTrue(self.matrix.flags.c_contiguous)

    def test_f_contiguous(self):
        self.assertFalse(self.matrix.flags.f_contiguous)

    def test_independent_calls(self):
        second = z.create_matrix()

        self.assertFalse(
            np.shares_memory(self.matrix, second)
        )

    def test_modification_isolation(self):
        second = z.create_matrix()

        self.matrix[0, 0] = 999

        self.assertEqual(second[0, 0], 1)

    def test_repeatability(self):
        np.testing.assert_array_equal(
            self.matrix,
            z.create_matrix()
        )


# ============================================================
# 3. TESTY WALIDACJI MACIERZY
# ============================================================

class TestValidateMatrix(unittest.TestCase):

    def test_valid_original(self):
        z.validate_matrix(z.create_matrix())

    def test_valid_transposed(self):
        z.validate_matrix(z.create_matrix().T)

    def test_valid_single_element(self):
        z.validate_matrix(np.array([[1]]))

    def test_valid_single_row(self):
        z.validate_matrix(np.arange(12).reshape(1, 12))

    def test_valid_single_column(self):
        z.validate_matrix(np.arange(12).reshape(12, 1))

    def test_valid_negative_values(self):
        z.validate_matrix(-z.create_matrix())

    def test_valid_zero_matrix(self):
        z.validate_matrix(np.zeros((3, 4)))

    def test_valid_float_values(self):
        z.validate_matrix(z.create_matrix() / 3)

    def test_valid_numeric_dtypes(self):
        dtypes = [
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint32,
            np.uint64,
            np.float32,
            np.float64,
        ]

        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                z.validate_matrix(
                    z.create_matrix().astype(dtype)
                )

    def test_valid_non_contiguous(self):
        matrix = np.arange(24).reshape(3, 8)[:, ::2]

        z.validate_matrix(matrix)

    def test_valid_fortran_order(self):
        matrix = np.asfortranarray(z.create_matrix())

        z.validate_matrix(matrix)

    def test_valid_read_only(self):
        matrix = z.create_matrix()
        matrix.flags.writeable = False

        z.validate_matrix(matrix)

    def test_list_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix([[1, 2]])

    def test_tuple_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(((1, 2),))

    def test_none_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(None)

    def test_number_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(12)

    def test_string_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix("matrix")

    def test_zero_dimensional_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array(1))

    def test_one_dimensional_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.arange(12))

    def test_three_dimensional_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.ones((2, 2, 3)))

    def test_empty_matrix_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((0, 0)))

    def test_empty_rows_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((0, 4)))

    def test_empty_columns_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.empty((3, 0)))

    def test_bool_dtype_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(np.array([[True]]))

    def test_string_dtype_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(np.array([["a"]]))

    def test_object_dtype_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(
                np.array([[1]], dtype=object)
            )

    def test_complex_dtype_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_matrix(np.array([[1 + 2j]]))

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([[np.nan]]))

    def test_positive_infinity_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([[np.inf]]))

    def test_negative_infinity_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_matrix(np.array([[-np.inf]]))

    def test_validation_does_not_modify_matrix(self):
        matrix = z.create_matrix()
        original = matrix.copy()

        z.validate_matrix(matrix)

        np.testing.assert_array_equal(
            matrix,
            original
        )


# ============================================================
# 4. TESTY WALIDACJI KSZTALTU
# ============================================================

class TestValidateShape(unittest.TestCase):

    def test_original_shape(self):
        z.validate_shape((3, 4), 12)

    def test_transposed_shape(self):
        z.validate_shape((4, 3), 12)

    def test_reshape_2x6(self):
        z.validate_shape((2, 6), 12)

    def test_reshape_6x2(self):
        z.validate_shape((6, 2), 12)

    def test_single_row(self):
        z.validate_shape((1, 12), 12)

    def test_single_column(self):
        z.validate_shape((12, 1), 12)

    def test_single_element(self):
        z.validate_shape((1, 1), 1)

    def test_square_shape(self):
        z.validate_shape((5, 5), 25)

    def test_numpy_integer_dimensions(self):
        z.validate_shape(
            (np.int64(3), np.int64(4)),
            12
        )

    def test_numpy_integer_size(self):
        z.validate_shape((3, 4), np.int64(12))

    def test_list_shape_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape([3, 4], 12)

    def test_none_shape_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape(None, 12)

    def test_string_shape_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape("3x4", 12)

    def test_integer_shape_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape(12, 12)

    def test_empty_shape_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((), 12)

    def test_one_dimension_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((12,), 12)

    def test_three_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((2, 2, 3), 12)

    def test_zero_dimension_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((0, 4), 12)

    def test_negative_dimension_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((-3, 4), 12)

    def test_automatic_dimension_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((-1, 4), 12)

    def test_float_dimension_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((3.0, 4), 12)

    def test_string_dimension_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape(("3", 4), 12)

    def test_bool_dimension_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((True, 12), 12)

    def test_numpy_bool_dimension_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((np.bool_(True), 12), 12)

    def test_too_small_shape_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((2, 5), 12)

    def test_too_large_shape_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((4, 4), 12)

    def test_zero_size_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((3, 4), 0)

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_shape((3, 4), -12)

    def test_float_size_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((3, 4), 12.0)

    def test_string_size_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((3, 4), "12")

    def test_bool_size_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((1, 1), True)

    def test_none_size_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_shape((3, 4), None)

    def test_large_dimensions_without_overflow(self):
        with self.assertRaises(ValueError):
            z.validate_shape(
                (np.int64(2**62), np.int64(4)),
                12
            )


# ============================================================
# 5. TESTY INFORMACJI O MACIERZY
# ============================================================

class TestMatrixInfo(unittest.TestCase):

    def setUp(self):
        self.matrix = z.create_matrix()
        self.info = z.matrix_info(self.matrix)

    def test_dictionary(self):
        self.assertIsInstance(self.info, dict)

    def test_number_of_fields(self):
        self.assertEqual(len(self.info), 12)

    def test_expected_keys(self):
        expected = {
            "shape",
            "ndim",
            "size",
            "dtype",
            "rows",
            "columns",
            "itemsize",
            "nbytes",
            "strides",
            "c_contiguous",
            "f_contiguous",
            "writeable",
        }

        self.assertEqual(set(self.info), expected)

    def test_shape(self):
        self.assertEqual(self.info["shape"], (3, 4))

    def test_ndim(self):
        self.assertEqual(self.info["ndim"], 2)

    def test_size(self):
        self.assertEqual(self.info["size"], 12)

    def test_dtype(self):
        self.assertEqual(self.info["dtype"], "int64")

    def test_rows(self):
        self.assertEqual(self.info["rows"], 3)

    def test_columns(self):
        self.assertEqual(self.info["columns"], 4)

    def test_itemsize(self):
        self.assertEqual(self.info["itemsize"], 8)

    def test_nbytes(self):
        self.assertEqual(self.info["nbytes"], 96)

    def test_strides(self):
        self.assertEqual(self.info["strides"], (32, 8))

    def test_c_contiguous(self):
        self.assertIs(self.info["c_contiguous"], True)

    def test_f_contiguous(self):
        self.assertIs(self.info["f_contiguous"], False)

    def test_writeable(self):
        self.assertIs(self.info["writeable"], True)

    def test_transposed_shape(self):
        info = z.matrix_info(self.matrix.T)

        self.assertEqual(info["shape"], (4, 3))

    def test_transposed_strides(self):
        info = z.matrix_info(self.matrix.T)

        self.assertEqual(info["strides"], (8, 32))

    def test_transposed_contiguity(self):
        info = z.matrix_info(self.matrix.T)

        self.assertIs(info["c_contiguous"], False)
        self.assertIs(info["f_contiguous"], True)

    def test_transposed_nbytes(self):
        info = z.matrix_info(self.matrix.T)

        self.assertEqual(info["nbytes"], 96)

    def test_read_only_matrix(self):
        self.matrix.flags.writeable = False

        info = z.matrix_info(self.matrix)

        self.assertIs(info["writeable"], False)

    def test_float32_matrix(self):
        matrix = self.matrix.astype(np.float32)
        info = z.matrix_info(matrix)

        self.assertEqual(info["dtype"], "float32")
        self.assertEqual(info["itemsize"], 4)
        self.assertEqual(info["nbytes"], 48)

    def test_non_contiguous_matrix(self):
        matrix = self.matrix[:, ::2]
        info = z.matrix_info(matrix)

        self.assertEqual(info["shape"], (3, 2))
        self.assertEqual(info["strides"], (32, 16))
        self.assertIs(info["c_contiguous"], False)
        self.assertIs(info["f_contiguous"], False)

    def test_repeatability(self):
        self.assertEqual(
            self.info,
            z.matrix_info(self.matrix)
        )

    def test_no_modification(self):
        original = self.matrix.copy()

        z.matrix_info(self.matrix)

        np.testing.assert_array_equal(
            self.matrix,
            original
        )

    def test_invalid_matrix_rejected(self):
        with self.assertRaises(TypeError):
            z.matrix_info([[1, 2]])

    def test_empty_matrix_rejected(self):
        with self.assertRaises(ValueError):
            z.matrix_info(np.empty((0, 4)))


# ============================================================
# 6. TESTY TRANSPOZYCJI
# ============================================================

class TestTranspose(unittest.TestCase):

    def setUp(self):
        self.matrix = z.create_matrix()

        self.expected = np.array([
            [1, 5, 9],
            [2, 6, 10],
            [3, 7, 11],
            [4, 8, 12],
        ])

        self.methods = (
            z.transpose_matrix,
            z.transpose_numpy,
            z.transpose_manual,
        )

    def test_transpose_matrix_values(self):
        np.testing.assert_array_equal(
            z.transpose_matrix(self.matrix),
            self.expected
        )

    def test_transpose_numpy_values(self):
        np.testing.assert_array_equal(
            z.transpose_numpy(self.matrix),
            self.expected
        )

    def test_transpose_manual_values(self):
        np.testing.assert_array_equal(
            z.transpose_manual(self.matrix),
            self.expected
        )

    def test_all_methods_shape(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(self.matrix).shape,
                    (4, 3)
                )

    def test_all_methods_ndarray(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertIsInstance(
                    method(self.matrix),
                    np.ndarray
                )

    def test_all_methods_ndim(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(self.matrix).ndim,
                    2
                )

    def test_all_methods_size(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(self.matrix).size,
                    12
                )

    def test_all_methods_dtype(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(self.matrix).dtype,
                    self.matrix.dtype
                )

    def test_all_methods_sum(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(self.matrix).sum(),
                    78
                )

    def test_all_methods_mean(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(self.matrix).mean(),
                    6.5
                )

    def test_all_methods_nbytes(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(self.matrix).nbytes,
                    96
                )

    def test_methods_agree(self):
        first = z.transpose_matrix(self.matrix)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(self.matrix),
                    first
                )

    def test_double_transpose(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(method(self.matrix)),
                    self.matrix
                )

    def test_index_mapping(self):
        for method in self.methods:
            result = method(self.matrix)

            for i in range(self.matrix.shape[0]):
                for j in range(self.matrix.shape[1]):
                    with self.subTest(
                        method=method.__name__,
                        row=i,
                        column=j
                    ):
                        self.assertEqual(
                            self.matrix[i, j],
                            result[j, i]
                        )

    def test_square_matrix(self):
        matrix = np.arange(1, 10).reshape(3, 3)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix.T
                )

    def test_identity_matrix(self):
        matrix = np.eye(4)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix
                )

    def test_single_element(self):
        matrix = np.array([[42]])

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix
                )

    def test_single_row(self):
        matrix = np.arange(12).reshape(1, 12)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(matrix).shape,
                    (12, 1)
                )

    def test_single_column(self):
        matrix = np.arange(12).reshape(12, 1)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(
                    method(matrix).shape,
                    (1, 12)
                )

    def test_negative_values(self):
        matrix = -self.matrix

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix.T
                )

    def test_float_values(self):
        matrix = self.matrix.astype(np.float64) / 3

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix.T
                )

    def test_zero_matrix(self):
        matrix = np.zeros((3, 4))

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    np.zeros((4, 3))
                )

    def test_non_contiguous_matrix(self):
        matrix = np.arange(24).reshape(3, 8)[:, ::2]

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix.T
                )

    def test_reversed_matrix(self):
        matrix = self.matrix[::-1, ::-1]

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix.T
                )

    def test_fortran_order_matrix(self):
        matrix = np.asfortranarray(self.matrix)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(matrix),
                    matrix.T
                )

    def test_read_only_matrix(self):
        self.matrix.flags.writeable = False

        for method in self.methods:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(
                    method(self.matrix),
                    self.expected
                )

    def test_input_not_modified(self):
        original = self.matrix.copy()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                method(self.matrix)

                np.testing.assert_array_equal(
                    self.matrix,
                    original
                )

    def test_list_rejected(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(TypeError):
                    method([[1, 2]])

    def test_one_dimensional_rejected(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(np.arange(12))

    def test_empty_matrix_rejected(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(np.empty((0, 4)))

    def test_nan_rejected(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(np.array([[np.nan]]))

    def test_complex_matrix_rejected(self):
        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(TypeError):
                    method(np.array([[1 + 2j]]))


# ============================================================
# 7. TESTY RESHAPE
# ============================================================

class TestReshape(unittest.TestCase):

    def setUp(self):
        self.matrix = z.create_matrix()

        self.methods = (
            z.reshape_matrix,
            z.reshape_numpy,
            z.reshape_manual,
        )

    def test_reshape_matrix_2x6(self):
        np.testing.assert_array_equal(
            z.reshape_matrix(self.matrix, (2, 6)),
            z.EXPECTED_RESHAPE_2X6
        )

    def test_reshape_matrix_6x2(self):
        np.testing.assert_array_equal(
            z.reshape_matrix(self.matrix, (6, 2)),
            z.EXPECTED_RESHAPE_6X2
        )

    def test_reshape_numpy_2x6(self):
        np.testing.assert_array_equal(
            z.reshape_numpy(self.matrix, (2, 6)),
            z.EXPECTED_RESHAPE_2X6
        )

    def test_reshape_numpy_6x2(self):
        np.testing.assert_array_equal(
            z.reshape_numpy(self.matrix, (6, 2)),
            z.EXPECTED_RESHAPE_6X2
        )

    def test_reshape_manual_2x6(self):
        np.testing.assert_array_equal(
            z.reshape_manual(self.matrix, (2, 6)),
            z.EXPECTED_RESHAPE_2X6
        )

    def test_reshape_manual_6x2(self):
        np.testing.assert_array_equal(
            z.reshape_manual(self.matrix, (6, 2)),
            z.EXPECTED_RESHAPE_6X2
        )

    def test_all_valid_shapes(self):
        shapes = (
            (1, 12), (2, 6), (3, 4),
            (4, 3), (6, 2), (12, 1)
        )

        for method in self.methods:
            for shape in shapes:
                with self.subTest(
                    method=method.__name__,
                    shape=shape
                ):
                    self.assertEqual(
                        method(self.matrix, shape).shape,
                        shape
                    )

    def test_ndarray(self):
        for method in self.methods:
            self.assertIsInstance(
                method(self.matrix, (2, 6)),
                np.ndarray
            )

    def test_ndim(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (2, 6)).ndim,
                2
            )

    def test_size_preserved(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (2, 6)).size,
                12
            )

    def test_dtype_preserved(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (2, 6)).dtype,
                self.matrix.dtype
            )

    def test_sum_preserved(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (6, 2)).sum(),
                78
            )

    def test_mean_preserved(self):
        for method in self.methods:
            self.assertAlmostEqual(
                method(self.matrix, (6, 2)).mean(),
                6.5
            )

    def test_minimum_preserved(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (2, 6)).min(),
                1
            )

    def test_maximum_preserved(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (2, 6)).max(),
                12
            )

    def test_nbytes_preserved(self):
        for method in self.methods:
            self.assertEqual(
                method(self.matrix, (2, 6)).nbytes,
                96
            )

    def test_flattened_order_preserved(self):
        for method in self.methods:
            np.testing.assert_array_equal(
                method(self.matrix, (6, 2)).ravel(),
                np.arange(1, 13)
            )

    def test_methods_agree(self):
        for shape in ((2, 6), (6, 2)):
            expected = self.matrix.reshape(shape)

            for method in self.methods:
                np.testing.assert_array_equal(
                    method(self.matrix, shape),
                    expected
                )

    def test_round_trip(self):
        for method in self.methods:
            reshaped = method(self.matrix, (2, 6))
            restored = method(reshaped, (3, 4))

            np.testing.assert_array_equal(
                restored,
                self.matrix
            )

    def test_same_shape(self):
        for method in self.methods:
            np.testing.assert_array_equal(
                method(self.matrix, (3, 4)),
                self.matrix
            )

    def test_single_element(self):
        matrix = np.array([[42]])

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (1, 1)),
                matrix
            )

    def test_negative_values(self):
        matrix = -self.matrix

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (2, 6)),
                matrix.reshape(2, 6)
            )

    def test_float32_values(self):
        matrix = self.matrix.astype(np.float32) / 3

        for method in self.methods:
            result = method(matrix, (6, 2))

            np.testing.assert_array_equal(
                result,
                matrix.reshape(6, 2)
            )

            self.assertEqual(result.dtype, matrix.dtype)

    def test_zero_matrix(self):
        matrix = np.zeros((3, 4))

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (2, 6)),
                np.zeros((2, 6))
            )

    def test_transposed_matrix(self):
        matrix = self.matrix.T

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (2, 6)),
                matrix.reshape(2, 6)
            )

    def test_non_contiguous_matrix(self):
        matrix = np.arange(24).reshape(3, 8)[:, ::2]

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (6, 2)),
                matrix.reshape(6, 2)
            )

    def test_reversed_matrix(self):
        matrix = self.matrix[::-1, ::-1]

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (2, 6)),
                matrix.reshape(2, 6)
            )

    def test_fortran_order(self):
        matrix = np.asfortranarray(self.matrix)

        for method in self.methods:
            np.testing.assert_array_equal(
                method(matrix, (2, 6)),
                matrix.reshape(2, 6)
            )

    def test_read_only_matrix(self):
        self.matrix.flags.writeable = False

        for method in self.methods:
            np.testing.assert_array_equal(
                method(self.matrix, (2, 6)),
                self.matrix.reshape(2, 6)
            )

    def test_input_not_modified(self):
        original = self.matrix.copy()

        for method in self.methods:
            method(self.matrix, (2, 6))

            np.testing.assert_array_equal(
                self.matrix,
                original
            )

    def test_invalid_element_count(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                method(self.matrix, (5, 3))

    def test_zero_dimension_rejected(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                method(self.matrix, (0, 12))

    def test_negative_dimension_rejected(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                method(self.matrix, (-1, 4))

    def test_float_dimension_rejected(self):
        for method in self.methods:
            with self.assertRaises(TypeError):
                method(self.matrix, (2.0, 6))

    def test_list_shape_rejected(self):
        for method in self.methods:
            with self.assertRaises(TypeError):
                method(self.matrix, [2, 6])

    def test_invalid_matrix_rejected(self):
        for method in self.methods:
            with self.assertRaises(TypeError):
                method([[1, 2]], (1, 2))

    def test_empty_matrix_rejected(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                method(np.empty((0, 4)), (2, 6))

    def test_nan_rejected(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                method(np.array([[np.nan]]), (1, 1))

    def test_complex_matrix_rejected(self):
        for method in self.methods:
            with self.assertRaises(TypeError):
                method(np.array([[1 + 2j]]), (1, 1))

    def test_numpy_integer_shape(self):
        for method in self.methods:
            result = method(
                self.matrix,
                (np.int64(2), np.int64(6))
            )

            self.assertEqual(result.shape, (2, 6))


# ============================================================
# 8. TESTY WSPOLDZIELENIA PAMIECI
# ============================================================

class TestMemorySharing(unittest.TestCase):

    def setUp(self):
        self.matrix = z.create_matrix()

    def test_transpose_matrix_shares_memory(self):
        result = z.transpose_matrix(self.matrix)

        self.assertTrue(
            np.shares_memory(self.matrix, result)
        )

    def test_transpose_numpy_shares_memory(self):
        result = z.transpose_numpy(self.matrix)

        self.assertTrue(
            np.shares_memory(self.matrix, result)
        )

    def test_transpose_manual_independent(self):
        result = z.transpose_manual(self.matrix)

        self.assertFalse(
            np.shares_memory(self.matrix, result)
        )

    def test_reshape_matrix_2x6_shares_memory(self):
        result = z.reshape_matrix(self.matrix, (2, 6))

        self.assertTrue(
            np.shares_memory(self.matrix, result)
        )

    def test_reshape_matrix_6x2_shares_memory(self):
        result = z.reshape_matrix(self.matrix, (6, 2))

        self.assertTrue(
            np.shares_memory(self.matrix, result)
        )

    def test_reshape_numpy_2x6_shares_memory(self):
        result = z.reshape_numpy(self.matrix, (2, 6))

        self.assertTrue(
            np.shares_memory(self.matrix, result)
        )

    def test_reshape_numpy_6x2_shares_memory(self):
        result = z.reshape_numpy(self.matrix, (6, 2))

        self.assertTrue(
            np.shares_memory(self.matrix, result)
        )

    def test_reshape_manual_2x6_independent(self):
        result = z.reshape_manual(self.matrix, (2, 6))

        self.assertFalse(
            np.shares_memory(self.matrix, result)
        )

    def test_reshape_manual_6x2_independent(self):
        result = z.reshape_manual(self.matrix, (6, 2))

        self.assertFalse(
            np.shares_memory(self.matrix, result)
        )

    def test_transpose_view_modification(self):
        result = z.transpose_matrix(self.matrix)
        result[0, 0] = 999

        self.assertEqual(self.matrix[0, 0], 999)

    def test_transpose_copy_modification(self):
        result = z.transpose_manual(self.matrix)
        result[0, 0] = 999

        self.assertEqual(self.matrix[0, 0], 1)

    def test_reshape_view_modification(self):
        result = z.reshape_matrix(self.matrix, (2, 6))
        result[0, 0] = 999

        self.assertEqual(self.matrix[0, 0], 999)

    def test_reshape_copy_modification(self):
        result = z.reshape_manual(self.matrix, (2, 6))
        result[0, 0] = 999

        self.assertEqual(self.matrix[0, 0], 1)

    def test_original_modification_visible_in_view(self):
        result = z.reshape_numpy(self.matrix, (6, 2))
        self.matrix[0, 0] = 999

        self.assertEqual(result[0, 0], 999)

    def test_original_modification_not_visible_in_copy(self):
        result = z.reshape_manual(self.matrix, (6, 2))
        self.matrix[0, 0] = 999

        self.assertEqual(result[0, 0], 1)

    def test_two_reshape_views_share_memory(self):
        first = z.reshape_matrix(self.matrix, (2, 6))
        second = z.reshape_matrix(self.matrix, (6, 2))

        self.assertTrue(
            np.shares_memory(first, second)
        )

    def test_two_manual_copies_independent(self):
        first = z.reshape_manual(self.matrix, (2, 6))
        second = z.reshape_manual(self.matrix, (6, 2))

        self.assertFalse(
            np.shares_memory(first, second)
        )

    def test_transpose_strides(self):
        result = z.transpose_matrix(self.matrix)

        self.assertEqual(result.strides, (8, 32))

    def test_reshape_2x6_strides(self):
        result = z.reshape_matrix(self.matrix, (2, 6))

        self.assertEqual(result.strides, (48, 8))

    def test_reshape_6x2_strides(self):
        result = z.reshape_matrix(self.matrix, (6, 2))

        self.assertEqual(result.strides, (16, 8))

    def test_transpose_fortran_contiguous(self):
        result = z.transpose_matrix(self.matrix)

        self.assertTrue(result.flags.f_contiguous)
        self.assertFalse(result.flags.c_contiguous)

    def test_reshape_c_contiguous(self):
        result = z.reshape_matrix(self.matrix, (2, 6))

        self.assertTrue(result.flags.c_contiguous)

    def test_transpose_read_only_view(self):
        self.matrix.flags.writeable = False
        result = z.transpose_matrix(self.matrix)

        self.assertFalse(result.flags.writeable)

    def test_reshape_read_only_view(self):
        self.matrix.flags.writeable = False
        result = z.reshape_matrix(self.matrix, (2, 6))

        self.assertFalse(result.flags.writeable)

    def test_manual_copy_from_read_only_matrix(self):
        self.matrix.flags.writeable = False
        result = z.reshape_manual(self.matrix, (2, 6))

        self.assertTrue(result.flags.writeable)

    def test_transposed_reshape_requires_copy(self):
        transposed = self.matrix.T
        result = z.reshape_matrix(transposed, (2, 6))

        self.assertFalse(
            np.shares_memory(transposed, result)
        )

    def test_transposed_reshape_preserves_values(self):
        transposed = self.matrix.T
        result = z.reshape_matrix(transposed, (2, 6))

        np.testing.assert_array_equal(
            result,
            transposed.reshape(2, 6)
        )

    def test_all_matrices_nbytes(self):
        matrices = (
            self.matrix,
            z.transpose_matrix(self.matrix),
            z.transpose_manual(self.matrix),
            z.reshape_matrix(self.matrix, (2, 6)),
            z.reshape_manual(self.matrix, (6, 2)),
        )

        for matrix in matrices:
            self.assertEqual(matrix.nbytes, 96)


# ============================================================
# 9. TESTY INTEGRACJI
# ============================================================

class TestIntegration(unittest.TestCase):

    def setUp(self):
        self.matrices = z.create_all_matrices()

    def test_dictionary(self):
        self.assertIsInstance(self.matrices, dict)

    def test_number_of_matrices(self):
        self.assertEqual(len(self.matrices), 4)

    def test_original_values(self):
        np.testing.assert_array_equal(
            self.matrices["original"],
            z.EXPECTED_ORIGINAL
        )

    def test_all_shapes(self):
        self.assertEqual(
            {m.shape for m in self.matrices.values()},
            {(3, 4), (4, 3), (2, 6), (6, 2)}
        )

    def test_all_ndarrays(self):
        for matrix in self.matrices.values():
            self.assertIsInstance(matrix, np.ndarray)

    def test_all_sizes(self):
        for matrix in self.matrices.values():
            self.assertEqual(matrix.size, 12)

    def test_all_dimensions(self):
        for matrix in self.matrices.values():
            self.assertEqual(matrix.ndim, 2)

    def test_all_dtypes(self):
        for matrix in self.matrices.values():
            self.assertEqual(matrix.dtype, np.int64)

    def test_all_sums(self):
        for matrix in self.matrices.values():
            self.assertEqual(matrix.sum(), 78)

    def test_all_means(self):
        for matrix in self.matrices.values():
            self.assertAlmostEqual(matrix.mean(), 6.5)

    def test_all_elements(self):
        for matrix in self.matrices.values():
            np.testing.assert_array_equal(
                np.sort(matrix.ravel()),
                np.arange(1, 13)
            )

    def test_transposed_values(self):
        matrix = next(
            m for m in self.matrices.values()
            if m.shape == (4, 3)
        )

        np.testing.assert_array_equal(
            matrix,
            z.EXPECTED_TRANSPOSED
        )

    def test_reshaped_2x6_values(self):
        matrix = next(
            m for m in self.matrices.values()
            if m.shape == (2, 6)
        )

        np.testing.assert_array_equal(
            matrix,
            z.EXPECTED_RESHAPE_2X6
        )

    def test_reshaped_6x2_values(self):
        matrix = next(
            m for m in self.matrices.values()
            if m.shape == (6, 2)
        )

        np.testing.assert_array_equal(
            matrix,
            z.EXPECTED_RESHAPE_6X2
        )

    def test_create_reshaped_matrices(self):
        original = z.create_matrix()

        first, second = z.create_reshaped_matrices(
            original
        )

        self.assertEqual(first.shape, (2, 6))
        self.assertEqual(second.shape, (6, 2))

    def test_repeatability(self):
        second = z.create_all_matrices()

        for key in self.matrices:
            np.testing.assert_array_equal(
                self.matrices[key],
                second[key]
            )

    def test_independent_calls(self):
        second = z.create_all_matrices()

        self.assertFalse(
            np.shares_memory(
                self.matrices["original"],
                second["original"]
            )
        )

    def test_shared_memory(self):
        original = self.matrices["original"]

        for matrix in self.matrices.values():
            self.assertTrue(
                np.shares_memory(original, matrix)
            )


# ============================================================
# 10. TESTY WERYFIKACJI ELEMENTOW
# ============================================================

class TestVerification(unittest.TestCase):

    def setUp(self):
        self.matrix = z.create_matrix()

    def test_identical_elements(self):
        self.assertTrue(
            z.have_same_elements(
                self.matrix,
                self.matrix.copy()
            )
        )

    def test_transposed_elements(self):
        self.assertTrue(
            z.have_same_elements(
                self.matrix,
                self.matrix.T
            )
        )

    def test_reshape_2x6_elements(self):
        self.assertTrue(
            z.have_same_elements(
                self.matrix,
                self.matrix.reshape(2, 6)
            )
        )

    def test_reshape_6x2_elements(self):
        self.assertTrue(
            z.have_same_elements(
                self.matrix,
                self.matrix.reshape(6, 2)
            )
        )

    def test_reversed_elements(self):
        self.assertTrue(
            z.have_same_elements(
                self.matrix,
                self.matrix[::-1, ::-1]
            )
        )

    def test_different_elements(self):
        self.assertFalse(
            z.have_same_elements(
                self.matrix,
                self.matrix + 1
            )
        )

    def test_different_sizes(self):
        self.assertFalse(
            z.have_same_elements(
                self.matrix,
                self.matrix[:2]
            )
        )

    def test_duplicate_elements(self):
        first = np.array([[1, 1, 2, 2]])
        second = np.array([[2, 1], [2, 1]])

        self.assertTrue(
            z.have_same_elements(first, second)
        )

    def test_different_duplicate_counts(self):
        first = np.array([[1, 1, 2, 2]])
        second = np.array([[1, 2, 2, 2]])

        self.assertFalse(
            z.have_same_elements(first, second)
        )

    def test_negative_elements(self):
        first = -self.matrix

        self.assertTrue(
            z.have_same_elements(first, first.T)
        )

    def test_zero_elements(self):
        self.assertTrue(
            z.have_same_elements(
                np.zeros((3, 4)),
                np.zeros((6, 2))
            )
        )

    def test_single_element(self):
        self.assertTrue(
            z.have_same_elements(
                np.array([[42]]),
                np.array([[42]])
            )
        )

    def test_float_elements(self):
        first = self.matrix.astype(np.float64) / 3

        self.assertTrue(
            z.have_same_elements(
                first,
                first.reshape(6, 2)
            )
        )

    def test_invalid_first_matrix(self):
        with self.assertRaises(TypeError):
            z.have_same_elements(
                [[1, 2]],
                self.matrix
            )

    def test_invalid_second_matrix(self):
        with self.assertRaises(TypeError):
            z.have_same_elements(
                self.matrix,
                [[1, 2]]
            )

    def test_empty_matrix_rejected(self):
        with self.assertRaises(ValueError):
            z.have_same_elements(
                self.matrix,
                np.empty((0, 4))
            )

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            z.have_same_elements(
                self.matrix,
                np.array([[np.nan]])
            )

    def test_no_modification(self):
        original = self.matrix.copy()
        second = self.matrix.T.copy()
        second_before = second.copy()

        z.have_same_elements(self.matrix, second)

        np.testing.assert_array_equal(
            self.matrix,
            original
        )

        np.testing.assert_array_equal(
            second,
            second_before
        )


# ============================================================
# 11. TESTY PREZENTACJI
# ============================================================

class TestPresentation(unittest.TestCase):

    def capture_output(self, function, *args):
        import io
        from contextlib import redirect_stdout

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            function(*args)

        return buffer.getvalue()

    def test_header_not_empty(self):
        output = self.capture_output(z.print_header)

        self.assertTrue(output.strip())

    def test_header_lesson(self):
        output = self.capture_output(z.print_header)

        self.assertIn("LEKCJA 15", output)

    def test_header_task(self):
        output = self.capture_output(z.print_header)

        self.assertIn("ZADANIE 4", output)

    def test_header_title(self):
        output = self.capture_output(z.print_header)

        self.assertIn(
            "TRANSPOZYCJA I RESHAPE",
            output
        )

    def test_header_numpy_version(self):
        output = self.capture_output(z.print_header)

        self.assertIn(np.__version__, output)

    def test_matrix_name(self):
        output = self.capture_output(
            z.print_matrix,
            "MACIERZ TESTOWA",
            z.create_matrix()
        )

        self.assertIn("MACIERZ TESTOWA", output)

    def test_original_shape(self):
        output = self.capture_output(
            z.print_matrix,
            "Oryginalna",
            z.create_matrix()
        )

        self.assertIn("(3, 4)", output)

    def test_transposed_shape(self):
        output = self.capture_output(
            z.print_matrix,
            "Transponowana",
            z.create_matrix().T
        )

        self.assertIn("(4, 3)", output)

    def test_reshape_2x6_shape(self):
        output = self.capture_output(
            z.print_matrix,
            "Reshape",
            z.create_matrix().reshape(2, 6)
        )

        self.assertIn("(2, 6)", output)

    def test_reshape_6x2_shape(self):
        output = self.capture_output(
            z.print_matrix,
            "Reshape",
            z.create_matrix().reshape(6, 2)
        )

        self.assertIn("(6, 2)", output)

    def test_matrix_values(self):
        matrix = z.create_matrix()

        output = self.capture_output(
            z.print_matrix,
            "Oryginalna",
            matrix
        )

        self.assertIn(str(matrix), output)

    def test_matrix_dtype(self):
        output = self.capture_output(
            z.print_matrix,
            "Oryginalna",
            z.create_matrix()
        )

        self.assertIn("int64", output)

    def test_matrix_not_modified(self):
        matrix = z.create_matrix()
        original = matrix.copy()

        self.capture_output(
            z.print_matrix,
            "Oryginalna",
            matrix
        )

        np.testing.assert_array_equal(
            matrix,
            original
        )

    def test_repeatable_output(self):
        matrix = z.create_matrix()

        first = self.capture_output(
            z.print_matrix,
            "Oryginalna",
            matrix
        )

        second = self.capture_output(
            z.print_matrix,
            "Oryginalna",
            matrix
        )

        self.assertEqual(first, second)

    def test_invalid_matrix_rejected(self):
        with self.assertRaises(TypeError):
            self.capture_output(
                z.print_matrix,
                "Niepoprawna",
                [[1, 2]]
            )


# ============================================================
# 12. TESTY FUNKCJI MAIN
# ============================================================

class TestMain(unittest.TestCase):

    def run_main(self):
        import io
        from contextlib import redirect_stdout

        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.main()

        return result, buffer.getvalue()

    def run_subprocess(self, *args):
        import subprocess
        import sys
        from pathlib import Path

        return subprocess.run(
            [sys.executable, "-W", "error", *args],
            cwd=Path(z.__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=30
        )

    def test_main_return_code(self):
        result, _ = self.run_main()

        self.assertEqual(result, 0)

    def test_main_output_not_empty(self):
        _, output = self.run_main()

        self.assertTrue(output.strip())

    def test_main_original_shape(self):
        _, output = self.run_main()

        self.assertIn("(3, 4)", output)

    def test_main_transposed_shape(self):
        _, output = self.run_main()

        self.assertIn("(4, 3)", output)

    def test_main_reshape_2x6(self):
        _, output = self.run_main()

        self.assertIn("(2, 6)", output)

    def test_main_reshape_6x2(self):
        _, output = self.run_main()

        self.assertIn("(6, 2)", output)

    def test_main_pass(self):
        _, output = self.run_main()

        self.assertIn("PASS", output)

    def test_main_no_fail(self):
        _, output = self.run_main()

        self.assertNotIn("FAIL", output)

    def test_main_repeatability(self):
        first = self.run_main()
        second = self.run_main()

        self.assertEqual(first, second)

    def test_subprocess_return_code(self):
        result = self.run_subprocess("zadanie4.py")

        self.assertEqual(
            result.returncode,
            0,
            result.stderr
        )

    def test_subprocess_stderr_empty(self):
        result = self.run_subprocess("zadanie4.py")

        self.assertEqual(result.stderr, "")

    def test_subprocess_output(self):
        result = self.run_subprocess("zadanie4.py")

        self.assertTrue(result.stdout.strip())

    def test_subprocess_matches_main(self):
        result = self.run_subprocess("zadanie4.py")
        _, output = self.run_main()

        self.assertEqual(result.stdout, output)

    def test_import_return_code(self):
        result = self.run_subprocess(
            "-c", "import zadanie4"
        )

        self.assertEqual(result.returncode, 0)

    def test_import_stdout_empty(self):
        result = self.run_subprocess(
            "-c", "import zadanie4"
        )

        self.assertEqual(result.stdout, "")

    def test_import_stderr_empty(self):
        result = self.run_subprocess(
            "-c", "import zadanie4"
        )

        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
