"""
LearnIT - Data Scientist
Lekcja 15 - Algebra liniowa w praktyce DS
Zadanie 6 - Normy wektora

Testy jednostkowe i integracyjne.

Uruchomienie:
    python -m unittest -v zadanie6_test
    python -W error -m unittest -v zadanie6_test
"""

import unittest
import io
import contextlib
import subprocess
import sys

from unittest.mock import patch
from pathlib import Path

import numpy as np

import zadanie6 as z


# ============================================================
# 1. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_01_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_02_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 6)

    def test_03_task_title(self):
        self.assertEqual(z.TASK_TITLE, "Normy wektora")

    def test_04_vector_values(self):
        self.assertEqual(
            z.VECTOR_VALUES,
            (3, -4, 12, 0, -5)
        )

    def test_05_vector_size(self):
        self.assertEqual(z.VECTOR_SIZE, 5)

    def test_06_vector_shape(self):
        self.assertEqual(z.VECTOR_SHAPE, (5,))

    def test_07_vector_dtype(self):
        self.assertEqual(z.VECTOR_DTYPE, np.float64)

    def test_08_table_width(self):
        self.assertEqual(z.TABLE_WIDTH, 75)

    def test_09_decimal_places(self):
        self.assertEqual(z.DECIMAL_PLACES, 6)

    def test_10_bar_width(self):
        self.assertEqual(z.BAR_WIDTH, 40)

    def test_11_expected_l1(self):
        self.assertEqual(z.EXPECTED_L1, 24.0)

    def test_12_expected_l2(self):
        self.assertAlmostEqual(
            z.EXPECTED_L2,
            np.sqrt(194.0)
        )

    def test_13_expected_linf(self):
        self.assertEqual(z.EXPECTED_LINF, 12.0)

    def test_14_expected_normalized(self):
        expected = (
            np.array([3, -4, 12, 0, -5])
            / np.sqrt(194.0)
        )

        np.testing.assert_allclose(
            z.EXPECTED_NORMALIZED,
            expected
        )

    def test_15_supported_orders(self):
        self.assertEqual(
            z.SUPPORTED_ORDERS,
            (1, 2, np.inf)
        )

    def test_16_tolerances(self):
        self.assertEqual(z.RTOL, 1e-9)
        self.assertEqual(z.ATOL, 1e-12)

    def test_17_expected_statistics(self):
        self.assertEqual(z.EXPECTED_SUM, 6.0)
        self.assertEqual(z.EXPECTED_MEAN, 1.2)
        self.assertEqual(
            z.EXPECTED_SUM_OF_SQUARES, 194.0
        )
        self.assertEqual(z.EXPECTED_MIN, -5.0)
        self.assertEqual(z.EXPECTED_MAX, 12.0)

    def test_18_expected_counts(self):
        self.assertEqual(z.EXPECTED_POSITIVE_COUNT, 2)
        self.assertEqual(z.EXPECTED_NEGATIVE_COUNT, 2)
        self.assertEqual(z.EXPECTED_ZERO_COUNT, 1)
        self.assertEqual(z.EXPECTED_NONZERO_COUNT, 4)

    def test_19_expected_normalized_norms(self):
        self.assertAlmostEqual(
            z.EXPECTED_NORMALIZED_L1,
            24.0 / np.sqrt(194.0)
        )

        self.assertEqual(
            z.EXPECTED_NORMALIZED_L2, 1.0
        )

        self.assertAlmostEqual(
            z.EXPECTED_NORMALIZED_LINF,
            12.0 / np.sqrt(194.0)
        )

    def test_20_header(self):
        buffer = io.StringIO()

        with contextlib.redirect_stdout(buffer):
            result = z.print_header()

        output = buffer.getvalue()

        self.assertIsNone(result)
        self.assertIn("LEARNIT", output)
        self.assertIn("ZADANIE 6", output)
        self.assertIn("NORMY WEKTORA", output)


# ============================================================
# 2. TESTY TWORZENIA WEKTOROW
# ============================================================

class TestCreateVector(unittest.TestCase):

    def test_01_default_vector(self):
        np.testing.assert_array_equal(
            z.create_vector(),
            [3, -4, 12, 0, -5]
        )

    def test_02_array_type(self):
        self.assertIsInstance(
            z.create_vector(),
            np.ndarray
        )

    def test_03_dtype(self):
        self.assertEqual(
            z.create_vector().dtype,
            np.float64
        )

    def test_04_shape(self):
        self.assertEqual(
            z.create_vector().shape,
            (5,)
        )

    def test_05_ndim(self):
        self.assertEqual(z.create_vector().ndim, 1)

    def test_06_size(self):
        self.assertEqual(z.create_vector().size, 5)

    def test_07_nbytes(self):
        self.assertEqual(z.create_vector().nbytes, 40)

    def test_08_list_input(self):
        np.testing.assert_array_equal(
            z.create_vector([3, 4]),
            [3.0, 4.0]
        )

    def test_09_tuple_input(self):
        np.testing.assert_array_equal(
            z.create_vector((3, -4)),
            [3.0, -4.0]
        )

    def test_10_ndarray_input(self):
        np.testing.assert_array_equal(
            z.create_vector(np.array([1, 2])),
            [1.0, 2.0]
        )

    def test_11_single_element(self):
        np.testing.assert_array_equal(
            z.create_vector([5]),
            [5.0]
        )

    def test_12_zero_vector(self):
        np.testing.assert_array_equal(
            z.create_vector([0, 0, 0]),
            np.zeros(3)
        )

    def test_13_negative_values(self):
        np.testing.assert_array_equal(
            z.create_vector([-1, -2, -3]),
            [-1.0, -2.0, -3.0]
        )

    def test_14_decimal_values(self):
        np.testing.assert_allclose(
            z.create_vector([0.1, -0.2, 0.3]),
            [0.1, -0.2, 0.3]
        )

    def test_15_float32_input(self):
        source = np.array([3, 4], dtype=np.float32)

        self.assertEqual(
            z.create_vector(source).dtype,
            np.float64
        )

    def test_16_int32_input(self):
        source = np.array([3, 4], dtype=np.int32)

        self.assertEqual(
            z.create_vector(source).dtype,
            np.float64
        )

    def test_17_uint64_input(self):
        source = np.array([3, 4], dtype=np.uint64)

        np.testing.assert_array_equal(
            z.create_vector(source),
            [3.0, 4.0]
        )

    def test_18_noncontiguous_input(self):
        source = np.arange(10)[::2]

        np.testing.assert_array_equal(
            z.create_vector(source),
            source
        )

    def test_19_reversed_input(self):
        source = np.arange(5)[::-1]

        np.testing.assert_array_equal(
            z.create_vector(source),
            source
        )

    def test_20_independent_calls(self):
        first = z.create_vector()
        second = z.create_vector()

        self.assertIsNot(first, second)
        self.assertFalse(
            np.shares_memory(first, second)
        )

    def test_21_independent_source(self):
        source = np.array([3.0, 4.0])
        result = z.create_vector(source)

        self.assertFalse(
            np.shares_memory(source, result)
        )

    def test_22_source_unchanged(self):
        source = np.array([3.0, 4.0])
        result = z.create_vector(source)

        result[0] = 100.0

        np.testing.assert_array_equal(
            source,
            [3.0, 4.0]
        )

    def test_23_readonly_source(self):
        source = np.array([3.0, 4.0])
        source.flags.writeable = False

        result = z.create_vector(source)

        self.assertTrue(result.flags.writeable)
        self.assertFalse(source.flags.writeable)

    def test_24_empty_input(self):
        with self.assertRaises(ValueError):
            z.create_vector([])

    def test_25_matrix_input(self):
        with self.assertRaises(ValueError):
            z.create_vector([[1, 2], [3, 4]])

    def test_26_nan_input(self):
        with self.assertRaises(ValueError):
            z.create_vector([1.0, np.nan])

    def test_27_positive_infinity(self):
        with self.assertRaises(ValueError):
            z.create_vector([1.0, np.inf])

    def test_28_negative_infinity(self):
        with self.assertRaises(ValueError):
            z.create_vector([1.0, -np.inf])

    def test_29_complex_input(self):
        with self.assertRaises(TypeError):
            z.create_vector([1 + 2j])

    def test_30_string_input(self):
        with self.assertRaises(TypeError):
            z.create_vector(["1", "2"])


# ============================================================
# 3. TESTY WALIDACJI WEKTOROW
# ============================================================

class TestValidateVector(unittest.TestCase):

    def test_01_valid_vector(self):
        self.assertIsNone(
            z.validate_vector(z.create_vector())
        )

    def test_02_float32(self):
        self.assertIsNone(
            z.validate_vector(
                np.array([1, 2], dtype=np.float32)
            )
        )

    def test_03_float64(self):
        self.assertIsNone(
            z.validate_vector(
                np.array([1, 2], dtype=np.float64)
            )
        )

    def test_04_int32(self):
        self.assertIsNone(
            z.validate_vector(
                np.array([1, 2], dtype=np.int32)
            )
        )

    def test_05_int64(self):
        self.assertIsNone(
            z.validate_vector(
                np.array([1, 2], dtype=np.int64)
            )
        )

    def test_06_uint64(self):
        self.assertIsNone(
            z.validate_vector(
                np.array([1, 2], dtype=np.uint64)
            )
        )

    def test_07_zero_vector(self):
        self.assertIsNone(
            z.validate_vector(np.zeros(5))
        )

    def test_08_single_element(self):
        self.assertIsNone(
            z.validate_vector(np.array([5]))
        )

    def test_09_negative_values(self):
        self.assertIsNone(
            z.validate_vector(np.array([-3, -4]))
        )

    def test_10_noncontiguous(self):
        self.assertIsNone(
            z.validate_vector(np.arange(10)[::2])
        )

    def test_11_reversed(self):
        self.assertIsNone(
            z.validate_vector(np.arange(5)[::-1])
        )

    def test_12_readonly(self):
        vector = np.array([1.0, 2.0])
        vector.flags.writeable = False

        self.assertIsNone(
            z.validate_vector(vector)
        )

    def test_13_list_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector([1, 2])

    def test_14_tuple_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector((1, 2))

    def test_15_none_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(None)

    def test_16_string_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector("vector")

    def test_17_integer_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(5)

    def test_18_empty_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([]))

    def test_19_scalar_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array(5))

    def test_20_matrix_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.ones((2, 2)))

    def test_21_three_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.ones((2, 2, 2)))

    def test_22_nan_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([np.nan]))

    def test_23_positive_infinity_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([np.inf]))

    def test_24_negative_infinity_rejected(self):
        with self.assertRaises(ValueError):
            z.validate_vector(np.array([-np.inf]))

    def test_25_boolean_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([True, False]))

    def test_26_complex_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array([1 + 2j]))

    def test_27_unicode_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(np.array(["1", "2"]))

    def test_28_object_rejected(self):
        with self.assertRaises(TypeError):
            z.validate_vector(
                np.array([1, 2], dtype=object)
            )

    def test_29_largest_float(self):
        largest = np.finfo(np.float64).max

        self.assertIsNone(
            z.validate_vector(np.array([largest]))
        )

    def test_30_smallest_float(self):
        smallest = np.nextafter(0.0, 1.0)

        self.assertIsNone(
            z.validate_vector(np.array([smallest]))
        )

    def test_31_input_unchanged(self):
        vector = z.create_vector()
        before = vector.copy()

        z.validate_vector(vector)

        np.testing.assert_array_equal(
            vector,
            before
        )


# ============================================================
# 4. TESTY KONWERSJI FLOAT64
# ============================================================

class TestFloatConversion(unittest.TestCase):

    def test_01_int32_conversion(self):
        result = z.to_float_vector(
            np.array([3, -4], dtype=np.int32)
        )

        self.assertEqual(result.dtype, np.float64)

        np.testing.assert_array_equal(
            result,
            [3.0, -4.0]
        )

    def test_02_int64_conversion(self):
        result = z.to_float_vector(
            np.array([3, -4], dtype=np.int64)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_03_uint64_conversion(self):
        result = z.to_float_vector(
            np.array([3, 4], dtype=np.uint64)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_04_float32_conversion(self):
        result = z.to_float_vector(
            np.array([3, -4], dtype=np.float32)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_05_float64_conversion(self):
        result = z.to_float_vector(
            np.array([3, -4], dtype=np.float64)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_06_shape_preserved(self):
        vector = np.arange(10)

        self.assertEqual(
            z.to_float_vector(vector).shape,
            vector.shape
        )

    def test_07_values_preserved(self):
        vector = np.array([3, -4, 12, 0, -5])

        np.testing.assert_array_equal(
            z.to_float_vector(vector),
            vector
        )

    def test_08_source_unchanged(self):
        vector = np.array([3, -4], dtype=np.int32)
        before = vector.copy()

        z.to_float_vector(vector)

        np.testing.assert_array_equal(vector, before)

        self.assertEqual(vector.dtype, np.int32)

    def test_09_noncontiguous(self):
        vector = np.arange(10)[::2]

        np.testing.assert_array_equal(
            z.to_float_vector(vector),
            vector
        )

    def test_10_readonly(self):
        vector = np.array([3.0, 4.0])
        vector.flags.writeable = False

        result = z.to_float_vector(vector)

        np.testing.assert_array_equal(
            result,
            vector
        )

        self.assertFalse(vector.flags.writeable)

    def test_11_list_rejected(self):
        with self.assertRaises(TypeError):
            z.to_float_vector([1, 2])

    def test_12_nan_rejected(self):
        with self.assertRaises(ValueError):
            z.to_float_vector(np.array([np.nan]))

    def test_13_complex_rejected(self):
        with self.assertRaises(TypeError):
            z.to_float_vector(np.array([1 + 2j]))

    def test_14_empty_rejected(self):
        with self.assertRaises(ValueError):
            z.to_float_vector(np.array([]))

    def test_15_extreme_values(self):
        largest = np.finfo(np.float64).max
        smallest = np.nextafter(0.0, 1.0)

        vector = np.array([largest, smallest])

        np.testing.assert_array_equal(
            z.to_float_vector(vector),
            vector
        )


# ============================================================
# 5. TESTY WALIDACJI RZEDU NORMY
# ============================================================

class TestValidateOrder(unittest.TestCase):

    def test_01_l1(self):
        self.assertIsNone(z.validate_order(1))

    def test_02_l2(self):
        self.assertIsNone(z.validate_order(2))

    def test_03_linf(self):
        self.assertIsNone(z.validate_order(np.inf))

    def test_04_numpy_integer(self):
        self.assertIsNone(z.validate_order(np.int64(2)))

    def test_05_numpy_float(self):
        self.assertIsNone(z.validate_order(np.float64(2)))

    def test_06_float_order(self):
        self.assertIsNone(z.validate_order(1.0))

    def test_07_zero(self):
        with self.assertRaises(ValueError):
            z.validate_order(0)

    def test_08_negative(self):
        with self.assertRaises(ValueError):
            z.validate_order(-1)

    def test_09_unsupported_order(self):
        with self.assertRaises(ValueError):
            z.validate_order(3)

    def test_10_fraction(self):
        with self.assertRaises(ValueError):
            z.validate_order(0.5)

    def test_11_negative_infinity(self):
        with self.assertRaises(ValueError):
            z.validate_order(-np.inf)

    def test_12_nan(self):
        with self.assertRaises(ValueError):
            z.validate_order(np.nan)

    def test_13_boolean(self):
        with self.assertRaises(TypeError):
            z.validate_order(True)

    def test_14_string(self):
        with self.assertRaises(TypeError):
            z.validate_order("2")

    def test_15_none(self):
        with self.assertRaises(TypeError):
            z.validate_order(None)

    def test_16_complex(self):
        with self.assertRaises(TypeError):
            z.validate_order(2 + 0j)


# ============================================================
# 6. TESTY SKALI I WEKTORA ZEROWEGO
# ============================================================

class TestVectorScale(unittest.TestCase):

    def test_01_default_scale(self):
        self.assertEqual(
            z.vector_scale(z.create_vector()), 12.0
        )

    def test_02_positive_values(self):
        self.assertEqual(
            z.vector_scale(np.array([1, 2, 3])), 3.0
        )

    def test_03_negative_values(self):
        self.assertEqual(
            z.vector_scale(np.array([-1, -8, -3])), 8.0
        )

    def test_04_zero_scale(self):
        self.assertEqual(
            z.vector_scale(np.zeros(5)), 0.0
        )

    def test_05_single_element(self):
        self.assertEqual(
            z.vector_scale(np.array([-7])), 7.0
        )

    def test_06_largest_float(self):
        largest = np.finfo(np.float64).max

        self.assertEqual(
            z.vector_scale(np.array([largest])),
            largest
        )

    def test_07_smallest_float(self):
        smallest = np.nextafter(0.0, 1.0)

        self.assertEqual(
            z.vector_scale(np.array([smallest])),
            smallest
        )

    def test_08_zero_vector(self):
        self.assertTrue(
            z.is_zero_vector(np.zeros(5))
        )

    def test_09_nonzero_vector(self):
        self.assertFalse(
            z.is_zero_vector(z.create_vector())
        )

    def test_10_signed_zero(self):
        self.assertTrue(
            z.is_zero_vector(np.array([-0.0, 0.0]))
        )

    def test_11_tiny_nonzero_vector(self):
        self.assertFalse(
            z.is_zero_vector(np.array([1e-300]))
        )

    def test_12_invalid_vector(self):
        for function in (
            z.vector_scale,
            z.is_zero_vector
        ):
            with self.subTest(function=function.__name__):
                with self.assertRaises(ValueError):
                    function(np.array([np.nan]))


# ============================================================
# 7. TESTY OBLICZANIA NORM NUMPY
# ============================================================

class TestCalculateNorm(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()

    def test_01_default_l1(self):
        self.assertAlmostEqual(
            z.calculate_norm(self.vector, 1), 24.0
        )

    def test_02_default_l2(self):
        self.assertAlmostEqual(
            z.calculate_norm(self.vector, 2),
            np.sqrt(194.0)
        )

    def test_03_default_linf(self):
        self.assertAlmostEqual(
            z.calculate_norm(self.vector, np.inf),
            12.0
        )

    def test_04_wrapper_l1(self):
        self.assertAlmostEqual(
            z.norm_l1(self.vector), 24.0
        )

    def test_05_wrapper_l2(self):
        self.assertAlmostEqual(
            z.norm_l2(self.vector), np.sqrt(194.0)
        )

    def test_06_wrapper_linf(self):
        self.assertAlmostEqual(
            z.norm_linf(self.vector), 12.0
        )

    def test_07_vector_345(self):
        vector = np.array([3, 4])

        self.assertAlmostEqual(
            z.calculate_norm(vector, 1), 7.0
        )
        self.assertAlmostEqual(
            z.calculate_norm(vector, 2), 5.0
        )
        self.assertAlmostEqual(
            z.calculate_norm(vector, np.inf), 4.0
        )

    def test_08_zero_vector(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertEqual(
                    z.calculate_norm(np.zeros(5), order),
                    0.0
                )

    def test_09_single_positive(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_norm(np.array([5]), order),
                    5.0
                )

    def test_10_single_negative(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_norm(np.array([-5]), order),
                    5.0
                )

    def test_11_negative_values(self):
        vector = np.array([-3, -4])

        self.assertAlmostEqual(
            z.calculate_norm(vector, 2), 5.0
        )

    def test_12_numpy_agreement(self):
        rng = np.random.default_rng(42)

        for size in (1, 5, 10, 100):
            vector = rng.normal(size=size)

            for order in z.SUPPORTED_ORDERS:
                with self.subTest(size=size, order=order):
                    np.testing.assert_allclose(
                        z.calculate_norm(vector, order),
                        np.linalg.norm(vector, ord=order),
                        rtol=1e-12,
                        atol=0.0
                    )

    def test_13_norm_ordering(self):
        self.assertLessEqual(
            z.norm_linf(self.vector),
            z.norm_l2(self.vector)
        )

        self.assertLessEqual(
            z.norm_l2(self.vector),
            z.norm_l1(self.vector)
        )

    def test_14_absolute_homogeneity(self):
        for order in z.SUPPORTED_ORDERS:
            for scalar in (-3.0, 0.0, 0.5, 2.0):
                with self.subTest(order=order, scalar=scalar):
                    self.assertAlmostEqual(
                        z.calculate_norm(
                            scalar * self.vector, order
                        ),
                        abs(scalar) * z.calculate_norm(
                            self.vector, order
                        )
                    )

    def test_15_triangle_inequality(self):
        a = np.array([3.0, -4.0, 5.0])
        b = np.array([-1.0, 2.0, 3.0])

        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertLessEqual(
                    z.calculate_norm(a + b, order),
                    z.calculate_norm(a, order)
                    + z.calculate_norm(b, order)
                    + 1e-12
                )

    def test_16_sign_invariance(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_norm(-self.vector, order),
                    z.calculate_norm(self.vector, order)
                )

    def test_17_permutation_invariance(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_norm(self.vector[::-1], order),
                    z.calculate_norm(self.vector, order)
                )

    def test_18_input_unchanged(self):
        before = self.vector.copy()

        for order in z.SUPPORTED_ORDERS:
            z.calculate_norm(self.vector, order)

        np.testing.assert_array_equal(
            self.vector, before
        )

    def test_19_invalid_vector(self):
        with self.assertRaises(ValueError):
            z.calculate_norm(np.array([]), 2)

    def test_20_invalid_order(self):
        with self.assertRaises(ValueError):
            z.calculate_norm(self.vector, 3)


# ============================================================
# 8. TESTY RECZNEGO OBLICZANIA NORM
# ============================================================

class TestManualNorm(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()

    def test_01_manual_l1(self):
        self.assertAlmostEqual(
            z.calculate_norm_manual(self.vector, 1),
            24.0
        )

    def test_02_manual_l2(self):
        self.assertAlmostEqual(
            z.calculate_norm_manual(self.vector, 2),
            np.sqrt(194.0)
        )

    def test_03_manual_linf(self):
        self.assertAlmostEqual(
            z.calculate_norm_manual(self.vector, np.inf),
            12.0
        )

    def test_04_zero_vector(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertEqual(
                    z.calculate_norm_manual(
                        np.zeros(5), order
                    ),
                    0.0
                )

    def test_05_single_element(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_norm_manual(
                        np.array([-7]), order
                    ),
                    7.0
                )

    def test_06_numpy_agreement(self):
        rng = np.random.default_rng(42)

        for size in (1, 5, 10, 100):
            vector = rng.normal(size=size)

            for order in z.SUPPORTED_ORDERS:
                with self.subTest(size=size, order=order):
                    np.testing.assert_allclose(
                        z.calculate_norm_manual(vector, order),
                        np.linalg.norm(vector, ord=order),
                        rtol=1e-12,
                        atol=0.0
                    )

    def test_07_agreement_with_main_method(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertAlmostEqual(
                    z.calculate_norm_manual(
                        self.vector, order
                    ),
                    z.calculate_norm(self.vector, order)
                )

    def test_08_without_numpy_norm(self):
        with patch.object(
            np.linalg,
            "norm",
            side_effect=AssertionError(
                "Metoda reczna wywolala np.linalg.norm"
            )
        ):
            for order in z.SUPPORTED_ORDERS:
                with self.subTest(order=order):
                    result = z.calculate_norm_manual(
                        self.vector, order
                    )
                    self.assertGreater(result, 0)

    def test_09_input_unchanged(self):
        before = self.vector.copy()

        for order in z.SUPPORTED_ORDERS:
            z.calculate_norm_manual(self.vector, order)

        np.testing.assert_array_equal(
            self.vector, before
        )

    def test_10_invalid_vector_type(self):
        with self.assertRaises(TypeError):
            z.calculate_norm_manual([3, 4], 2)

    def test_11_invalid_vector_values(self):
        with self.assertRaises(ValueError):
            z.calculate_norm_manual(
                np.array([np.nan]), 2
            )

    def test_12_invalid_order(self):
        with self.assertRaises(ValueError):
            z.calculate_norm_manual(self.vector, 3)


# ============================================================
# 9. TESTY ZBIORCZEGO OBLICZANIA NORM
# ============================================================

class TestAllNorms(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()

    def test_01_dictionary(self):
        self.assertIsInstance(
            z.calculate_all_norms(self.vector), dict
        )

    def test_02_keys(self):
        self.assertEqual(
            set(z.calculate_all_norms(self.vector)),
            {"L1", "L2", "Linf"}
        )

    def test_03_expected_values(self):
        result = z.calculate_all_norms(self.vector)

        self.assertAlmostEqual(result["L1"], 24.0)
        self.assertAlmostEqual(result["L2"], np.sqrt(194.0))
        self.assertAlmostEqual(result["Linf"], 12.0)

    def test_04_manual_dictionary(self):
        self.assertIsInstance(
            z.calculate_all_norms_manual(self.vector),
            dict
        )

    def test_05_manual_keys(self):
        self.assertEqual(
            set(z.calculate_all_norms_manual(self.vector)),
            {"L1", "L2", "Linf"}
        )

    def test_06_manual_agreement(self):
        first = z.calculate_all_norms(self.vector)
        second = z.calculate_all_norms_manual(self.vector)

        for key in first:
            with self.subTest(key=key):
                self.assertAlmostEqual(
                    first[key], second[key]
                )

    def test_07_zero_vector(self):
        expected = {
            "L1": 0.0,
            "L2": 0.0,
            "Linf": 0.0
        }

        self.assertEqual(
            z.calculate_all_norms(np.zeros(5)),
            expected
        )

        self.assertEqual(
            z.calculate_all_norms_manual(np.zeros(5)),
            expected
        )

    def test_08_independent_dictionaries(self):
        for function in (
            z.calculate_all_norms,
            z.calculate_all_norms_manual
        ):
            with self.subTest(function=function.__name__):
                first = function(self.vector)
                second = function(self.vector)

                self.assertIsNot(first, second)

                first["L1"] = -100

                self.assertAlmostEqual(
                    second["L1"], 24.0
                )

    def test_09_input_unchanged(self):
        before = self.vector.copy()

        z.calculate_all_norms(self.vector)
        z.calculate_all_norms_manual(self.vector)

        np.testing.assert_array_equal(
            self.vector, before
        )

    def test_10_invalid_vector(self):
        for function in (
            z.calculate_all_norms,
            z.calculate_all_norms_manual
        ):
            with self.subTest(function=function.__name__):
                with self.assertRaises(ValueError):
                    function(np.array([]))


# ============================================================
# 10. TESTY STABILNOSCI NUMERYCZNEJ
# ============================================================

class TestNormNumericalStability(unittest.TestCase):

    def check_norms(self, vector, expected):
        for function in (
            z.calculate_norm,
            z.calculate_norm_manual
        ):
            for order, target in zip(
                z.SUPPORTED_ORDERS, expected
            ):
                with self.subTest(
                    function=function.__name__,
                    order=order
                ):
                    result = function(vector, order)

                    self.assertTrue(np.isfinite(result))

                    np.testing.assert_allclose(
                        result,
                        target,
                        rtol=1e-12,
                        atol=0.0
                    )

    def test_01_large_values(self):
        self.check_norms(
            np.array([3e200, 4e200]),
            (7e200, 5e200, 4e200)
        )

    def test_02_very_large_values(self):
        self.check_norms(
            np.array([3e300, 4e300]),
            (7e300, 5e300, 4e300)
        )

    def test_03_small_values(self):
        self.check_norms(
            np.array([3e-200, 4e-200]),
            (7e-200, 5e-200, 4e-200)
        )

    def test_04_very_small_values(self):
        self.check_norms(
            np.array([3e-300, 4e-300]),
            (7e-300, 5e-300, 4e-300)
        )

    def test_05_largest_float(self):
        largest = np.finfo(np.float64).max

        self.check_norms(
            np.array([largest]),
            (largest, largest, largest)
        )

    def test_06_smallest_normal_float(self):
        tiny = np.finfo(np.float64).tiny

        self.check_norms(
            np.array([tiny]),
            (tiny, tiny, tiny)
        )

    def test_07_smallest_positive_float(self):
        smallest = np.nextafter(0.0, 1.0)

        self.check_norms(
            np.array([smallest]),
            (smallest, smallest, smallest)
        )

    def test_08_mixed_scales(self):
        self.check_norms(
            np.array([1e200, 1e-200]),
            (1e200, 1e200, 1e200)
        )

    def test_09_negative_large_values(self):
        self.check_norms(
            np.array([-3e200, -4e200]),
            (7e200, 5e200, 4e200)
        )

    def test_10_l1_overflow(self):
        largest = np.finfo(np.float64).max
        vector = np.array([largest, largest])

        for function in (
            z.calculate_norm,
            z.calculate_norm_manual
        ):
            with self.subTest(function=function.__name__):
                with self.assertRaises(OverflowError):
                    function(vector, 1)

    def test_11_l2_overflow(self):
        largest = np.finfo(np.float64).max
        vector = np.array([largest, largest])

        for function in (
            z.calculate_norm,
            z.calculate_norm_manual
        ):
            with self.subTest(function=function.__name__):
                with self.assertRaises(OverflowError):
                    function(vector, 2)

    def test_12_linf_without_overflow(self):
        largest = np.finfo(np.float64).max
        vector = np.array([largest, -largest])

        for function in (
            z.calculate_norm,
            z.calculate_norm_manual
        ):
            with self.subTest(function=function.__name__):
                self.assertEqual(
                    function(vector, np.inf),
                    largest
                )

    def test_13_integer_minimum(self):
        vector = np.array(
            [np.iinfo(np.int64).min],
            dtype=np.int64
        )

        expected = float(2**63)

        self.check_norms(
            vector,
            (expected, expected, expected)
        )

    def test_14_unsigned_integer_maximum(self):
        vector = np.array(
            [np.iinfo(np.uint64).max],
            dtype=np.uint64
        )

        expected = float(np.iinfo(np.uint64).max)

        self.check_norms(
            vector,
            (expected, expected, expected)
        )


# ============================================================
# 11. TESTY NORMALIZACJI WEKTORA
# ============================================================

class TestNormalizeVector(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()

    def test_01_default_l1(self):
        np.testing.assert_allclose(
            z.normalize_vector(self.vector, 1),
            self.vector / 24.0
        )

    def test_02_default_l2(self):
        np.testing.assert_allclose(
            z.normalize_vector(self.vector, 2),
            self.vector / np.sqrt(194.0)
        )

    def test_03_default_linf(self):
        np.testing.assert_allclose(
            z.normalize_vector(self.vector, np.inf),
            self.vector / 12.0
        )

    def test_04_wrapper_l1(self):
        np.testing.assert_allclose(
            z.normalize_l1(self.vector),
            self.vector / 24.0
        )

    def test_05_wrapper_l2(self):
        np.testing.assert_allclose(
            z.normalize_l2(self.vector),
            z.EXPECTED_NORMALIZED
        )

    def test_06_wrapper_linf(self):
        np.testing.assert_allclose(
            z.normalize_linf(self.vector),
            self.vector / 12.0
        )

    def test_07_unit_norms(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                result = z.normalize_vector(
                    self.vector, order
                )

                self.assertAlmostEqual(
                    np.linalg.norm(result, ord=order),
                    1.0
                )

    def test_08_vector_345(self):
        np.testing.assert_allclose(
            z.normalize_l2(np.array([3, 4])),
            [0.6, 0.8]
        )

    def test_09_single_positive(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                np.testing.assert_array_equal(
                    z.normalize_vector(
                        np.array([5]), order
                    ),
                    [1.0]
                )

    def test_10_single_negative(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                np.testing.assert_array_equal(
                    z.normalize_vector(
                        np.array([-5]), order
                    ),
                    [-1.0]
                )

    def test_11_shape_preserved(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertEqual(
                    z.normalize_vector(
                        self.vector, order
                    ).shape,
                    self.vector.shape
                )

    def test_12_dtype_float64(self):
        result = z.normalize_l2(
            np.array([3, 4], dtype=np.int32)
        )

        self.assertEqual(result.dtype, np.float64)

    def test_13_signs_preserved(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                np.testing.assert_array_equal(
                    np.sign(
                        z.normalize_vector(
                            self.vector, order
                        )
                    ),
                    np.sign(self.vector)
                )

    def test_14_zero_components_preserved(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                result = z.normalize_vector(
                    self.vector, order
                )

                self.assertEqual(result[3], 0.0)

    def test_15_direction_preserved(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                result = z.normalize_vector(
                    self.vector, order
                )

                reconstructed = (
                    result
                    * z.calculate_norm(
                        self.vector, order
                    )
                )

                np.testing.assert_allclose(
                    reconstructed,
                    self.vector,
                    rtol=1e-12,
                    atol=0.0
                )

    def test_16_idempotence(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                first = z.normalize_vector(
                    self.vector, order
                )

                second = z.normalize_vector(
                    first, order
                )

                np.testing.assert_allclose(
                    first, second
                )

    def test_17_zero_vector_rejected(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    z.normalize_vector(
                        np.zeros(5), order
                    )

    def test_18_invalid_order(self):
        with self.assertRaises(ValueError):
            z.normalize_vector(self.vector, 3)

    def test_19_invalid_vector_type(self):
        with self.assertRaises(TypeError):
            z.normalize_vector([3, 4], 2)

    def test_20_invalid_vector_values(self):
        for vector in (
            np.array([]),
            np.array([np.nan]),
            np.array([np.inf])
        ):
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    z.normalize_vector(vector, 2)


# ============================================================
# 12. TESTY RECZNEJ NORMALIZACJI
# ============================================================

class TestNormalizeManual(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()

    def test_01_manual_l1(self):
        np.testing.assert_allclose(
            z.normalize_vector_manual(
                self.vector, 1
            ),
            self.vector / 24.0
        )

    def test_02_manual_l2(self):
        np.testing.assert_allclose(
            z.normalize_vector_manual(
                self.vector, 2
            ),
            z.EXPECTED_NORMALIZED
        )

    def test_03_manual_linf(self):
        np.testing.assert_allclose(
            z.normalize_vector_manual(
                self.vector, np.inf
            ),
            self.vector / 12.0
        )

    def test_04_unit_norms(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                result = z.normalize_vector_manual(
                    self.vector, order
                )

                self.assertAlmostEqual(
                    np.linalg.norm(result, ord=order),
                    1.0
                )

    def test_05_numpy_agreement(self):
        rng = np.random.default_rng(42)

        for size in (1, 5, 10, 100):
            vector = rng.normal(size=size)

            for order in z.SUPPORTED_ORDERS:
                with self.subTest(
                    size=size, order=order
                ):
                    expected = (
                        vector
                        / np.linalg.norm(
                            vector, ord=order
                        )
                    )

                    np.testing.assert_allclose(
                        z.normalize_vector_manual(
                            vector, order
                        ),
                        expected,
                        rtol=1e-12,
                        atol=0.0
                    )

    def test_06_main_method_agreement(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                np.testing.assert_allclose(
                    z.normalize_vector_manual(
                        self.vector, order
                    ),
                    z.normalize_vector(
                        self.vector, order
                    )
                )

    def test_07_without_numpy_norm(self):
        with patch.object(
            np.linalg,
            "norm",
            side_effect=AssertionError(
                "Metoda reczna wywolala np.linalg.norm"
            )
        ):
            for order in z.SUPPORTED_ORDERS:
                with self.subTest(order=order):
                    result = z.normalize_vector_manual(
                        self.vector, order
                    )

                    self.assertTrue(
                        np.all(np.isfinite(result))
                    )

    def test_08_zero_vector(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                with self.assertRaises(ValueError):
                    z.normalize_vector_manual(
                        np.zeros(5), order
                    )

    def test_09_invalid_order(self):
        with self.assertRaises(ValueError):
            z.normalize_vector_manual(
                self.vector, 3
            )

    def test_10_invalid_type(self):
        with self.assertRaises(TypeError):
            z.normalize_vector_manual([3, 4], 2)

    def test_11_invalid_values(self):
        with self.assertRaises(ValueError):
            z.normalize_vector_manual(
                np.array([np.nan]), 2
            )

    def test_12_input_unchanged(self):
        before = self.vector.copy()

        for order in z.SUPPORTED_ORDERS:
            z.normalize_vector_manual(
                self.vector, order
            )

        np.testing.assert_array_equal(
            self.vector, before
        )


# ============================================================
# 13. TESTY WEKTOROW JEDNOSTKOWYCH
# ============================================================

class TestUnitVector(unittest.TestCase):

    def test_01_unit_l1(self):
        self.assertTrue(
            z.is_unit_vector(
                np.array([0.5, 0.5]), 1
            )
        )

    def test_02_unit_l2(self):
        self.assertTrue(
            z.is_unit_vector(
                np.array([0.6, 0.8]), 2
            )
        )

    def test_03_unit_linf(self):
        self.assertTrue(
            z.is_unit_vector(
                np.array([1.0, -0.5]), np.inf
            )
        )

    def test_04_negative_unit(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertTrue(
                    z.is_unit_vector(
                        np.array([-1.0]), order
                    )
                )

    def test_05_nonunit_vector(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertFalse(
                    z.is_unit_vector(
                        np.array([3.0, 4.0]), order
                    )
                )

    def test_06_zero_vector(self):
        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertFalse(
                    z.is_unit_vector(
                        np.zeros(5), order
                    )
                )

    def test_07_normalized_vectors(self):
        vector = z.create_vector()

        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertTrue(
                    z.is_unit_vector(
                        z.normalize_vector(
                            vector, order
                        ),
                        order
                    )
                )

    def test_08_manual_normalized_vectors(self):
        vector = z.create_vector()

        for order in z.SUPPORTED_ORDERS:
            with self.subTest(order=order):
                self.assertTrue(
                    z.is_unit_vector(
                        z.normalize_vector_manual(
                            vector, order
                        ),
                        order
                    )
                )

    def test_09_tiny_vector(self):
        self.assertFalse(
            z.is_unit_vector(
                np.array([1e-300]), 2
            )
        )

    def test_10_huge_vector(self):
        self.assertFalse(
            z.is_unit_vector(
                np.array([1e300]), 2
            )
        )

    def test_11_overflow_l1(self):
        largest = np.finfo(np.float64).max

        self.assertFalse(
            z.is_unit_vector(
                np.array([largest, largest]), 1
            )
        )

    def test_12_overflow_l2(self):
        largest = np.finfo(np.float64).max

        self.assertFalse(
            z.is_unit_vector(
                np.array([largest, largest]), 2
            )
        )


# ============================================================
# 14. TESTY ZBIORCZEJ NORMALIZACJI
# ============================================================

class TestAllNormalizations(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()

    def test_01_dictionary(self):
        self.assertIsInstance(
            z.calculate_all_normalizations(
                self.vector
            ),
            dict
        )

    def test_02_keys(self):
        self.assertEqual(
            set(
                z.calculate_all_normalizations(
                    self.vector
                )
            ),
            {"L1", "L2", "Linf"}
        )

    def test_03_expected_values(self):
        results = z.calculate_all_normalizations(
            self.vector
        )

        for key, order in zip(
            ("L1", "L2", "Linf"),
            z.SUPPORTED_ORDERS
        ):
            with self.subTest(key=key):
                np.testing.assert_allclose(
                    results[key],
                    self.vector / np.linalg.norm(
                        self.vector, ord=order
                    )
                )

    def test_04_unit_norms(self):
        results = z.calculate_all_normalizations(
            self.vector
        )

        for key, order in zip(
            ("L1", "L2", "Linf"),
            z.SUPPORTED_ORDERS
        ):
            with self.subTest(key=key):
                self.assertTrue(
                    z.is_unit_vector(
                        results[key], order
                    )
                )

    def test_05_independent_arrays(self):
        results = z.calculate_all_normalizations(
            self.vector
        )

        self.assertFalse(
            np.shares_memory(
                results["L1"], results["L2"]
            )
        )

        self.assertFalse(
            np.shares_memory(
                results["L1"], results["Linf"]
            )
        )

        self.assertFalse(
            np.shares_memory(
                results["L2"], results["Linf"]
            )
        )

    def test_06_independent_calls(self):
        first = z.calculate_all_normalizations(
            self.vector
        )

        second = z.calculate_all_normalizations(
            self.vector
        )

        self.assertIsNot(first, second)

        for key in first:
            with self.subTest(key=key):
                self.assertFalse(
                    np.shares_memory(
                        first[key], second[key]
                    )
                )

    def test_07_input_unchanged(self):
        before = self.vector.copy()

        z.calculate_all_normalizations(
            self.vector
        )

        np.testing.assert_array_equal(
            self.vector, before
        )

    def test_08_zero_vector(self):
        with self.assertRaises(ValueError):
            z.calculate_all_normalizations(
                np.zeros(5)
            )


# ============================================================
# 15. TESTY STABILNOSCI NORMALIZACJI
# ============================================================

class TestNormalizationStability(unittest.TestCase):

    def check_normalizations(self, vector, direction):
        direction = np.asarray(
            direction, dtype=np.float64
        )

        for function in (
            z.normalize_vector,
            z.normalize_vector_manual
        ):
            for order in z.SUPPORTED_ORDERS:
                with self.subTest(
                    function=function.__name__,
                    order=order
                ):
                    expected = (
                        direction
                        / np.linalg.norm(
                            direction, ord=order
                        )
                    )

                    result = function(
                        vector, order
                    )

                    self.assertTrue(
                        np.all(np.isfinite(result))
                    )

                    np.testing.assert_allclose(
                        result,
                        expected,
                        rtol=1e-12,
                        atol=0.0
                    )

                    self.assertAlmostEqual(
                        np.linalg.norm(
                            result, ord=order
                        ),
                        1.0
                    )

    def test_01_large_values(self):
        self.check_normalizations(
            np.array([3e200, 4e200]),
            [3, 4]
        )

    def test_02_very_large_values(self):
        self.check_normalizations(
            np.array([3e300, 4e300]),
            [3, 4]
        )

    def test_03_small_values(self):
        self.check_normalizations(
            np.array([3e-200, 4e-200]),
            [3, 4]
        )

    def test_04_very_small_values(self):
        self.check_normalizations(
            np.array([3e-300, 4e-300]),
            [3, 4]
        )

    def test_05_largest_float(self):
        largest = np.finfo(np.float64).max

        self.check_normalizations(
            np.array([largest]),
            [1]
        )

    def test_06_smallest_normal_float(self):
        tiny = np.finfo(np.float64).tiny

        self.check_normalizations(
            np.array([tiny]),
            [1]
        )

    def test_07_smallest_positive_float(self):
        smallest = np.nextafter(0.0, 1.0)

        self.check_normalizations(
            np.array([smallest]),
            [1]
        )

    def test_08_overflow_original_norm(self):
        largest = np.finfo(np.float64).max

        self.check_normalizations(
            np.array([largest, largest]),
            [1, 1]
        )

    def test_09_negative_extreme_values(self):
        largest = np.finfo(np.float64).max

        self.check_normalizations(
            np.array([-largest, largest]),
            [-1, 1]
        )

    def test_10_subnormal_components(self):
        smallest = np.nextafter(0.0, 1.0)

        self.check_normalizations(
            np.array([smallest, smallest]),
            [1, 1]
        )

    def test_11_mixed_scales(self):
        self.check_normalizations(
            np.array([1e200, 1e-200]),
            [1, 0]
        )

    def test_12_integer_minimum(self):
        self.check_normalizations(
            np.array(
                [np.iinfo(np.int64).min],
                dtype=np.int64
            ),
            [-1]
        )


# ============================================================
# 16. TESTY NIEZALEZNOSCI PAMIECI
# ============================================================

class TestNormalizationMemory(unittest.TestCase):

    def check_memory(self, vector):
        before = vector.copy()
        dtype_before = vector.dtype
        writable_before = vector.flags.writeable

        for function in (
            z.normalize_vector,
            z.normalize_vector_manual
        ):
            for order in z.SUPPORTED_ORDERS:
                with self.subTest(
                    function=function.__name__,
                    order=order
                ):
                    first = function(vector, order)
                    second = function(vector, order)

                    self.assertFalse(
                        np.shares_memory(
                            vector, first
                        )
                    )

                    self.assertFalse(
                        np.shares_memory(
                            first, second
                        )
                    )

                    self.assertEqual(
                        first.dtype, np.float64
                    )

                    self.assertEqual(
                        first.shape, vector.shape
                    )

                    np.testing.assert_array_equal(
                        first, second
                    )

                    first[0] = 100.0

                    np.testing.assert_array_equal(
                        vector, before
                    )

                    self.assertNotEqual(
                        second[0], 100.0
                    )

                    self.assertEqual(
                        vector.dtype, dtype_before
                    )

                    self.assertEqual(
                        vector.flags.writeable,
                        writable_before
                    )

    def test_01_int32(self):
        self.check_memory(
            np.array([3, -4], dtype=np.int32)
        )

    def test_02_int64(self):
        self.check_memory(
            np.array([3, -4], dtype=np.int64)
        )

    def test_03_uint64(self):
        self.check_memory(
            np.array([3, 4], dtype=np.uint64)
        )

    def test_04_float32(self):
        self.check_memory(
            np.array([3, -4], dtype=np.float32)
        )

    def test_05_float64(self):
        self.check_memory(
            np.array([3, -4], dtype=np.float64)
        )

    def test_06_noncontiguous(self):
        self.check_memory(
            np.arange(10)[::2]
        )

    def test_07_reversed(self):
        self.check_memory(
            np.arange(5)[::-1]
        )

    def test_08_readonly(self):
        vector = np.array([3.0, -4.0])
        vector.flags.writeable = False

        self.check_memory(vector)


# ============================================================
# 17. TESTY INTEGRACJI MATEMATYCZNEJ
# ============================================================

class TestMathematicalIntegration(unittest.TestCase):

    def setUp(self):
        self.vector = z.create_vector()
        self.norms = z.calculate_all_norms(self.vector)
        self.normalized = z.normalize_l2(self.vector)

    def test_01_original_l1(self):
        self.assertAlmostEqual(
            self.norms["L1"], 24.0
        )

    def test_02_original_l2(self):
        self.assertAlmostEqual(
            self.norms["L2"], np.sqrt(194.0)
        )

    def test_03_original_linf(self):
        self.assertAlmostEqual(
            self.norms["Linf"], 12.0
        )

    def test_04_normalized_values(self):
        np.testing.assert_allclose(
            self.normalized,
            self.vector / np.sqrt(194.0)
        )

    def test_05_normalized_l1(self):
        self.assertAlmostEqual(
            np.linalg.norm(self.normalized, ord=1),
            24.0 / np.sqrt(194.0)
        )

    def test_06_normalized_l2(self):
        self.assertAlmostEqual(
            np.linalg.norm(self.normalized, ord=2),
            1.0
        )

    def test_07_normalized_linf(self):
        self.assertAlmostEqual(
            np.linalg.norm(self.normalized, ord=np.inf),
            12.0 / np.sqrt(194.0)
        )

    def test_08_reconstruction(self):
        np.testing.assert_allclose(
            self.normalized * self.norms["L2"],
            self.vector
        )

    def test_09_original_unchanged(self):
        np.testing.assert_array_equal(
            self.vector, [3, -4, 12, 0, -5]
        )

    def test_10_sum_of_squares(self):
        self.assertAlmostEqual(
            np.sum(self.vector ** 2),
            self.norms["L2"] ** 2
        )

    def test_11_normalized_sum_of_squares(self):
        self.assertAlmostEqual(
            np.sum(self.normalized ** 2),
            1.0
        )

    def test_12_norm_ordering(self):
        self.assertLessEqual(
            self.norms["Linf"],
            self.norms["L2"]
        )

        self.assertLessEqual(
            self.norms["L2"],
            self.norms["L1"]
        )

    def test_13_cauchy_schwarz_bound(self):
        self.assertLessEqual(
            self.norms["L1"],
            np.sqrt(self.vector.size)
            * self.norms["L2"]
        )

    def test_14_cosine_direction(self):
        cosine = (
            np.dot(self.vector, self.normalized)
            / (
                np.linalg.norm(self.vector)
                * np.linalg.norm(self.normalized)
            )
        )

        self.assertAlmostEqual(cosine, 1.0)

    def test_15_random_vectors(self):
        rng = np.random.default_rng(42)

        for size in (1, 2, 5, 10, 100):
            for iteration in range(10):
                vector = rng.normal(size=size)

                for order in z.SUPPORTED_ORDERS:
                    with self.subTest(
                        size=size,
                        iteration=iteration,
                        order=order
                    ):
                        expected_norm = np.linalg.norm(
                            vector, ord=order
                        )

                        actual_norm = z.calculate_norm(
                            vector, order
                        )

                        self.assertAlmostEqual(
                            actual_norm,
                            expected_norm
                        )

                        normalized = z.normalize_vector(
                            vector, order
                        )

                        np.testing.assert_allclose(
                            normalized,
                            vector / expected_norm,
                            rtol=1e-12,
                            atol=0.0
                        )

                        self.assertAlmostEqual(
                            np.linalg.norm(
                                normalized, ord=order
                            ),
                            1.0
                        )


# ============================================================
# 18. TESTY PREZENTACJI PROGRAMU
# ============================================================

class TestProgramPresentation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import subprocess
        import sys
        from pathlib import Path

        program = Path(z.__file__).resolve()

        cls.result = subprocess.run(
            [sys.executable, "-W", "error", str(program)],
            cwd=program.parent,
            capture_output=True,
            text=True,
            timeout=30
        )

        cls.output = cls.result.stdout

    def test_01_output_not_empty(self):
        self.assertTrue(self.output.strip())

    def test_02_lesson_number(self):
        self.assertIn("15", self.output)

    def test_03_task_title(self):
        self.assertIn(
            z.TASK_TITLE.lower(),
            self.output.lower()
        )

    def test_04_l1_label(self):
        self.assertIn("L1", self.output)

    def test_05_l2_label(self):
        self.assertIn("L2", self.output)

    def test_06_linf_label(self):
        self.assertIn("linf", self.output.lower())

    def test_07_l1_value(self):
        self.assertIn("24.000000", self.output)

    def test_08_l2_value(self):
        self.assertIn("13.928388", self.output)

    def test_09_linf_value(self):
        self.assertIn("12.000000", self.output)

    def test_10_unit_norm_value(self):
        self.assertIn("1.000000", self.output)


# ============================================================
# 19. TESTY INTEGRACYJNE PROGRAMU
# ============================================================

class TestProgramIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import subprocess
        import sys
        from pathlib import Path

        program = Path(z.__file__).resolve()

        def run(*arguments):
            return subprocess.run(
                [sys.executable, *arguments],
                cwd=program.parent,
                capture_output=True,
                text=True,
                timeout=30
            )

        cls.standard = run(str(program))

        cls.strict = run(
            "-W", "error", str(program)
        )

        cls.import_result = run(
            "-W", "error", "-c", "import zadanie6"
        )

        cls.repeated = run(str(program))

    def test_01_standard_exit_code(self):
        self.assertEqual(
            self.standard.returncode, 0
        )

    def test_02_standard_stderr(self):
        self.assertEqual(
            self.standard.stderr, ""
        )

    def test_03_strict_exit_code(self):
        self.assertEqual(
            self.strict.returncode, 0
        )

    def test_04_strict_stderr(self):
        self.assertEqual(
            self.strict.stderr, ""
        )

    def test_05_strict_output(self):
        self.assertEqual(
            self.standard.stdout,
            self.strict.stdout
        )

    def test_06_import_exit_code(self):
        self.assertEqual(
            self.import_result.returncode, 0
        )

    def test_07_quiet_import_stdout(self):
        self.assertEqual(
            self.import_result.stdout, ""
        )

    def test_08_quiet_import_stderr(self):
        self.assertEqual(
            self.import_result.stderr, ""
        )

    def test_09_repeated_exit_code(self):
        self.assertEqual(
            self.repeated.returncode, 0
        )

    def test_10_deterministic_output(self):
        self.assertEqual(
            self.standard.stdout,
            self.repeated.stdout
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
