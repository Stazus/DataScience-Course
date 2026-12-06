"""Testy jednostkowe - Lekcja 15, Zadanie 3."""

from __future__ import annotations

import io
import math
import unittest
from contextlib import redirect_stdout

import numpy as np

import zadanie3 as z


# ============================================================
# 1. TWORZENIE WEKTOROW
# ============================================================

class TestCreateVectors(unittest.TestCase):

    def setUp(self):
        self.a, self.b = z.create_vectors()

    def test_vector_a(self):
        np.testing.assert_array_equal(self.a, [1, 2, 3])

    def test_vector_b(self):
        np.testing.assert_array_equal(self.b, [4, 5, 6])

    def test_shape_a(self):
        self.assertEqual(self.a.shape, (3,))

    def test_shape_b(self):
        self.assertEqual(self.b.shape, (3,))

    def test_dtype_a(self):
        self.assertEqual(self.a.dtype, np.float64)

    def test_dtype_b(self):
        self.assertEqual(self.b.dtype, np.float64)

    def test_independent_memory(self):
        self.assertFalse(np.shares_memory(self.a, self.b))

    def test_repeatability(self):
        a, b = z.create_vectors()
        np.testing.assert_array_equal(a, self.a)
        np.testing.assert_array_equal(b, self.b)

    def test_independent_calls(self):
        a, b = z.create_vectors()
        self.assertFalse(np.shares_memory(a, self.a))
        self.assertFalse(np.shares_memory(b, self.b))

    def test_mutation_does_not_change_defaults(self):
        self.a[0] = 999
        self.b[0] = 999

        a, b = z.create_vectors()

        np.testing.assert_array_equal(a, [1, 2, 3])
        np.testing.assert_array_equal(b, [4, 5, 6])


# ============================================================
# 2. WALIDACJA WEKTOROW
# ============================================================

class TestValidation(unittest.TestCase):

    def test_valid_float_vector(self):
        z.validate_vector(np.array([1.0, 2.0]))

    def test_valid_integer_vector(self):
        z.validate_vector(np.array([1, 2]))

    def test_valid_unsigned_vector(self):
        z.validate_vector(
            np.array([1, 2], dtype=np.uint64)
        )

    def test_valid_zero_vector(self):
        z.validate_vector(np.zeros(3))

    def test_valid_negative_vector(self):
        z.validate_vector(np.array([-1, -2]))

    def test_valid_single_element(self):
        z.validate_vector(np.array([5]))

    def test_valid_pair(self):
        z.validate_vector_pair(
            np.array([1, 2]),
            np.array([3, 4])
        )

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            z.validate_vector_pair(
                np.ones(2),
                np.ones(3)
            )

    def test_invalid_types(self):
        cases = [
            None,
            [1, 2],
            (1, 2),
            5,
            "vector",
            np.array(["a", "b"]),
            np.array([True, False]),
            np.array([1 + 2j]),
            np.array([1, 2], dtype=object),
        ]

        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.validate_vector(value)

    def test_invalid_values_and_shapes(self):
        cases = [
            np.array([]),
            np.array(5),
            np.ones((2, 2)),
            np.ones((2, 2, 2)),
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
        ]

        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.validate_vector(value)


# ============================================================
# 3. KONWERSJA FLOAT64
# ============================================================

class TestFloat64Conversion(unittest.TestCase):

    def test_integer_conversion(self):
        original = np.array([1, 2, 3], dtype=np.int32)
        result = z.to_float64(original)

        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, original)

    def test_float32_conversion(self):
        original = np.array([1.5, 2.5], dtype=np.float32)
        result = z.to_float64(original)

        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, original)

    def test_independent_copy(self):
        original = np.array([1.0, 2.0])
        result = z.to_float64(original)

        self.assertFalse(np.shares_memory(original, result))

    def test_original_unchanged(self):
        original = np.array([1, 2, 3])
        result = z.to_float64(original)

        result[0] = 999

        np.testing.assert_array_equal(original, [1, 2, 3])

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            z.to_float64([1, 2])

    def test_invalid_value(self):
        with self.assertRaises(ValueError):
            z.to_float64(np.array([np.nan]))


# ============================================================
# 4. ILOCZYN SKALARNY
# ============================================================

class TestDotProduct(unittest.TestCase):

    methods = (
        staticmethod(z.dot_product),
        staticmethod(z.dot_product_operator),
        staticmethod(z.dot_product_vectorized),
    )

    def test_mathematical_cases(self):
        cases = [
            ([1, 2, 3], [4, 5, 6], 32),
            ([1, 0], [0, 1], 0),
            ([1, 2], [2, 4], 10),
            ([1, 2], [-1, -2], -5),
            ([0, 0], [1, 2], 0),
            ([1, 2], [0, 0], 0),
            ([0, 0], [0, 0], 0),
            ([-1, -2], [-3, -4], 11),
            ([-1, 2, -3], [4, -5, 6], -32),
            ([5], [6], 30),
            ([0.5, 1.5], [2, 4], 7),
            ([1e100, 2e100], [3e100, 4e100], 11e200),
            ([1e-100, 2e-100], [3e-100, 4e-100], 11e-200),
            (np.ones(100), np.ones(100) * 2, 200),
        ]

        for method in self.methods:
            for a, b, expected in cases:
                with self.subTest(
                    method=method.__name__,
                    expected=expected
                ):
                    result = method(np.array(a), np.array(b))

                    self.assertTrue(
                        math.isclose(
                            result,
                            expected,
                            rel_tol=1e-10,
                            abs_tol=0.0
                        )
                    )

    def test_integer_overflow_protection(self):
        a = np.array([100, 100], dtype=np.int8)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertEqual(method(a, a), 20000)

    def test_commutativity(self):
        a, b = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(a, b),
                    method(b, a)
                )

    def test_distributivity(self):
        a, b = z.create_vectors()
        c = np.array([7.0, 8.0, 9.0])

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(a, b + c),
                    method(a, b) + method(a, c)
                )

    def test_homogeneity(self):
        a, b = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(3 * a, b),
                    3 * method(a, b)
                )

    def test_cauchy_schwarz(self):
        a, b = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertLessEqual(
                    abs(method(a, b)),
                    z.vector_norm(a) * z.vector_norm(b)
                )

    def test_return_type(self):
        a, b = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertIsInstance(method(a, b), float)

    def test_inputs_unchanged(self):
        a, b = z.create_vectors()
        original_a = a.copy()
        original_b = b.copy()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                method(a, b)

                np.testing.assert_array_equal(a, original_a)
                np.testing.assert_array_equal(b, original_b)

    def test_overflow(self):
        a = np.array([1e308])

        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(a, a)

    def test_invalid_arguments(self):
        cases = [
            (np.ones(2), np.ones(3), ValueError),
            (np.array([]), np.ones(1), ValueError),
            ([1, 2], np.ones(2), TypeError),
            (None, np.ones(2), TypeError),
            (np.ones((2, 2)), np.ones(2), ValueError),
            (np.array([np.nan]), np.ones(1), ValueError),
            (np.array([np.inf]), np.ones(1), ValueError),
            (np.array([1 + 2j]), np.ones(1), TypeError),
        ]

        for method in self.methods:
            for a, b, error in cases:
                with self.subTest(method=method.__name__, a=a, b=b):
                    with self.assertRaises(error):
                        method(a, b)


# ============================================================
# 5. NORMY EUKLIDESOWE
# ============================================================

class TestVectorNorm(unittest.TestCase):

    methods = (
        staticmethod(z.vector_norm),
        staticmethod(z.vector_norm_manual),
        staticmethod(z.vector_norm_dot),
    )

    def test_mathematical_cases(self):
        cases = [
            ([1, 2, 3], math.sqrt(14)),
            ([4, 5, 6], math.sqrt(77)),
            ([3, 4], 5),
            ([0, 0, 0], 0),
            ([1, 0, 0], 1),
            ([-3, -4], 5),
            ([-3, 4], 5),
            ([7], 7),
            ([-7], 7),
            ([0], 0),
            ([0.3, 0.4], 0.5),
            (np.ones(100), 10),
            ([1, 2, 2, 4], 5),
            ([3e100, 4e100], 5e100),
            ([3e200, 4e200], 5e200),
            ([3e307, 4e307], 5e307),
            ([3e-100, 4e-100], 5e-100),
            ([3e-200, 4e-200], 5e-200),
            ([3e-300, 4e-300], 5e-300),
        ]

        for method in self.methods:
            for vector, expected in cases:
                with self.subTest(
                    method=method.__name__,
                    expected=expected
                ):
                    result = method(np.array(vector))

                    self.assertTrue(
                        math.isclose(
                            result,
                            expected,
                            rel_tol=1e-10,
                            abs_tol=0.0
                        )
                    )

    def test_nonnegative(self):
        a, b = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertGreaterEqual(method(a), 0)
                self.assertGreaterEqual(method(b), 0)

    def test_homogeneity(self):
        a, _ = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(-3 * a),
                    3 * method(a)
                )

    def test_triangle_inequality(self):
        a, b = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertLessEqual(
                    method(a + b),
                    method(a) + method(b) + 1e-12
                )

    def test_dot_product_relation(self):
        a, _ = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(a) ** 2,
                    z.dot_product(a, a)
                )

    def test_sign_invariance(self):
        a, _ = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(method(a), method(-a))

    def test_permutation_invariance(self):
        a, _ = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(method(a), method(a[::-1]))

    def test_integer_overflow_protection(self):
        a = np.array([100, 100], dtype=np.int8)

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertAlmostEqual(
                    method(a),
                    math.sqrt(20000)
                )

    def test_input_unchanged(self):
        a, _ = z.create_vectors()
        original = a.copy()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                method(a)
                np.testing.assert_array_equal(a, original)

    def test_return_type(self):
        a, _ = z.create_vectors()

        for method in self.methods:
            with self.subTest(method=method.__name__):
                self.assertIsInstance(method(a), float)

    def test_overflow(self):
        a = np.array([1.7e308, 1.7e308])

        for method in self.methods:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method(a)

    def test_invalid_arguments(self):
        cases = [
            (None, TypeError),
            ([1, 2], TypeError),
            (np.array([]), ValueError),
            (np.ones((2, 2)), ValueError),
            (np.array([np.nan]), ValueError),
            (np.array([np.inf]), ValueError),
            (np.array([1 + 2j]), TypeError),
            (np.array([True]), TypeError),
        ]

        for method in self.methods:
            for value, error in cases:
                with self.subTest(
                    method=method.__name__,
                    value=value
                ):
                    with self.assertRaises(error):
                        method(value)


# ============================================================
# 6. WEKTORY JEDNOSTKOWE
# ============================================================

class TestUnitVector(unittest.TestCase):

    def test_unit_norm(self):
        cases = [
            [1, 2, 3],
            [4, 5, 6],
            [3, 4],
            [-3, -4],
            [-3, 4],
            [7],
            [3e200, 4e200],
            [3e-200, 4e-200],
            [1.7e308, 1.7e308],
            np.ones(100),
        ]

        for values in cases:
            with self.subTest(values=values):
                result = z.unit_vector(np.array(values))
                self.assertAlmostEqual(z.vector_norm(result), 1.0)

    def test_known_unit_vector(self):
        result = z.unit_vector(np.array([3, 4]))
        np.testing.assert_allclose(result, [0.6, 0.8])

    def test_shape(self):
        result = z.unit_vector(np.array([1, 2, 3]))
        self.assertEqual(result.shape, (3,))

    def test_dtype(self):
        result = z.unit_vector(np.array([1, 2, 3]))
        self.assertEqual(result.dtype, np.float64)

    def test_independent_memory(self):
        a = np.array([1.0, 2.0])
        result = z.unit_vector(a)

        self.assertFalse(np.shares_memory(a, result))

    def test_input_unchanged(self):
        a = np.array([3.0, 4.0])
        original = a.copy()

        z.unit_vector(a)

        np.testing.assert_array_equal(a, original)

    def test_zero_vector(self):
        with self.assertRaises(ValueError):
            z.unit_vector(np.zeros(3))

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            z.unit_vector([1, 2])

    def test_invalid_value(self):
        with self.assertRaises(ValueError):
            z.unit_vector(np.array([np.nan]))


# ============================================================
# 7. COSINUS I KAT
# ============================================================

class TestAngles(unittest.TestCase):

    def setUp(self):
        self.a, self.b = z.create_vectors()

    def test_expected_cosine(self):
        expected = 32 / math.sqrt(14 * 77)

        self.assertAlmostEqual(
            z.cosine_similarity(self.a, self.b),
            expected,
            places=12
        )

    def test_expected_radians(self):
        expected = math.acos(32 / math.sqrt(14 * 77))

        self.assertAlmostEqual(
            z.angle_radians(self.a, self.b),
            expected,
            places=12
        )

    def test_expected_degrees(self):
        expected = math.degrees(
            math.acos(32 / math.sqrt(14 * 77))
        )

        self.assertAlmostEqual(
            z.angle_degrees(self.a, self.b),
            expected,
            places=10
        )

    def test_known_angles(self):
        cases = [
            ([1, 0], [2, 0], 0),
            ([1, 0], [math.sqrt(3), 1], 30),
            ([1, 0], [1, 1], 45),
            ([1, 0], [1, math.sqrt(3)], 60),
            ([1, 0], [0, 1], 90),
            ([1, 0], [-1, math.sqrt(3)], 120),
            ([1, 0], [-1, 1], 135),
            ([1, 0], [-math.sqrt(3), 1], 150),
            ([1, 0], [-1, 0], 180),
            ([5], [7], 0),
            ([5], [-7], 180),
            ([1, 1, 0], [1, -1, 0], 90),
            ([1e200, 0], [1e200, 1e200], 45),
            ([1e-200, 0], [1e-200, 1e-200], 45),
        ]

        for a, b, expected in cases:
            with self.subTest(expected=expected, a=a, b=b):
                a = np.array(a)
                b = np.array(b)

                self.assertAlmostEqual(
                    z.cosine_similarity(a, b),
                    math.cos(math.radians(expected)),
                    places=12
                )

                self.assertAlmostEqual(
                    z.angle_radians(a, b),
                    math.radians(expected),
                    delta=1e-7
                )

                self.assertAlmostEqual(
                    z.angle_degrees(a, b),
                    expected,
                    delta=1e-5
                )

    def test_symmetry(self):
        self.assertAlmostEqual(
            z.angle_degrees(self.a, self.b),
            z.angle_degrees(self.b, self.a)
        )

    def test_scaling_invariance(self):
        self.assertAlmostEqual(
            z.angle_degrees(self.a, self.b),
            z.angle_degrees(5 * self.a, 7 * self.b)
        )

    def test_negative_scaling(self):
        self.assertAlmostEqual(
            z.angle_degrees(-self.a, self.b),
            180 - z.angle_degrees(self.a, self.b)
        )

    def test_same_vector(self):
        self.assertAlmostEqual(
            z.angle_degrees(self.a, self.a),
            0,
            delta=1e-5
        )

    def test_opposite_vector(self):
        self.assertAlmostEqual(
            z.angle_degrees(self.a, -self.a),
            180,
            delta=1e-5
        )

    def test_cosine_range(self):
        result = z.cosine_similarity(self.a, self.b)
        self.assertGreaterEqual(result, -1)
        self.assertLessEqual(result, 1)

    def test_radians_range(self):
        result = z.angle_radians(self.a, self.b)
        self.assertGreaterEqual(result, 0)
        self.assertLessEqual(result, math.pi)

    def test_degrees_range(self):
        result = z.angle_degrees(self.a, self.b)
        self.assertGreaterEqual(result, 0)
        self.assertLessEqual(result, 180)

    def test_degree_conversion(self):
        self.assertAlmostEqual(
            z.angle_degrees(self.a, self.b),
            math.degrees(z.angle_radians(self.a, self.b))
        )

    def test_dot_product_reconstruction(self):
        result = (
            z.vector_norm(self.a)
            * z.vector_norm(self.b)
            * z.cosine_similarity(self.a, self.b)
        )

        self.assertAlmostEqual(
            result,
            z.dot_product(self.a, self.b)
        )

    def test_return_types(self):
        methods = [
            z.cosine_similarity,
            z.angle_radians,
            z.angle_degrees,
        ]

        for method in methods:
            with self.subTest(method=method.__name__):
                self.assertIsInstance(
                    method(self.a, self.b),
                    float
                )

    def test_inputs_unchanged(self):
        a = self.a.copy()
        b = self.b.copy()

        z.cosine_similarity(self.a, self.b)
        z.angle_radians(self.a, self.b)
        z.angle_degrees(self.a, self.b)

        np.testing.assert_array_equal(self.a, a)
        np.testing.assert_array_equal(self.b, b)

    def test_zero_vectors(self):
        methods = [
            z.cosine_similarity,
            z.angle_radians,
            z.angle_degrees,
        ]

        zero = np.zeros(3)

        cases = [
            (zero, self.b),
            (self.a, zero),
            (zero, zero),
        ]

        for method in methods:
            for a, b in cases:
                with self.subTest(method=method.__name__, a=a, b=b):
                    with self.assertRaises(ValueError):
                        method(a, b)

    def test_invalid_arguments(self):
        methods = [
            z.cosine_similarity,
            z.angle_radians,
            z.angle_degrees,
        ]

        cases = [
            (np.ones(2), np.ones(3), ValueError),
            (np.array([]), np.ones(1), ValueError),
            ([1, 2], np.ones(2), TypeError),
            (None, np.ones(2), TypeError),
            (np.ones((2, 2)), np.ones(2), ValueError),
            (np.array([np.nan]), np.ones(1), ValueError),
            (np.array([np.inf]), np.ones(1), ValueError),
            (np.array([1 + 2j]), np.ones(1), TypeError),
        ]

        for method in methods:
            for a, b, error in cases:
                with self.subTest(method=method.__name__, a=a, b=b):
                    with self.assertRaises(error):
                        method(a, b)


# ============================================================
# 8. KLASYFIKACJA KATOW
# ============================================================

class TestAngleClassification(unittest.TestCase):

    def test_zero_angle(self):
        self.assertEqual(z.classify_angle(0), "zerowy")

    def test_acute_angle(self):
        self.assertEqual(z.classify_angle(45), "ostry")

    def test_right_angle(self):
        self.assertEqual(z.classify_angle(90), "prosty")

    def test_obtuse_angle(self):
        self.assertEqual(z.classify_angle(135), "rozwarty")

    def test_straight_angle(self):
        self.assertEqual(z.classify_angle(180), "polpelny")

    def test_zero_tolerance(self):
        self.assertEqual(z.classify_angle(1e-6), "zerowy")

    def test_right_angle_tolerance(self):
        self.assertEqual(
            z.classify_angle(90 + 1e-6),
            "prosty"
        )

    def test_straight_angle_tolerance(self):
        self.assertEqual(
            z.classify_angle(180 - 1e-6),
            "polpelny"
        )

    def test_numpy_scalar(self):
        self.assertEqual(
            z.classify_angle(np.float64(45)),
            "ostry"
        )

    def test_invalid_values(self):
        for value in [-1, 181, np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    z.classify_angle(value)

    def test_invalid_types(self):
        for value in [None, "90", True, np.bool_(False), 1j]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    z.classify_angle(value)


# ============================================================
# 9. PREZENTACJA WYNIKOW
# ============================================================

class TestPresentation(unittest.TestCase):

    def setUp(self):
        self.a, self.b = z.create_vectors()
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            self.result = z.print_results(self.a, self.b)

        self.output = buffer.getvalue()

    def test_header(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            z.print_header()

        self.assertTrue(buffer.getvalue().strip())

    def test_return_type(self):
        self.assertIsInstance(self.result, str)

    def test_output_matches_result(self):
        self.assertEqual(self.output, self.result + "\n")

    def test_table_header(self):
        self.assertIn("WYNIKI OBLICZEN", self.result)

    def test_vector_a(self):
        self.assertIn("Wektor a: [1. 2. 3.]", self.result)

    def test_vector_b(self):
        self.assertIn("Wektor b: [4. 5. 6.]", self.result)

    def test_dot_product(self):
        self.assertIn("32.000000", self.result)

    def test_norm_a(self):
        self.assertIn("3.741657", self.result)

    def test_norm_b(self):
        self.assertIn("8.774964", self.result)

    def test_cosine(self):
        self.assertIn("0.974632", self.result)

    def test_radians(self):
        self.assertIn("0.225726", self.result)

    def test_degrees(self):
        self.assertIn("12.933154", self.result)

    def test_classification(self):
        self.assertIn("ostry", self.result)

    def test_all_methods(self):
        labels = [
            "Iloczyn skalarny np.dot()",
            "Iloczyn skalarny @",
            "Iloczyn skalarny np.sum()",
        ]

        for label in labels:
            with self.subTest(label=label):
                self.assertIn(label, self.result)

    def test_separator_width(self):
        separators = [
            line
            for line in self.result.splitlines()
            if line.startswith("=") or line.startswith("-")
        ]

        self.assertTrue(separators)

        for line in separators:
            self.assertEqual(len(line), z.TABLE_WIDTH)

    def test_invalid_pair(self):
        with self.assertRaises(ValueError):
            z.print_results(np.ones(2), np.ones(3))

    def test_zero_vector(self):
        with self.assertRaises(ValueError):
            z.print_results(np.zeros(3), np.ones(3))


# ============================================================
# 10. TESTY INTEGRACYJNE
# ============================================================

class TestIntegration(unittest.TestCase):

    def test_complete_calculation(self):
        a, b = z.create_vectors()

        self.assertEqual(z.dot_product(a, b), 32)

        self.assertAlmostEqual(
            z.vector_norm(a),
            math.sqrt(14)
        )

        self.assertAlmostEqual(
            z.vector_norm(b),
            math.sqrt(77)
        )

        expected_cosine = 32 / math.sqrt(14 * 77)

        self.assertAlmostEqual(
            z.cosine_similarity(a, b),
            expected_cosine
        )

        expected_angle = math.degrees(
            math.acos(expected_cosine)
        )

        self.assertAlmostEqual(
            z.angle_degrees(a, b),
            expected_angle
        )

        self.assertEqual(
            z.classify_angle(z.angle_degrees(a, b)),
            "ostry"
        )

    def test_random_vectors_against_numpy(self):
        rng = np.random.default_rng(42)

        for dimension in [2, 3, 5, 10, 100]:
            for iteration in range(10):
                with self.subTest(
                    dimension=dimension,
                    iteration=iteration
                ):
                    a = rng.normal(size=dimension)
                    b = rng.normal(size=dimension)

                    expected_dot = float(np.dot(a, b))

                    expected_norm_a = float(np.linalg.norm(a))
                    expected_norm_b = float(np.linalg.norm(b))

                    expected_cosine = np.clip(
                        expected_dot
                        / (expected_norm_a * expected_norm_b),
                        -1,
                        1
                    )

                    expected_angle = np.degrees(
                        np.arccos(expected_cosine)
                    )

                    self.assertAlmostEqual(
                        z.dot_product(a, b),
                        expected_dot,
                        places=10
                    )

                    self.assertAlmostEqual(
                        z.vector_norm(a),
                        expected_norm_a,
                        places=10
                    )

                    self.assertAlmostEqual(
                        z.vector_norm(b),
                        expected_norm_b,
                        places=10
                    )

                    self.assertAlmostEqual(
                        z.cosine_similarity(a, b),
                        expected_cosine,
                        places=10
                    )

                    self.assertAlmostEqual(
                        z.angle_degrees(a, b),
                        expected_angle,
                        places=8
                    )

    def test_extreme_vector_angles(self):
        for scale in [1e-300, 1e-200, 1e200, 1e300]:
            with self.subTest(scale=scale):
                a = np.array([scale, 0])
                b = np.array([scale, scale])

                self.assertAlmostEqual(
                    z.angle_degrees(a, b),
                    45,
                    places=10
                )

    def test_consistency_of_all_methods(self):
        a, b = z.create_vectors()

        dot = z.dot_product(a, b)

        self.assertAlmostEqual(dot, z.dot_product_operator(a, b))
        self.assertAlmostEqual(dot, z.dot_product_vectorized(a, b))

        for vector in [a, b]:
            norm = z.vector_norm(vector)

            self.assertAlmostEqual(
                norm,
                z.vector_norm_manual(vector)
            )

            self.assertAlmostEqual(
                norm,
                z.vector_norm_dot(vector)
            )



# ============================================================
# 11. TESTY GLOWNEJ FUNKCJI PROGRAMU
# ============================================================

class TestMain(unittest.TestCase):

    def run_main(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.main()

        return result, buffer.getvalue()

    def test_return_code(self):
        result, _ = self.run_main()
        self.assertEqual(result, 0)

    def test_return_type(self):
        result, _ = self.run_main()
        self.assertIsInstance(result, int)

    def test_success_status(self):
        _, output = self.run_main()
        self.assertIn("STATUS KONCOWY: PASS", output)

    def test_all_checks_passed(self):
        _, output = self.run_main()
        self.assertIn("9/9", output)

    def test_dot_product(self):
        _, output = self.run_main()
        self.assertIn("32.000000", output)

    def test_angle_degrees(self):
        _, output = self.run_main()
        self.assertIn("12.933154", output)

    def test_header(self):
        _, output = self.run_main()
        self.assertIn("LEKCJA 15 - ZADANIE 3", output)

    def test_results_table(self):
        _, output = self.run_main()
        self.assertIn("WYNIKI OBLICZEN", output)

    def test_classification(self):
        _, output = self.run_main()
        self.assertIn("ostry", output)

    def test_repeatability(self):
        result1, output1 = self.run_main()
        result2, output2 = self.run_main()

        self.assertEqual(result1, result2)
        self.assertEqual(output1, output2)

    def test_failure_return_code(self):
        from unittest.mock import patch

        with patch.object(z, "EXPECTED_DOT_PRODUCT", 999.0):
            result, output = self.run_main()

        self.assertEqual(result, 1)
        self.assertIn("STATUS KONCOWY: FAIL", output)
        self.assertIn("6/9", output)

    def test_reference_restored_after_failure(self):
        from unittest.mock import patch

        original = z.EXPECTED_DOT_PRODUCT

        with patch.object(z, "EXPECTED_DOT_PRODUCT", 999.0):
            self.run_main()

        self.assertEqual(z.EXPECTED_DOT_PRODUCT, original)

        result, _ = self.run_main()
        self.assertEqual(result, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
