"""
LearnIT - Data Scientist
Lekcja 15 - Zadanie 1

Testy jednostkowe operacji na wektorach 2D.

Uruchomienie:
    python -m unittest zadanie1_test -v
"""

import io
import unittest

from contextlib import redirect_stdout

import numpy as np

import zadanie1 as z


# ============================================================
# 1. TESTY KONFIGURACJI
# ============================================================

class TestConfiguration(unittest.TestCase):

    def test_lesson_number(self):
        self.assertEqual(z.LESSON_NUMBER, 15)

    def test_task_number(self):
        self.assertEqual(z.TASK_NUMBER, 1)

    def test_decimal_places(self):
        self.assertEqual(z.DECIMAL_PLACES, 4)

    def test_table_width(self):
        self.assertEqual(z.TABLE_WIDTH, 70)

    def test_task_title(self):
        self.assertIsInstance(z.TASK_TITLE, str)
        self.assertTrue(z.TASK_TITLE.strip())

    def test_print_header(self):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            z.print_header()

        output = buffer.getvalue()

        self.assertIn("LEARNIT", output)
        self.assertIn("DATA SCIENTIST", output)
        self.assertIn("LEKCJA 15", output)
        self.assertIn("ZADANIE 1", output)
        self.assertIn("NumPy", output)


# ============================================================
# 2. TESTY TWORZENIA WEKTOROW
# ============================================================

class TestCreateVectors(unittest.TestCase):

    def setUp(self):
        self.v1, self.v2 = z.create_vectors()

    def test_v1_type(self):
        self.assertIsInstance(self.v1, np.ndarray)

    def test_v2_type(self):
        self.assertIsInstance(self.v2, np.ndarray)

    def test_v1_shape(self):
        self.assertEqual(self.v1.shape, (2,))

    def test_v2_shape(self):
        self.assertEqual(self.v2.shape, (2,))

    def test_v1_values(self):
        np.testing.assert_array_equal(
            self.v1, [3, 4]
        )

    def test_v2_values(self):
        np.testing.assert_array_equal(
            self.v2, [1, 2]
        )

    def test_independent_vectors(self):
        self.assertFalse(
            np.shares_memory(self.v1, self.v2)
        )

    def test_independent_calls(self):
        other_v1, other_v2 = z.create_vectors()

        self.assertFalse(
            np.shares_memory(self.v1, other_v1)
        )

        self.assertFalse(
            np.shares_memory(self.v2, other_v2)
        )


# ============================================================
# 3. TESTY OPERACJI WEKTOROWYCH
# ============================================================

class TestVectorOperations(unittest.TestCase):

    def setUp(self):
        self.v1, self.v2 = z.create_vectors()

        self.suma, self.roznica = (
            z.calculate_vector_operations(
                self.v1, self.v2
            )
        )

    def test_sum(self):
        np.testing.assert_array_equal(
            self.suma, [4, 6]
        )

    def test_difference(self):
        np.testing.assert_array_equal(
            self.roznica, [2, 2]
        )

    def test_sum_type(self):
        self.assertIsInstance(
            self.suma, np.ndarray
        )

    def test_difference_type(self):
        self.assertIsInstance(
            self.roznica, np.ndarray
        )

    def test_sum_shape(self):
        self.assertEqual(self.suma.shape, (2,))

    def test_difference_shape(self):
        self.assertEqual(self.roznica.shape, (2,))

    def test_input_vectors_unchanged(self):
        np.testing.assert_array_equal(
            self.v1, [3, 4]
        )

        np.testing.assert_array_equal(
            self.v2, [1, 2]
        )

    def test_commutative_addition(self):
        reverse_sum, _ = (
            z.calculate_vector_operations(
                self.v2, self.v1
            )
        )

        np.testing.assert_array_equal(
            self.suma, reverse_sum
        )

    def test_reverse_difference(self):
        _, reverse_difference = (
            z.calculate_vector_operations(
                self.v2, self.v1
            )
        )

        np.testing.assert_array_equal(
            reverse_difference, -self.roznica
        )

    def test_reconstruct_v1(self):
        np.testing.assert_array_equal(
            self.roznica + self.v2,
            self.v1
        )

    def test_reconstruct_v2(self):
        np.testing.assert_array_equal(
            self.suma - self.v1,
            self.v2
        )

    def test_zero_vector(self):
        zero = np.zeros(2)

        suma, roznica = (
            z.calculate_vector_operations(
                self.v1, zero
            )
        )

        np.testing.assert_array_equal(
            suma, self.v1
        )

        np.testing.assert_array_equal(
            roznica, self.v1
        )

    def test_invalid_v1_type(self):
        with self.assertRaises(TypeError):
            z.calculate_vector_operations(
                [3, 4], self.v2
            )

    def test_invalid_v2_type(self):
        with self.assertRaises(TypeError):
            z.calculate_vector_operations(
                self.v1, [1, 2]
            )

    def test_invalid_shapes(self):
        invalid_vectors = [
            np.array([]),
            np.array([1]),
            np.array([1, 2, 3]),
            np.array([[1, 2]])
        ]

        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    z.calculate_vector_operations(
                        vector, self.v2
                    )

                with self.assertRaises(ValueError):
                    z.calculate_vector_operations(
                        self.v1, vector
                    )


# ============================================================
# 4. TESTY NORM L2
# ============================================================

class TestVectorNorms(unittest.TestCase):

    def setUp(self):
        self.v1, self.v2 = z.create_vectors()

        self.suma, self.roznica = (
            z.calculate_vector_operations(
                self.v1, self.v2
            )
        )

        self.norms = z.calculate_vector_norms(
            self.v1,
            self.v2,
            self.suma,
            self.roznica
        )

    def test_norm_v1(self):
        self.assertAlmostEqual(
            self.norms["v1"], 5.0
        )

    def test_norm_v2(self):
        self.assertAlmostEqual(
            self.norms["v2"], np.sqrt(5)
        )

    def test_norm_sum(self):
        self.assertAlmostEqual(
            self.norms["suma"], np.sqrt(52)
        )

    def test_norm_difference(self):
        self.assertAlmostEqual(
            self.norms["roznica"], np.sqrt(8)
        )

    def test_result_dictionary(self):
        self.assertIsInstance(self.norms, dict)

        self.assertEqual(
            set(self.norms),
            {"v1", "v2", "suma", "roznica"}
        )

    def test_result_types(self):
        for value in self.norms.values():
            self.assertIsInstance(value, float)

    def test_nonnegative_norms(self):
        for value in self.norms.values():
            self.assertGreaterEqual(value, 0)

    def test_zero_vector(self):
        self.assertEqual(
            z.calculate_l2_norm(np.zeros(2)),
            0.0
        )

    def test_unit_vectors(self):
        for vector in ([1, 0], [0, 1]):
            with self.subTest(vector=vector):
                self.assertAlmostEqual(
                    z.calculate_l2_norm(
                        np.array(vector)
                    ),
                    1.0
                )

    def test_negative_vector(self):
        self.assertAlmostEqual(
            z.calculate_l2_norm(
                np.array([-3, -4])
            ),
            5.0
        )

    def test_fractional_vector(self):
        self.assertAlmostEqual(
            z.calculate_l2_norm(
                np.array([1.5, 2.0])
            ),
            2.5
        )

    def test_opposite_vector(self):
        self.assertAlmostEqual(
            z.calculate_l2_norm(-self.v1),
            self.norms["v1"]
        )

    def test_scalar_multiplication(self):
        for scalar in (-3, -1, 0, 1, 2, 5):
            with self.subTest(scalar=scalar):
                self.assertAlmostEqual(
                    z.calculate_l2_norm(
                        scalar * self.v1
                    ),
                    abs(scalar) * self.norms["v1"]
                )

    def test_triangle_inequality(self):
        self.assertLessEqual(
            self.norms["suma"],
            self.norms["v1"] + self.norms["v2"]
        )

    def test_pythagorean_formula(self):
        for vector in (
            self.v1,
            self.v2,
            self.suma,
            self.roznica
        ):
            with self.subTest(vector=vector):
                expected = np.sqrt(
                    np.sum(vector ** 2)
                )

                self.assertAlmostEqual(
                    z.calculate_l2_norm(vector),
                    expected
                )

    def test_distance_between_vectors(self):
        self.assertAlmostEqual(
            self.norms["roznica"],
            np.linalg.norm(self.v1 - self.v2)
        )

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            z.calculate_l2_norm([3, 4])

    def test_invalid_shapes(self):
        invalid_vectors = [
            np.array([]),
            np.array([1]),
            np.array([1, 2, 3]),
            np.array([[3, 4]])
        ]

        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    z.calculate_l2_norm(vector)

    def test_invalid_dtypes(self):
        invalid_vectors = [
            np.array(["3", "4"]),
            np.array([3 + 1j, 4]),
            np.array([True, False])
        ]

        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(TypeError):
                    z.calculate_l2_norm(vector)

    def test_nonfinite_values(self):
        invalid_vectors = [
            np.array([np.nan, 4]),
            np.array([np.inf, 4]),
            np.array([3, -np.inf])
        ]

        for vector in invalid_vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    z.calculate_l2_norm(vector)

    def test_input_unchanged(self):
        vector = np.array([3, 4])
        before = vector.copy()

        z.calculate_l2_norm(vector)

        np.testing.assert_array_equal(
            vector, before
        )


# ============================================================
# 5. TESTY WIZUALIZACJI ASCII
# ============================================================

class TestAsciiVisualization(unittest.TestCase):

    def setUp(self):
        self.v1, self.v2 = z.create_vectors()

        self.suma, self.roznica = (
            z.calculate_vector_operations(
                self.v1, self.v2
            )
        )

        self.vectors = (
            self.v1,
            self.v2,
            self.suma,
            self.roznica
        )

        self.result = self.render(
            *self.vectors,
            labels=[
                "v1", "v2", "suma", "roznica"
            ]
        )

    def render(self, *vectors, labels=None):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.narysuj_wektory_2d(
                *vectors,
                labels=labels
            )

        self.assertEqual(
            buffer.getvalue(),
            result + "\n"
        )

        return result

    @staticmethod
    def get_cell(result, x, y):
        lines = result.splitlines()

        axis = next(
            line for line in lines
            if line.endswith("  X")
        )

        coordinates = [
            int(value)
            for value in axis.split()[:-1]
        ]

        for line in lines:
            parts = line.split()

            if parts and parts[0] == str(y):
                return parts[
                    1 + coordinates.index(x)
                ]

        raise AssertionError(
            "Nie znaleziono wspolrzednych."
        )

    def test_result_type(self):
        self.assertIsInstance(self.result, str)

    def test_header(self):
        self.assertIn(
            "WIZUALIZACJA WEKTOROW 2D",
            self.result
        )

    def test_legend(self):
        self.assertIn("LEGENDA:", self.result)

    def test_endpoint_v1(self):
        self.assertEqual(
            self.get_cell(self.result, 3, 4),
            "A"
        )

    def test_endpoint_v2(self):
        self.assertEqual(
            self.get_cell(self.result, 1, 2),
            "B"
        )

    def test_endpoint_sum(self):
        self.assertEqual(
            self.get_cell(self.result, 4, 6),
            "C"
        )

    def test_endpoint_difference(self):
        self.assertEqual(
            self.get_cell(self.result, 2, 2),
            "D"
        )

    def test_origin(self):
        self.assertEqual(
            self.get_cell(self.result, 0, 0),
            "O"
        )

    def test_legend_coordinates(self):
        expected = [
            "A - v1: [3, 4]",
            "B - v2: [1, 2]",
            "C - suma: [4, 6]",
            "D - roznica: [2, 2]"
        ]

        for entry in expected:
            with self.subTest(entry=entry):
                self.assertIn(entry, self.result)

    def test_overlapping_paths(self):
        self.assertEqual(
            self.get_cell(self.result, 2, 3),
            "*"
        )

    def test_negative_vector(self):
        result = self.render(
            np.array([-3, -4])
        )

        self.assertEqual(
            self.get_cell(result, -3, -4),
            "A"
        )

    def test_zero_vector(self):
        result = self.render(
            np.array([0, 0])
        )

        self.assertEqual(
            self.get_cell(result, 0, 0),
            "O"
        )

        self.assertIn("[0, 0]", result)

    def test_overlapping_endpoints(self):
        result = self.render(
            np.array([3, 3]),
            np.array([3, 3])
        )

        self.assertEqual(
            self.get_cell(result, 3, 3),
            "*"
        )

    def test_horizontal_vector(self):
        result = self.render(
            np.array([3, 0])
        )

        self.assertEqual(
            self.get_cell(result, 3, 0),
            "A"
        )

    def test_vertical_vector(self):
        result = self.render(
            np.array([0, 3])
        )

        self.assertEqual(
            self.get_cell(result, 0, 3),
            "A"
        )

    def test_default_labels(self):
        result = self.render(self.v1)

        self.assertIn(
            "A - v1: [3, 4]",
            result
        )

    def test_input_unchanged(self):
        before = [
            vector.copy()
            for vector in self.vectors
        ]

        self.render(*self.vectors)

        for original, copy in zip(
            self.vectors, before
        ):
            np.testing.assert_array_equal(
                original, copy
            )

    def test_no_vectors(self):
        with self.assertRaises(ValueError):
            self.render()

    def test_invalid_label_count(self):
        with self.assertRaises(ValueError):
            self.render(
                self.v1,
                self.v2,
                labels=["v1"]
            )

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            self.render([3, 4])

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            self.render(
                np.array([1, 2, 3])
            )

    def test_nonfinite_values(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.render(
                        np.array([value, 2])
                    )

    def test_fractional_coordinates(self):
        with self.assertRaises(ValueError):
            self.render(
                np.array([1.5, 2])
            )

    def test_grid_size_limit(self):
        with self.assertRaises(ValueError):
            self.render(
                np.array([100, 100])
            )

    def test_vector_count_limit(self):
        with self.assertRaises(ValueError):
            self.render(
                *([self.v1] * 27)
            )


# ============================================================
# 6. TESTY TABELI WYNIKOW
# ============================================================

class TestResultsTable(unittest.TestCase):

    def setUp(self):
        self.v1, self.v2 = z.create_vectors()

        self.suma, self.roznica = (
            z.calculate_vector_operations(
                self.v1, self.v2
            )
        )

        self.vectors = (
            self.v1,
            self.v2,
            self.suma,
            self.roznica
        )

        self.result = self.render(*self.vectors)
        self.rows = self.parse_rows(self.result)

    def render(self, *vectors):
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            result = z.print_results_table(
                *vectors
            )

        self.assertEqual(
            buffer.getvalue(),
            result + "\n"
        )

        return result

    @staticmethod
    def parse_rows(result):
        return {
            line.split()[0]: line.split()[1:]
            for line in result.splitlines()
            if line.split()
            and line.split()[0] in (
                "v1", "v2", "Suma", "Roznica"
            )
        }

    def test_result_type(self):
        self.assertIsInstance(self.result, str)

    def test_header(self):
        self.assertIn(
            "PODSUMOWANIE OPERACJI",
            self.result
        )

    def test_columns(self):
        self.assertEqual(
            self.result.splitlines()[3].split(),
            ["Wektor", "X", "Y", "Norma", "L2"]
        )

    def test_row_count(self):
        self.assertEqual(len(self.rows), 4)

    def test_v1_row(self):
        self.assertEqual(
            self.rows["v1"],
            ["3", "4", "5.0000"]
        )

    def test_v2_row(self):
        self.assertEqual(
            self.rows["v2"],
            ["1", "2", "2.2361"]
        )

    def test_sum_row(self):
        self.assertEqual(
            self.rows["Suma"],
            ["4", "6", "7.2111"]
        )

    def test_difference_row(self):
        self.assertEqual(
            self.rows["Roznica"],
            ["2", "2", "2.8284"]
        )

    def test_decimal_precision(self):
        for row in self.rows.values():
            self.assertEqual(
                len(row[2].split(".")[1]),
                z.DECIMAL_PLACES
            )

    def test_separator_width(self):
        for line in self.result.splitlines():
            if set(line) in ({"="}, {"-"}):
                self.assertEqual(
                    len(line),
                    z.TABLE_WIDTH
                )

    def test_data_row_width(self):
        for line in self.result.splitlines():
            parts = line.split()

            if parts and parts[0] in self.rows:
                self.assertEqual(
                    len(line),
                    z.TABLE_WIDTH
                )

    def test_zero_vector(self):
        result = self.render(
            np.zeros(2),
            self.v2,
            self.suma,
            self.roznica
        )

        rows = self.parse_rows(result)

        self.assertEqual(
            rows["v1"],
            ["0", "0", "0.0000"]
        )

    def test_negative_vector(self):
        result = self.render(
            np.array([-3, -4]),
            self.v2,
            self.suma,
            self.roznica
        )

        rows = self.parse_rows(result)

        self.assertEqual(
            rows["v1"],
            ["-3", "-4", "5.0000"]
        )

    def test_fractional_vector(self):
        result = self.render(
            np.array([1.5, 2.0]),
            self.v2,
            self.suma,
            self.roznica
        )

        rows = self.parse_rows(result)

        self.assertEqual(
            rows["v1"],
            ["1.5", "2", "2.5000"]
        )

    def test_input_unchanged(self):
        before = [
            vector.copy()
            for vector in self.vectors
        ]

        self.render(*self.vectors)

        for original, copy in zip(
            self.vectors, before
        ):
            np.testing.assert_array_equal(
                original, copy
            )

    def test_invalid_type(self):
        with self.assertRaises(TypeError):
            self.render(
                [3, 4],
                self.v2,
                self.suma,
                self.roznica
            )

    def test_invalid_shapes(self):
        for vector in (
            np.array([]),
            np.array([1]),
            np.array([1, 2, 3])
        ):
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    self.render(
                        vector,
                        self.v2,
                        self.suma,
                        self.roznica
                    )

    def test_invalid_dtype(self):
        with self.assertRaises(TypeError):
            self.render(
                np.array(["a", "b"]),
                self.v2,
                self.suma,
                self.roznica
            )

    def test_nonfinite_values(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.render(
                        np.array([value, 2]),
                        self.v2,
                        self.suma,
                        self.roznica
                    )


# ============================================================
# 7. URUCHOMIENIE TESTOW
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
