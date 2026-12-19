import unittest
import numpy as np
from p2_diagonal import measurements, paired_measurements, paired_input

class DiagonalTests(unittest.TestCase):
    def test_constant(self):
        values = measurements(np.ones((2, 3, 3)))
        np.testing.assert_array_equal(values[:, :6], 1)
        np.testing.assert_array_equal(values[:, 6:], 0)
    def test_index(self):
        matrix = np.arange(9).reshape(1, 3, 3)
        expected = [0, 4, 8, 3, 4, 5, -4, -8, -4, -1, -2, -1]
        np.testing.assert_array_equal(measurements(matrix)[0], expected)
    def test_pairing(self):
        full = np.ones((2, 3, 3))
        equal = full * .25
        np.testing.assert_allclose(paired_measurements(full, equal)[:, 2, :6], .75)
    def test_swapping(self):
        a = np.arange(18).reshape(2, 3, 3)
        b = np.zeros_like(a)
        np.testing.assert_array_equal(paired_measurements(a, b)[:, 2], -paired_measurements(b, a)[:, 2])
    def test_unpaired_shape(self):
        with self.assertRaises(ValueError):
            paired_measurements(np.zeros((2, 3, 3)), np.zeros((1, 3, 3)))
    def test_unpaired_ids(self):
        with self.assertRaises(ValueError):
            paired_input([], [])

if __name__ == '__main__':
    unittest.main()