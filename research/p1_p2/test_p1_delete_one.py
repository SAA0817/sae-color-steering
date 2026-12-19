import unittest
import numpy as np
from p1_delete_one import deletion_weights, effect_lookup

class DeleteOneTests(unittest.TestCase):
    def test_weights(self):
        weights = deletion_weights(4)
        np.testing.assert_array_equal(weights.sum(1), [3, 3, 3, 3])
        np.testing.assert_array_equal(weights.sum(0), [3, 3, 3, 3])
        np.testing.assert_array_equal(np.diag(weights), [0, 0, 0, 0])
    def test_lookup(self):
        self.assertEqual(effect_lookup([1, 2, 1], [.2, .3, .2]), {1: .2, 2: .3})
    def test_missing(self):
        self.assertIsNone(effect_lookup([1], [.2]).get(3))
    def test_inconsistent(self):
        with self.assertRaises(ValueError):
            effect_lookup([1, 1], [.2, .3])
    def test_degenerate(self):
        with self.assertRaises(ValueError):
            deletion_weights(1)

if __name__ == '__main__':
    unittest.main()