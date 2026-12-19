import unittest
import numpy as np
from selection import frozen_rules, weighted_auc_numerators, select


class SelectionTests(unittest.TestCase):
    def test_archived_self_tests(self):
        self.assertEqual(frozen_rules().self_tests(), 7)

    def test_exact_weighted_ties(self):
        x = np.array([[0., 1.], [1., 2.], [1., 1.], [2., 0.]])
        y = np.array([True, True, False, False])
        w = np.array([2, 1, 3, 1])
        got = weighted_auc_numerators(x, y, w)
        for j in range(2):
            expected = frozen_rules().naive_auc(x[:, j], y, w)
            self.assertEqual(got[j] / 24, expected)

    def fixture(self, g=4):
        x = np.zeros((g, 2))
        x[:g // 2] = [1., 2.]
        y = np.arange(g) < g // 2
        fire = np.ones((g, 2), dtype=int)
        return [x, y, np.arange(g), np.ones(g, dtype=int), fire,
                np.full(g, 10), fire.astype(float), fire]

    def test_full_dictionary_and_id_tie(self):
        result = select(*self.fixture())
        self.assertEqual(result['chosen']['A'], 0)
        self.assertEqual(result['chosen']['C'], 1)
        self.assertEqual(result['status'], 'matched')

    def test_pooled_160(self):
        self.assertEqual(select(*self.fixture(160))['chosen']['C'], 1)

    def test_missing_class(self):
        values = self.fixture()
        values[1][:] = False
        self.assertEqual(select(*values)['status'], 'invalid')

    def test_no_eligible(self):
        values = self.fixture()
        values[4][:] = 0
        self.assertEqual(select(*values)['status'], 'unmatched')

    def test_negative_rejected(self):
        values = self.fixture()
        values[0][0, 0] = -1
        with self.assertRaises(ValueError):
            select(*values)

    def test_bad_group_rejected(self):
        values = self.fixture()
        values[2][0] = 4
        with self.assertRaises(ValueError):
            select(*values)


if __name__ == '__main__':
    unittest.main()
