import unittest
from summarize_ranking import condition_budget, summarize_cells


class RankingSummaryTests(unittest.TestCase):
    def test_shared_candidates_preserve_role_count(self):
        roles = [{"color": "red", "seed": 1, "feature": 5} for _ in range(20)]
        controls = [{"color": "red", "seed": 1, "feature": 5, "nontarget": 7}]
        got = condition_budget(roles, controls)
        self.assertEqual(got["primary_roles"], 20)
        self.assertEqual(got["S"], 2)
        self.assertEqual(got["formal_conditions_with_six_unhook_checks"], 1526)
        self.assertEqual(got["pilot_conditions_with_twelve_unhook_checks"], 88)

    def test_missing_nontarget_not_imputed(self):
        got = condition_budget([{"color": "red", "seed": 1, "feature": 5}],
                               [{"color": "red", "seed": 1, "feature": 5, "nontarget": None}])
        self.assertEqual(got["unique_nontarget"], 0)

    def test_role_retention_and_pair_denominators(self):
        cells = [{"panel": "V1", "seed": 1, "color": "red",
                  "bootstrap": {"selected": {m: [4] * 1001 for m in "ABCDE"}},
                  "halves": {"selected": {m: [4] * 1000 for m in "ABCDE"}}} for _ in range(72)]
        got = summarize_cells(cells)
        self.assertEqual(got["C"]["mean_bootstrap_retention"], 1)
        self.assertEqual(got["C"]["halves_same_id_pairs"], 36000)


if __name__ == "__main__":
    unittest.main()
