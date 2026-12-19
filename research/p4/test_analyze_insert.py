"""Synthetic-only tests for P4b score analysis. No actual result records are read."""
import copy
import unittest
import numpy as np
from analyze_insert import summary, flags, verify_inventory, cohort_metrics, flag_summary
from effect_metrics import scene_indices, id_gap_decomposition


class AnalysisTests(unittest.TestCase):
    def fixture(self):
        effects = np.zeros((6, 2, 4, 6, 5, 3))
        ids = np.zeros((6, 4, 6, 5), dtype=np.int64)
        # RuleA changes in one panel. Opposite scene signs must not cancel gaps.
        effects[:,0,0,:,0,0] = 1
        effects[:,1,0,:,0,0] = -1
        ids[:,0,:,0] = 1
        ids[:,:,:,2] = 2
        return effects, ids

    def test_primary_and_cohorts(self):
        effects, ids = self.fixture()
        indices = scene_indices(2)
        for cohort in [[0,1,2],[3,4,5],list(range(6))]:
            result = cohort_metrics(effects, ids, cohort, indices)
            self.assertEqual(result['panel_gap']['point'][0], .5)
            self.assertEqual(result['panel_gap']['method_minus_A']['point'][2], -.5)
            self.assertEqual(result['panel_gap']['method_minus_A']['ci97_5'][0][2], -.5)
            self.assertEqual(result['panel_gap']['method_minus_A']['ci97_5'][1][2], -.5)
            np.testing.assert_array_equal(result['SAE_gap']['point'], 0)

    def test_paired_indices_not_independent(self):
        indices = scene_indices(2)
        values = np.zeros((6,2,5))
        values[:,:,0] = [1,9]
        values[:,:,2] = values[:,:,0] + .25
        result = summary(values,indices)['method_minus_A']
        self.assertAlmostEqual(result['point'][2], .25)
        np.testing.assert_allclose([result['ci97_5'][0][2],result['ci97_5'][1][2]], .25, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(indices,scene_indices(2))

    def test_changed_ID_decomposition_pools_pairs(self):
        effects, ids = self.fixture()
        result = id_gap_decomposition(effects[...,0],ids,[3,4,5])
        self.assertEqual(result['different_ID_fraction'][0], .5)
        self.assertEqual(result['conditional_gap_when_ID_changes'][0], 1)
        self.assertEqual(result['W'][0], .5)
        self.assertIsNone(result['conditional_gap_when_ID_changes'][2])

    def test_flags_and_eligible_denominator(self):
        self.assertEqual(flags(['blue','green','star'],['red','green','star'],'red'),[1,0,0,1,1])
        self.assertEqual(flags(['red','green','star'],['red','blue','star'],'red'),[0,1,0,0,0])
        values = np.zeros((6,2,4,6,5,5),dtype=np.int64)
        values[...,4] = 1
        values[0,0,0,3,2,0] = 1
        values[0,0,0,3,2,3] = 1
        result = flag_summary(values,[3,4,5])
        self.assertEqual(result['role_denominator_per_rule'],144)
        self.assertEqual(result['counts_by_rule'][2][0],1)
        self.assertEqual(result['toward_target_rate_among_eligible'][2],1/144)

    def test_inventory_actual_rejection_paths(self):
        ids=[f'g{i}' for i in range(120)]
        hashes={gid:'a'*64 for gid in ids}
        completion={'status':'complete','groups':120,'binding':{'panel':'formal','group_ids':ids},
                    'progress':[{'group_id':gid,'sha256':digest} for gid,digest in hashes.items()]}
        qa={'status':'engineering_passed','panel':'formal','groups':120,'stored_conditions':4160,
            'extra_unhook_conditions':6,'question_readouts_including_unhook':12498,'group_sha256':hashes}
        self.assertEqual(verify_inventory(ids,ids,completion,qa),hashes)
        with self.assertRaises(ValueError):
            verify_inventory(ids,ids[:-1],completion,qa)
        wrong=copy.deepcopy(completion)
        wrong['binding']['group_ids']=ids[::-1]
        with self.assertRaises(ValueError):
            verify_inventory(ids,ids,wrong,qa)
        wrong=copy.deepcopy(qa)
        wrong['stored_conditions']=4159
        with self.assertRaises(ValueError):
            verify_inventory(ids,ids,completion,wrong)

    def test_same_ID_and_nonfinite_rejected(self):
        effects,ids=self.fixture()
        effects[0,0,1,3,1,0]=1
        with self.assertRaises(ValueError):
            cohort_metrics(effects,ids,[3,4,5],scene_indices(2))
        with self.assertRaises(ValueError):
            summary(np.full((6,2,5),np.nan),scene_indices(2))


if __name__=='__main__':
    unittest.main()