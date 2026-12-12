"""Structural checks for the nested label-budget extension (no training/download)."""
import unittest
from unittest.mock import patch
import numpy as np
from ppi_mnar import core as C, convex as X


class NestedLabels(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(np.arange(10), 6000)

    def test_train_and_validation_remain_nested_without_role_switches(self):
        with patch.object(C, 'mnist', return_value={'labels': self.y}):
            for scenario in C.SCENARIOS:
                for seed in (180, 200):
                    previous_train, previous_val = set(), set()
                    for fraction in (.01, .05, .1, .2):
                        train, val = map(set, C.split(scenario, seed, fraction))
                        visible, pi = C.reveal(self.y, scenario, seed, fraction)
                        self.assertTrue(previous_train <= train)
                        self.assertTrue(previous_val <= val)
                        self.assertFalse(train & val)
                        self.assertEqual(train | val, set(visible))
                        self.assertAlmostEqual(float(pi.sum()), fraction * len(self.y))
                        if scenario == 'mnar_severe':
                            self.assertAlmostEqual(pi[0] / pi[5], 1 / 20)
                        previous_train, previous_val = train, val

    def test_old_default_masks_are_unchanged(self):
        for scenario in C.SCENARIOS:
            rng = np.random.default_rng(np.random.SeedSequence([200, 7730]))
            if scenario == 'mcar':
                old = rng.choice(len(self.y), C.LABEL_BUDGET, replace=False)
            else:
                score = np.where(self.y < 5, C.MNAR_RATIO, 1.)
                pi = C.LABEL_BUDGET * score / score.sum()
                old = rng.permutation(np.flatnonzero(rng.random(len(self.y)) < pi))
            np.testing.assert_array_equal(old, C.reveal(self.y, scenario, 200)[0])

    def test_impossible_fraction_is_rejected(self):
        with self.assertRaises(ValueError):
            C.reveal(self.y, 'mnar_severe', 200, .8)

    def test_precomputation_retains_full_gradient(self):
        rng = np.random.default_rng(9)
        x = np.column_stack([rng.normal(size=(15, 4)), np.ones(15)])
        q = X.softmax(rng.normal(size=(15,10)))
        th = rng.normal(size=(10,5))
        for lam in (.5, 1.):
            p = X.Problem(x,q,np.arange(6),np.arange(6),np.arange(1.,7.),.001,lam)
            full = p.full_grad(th)
            for variant in ('pc','pcall'):
                # Average all singleton item estimators, including regularisation.
                mean = np.mean([p.batch_grad_pc(th,np.array([i]),variant) for i in range(p.M)],axis=0)
                np.testing.assert_allclose(mean,full,atol=2e-15,rtol=2e-15)


if __name__ == '__main__':
    unittest.main()
