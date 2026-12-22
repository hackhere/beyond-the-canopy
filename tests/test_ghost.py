"""Ghost Population checks: cleaning, BLIND truth kept out, verdict rules, exact field-verification plan."""
import itertools
import unittest

import numpy as np
import pandas as pd

from canopy.ghost.clean import load
from canopy.ghost.run import plan, verdict


class GhostTest(unittest.TestCase):
    def test_clean(self):
        t, log = load()
        self.assertFalse(t['surveys'].survey_id.duplicated().any())
        self.assertTrue(t['detections'].model_score.dropna().between(0, 1).all())
        self.assertFalse(t['reference'].site_id.isin(t['sites'].site_id[t['sites'].split == 'BLIND']).any())
        self.assertEqual(t['habitat'][['canopy_fraction', 'fragmentation']].isna().sum().sum(), 0)

    def test_verdict(self):
        self.assertEqual(verdict(-.3, -.3, .99, 0), 'real decline')
        self.assertEqual(verdict(0, -.3, .99, 0), 'hidden decline')
        self.assertEqual(verdict(-.3, 0, .1, .1), 'false decline')
        self.assertEqual(verdict(.3, .02, 0, .1), 'false increase')
        self.assertEqual(verdict(.2, .15, 0, .6), 'possible increase')
        self.assertEqual(verdict(.02, 0, 0, 0), 'stable')

    def test_plan_is_exact(self):
        rng = np.random.default_rng(0)
        s = pd.DataFrame(dict(site_id=[f'S{i}' for i in range(12)], region=list('AAAABBBBCCCC'),
                              audit_cost=rng.integers(1, 6, 12), value=rng.random(12) * 10))
        budget = 14
        chosen = plan(s, budget=budget, per_region=2)
        best = 0
        for k in range(6, 13):
            for c in itertools.combinations(range(12), k):
                g = s.iloc[list(c)]
                if g.audit_cost.sum() <= budget and (g.region.value_counts().reindex(list('ABC')).fillna(0) >= 2).all():
                    best = max(best, g.value.sum())
        g = s[s.site_id.isin(chosen)]
        self.assertLessEqual(g.audit_cost.sum(), budget)
        self.assertTrue((g.region.value_counts() >= 2).all())
        self.assertAlmostEqual(g.value.sum(), best)


if __name__ == '__main__':
    unittest.main()
