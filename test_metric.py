import unittest
from math import log2

import numpy as np

from metric import NDCG


class MetricTests(unittest.TestCase):
    def test_linear_gain_and_ties(self):
        # Items are sorted lexicographically. Equal scores must preserve this order.
        metric = NDCG([1, 3], [2])
        self.assertAlmostEqual(metric([2, 2]), (1 + 3/log2(3))/(3 + 1/log2(3)))
        self.assertEqual(metric([-2, -1]), 1.0)

    def test_cutoff_and_equal_weight(self):
        metric = NDCG([0, 0, 1] + [0]*10 + [3], [2, 1, 11])
        self.assertEqual(metric(np.zeros(14)), 0.5)
        self.assertEqual(metric(metric.y), 1.0)

    def test_against_reference(self):
        rng = np.random.default_rng(2027)
        sizes = rng.integers(1,101,600)
        y = rng.choice([0,1,3], sum(sizes), p=[.96,.03,.01])
        scores = rng.integers(-4, 5, len(y))
        ref = []
        start = 0
        for n in sizes:
            labels = y[start:start+n]
            pred = scores[start:start+n]
            start += n
            if max(labels) == 0:
                continue
            def dcg(order):
                return sum(labels[idx]/log2(i+2) for i,idx in enumerate(order[:10]))
            ref.append(dcg(sorted(range(n),key=lambda j:-pred[j])) /
                       dcg(sorted(range(n),key=lambda j:-labels[j])))
        np.testing.assert_allclose(NDCG(y,sizes).per_search(scores), ref)
