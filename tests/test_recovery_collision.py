import unittest
from collections import defaultdict
from itertools import combinations, product

import numpy as np

from common.code_states import build_code
from common.collision import collision_pairs
from common.erasure import diagonal_mask, empty_mask, full_mask, rectangle_mask
from common.kl_condition import KLEvaluator
from common.recoverability import candidate_recovery, reconstruct_row_column


SEEDS = ("000111", "010101")


class RecoveryAndCollisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = build_code(*SEEDS, 0)
        cls.layouts = {label: list(cls.code.placements(label)) for label in cls.code.labels}

    def test_row_column_recovers_diagonal_but_kl_fails(self):
        mask = diagonal_mask(self.code.shape)
        tiles = self.code.placement("BA")
        observed = np.where(mask, -1, tiles)
        vertical, horizontal, restored = reconstruct_row_column(observed, mask)
        np.testing.assert_array_equal(vertical, tiles[:, 0] // 2)
        np.testing.assert_array_equal(horizontal, tiles[0, :] % 2)
        np.testing.assert_array_equal(restored, tiles)
        self.assertTrue(candidate_recovery(self.code, mask).all_recovered)
        self.assertFalse(KLEvaluator(self.code).evaluate(mask).passed)

    def test_method_one_unknown_and_candidate_unique(self):
        mask = rectangle_mask(self.code.shape, 1, self.code.axis_length)
        tiles = self.code.placement("BB")
        vertical, _, restored = reconstruct_row_column(tiles, mask)
        self.assertEqual(vertical[0], -1)
        np.testing.assert_array_equal(restored[0, :], np.full(self.code.axis_length, -1))
        result = candidate_recovery(self.code, mask)
        self.assertFalse(result.row_column_complete)
        self.assertTrue(result.all_recovered)

    def test_candidate_counts_match_direct_lookup(self):
        cases = (
            empty_mask(self.code.shape),
            full_mask(self.code.shape),
            ~rectangle_mask(self.code.shape, 2, self.code.axis_length),
        )
        for mask in cases:
            with self.subTest(erased=int(mask.sum())):
                lookup = defaultdict(dict)
                for label, layouts in self.layouts.items():
                    for layout in layouts:
                        lookup[layout[~mask].tobytes()][layout.tobytes()] = label
                total = sum(map(len, lookup.values()))
                unique = sum(len(group) == 1 for group in lookup.values())
                logical = sum(len(group) for group in lookup.values() if len(set(group.values())) == 1)
                result = candidate_recovery(self.code, mask)
                self.assertEqual((result.total_configurations, result.unique_configurations, result.uniquely_labeled_configurations),
                                 (total, unique, logical))
                self.assertEqual(result.logical_only_configurations, logical - unique)
        self.assertGreater(candidate_recovery(self.code, cases[-1]).logical_only_configurations, 0)

    def test_collision_pair_counts_match_direct_counting(self):
        mask = ~rectangle_mask(self.code.shape, 2, 2)
        for region, retained in (("K", mask), ("Kc", ~mask)):
            for row in collision_pairs(self.code, mask, region):
                a, b = (row[key] for key in ("alpha", "beta"))
                left, right = self.layouts[a], self.layouts[b]
                pairs = combinations(left, 2) if a == b else product(left, right)
                total = hits = 0
                for first, second in pairs:
                    if not np.array_equal(first, second):
                        total += 1
                        hits += np.array_equal(first[retained], second[retained])
                with self.subTest(region=region, alpha=a, beta=b):
                    self.assertEqual((row["collision_pairs"], row["possible_pairs"]), (hits, total))

    def test_shared_complete_layouts_are_excluded_from_cross_counts(self):
        with self.assertWarns(UserWarning):
            collapsed = build_code(SEEDS[0], SEEDS[0], 0)
        mask = empty_mask(collapsed.shape)
        result = candidate_recovery(collapsed, mask)
        self.assertEqual((result.total_configurations, result.unique_configurations, result.uniquely_labeled_configurations),
                         (36, 36, 0))
        cross = next(row for row in collision_pairs(collapsed, mask, "Kc") if row["alpha"] != row["beta"])
        self.assertEqual((cross["collision_pairs"], cross["possible_pairs"]), (0, 36 * 35))


if __name__ == "__main__":
    unittest.main()
