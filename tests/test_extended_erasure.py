import unittest
from math import comb

from common.code_states import build_code
from common.erasure import square_mask
from common.extended_erasure import (
    brute_box_counts,
    exact_box_profile,
    first_column_phase_witness,
    largest_correctable_square,
)
from common.fibonacci import inflate
from common.kl_condition import KLEvaluator


BASELINE = "000111", "010101"


class ExtendedErasureTests(unittest.TestCase):
    def test_large_square_algorithm_matches_the_2d_boundary(self):
        seed_pairs = (BASELINE, ("00001111", "01010101"), ("00010111", "00011101"))
        for pair in seed_pairs:
            for n in (0, 2, 4):
                with self.subTest(pair=pair, n=n):
                    code = build_code(*pair, n)
                    side = largest_correctable_square(*code.words)
                    evaluator = KLEvaluator(code)
                    self.assertTrue(evaluator.evaluate(square_mask(code.shape, side, (-1, -1))).passed)
                    self.assertFalse(evaluator.evaluate(square_mask(code.shape, side + 1)).passed)

    def test_work_budget_is_checked(self):
        words = tuple(inflate(seed, 4) for seed in BASELINE)
        with self.assertRaises(MemoryError):
            largest_correctable_square(*words, max_work_bytes=100)

    def test_profile_agrees_with_direct_enumeration_in_both_directions(self):
        for n in (0, 2):
            code = build_code(*BASELINE, n)
            rows = exact_box_profile(code, 3)
            self.assertEqual([row["passed_masks"] for row in rows], brute_box_counts(code, 3))

    def test_default_five_square_counts_match_corner_subsets(self):
        code = build_code(*BASELINE, 2)
        for row in exact_box_profile(code, 5):
            m = row["erased_sites"]
            self.assertEqual(row["passed_masks"], 4 * comb(16, m) - 4 * comb(12, m) + comb(9, m))

    def test_phase_witness_uses_distinct_diagonal_expectations(self):
        code = build_code(*BASELINE, 2)
        column, expectations = first_column_phase_witness(code)
        self.assertEqual(column, 4)
        self.assertEqual(tuple(map(str, expectations)), ("-1/15", "-3/5"))


if __name__ == "__main__":
    unittest.main()
