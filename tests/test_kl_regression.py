import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

import numpy as np

from common.code_states import build_code
from common.erasure import (
    bernoulli_mask, connected_mask, diagonal_mask, empty_mask, fixed_count_mask,
    full_mask, project_mask, rectangle_mask, square_mask,
)
from common.fibonacci import fibonacci_number
from common.kl_condition import KLEvaluator
from common.partial_trace import direct_reductions


SEEDS = ("000111", "010101")


def retained_signatures(orbit, erased):
    signatures = defaultdict(list)
    for word in orbit:
        signatures[tuple(bit for i, bit in enumerate(word) if i not in erased)].append(
            tuple(word[i] for i in erased)
        )
    return signatures


def diagonal_1d(signatures, orbit_size):
    counts = Counter((left, right) for group in signatures.values() for left in group for right in group)
    return {patterns: Fraction(count, orbit_size) for patterns, count in counts.items()}


class KLEngineRegressionTests(unittest.TestCase):
    def test_empty_full_and_diagonal_erasure(self):
        code = build_code(*SEEDS, 1)
        engine = KLEvaluator(code)
        for mask, expected in (
            (empty_mask(code.shape), (True, True)),
            (full_mask(code.shape), (False, False)),
            (diagonal_mask(code.shape), (False, True)),
        ):
            with self.subTest(erased=int(mask.sum())):
                result = engine.evaluate(mask)
                self.assertEqual((result.diagonal_ok, result.off_diagonal_ok), expected)
                self.assertEqual(result.passed, all(expected))
                self.assertEqual(np.asarray(result.table).shape, (4, 4))

    def test_contiguous_square_guarantees_and_first_failing_square(self):
        for n, largest in ((0, 1), (1, 2), (2, 4), (3, 7)):
            with self.subTest(n=n):
                code = build_code(*SEEDS, n)
                engine = KLEvaluator(code)
                if n:
                    guarantee = fibonacci_number(n) + 1
                    self.assertTrue(engine.evaluate(square_mask(code.shape, guarantee, (-1, -1))).passed)
                self.assertTrue(engine.evaluate(square_mask(code.shape, largest)).passed)
                failed = engine.evaluate(square_mask(code.shape, largest + 1))
                self.assertFalse(failed.diagonal_ok)
                self.assertTrue(failed.off_diagonal_ok)

    def test_periodic_translation_and_transpose_preserve_kl(self):
        code = build_code(*SEEDS, 2)
        engine = KLEvaluator(code)
        for mask in (rectangle_mask(code.shape, 2, 4), rectangle_mask(code.shape, 3, 7)):
            expected = engine.evaluate(mask)
            for translated in (np.roll(mask, (14, -5), axis=(0, 1)), mask.T):
                result = engine.evaluate(translated)
                self.assertEqual((result.passed, result.diagonal_ok, result.off_diagonal_ok),
                                 (expected.passed, expected.diagonal_ok, expected.off_diagonal_ok))

    def test_separable_blocks_match_direct_grouping_in_all_sixteen_entries(self):
        code = build_code(*SEEDS, 0)
        engine = KLEvaluator(code)
        mixed = empty_mask(code.shape)
        mixed[-1, :] = True
        mixed[0, (0, 2)] = True
        projection = project_mask(mixed)
        self.assertEqual(projection.erased_rows, (0, 5))
        self.assertEqual(projection.remaining_rows, (0, 1, 2, 3, 4))
        self.assertEqual(projection.erased_columns, projection.remaining_columns)
        ample = full_mask(code.shape)
        ample[0, 0] = False
        for mask in (empty_mask(code.shape), mixed, ample, full_mask(code.shape)):
            direct = direct_reductions(code, mask)
            separable = engine.reduce(mask)
            self.assertEqual(len(direct), 16)
            for labels, expected in direct.items():
                with self.subTest(sites=int(mask.sum()), labels=labels):
                    observed = separable.operator(*labels).site_entries()
                    self.assertEqual(set(observed), set(expected))
                    for patterns, value in expected.items():
                        self.assertAlmostEqual(observed[patterns], value, places=13)

    def test_existing_1d_two_site_result_and_product_embedding(self):
        # Existing recoverability/KL README: n=3, 144 KL passes out of C(24,2)=276.
        # https://github.com/r-ide-cyber/fibonacci-qecc/blob/main/fibonacci_recoverability_kl/README.md
        code = build_code(*SEEDS, 3)
        orbit_a, orbit_b = (
            {word[shift:] + word[:shift] for shift in range(len(word))} for word in code.words
        )
        engine = KLEvaluator(code)
        count = 0
        for erased in combinations(range(24), 2):
            remaining_a = retained_signatures(orbit_a, erased)
            remaining_b = retained_signatures(orbit_b, erased)
            self.assertEqual(len(remaining_a), len(orbit_a))
            self.assertEqual(len(remaining_b), len(orbit_b))
            self.assertFalse(remaining_a.keys() & remaining_b.keys())
            diag_a = diagonal_1d(remaining_a, len(orbit_a))
            diag_b = diagonal_1d(remaining_b, len(orbit_b))
            diagonal_ok = diag_a == diag_b
            count += diagonal_ok

            # All two-site 1D survivor signatures are injective, so using the full
            # horizontal survivor projection in this 2D embedding has the same marginal.
            embedded = empty_mask(code.shape)
            embedded[0, list(erased)] = True
            self.assertEqual(engine.evaluate(embedded).passed, diagonal_ok, msg=str(erased))
            if erased == (0, 7):
                self.assertEqual(diag_a[(('0', '0'), ('0', '0'))], Fraction(1, 12))
                self.assertNotIn((('0', '0'), ('0', '0')), diag_b)
        self.assertEqual(count, 144)

    def test_rng_reproduces_masks_and_kl_results(self):
        code = build_code(*SEEDS, 0)
        engine = KLEvaluator(code)

        def sample(seed):
            rng = np.random.default_rng(seed)
            return [
                make_mask(code.shape, parameter, rng)
                for _ in range(4)
                for make_mask, parameter in ((fixed_count_mask, 7), (connected_mask, 7), (bernoulli_mask, 0.22))
            ]

        first, repeated = sample(42), sample(42)
        for first_mask, repeated_mask in zip(first, repeated):
            np.testing.assert_array_equal(first_mask, repeated_mask)
            self.assertEqual(engine.evaluate(first_mask).passed, engine.evaluate(repeated_mask).passed)


if __name__ == "__main__":
    unittest.main()
