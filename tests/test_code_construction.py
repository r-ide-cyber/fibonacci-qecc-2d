import unittest

import numpy as np

from common.cartesian_product import product_pairs, product_tiles
from common.code_states import build_code, cyclic_orbit
from common.fibonacci import fibonacci_number, inflate, predicted_length, validate_seeds


SEEDS = ("000111", "010101")


class FibonacciConstructionTests(unittest.TestCase):
    def test_simultaneous_substitution_and_theoretical_lengths(self):
        self.assertEqual([fibonacci_number(i) for i in range(7)], [1, 1, 2, 3, 5, 8, 13])
        self.assertEqual(inflate("01", 1), "110")
        self.assertEqual(inflate("01", 2), "10101")
        for seed in (*SEEDS, "00001", "111", "000"):
            for n in range(7):
                with self.subTest(seed=seed, n=n):
                    word = inflate(seed, n)
                    self.assertEqual(len(word), predicted_length(seed, n))
                    if n:
                        self.assertEqual(word.count("0"), inflate(seed, n - 1).count("1"))
        self.assertEqual(inflate(SEEDS[0], 2), "101010101101101")
        self.assertEqual(inflate(SEEDS[1], 2), "101011010110101")

    def test_seed_conditions_include_wrapped_and_self_swaps(self):
        self.assertTrue(validate_seeds(*SEEDS).meets_paper_conditions)
        # Beginning-to-end adjacency is the only way from this A representative to this B class.
        with self.assertWarnsRegex(UserWarning, "相手の巡回同値類"):
            conditions = validate_seeds("000111", "001101")
        self.assertTrue(conditions.equal_counts)
        self.assertTrue(conditions.distinct_cyclic_classes)
        self.assertFalse(conditions.cross_swap_free)
        with self.assertWarnsRegex(UserWarning, "元の巡回同値類"):
            conditions = validate_seeds("0000111", "0010101")
        self.assertTrue(conditions.cross_swap_free)
        self.assertFalse(conditions.self_swap_free)

    def test_cartesian_product_matches_appendix_examples(self):
        encoded = np.array([[3, 2, 3], [1, 0, 1]], dtype=np.uint8)
        pairs = np.array([
            [[1, 1], [1, 0], [1, 1]],
            [[0, 1], [0, 0], [0, 1]],
        ], dtype=np.uint8)
        np.testing.assert_array_equal(product_pairs("10", "101"), pairs)
        np.testing.assert_array_equal(product_tiles("10", "101"), encoded)
        # Eq. (E3) labels the single product ket by the row-major digits of Eq. (E2).
        self.assertEqual(tuple(product_tiles([1, 0], [1, 0, 1]).flat), (3, 2, 3, 1, 0, 1))

    def test_periodic_words_generate_unique_shifts_in_shift_order(self):
        self.assertEqual(["".join(map(str, shift)) for shift in cyclic_orbit("010101")],
                         ["010101", "101010"])
        for n, expected in enumerate(((6, 2), (9, 3), (15, 5), (24, 8))):
            with self.subTest(n=n):
                code = build_code(*SEEDS, n)
                self.assertEqual(tuple(map(len, code.axis_orbits)), expected)

    def test_state_normalization_orthogonality_and_periodic_shifts(self):
        code = build_code(*SEEDS, 2)
        supports = {label: {tiles.tobytes() for tiles in code.placements(label)} for label in code.labels}
        self.assertEqual(tuple(map(len, supports.values())), (225, 75, 75, 25))
        gram = [
            [len(supports[a] & supports[b]) * code.amplitude(a) * code.amplitude(b) for b in code.labels]
            for a in code.labels
        ]
        np.testing.assert_allclose(gram, np.eye(4), rtol=0, atol=1e-14)
        np.testing.assert_array_equal(code.gram_matrix(), np.eye(4))
        np.testing.assert_array_equal(code.placement("AB", 2, 1),
                                      np.roll(code.placement("AB"), (-2, -1), axis=(0, 1)))
        self.assertEqual(code.dimension, 4)

    def test_cyclic_equivalence_collapses_the_space_and_warns(self):
        with self.assertWarnsRegex(UserWarning, "同じ巡回同値類"):
            code = build_code("000111", "001110", 1)
        self.assertFalse(code.is_orthonormal)
        self.assertEqual(code.dimension, 1)
        np.testing.assert_array_equal(code.gram_matrix(), np.ones((4, 4)))

    def test_orbit_memory_guard_runs_before_construction(self):
        with self.assertRaises(MemoryError):
            build_code(*SEEDS, 10, max_orbit_bytes=128)


if __name__ == "__main__":
    unittest.main()
