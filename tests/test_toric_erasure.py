import unittest

import numpy as np

from common.code_states import build_code
from common.erasure import rectangle_mask, square_mask
from common.kl_condition import KLEvaluator
from common.toric import evaluate_toric


def _binary_rank(vectors):
    basis = {}
    for vector in vectors:
        while vector:
            pivot = vector.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = vector
                break
            vector ^= basis[pivot]
    return len(basis)


def _winding_by_rank(mask, *, dual):
    """Check whether a torus cut has a nonzero pairing with a closed chain."""
    rows, columns = mask.shape
    edges = [(direction, r, c) for r, c in np.argwhere(mask).tolist() for direction in ("h", "v")]
    bits = {edge: 1 << i for i, edge in enumerate(edges)}

    def binary_vector(edges):
        vector = 0
        for edge in edges:
            vector ^= bits.get(edge, 0)
        return vector

    checks = []
    for r in range(rows):
        for c in range(columns):
            if dual:
                incident = (("h", r, c), ("v", r, (c + 1) % columns),
                            ("h", (r + 1) % rows, c), ("v", r, c))
            else:
                incident = (("h", r, c), ("h", r, (c - 1) % columns),
                            ("v", r, c), ("v", (r - 1) % rows, c))
            checks.append(binary_vector(incident))

    if dual:
        x_cut = binary_vector(("v", r, 0) for r in range(rows))
        y_cut = binary_vector(("h", 0, c) for c in range(columns))
    else:
        x_cut = binary_vector(("h", r, columns - 1) for r in range(rows))
        y_cut = binary_vector(("v", rows - 1, c) for c in range(columns))

    # A cut outside the row space has a nonzero pairing with the kernel.
    return _binary_rank([*checks, x_cut, y_cut]) > _binary_rank(checks)


class ToricErasureTests(unittest.TestCase):
    def test_square_boundaries_at_15_match_the_expected_codes(self):
        code = build_code("000111", "010101", 2)
        fibonacci = KLEvaluator(code)
        for side, expected_fibonacci, expected_toric in ((4, True, True), (5, False, True),
                                                         (14, False, True), (15, False, False)):
            with self.subTest(side=side):
                mask = square_mask(code.shape, side, origin=(13, 12))
                self.assertEqual(fibonacci.evaluate(mask).passed, expected_fibonacci)
                self.assertEqual(evaluate_toric(mask).passed, expected_toric)

    def test_complete_wrapping_line_and_diagonal_orientations(self):
        shorter = rectangle_mask((15, 15), 1, 14)
        self.assertTrue(evaluate_toric(shorter).passed)
        main_diagonal = np.eye(15, dtype=bool)
        self.assertTrue(evaluate_toric(main_diagonal).passed)
        for mask in (rectangle_mask((15, 15), 1, 15), rectangle_mask((15, 15), 15, 1),
                     np.fliplr(main_diagonal)):
            with self.subTest(mask=mask):
                result = evaluate_toric(mask)
                self.assertTrue(result.primal_winding)
                self.assertTrue(result.dual_winding)
                self.assertFalse(result.passed)
                self.assertEqual(result, evaluate_toric(np.roll(mask, (2, 4), axis=(0, 1))))

    def test_all_small_masks_agree_with_binary_rank(self):
        for shape in ((1, 2), (2, 3), (3, 3)):
            count = shape[0] * shape[1]
            for encoded_mask in range(1 << count):
                mask = np.array([bool(encoded_mask >> bit & 1) for bit in range(count)]).reshape(shape)
                with self.subTest(shape=shape, encoded_mask=encoded_mask):
                    result = evaluate_toric(mask)
                    self.assertEqual(result.primal_winding, _winding_by_rank(mask, dual=False))
                    self.assertEqual(result.dual_winding, _winding_by_rank(mask, dual=True))

    def test_requires_a_boolean_site_mask(self):
        with self.assertRaises(ValueError):
            evaluate_toric(np.zeros((5, 5), dtype=int))


if __name__ == "__main__":
    unittest.main()
