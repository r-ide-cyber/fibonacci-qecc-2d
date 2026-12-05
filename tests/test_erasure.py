import math
import unittest

import numpy as np

from common.erasure import (
    Projection,
    bernoulli_mask,
    connected_mask,
    diagonal_mask,
    empty_mask,
    fixed_count_mask,
    full_mask,
    mask_features,
    project_mask,
    rectangle_mask,
    square_mask,
    validate_mask,
)


class ErasureTests(unittest.TestCase):
    def test_empty_and_full(self):
        empty = empty_mask((4, 5))
        full = full_mask((4, 5))
        self.assertFalse(empty.any())
        self.assertTrue(full.all())
        for array in (empty, full):
            self.assertEqual(array.dtype, np.bool_)
            self.assertEqual(array.shape, (4, 5))
        self.assertEqual(project_mask(empty), Projection((), (), tuple(range(4)), tuple(range(5))))
        self.assertEqual(project_mask(full), Projection(tuple(range(4)), tuple(range(5)), (), ()))

    def test_rectangle_wraps_along_both_axes(self):
        corner = rectangle_mask((4, 5), 2, 3, origin=(-1, -1))
        expected = {(3, 4), (3, 0), (3, 1), (0, 4), (0, 0), (0, 1)}
        self.assertEqual(set(map(tuple, np.argwhere(corner))), expected)
        square = square_mask((4, 5), 2, origin=(3, 4))
        np.testing.assert_array_equal(square, np.roll(square_mask((4, 5), 2), (3, 4), axis=(0, 1)))

    def test_rectangular_diagonal_length(self):
        short = diagonal_mask((2, 3), origin=(1, 2))
        self.assertEqual(set(map(tuple, np.argwhere(short))), {(1, 2), (0, 0)})
        self.assertTrue(diagonal_mask((2, 3), 6).all())
        with self.assertRaises(ValueError):
            diagonal_mask((2, 3), 7)

    def test_projections_can_overlap(self):
        mask = square_mask((4, 5), 2, origin=(3, 4))
        self.assertEqual(project_mask(mask), Projection((0, 3), (0, 4), tuple(range(4)), tuple(range(5))))
        band = rectangle_mask((4, 5), 2, 5, origin=(3, 4))
        self.assertEqual(project_mask(band), Projection((0, 3), tuple(range(5)), (1, 2), tuple(range(5))))

    def test_random_masks_reproduce_independent_of_global_rng(self):
        for sampler, value in ((connected_mask, 9), (fixed_count_mask, 9), (bernoulli_mask, 0.35)):
            with self.subTest(sampler=sampler.__name__):
                first = np.random.default_rng(42)
                repeated = np.random.default_rng(42)
                for _ in range(4):
                    np.testing.assert_array_equal(sampler((5, 7), value, first), sampler((5, 7), value, repeated))

    def test_random_boundaries_and_fixed_counts(self):
        rng = np.random.default_rng(7)
        for shape in ((1, 1), (1, 5), (4, 5)):
            for sampler in (connected_mask, fixed_count_mask):
                for count in range(math.prod(shape) + 1):
                    with self.subTest(shape=shape, sampler=sampler.__name__, count=count):
                        mask = sampler(shape, count, rng)
                        self.assertEqual(mask.sum(), count)
                        if sampler is connected_mask:
                            self.assertEqual(mask_features(mask)["components"], int(count > 0))
            self.assertFalse(bernoulli_mask(shape, 0, rng).any())
            self.assertTrue(bernoulli_mask(shape, 1, rng).all())

    def test_features_on_wrapping_rectangle(self):
        mask = rectangle_mask((4, 5), 2, 3, origin=(3, 4))
        self.assertEqual(mask_features(mask), {
            "count": 6,
            "erasure_rate": 0.3,
            "projected_rows": 2,
            "projected_columns": 3,
            "longest_vertical_run": 2,
            "longest_horizontal_run": 3,
            "projected_longest_row_run": 2,
            "projected_longest_column_run": 3,
            "covering_rows_start": 3,
            "covering_rows_length": 2,
            "covering_columns_start": 4,
            "covering_columns_length": 3,
            "aspect_ratio": 2 / 3,
            "perimeter": 10,
            "components": 1,
            "fully_erased_rows": 0,
            "fully_erased_columns": 0,
        })

    def test_features_on_disconnected_and_full_width_masks(self):
        mask = diagonal_mask((4, 5))
        features = mask_features(mask)
        self.assertEqual(features["components"], 4)
        self.assertEqual(features["longest_vertical_run"], 1)
        self.assertEqual(features["projected_longest_row_run"], 4)
        self.assertEqual(features["perimeter"], 16)

        band = rectangle_mask((4, 5), 2, 5, origin=(3, 4))
        self.assertEqual(mask_features(band)["fully_erased_rows"], 2)
        self.assertEqual(mask_features(band)["perimeter"], 10)

    def test_features_on_empty_and_full_masks(self):
        empty = mask_features(empty_mask((4, 5)))
        self.assertIsNone(empty["covering_rows_start"])
        self.assertEqual(empty["covering_rows_length"], 0)
        self.assertTrue(math.isnan(empty["aspect_ratio"]))
        self.assertEqual(empty["components"], 0)
        self.assertEqual(empty["perimeter"], 0)

        full = mask_features(full_mask((4, 5)))
        self.assertEqual(full["longest_vertical_run"], 4)
        self.assertEqual(full["longest_horizontal_run"], 5)
        self.assertEqual(full["covering_rows_start"], 0)
        self.assertEqual(full["components"], 1)
        self.assertEqual(full["perimeter"], 0)
        self.assertEqual(full["fully_erased_rows"], 4)
        self.assertEqual(full["fully_erased_columns"], 5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            validate_mask(np.ones((2, 2)))
        with self.assertRaises(ValueError):
            validate_mask(np.ones(2, dtype=bool))
        with self.assertRaises(ValueError):
            validate_mask(empty_mask((2, 3)), shape=(3, 2))
        with self.assertRaises(ValueError):
            empty_mask((0, 5))
        with self.assertRaises(ValueError):
            rectangle_mask((4, 5), 5, 2)
        with self.assertRaises(ValueError):
            fixed_count_mask((4, 5), -1, np.random.default_rng(42))
        with self.assertRaises(ValueError):
            bernoulli_mask((4, 5), float("nan"), np.random.default_rng(42))


if __name__ == "__main__":
    unittest.main()
