import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.code_states import build_code
from common.erasure_studies import run_finite_size, run_performance, run_shapes
from common.kl_condition import KLEvaluator
from common.settings import resolve_size


class _MemoryRun:
    def __init__(self, **settings):
        self.settings = settings

    def table(self, name, rows):
        return pd.DataFrame(rows)

    def checkpoint(self, name, rows, detail):
        pass

    def figure(self, name, figure):
        plt.close(figure)

    def preflight(self, axis_length, mask_budget, *, extra_bytes=0):
        pass


class StudyTests(unittest.TestCase):
    seeds = ("000111", "010101")

    def test_performance_keeps_all_square_sizes_and_reproduces_trials(self):
        code = build_code(*self.seeds, 2)
        rates = [0, 0.05, 0.10, 1]

        def execute():
            return run_performance(code, KLEvaluator(code), _MemoryRun(), rates, 4,
                                   np.random.default_rng(42))

        first, second = execute(), execute()
        pd.testing.assert_frame_equal(first["trials"], second["trials"])
        summary = first["summary"]
        squares = summary.loc[summary["pattern"] == "Square"]
        self.assertEqual(squares["height"].tolist(), list(range(16)))
        self.assertEqual(squares.loc[squares["height"] == 4, "p_kl"].item(), 1)
        self.assertTrue(squares[["ci_low", "ci_high"]].isna().all().all())
        sampled = summary.loc[summary["sampled"]]
        self.assertTrue((sampled["n_trials"] == 4).all())
        self.assertFalse(sampled[["ci_low", "ci_high"]].isna().any().any())

    def test_shape_study_labels_unequal_areas_and_unavailable_shapes(self):
        code = build_code(*self.seeds, 2)
        result = run_shapes(code, KLEvaluator(code), _MemoryRun(shape_count=9), 4,
                            np.random.default_rng(42))
        summary = result["summary"].set_index("pattern")
        self.assertTrue(summary.loc["Square", "count_matches"])
        self.assertFalse(summary.loc["Rectangle", "count_matches"])
        self.assertFalse(summary.loc["Wrapped band", "count_matches"])
        self.assertEqual(result["axis_symmetry"]["transpose_kl_mismatches"].item(), 0)
        self.assertEqual(result["projection_summary"]["observations"].sum(), 4)
        small = run_shapes(code, KLEvaluator(code), _MemoryRun(shape_count=2), 4,
                           np.random.default_rng(42))
        self.assertEqual(set(small["unavailable_shapes"]["pattern"]), {"L shape", "Cross"})

    def test_finite_guarantee_applies_only_at_eligible_sizes(self):
        sizes = [resolve_size(target, "axis_bits", *self.seeds) for target in (6, 7, 15)]
        result = run_finite_size(*self.seeds, sizes, _MemoryRun(), 1e-10, [0, 0.05, 1], 3, 42)
        summary = result["size_summary"].set_index("axis_length")
        self.assertEqual(set(summary.index), {6, 15})
        self.assertFalse(summary.loc[6, "guarantee_applicable"])
        self.assertTrue(pd.isna(summary.loc[6, "theory_guaranteed_side"]))
        self.assertTrue(summary.loc[15, "guarantee_applicable"])
        self.assertEqual(summary.loc[15, "maximum_square_side"], 4)
        self.assertEqual(summary.loc[15, "theory_guaranteed_side"], 3)


if __name__ == "__main__":
    unittest.main()
