import unittest

from common.settings import resolve_size


SEEDS = ("000111", "010101")


class ResolveSizeTests(unittest.TestCase):
    def test_default_dimensions(self):
        size = resolve_size(15, "axis_bits", *SEEDS)
        self.assertEqual((size.inflations, size.axis_length), (2, 15))
        self.assertEqual((size.actual, size.sites, size.physical_qubits), (15, 225, 450))

    def test_exact_and_rounded_targets_in_all_modes(self):
        for mode, exact, below, rounded in (
            ("axis_bits", 15, 14, 9),
            ("sites", 225, 224, 81),
            ("physical_qubits", 450, 449, 162),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(resolve_size(exact, mode, *SEEDS).inflations, 2)
                size = resolve_size(below, mode, *SEEDS)
                self.assertEqual((size.actual, size.inflations), (rounded, 1))

    def test_minimum_in_all_modes(self):
        for mode, minimum in (("axis_bits", 6), ("sites", 36), ("physical_qubits", 72)):
            with self.subTest(mode=mode):
                self.assertEqual(resolve_size(minimum, mode, *SEEDS).inflations, 0)
                with self.assertRaisesRegex(ValueError, f"最小有効サイズ {minimum} 未満"):
                    resolve_size(minimum - 1, mode, *SEEDS)

    def test_scan_sizes(self):
        lengths = [9, 15, 24, 39, 63, 102, 165]
        for n, length in enumerate(lengths, start=1):
            with self.subTest(length=length):
                self.assertEqual(resolve_size(length, "axis_bits", *SEEDS).inflations, n)

    def test_common_seed_composition_can_change(self):
        size = resolve_size(7, "axis_bits", "0001", "0100")
        self.assertEqual((size.inflations, size.axis_length), (1, 5))

    def test_unequal_compositions_only_use_shared_lengths(self):
        with self.assertWarnsRegex(UserWarning, "同一組成"):
            size = resolve_size(15, "axis_bits", "001", "011")
        self.assertEqual((size.inflations, size.axis_length), (0, 3))
        with self.assertWarnsRegex(UserWarning, "同一組成"):
            size = resolve_size(15, "axis_bits", "000", "11")
        self.assertEqual((size.inflations, size.axis_length), (2, 6))
        with self.assertWarnsRegex(UserWarning, "同一組成"):
            with self.assertRaisesRegex(ValueError, "共通サイズがありません"):
                resolve_size(5, "axis_bits", "000", "11")

    def test_first_inflation_is_chosen_if_length_ties(self):
        self.assertEqual(resolve_size(2, "axis_bits", "00", "00").inflations, 0)

    def test_invalid_settings(self):
        cases = (
            (15.5, "axis_bits", *SEEDS),
            (True, "axis_bits", *SEEDS),
            (15, "site", *SEEDS),
            (15, "axis_bits", "", "0"),
            (15, "axis_bits", "0012", "0101"),
        )
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                resolve_size(*case)


if __name__ == "__main__":
    unittest.main()
