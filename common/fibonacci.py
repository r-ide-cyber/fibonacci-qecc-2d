"""有限の巡回 Fibonacci 語と Appendix E.1 の seed 条件。"""

from dataclasses import dataclass
from numbers import Integral
from warnings import warn


def _check_word(word: str) -> None:
    if not isinstance(word, str) or not word or set(word) - {"0", "1"}:
        raise ValueError("ビット列は 0 と 1 からなる空でない文字列で指定してください。")


def _check_n(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("インフレーション回数は 0 以上の整数で指定してください。")


def fibonacci_number(n: int) -> int:
    """論文の添字規約 f_0=f_1=1 に従う。"""
    _check_n(n)
    current, following = 1, 1
    for _ in range(n):
        current, following = following, current + following
    return current


def predicted_length(seed: str, n: int) -> int:
    _check_word(seed)
    return seed.count("0") * fibonacci_number(n) + seed.count("1") * fibonacci_number(n + 1)


def inflate(seed: str, n: int) -> str:
    """同時置換 0→1、1→10 を n 回適用する。"""
    _check_word(seed)
    _check_n(n)
    substitution = {"0": "1", "1": "10"}
    word = seed
    for _ in range(n):
        word = "".join(substitution[bit] for bit in word)
    return word


def same_cyclic_orbit(left: str, right: str) -> bool:
    return len(left) == len(right) and left in right + right


def _adjacent_swaps(word: str):
    for i in range(len(word)):
        j = (i + 1) % len(word)
        if word[i] != word[j]:
            swapped = list(word)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            yield "".join(swapped)


@dataclass(frozen=True)
class SeedConditions:
    equal_counts: bool
    distinct_cyclic_classes: bool
    cross_swap_free: bool
    self_swap_free: bool

    @property
    def meets_paper_conditions(self) -> bool:
        return all((self.equal_counts, self.distinct_cyclic_classes,
                    self.cross_swap_free, self.self_swap_free))


def validate_seeds(seed_a: str, seed_b: str, *, emit_warning: bool = True) -> SeedConditions:
    """閉環の隣接交換を、相手・自身の選択巡回類の両方に照合する。"""
    _check_word(seed_a)
    _check_word(seed_b)
    conditions = SeedConditions(
        equal_counts=(seed_a.count("0"), seed_a.count("1")) ==
                     (seed_b.count("0"), seed_b.count("1")),
        distinct_cyclic_classes=not same_cyclic_orbit(seed_a, seed_b),
        cross_swap_free=not any(same_cyclic_orbit(swapped, seed_b) for swapped in _adjacent_swaps(seed_a)),
        self_swap_free=not any(
            same_cyclic_orbit(swapped, seed)
            for seed in (seed_a, seed_b) for swapped in _adjacent_swaps(seed)
        ),
    )
    if emit_warning and not conditions.meets_paper_conditions:
        failures = [label for ok, label in (
            (conditions.equal_counts, "組成が異なる"),
            (conditions.distinct_cyclic_classes, "同じ巡回同値類"),
            (conditions.cross_swap_free, "隣接交換で相手の巡回同値類に入る"),
            (conditions.self_swap_free, "隣接交換で元の巡回同値類に戻る"),
        ) if not ok]
        warn("Appendix E.1 の seed 条件を満たしません（" + "、".join(failures) + "）。", stacklevel=2)
    return conditions
