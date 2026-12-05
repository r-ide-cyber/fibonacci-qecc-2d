"""Fibonacci語を展開せず、Notebookの目標サイズを解決する。"""

from dataclasses import dataclass
from numbers import Integral
from warnings import warn


SIZE_MODES = ("axis_bits", "sites", "physical_qubits")


def _size_in_units(length: int, mode: str) -> int:
    if mode == "axis_bits":
        return length
    if mode == "sites":
        return length**2
    return 2 * length**2


@dataclass(frozen=True)
class SystemSize:
    """4つの論理ラベルが共有できる正方格子の設定値。"""

    target: int
    mode: str
    inflations: int
    axis_length: int

    @property
    def sites(self) -> int:
        return self.axis_length**2

    @property
    def physical_qubits(self) -> int:
        return 2 * self.sites

    @property
    def actual(self) -> int:
        return _size_in_units(self.axis_length, self.mode)


def _symbol_counts(seed: str, name: str) -> tuple[int, int]:
    if not isinstance(seed, str) or not seed or set(seed) - {"0", "1"}:
        raise ValueError(f"{name} は 0 と 1 からなる空でない文字列を指定してください。")
    return seed.count("0"), seed.count("1")


def resolve_size(target: int, mode: str, seed_a: str, seed_b: str) -> SystemSize:
    """目標以下の最大の共通サイズを選び、同じ長さなら最小の反復回数を採る。"""
    if not isinstance(target, Integral) or isinstance(target, bool):
        raise ValueError("N は整数で指定してください。")
    if mode not in SIZE_MODES:
        raise ValueError(f"N_MODE は {', '.join(SIZE_MODES)} のいずれかです。")

    target = int(target)
    a_zero, a_one = _symbol_counts(seed_a, "SEED_A")
    b_zero, b_one = _symbol_counts(seed_b, "SEED_B")
    if (a_zero, a_one) != (b_zero, b_one):
        warn(
            f"seed の文字数 (k0, k1) が異なります（A={(a_zero, a_one)}, "
            f"B={(b_zero, b_one)}）。Appendix E.1 の同一組成条件を満たしません。",
            stacklevel=2,
        )

    n = 0
    best = None
    while True:
        length_a = a_zero + a_one
        length_b = b_zero + b_one
        required = _size_in_units(max(length_a, length_b), mode)
        if required > target:
            break
        if length_a == length_b and (best is None or length_a > best.axis_length):
            best = SystemSize(target, mode, n, length_a)

        # 0 → 1、1 → 10 で、次の 0 の数は k1、1 の数は k0 + k1。
        a_zero, a_one = a_one, length_a
        b_zero, b_one = b_one, length_b
        n += 1

    if best is not None:
        return best
    if n == 0 and length_a == length_b:
        raise ValueError(f"N={target} ({mode}) は最小有効サイズ {required} 未満です。")
    raise ValueError(
        f"N={target} ({mode}) 以下に A と B の長さが一致する共通サイズがありません。"
        f"目標を超えた最初の段階は n={n}（A={length_a} ビット、B={length_b} ビット）です。"
    )
