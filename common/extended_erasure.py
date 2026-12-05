"""大きな正方形消失の厳密判定と、小窓内のマスクの組合せ計数。"""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np

from .erasure import empty_mask
from .fibonacci import same_cyclic_orbit
from .kl_condition import KLEvaluator


def square_work_bytes(length: int) -> int:
    """二つの窓頻度辞書が同時に最大になる場合の作業メモリ概算。"""
    # Python int の30 bitごとの桁と Counter の項目・再配置の余裕を含む。
    return 2 * length * (192 + 4 * ((length + 29) // 30)) + 16 * length


def _window_counts(word: str, side: int) -> Counter:
    if side == 0:
        return Counter({0: len(word)})
    window_bits = (1 << side) - 1
    value = int(word[:side], 2)
    counts = Counter({value: 1})
    for bit in word[side:] + word[:side - 1]:
        value = ((value << 1) | (bit == "1")) & window_bits
        counts[value] += 1
    return counts


def largest_correctable_square(word_a: str, word_b: str, *, max_work_bytes: int = 192 * 1024**2) -> int:
    """同長の巡回語の積符号について、原点と任意の平行移動で成立する最大辺長。"""
    length = len(word_a)
    if not length or length != len(word_b) or set(word_a + word_b) - {"0", "1"}:
        raise ValueError("同じ長さの空でない二進列が必要です。")
    if same_cyclic_orbit(word_a, word_b):
        raise ValueError("異なる巡回同値類が必要です。")
    estimated = square_work_bytes(length)
    if estimated > max_work_bytes:
        raise MemoryError(f"巡回窓の作業メモリ概算 {estimated:,} bytes が上限 {max_work_bytes:,} bytes を超えます。")

    # 0は空消失で成立し、全消失に当たるLは不成立。成立集合は下方閉鎖。
    low, high = 0, length
    while high - low > 1:
        side = (low + high) // 2
        if _window_counts(word_a, side) == _window_counts(word_b, side):
            low = side
        else:
            high = side
    return low


def _matching_projection_counts(axis_orbits, box_side: int) -> Counter:
    passing = Counter()
    for size in range(box_side + 1):
        for indices in combinations(range(box_side), size):
            count_a, count_b = [Counter(row.tobytes() for row in orbit[:, indices]) for orbit in axis_orbits]
            size_a, size_b = map(len, axis_orbits)
            if all(count_a[key] * size_b == count_b[key] * size_a for key in count_a.keys() | count_b.keys()):
                passing[size] += 1
    return passing


def _covering_choices(rows: int, columns: int, erased: int) -> int:
    """指定の全行・全列に最低1サイトを置く、erased個の選び方。"""
    return sum(
        (-1) ** (rows + columns - i - j) * comb(rows, i) * comb(columns, j) * comb(i * j, erased)
        for i in range(rows + 1) for j in range(columns + 1)
    )


def exact_box_profile(code, box_side: int) -> list[dict]:
    """指定窓内の全マスクを、消失個数ごとに整数で分類する。"""
    if not code.is_orthonormal:
        raise ValueError("4つの直交した論理基底が必要です。")
    if not isinstance(box_side, Integral) or isinstance(box_side, bool) or not 1 <= box_side <= 10:
        raise ValueError("窓の一辺は1以上10以下の整数としてください。")
    if box_side >= code.axis_length:
        raise ValueError("窓の一辺を格子の辺より短くしてください。")

    box_side = int(box_side)
    projected = _matching_projection_counts(code.axis_orbits, box_side)
    site_count = box_side**2
    profile = []
    for m in range(site_count + 1):
        passed = sum(a * b * _covering_choices(i, j, m)
                     for i, a in projected.items() for j, b in projected.items())
        candidates = comb(site_count, m)
        profile.append(dict(box_side=box_side, erased_sites=m, retained_inside_window=site_count - m,
                            passed_masks=passed, total_masks=candidates, kl_rate=passed / candidates))
    return profile


def brute_box_counts(code, side: int) -> list[int]:
    """既存2次元評価器で一枚ずつ照合する。最大は4×4の全65,536枚。"""
    if not isinstance(side, Integral) or isinstance(side, bool) or not 1 <= side <= min(4, code.axis_length):
        raise ValueError("全枚照合の一辺は格子内の1〜4に制限します。")
    engine = KLEvaluator(code)
    mask = empty_mask(code.shape)
    box = mask[:side, :side]
    positions = np.arange(side**2, dtype=np.uint32).reshape(side, side)
    passed = [0] * (side**2 + 1)
    for bits in range(1 << side**2):
        box[:] = (bits >> positions) & 1
        if engine.evaluate(mask).passed:
            passed[bits.bit_count()] += 1
    return passed


def first_column_phase_witness(code):
    """位置不明の単一Z候補を排除する最初の列ペアを厳密分数で返す。"""
    # b_j に作用するZは、行によらず同じ b_j に位相 (-1)**b_j を与える。
    for column in range(1, code.axis_length):
        expectations = []
        for orbit in code.axis_orbits:
            differing = np.count_nonzero(orbit[:, 0] != orbit[:, column])
            expectations.append(Fraction(len(orbit) - 2 * int(differing), len(orbit)))
        if expectations[0] != expectations[1]:
            return column, tuple(expectations)
    return None
