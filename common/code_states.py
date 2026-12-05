"""巡回軌道の直積で、等振幅状態の支持を保持する。"""

from dataclasses import dataclass
from itertools import product
from math import sqrt
from typing import ClassVar

import numpy as np

from .cartesian_product import as_bits, product_tiles
from .fibonacci import SeedConditions, inflate, predicted_length, same_cyclic_orbit, validate_seeds


def cyclic_orbit(word: str) -> np.ndarray:
    """左への変位順に並べ、最小周期以降の重複を除く。"""
    bits = as_bits(word)
    period = (word + word).find(word, 1)
    orbit = np.empty((period, len(word)), dtype=np.uint8)
    doubled = np.tile(bits, 2)
    for shift in range(period):
        orbit[shift] = doubled[shift:shift + len(word)]
    orbit.setflags(write=False)
    return orbit


@dataclass(frozen=True)
class CodeSpace:
    words: tuple[str, str]
    axis_orbits: tuple[np.ndarray, np.ndarray]
    seed_conditions: SeedConditions
    inflations: int

    labels: ClassVar[tuple[str, ...]] = ("AA", "AB", "BA", "BB")

    @property
    def axis_length(self) -> int:
        return len(self.words[0])

    @property
    def shape(self) -> tuple[int, int]:
        return self.axis_length, self.axis_length

    @property
    def is_orthonormal(self) -> bool:
        return not same_cyclic_orbit(*self.words)

    @property
    def dimension(self) -> int:
        return 4 if self.is_orthonormal else 1

    def _axes(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        if label not in self.labels:
            raise ValueError(f"未知の論理ラベル {label!r}")
        return tuple(self.axis_orbits["AB".index(axis)] for axis in label)

    def support_size(self, label: str) -> int:
        a, b = self._axes(label)
        return len(a) * len(b)

    def amplitude(self, label: str) -> float:
        return 1 / sqrt(self.support_size(label))

    def placement(self, label: str, row_shift: int = 0, column_shift: int = 0) -> np.ndarray:
        a, b = self._axes(label)
        return product_tiles(a[row_shift % len(a)], b[column_shift % len(b)])

    def placements(self, label: str):
        """一度に一配置を生成する。"""
        for a, b in product(*self._axes(label)):
            yield product_tiles(a, b)

    def gram_matrix(self) -> np.ndarray:
        """各軸の巡回軌道は同一か互いに素なので、重なりから厳密に求まる。"""
        return np.eye(4, dtype=int) if self.is_orthonormal else np.ones((4, 4), dtype=int)


def build_code(seed_a: str, seed_b: str, n: int, *, max_orbit_bytes: int = 64 * 1024**2) -> CodeSpace:
    """予測長を検査してから二つの一次元巡回軌道を生成する。"""
    lengths = tuple(predicted_length(seed, n) for seed in (seed_a, seed_b))
    if lengths[0] != lengths[1]:
        raise ValueError(f"両 seed が同じ格子を共有できません。インフレーション後の長さは {lengths} です。")
    length = lengths[0]
    estimate = 2 * length**2 + 8 * length
    if estimate > max_orbit_bytes:
        raise MemoryError(f"軌道生成前に停止しました。保守的な見積り {estimate:,} bytes、上限 {max_orbit_bytes:,} bytes。")

    conditions = validate_seeds(seed_a, seed_b)
    words = (inflate(seed_a, n), inflate(seed_b, n))
    if tuple(map(len, words)) != lengths:
        raise RuntimeError("生成した列の長さが理論値と一致しません。")
    return CodeSpace(words, tuple(cyclic_orbit(word) for word in words), conditions, n)
