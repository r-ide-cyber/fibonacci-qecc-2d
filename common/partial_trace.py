"""消失領域の縮約演算子を 1 次元ずつ計算する。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import prod, sqrt

import numpy as np
from scipy import sparse

from .erasure import validate_mask


DEFAULT_WORK_BYTES = 128 * 1024**2
AXIS_LABELS = {"A": 0, "B": 1}


def canonical_axis(
    length: int, erased: tuple[int, ...], remaining: tuple[int, ...]
) -> tuple[bytes, int]:
    """2 種類の射影を同じ量だけ周期移動し、辞書順で最小の回転を選ぶ。"""
    marks = bytearray(length)
    for index in erased:
        marks[index] |= 1
    for index in remaining:
        marks[index] |= 2

    # Booth の最小回転。各比較で、先頭候補のうち一致区間の後で負けた候補を飛ばす。
    doubled = marks + marks
    first, second, offset = 0, 1, 0
    while first < length and second < length and offset < length:
        left, right = doubled[first + offset], doubled[second + offset]
        if left == right:
            offset += 1
            continue
        if left > right:
            first += offset + 1
            if first <= second:
                first = second + 1
        else:
            second += offset + 1
            if second <= first:
                second = first + 1
        offset = 0
    start = min(first, second)
    return bytes(doubled[start : start + length]), start


def _require_budget(estimated_bytes: int, limit: int, operation: str) -> None:
    if estimated_bytes > limit:
        raise MemoryError(
            f"{operation} の作業メモリ概算 {estimated_bytes:,} B が上限 {limit:,} B を超えます。"
        )


def _equal_scaled(left: np.ndarray, right: np.ndarray, left_size: int, right_size: int) -> bool:
    # 各出現回数はその orbit のサイズ以下。通常は int64 で厳密に比較する。
    if left_size * right_size <= np.iinfo(np.int64).max:
        return bool(np.array_equal(left * right_size, right * left_size))
    return all(int(a) * right_size == int(b) * left_size for a, b in zip(left, right))


@dataclass(frozen=True)
class AxisReduction:
    """共通の K・R パターン基底上の疎な係数行列 A[p,r] を保持する。"""

    _incidence: tuple[sparse.csr_matrix, sparse.csr_matrix]
    erased_positions: tuple[int, ...]
    erased_patterns: tuple[bytes, ...]
    orbit_sizes: tuple[int, int]
    max_work_bytes: int

    @classmethod
    def build(
        cls, orbits: tuple[np.ndarray, np.ndarray], signature: bytes, max_work_bytes: int
    ) -> "AxisReduction":
        erased = tuple(index for index, mark in enumerate(signature) if mark & 1)
        remaining = tuple(index for index, mark in enumerate(signature) if mark & 2)
        orbit_sizes = tuple(len(orbit) for orbit in orbits)
        estimated = (3 * (len(erased) + len(remaining)) + 512) * sum(orbit_sizes)
        _require_budget(estimated, max_work_bytes, "軸射影と残存パターンのグループ化")
        active_index: dict[bytes, int] = {}
        remaining_index: dict[bytes, int] = {}
        coordinates = []
        for orbit in orbits:
            rows, columns = [], []
            active_fields = np.asarray(orbit[:, erased], dtype=np.uint8)
            remaining_fields = np.asarray(orbit[:, remaining], dtype=np.uint8)
            for active, retained in zip(active_fields, remaining_fields):
                active_key, remaining_key = active.tobytes(), retained.tobytes()
                rows.append(active_index.setdefault(active_key, len(active_index)))
                columns.append(remaining_index.setdefault(remaining_key, len(remaining_index)))
            coordinates.append((rows, columns))

        shape = (len(active_index), len(remaining_index))
        incidence = tuple(
            sparse.csr_matrix((np.ones(n, dtype=np.int64), coords), shape=shape)
            for n, coords in zip(orbit_sizes, coordinates)
        )
        return cls(incidence, erased, tuple(active_index), orbit_sizes, max_work_bytes)

    @cached_property
    def remaining_group_sizes(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.asarray(matrix.sum(axis=0)).ravel() for matrix in self._incidence)

    @property
    def memory_bytes(self) -> int:
        pattern_bytes = sum(len(pattern) + 48 for pattern in self.erased_patterns)
        incidence_bytes = sum(
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            for matrix in self._incidence
        )
        return pattern_bytes + incidence_bytes + 16 * self._incidence[0].shape[1] + 1024

    @property
    def dimension(self) -> int:
        return len(self.erased_patterns)

    def _operator_bytes(self, left: int, right: int) -> int:
        group_sizes = self.remaining_group_sizes
        max_nnz = min(self.dimension**2, int(group_sizes[left] @ group_sizes[right]))
        return 64 * max_nnz + 16 * (sum(self._incidence[0].shape) + 2)

    def integer_operator(self, left: int, right: int) -> sparse.csr_matrix:
        """部分トレースの整数分子 A_left A_right^T。"""
        _require_budget(self._operator_bytes(left, right), self.max_work_bytes, "疎な軸縮約演算子")
        matrix = self._incidence[left] @ self._incidence[right].T
        matrix.sort_indices()
        return matrix

    def normalized_operator(self, left: int, right: int) -> sparse.csr_matrix:
        return self.integer_operator(left, right) / sqrt(self.orbit_sizes[left] * self.orbit_sizes[right])

    def diagonal_distribution(self, label: int) -> np.ndarray:
        return np.asarray(self._incidence[label].sum(axis=1)).ravel() / self.orbit_sizes[label]

    @property
    def computationally_diagonal(self) -> bool:
        return all(not np.any(counts > 1) for counts in self.remaining_group_sizes)

    @cached_property
    def off_diagonal_zero(self) -> bool:
        # 全て正の振幅なので、共通の残存キーが 1 個でもあれば相殺できない。
        left, right = self.remaining_group_sizes
        return not bool(np.any((left > 0) & (right > 0)))

    @cached_property
    def diagonal_equal(self) -> bool:
        n_a, n_b = self.orbit_sizes
        hist_a, hist_b = (np.asarray(matrix.sum(axis=1)).ravel() for matrix in self._incidence)
        if not _equal_scaled(hist_a, hist_b, n_a, n_b):
            return False
        collision_a, collision_b = (bool(np.any(counts > 1)) for counts in self.remaining_group_sizes)
        if not (collision_a and collision_b):
            # K∪R が軸全体を覆うため、同じ R を共有する異なる語は異なる K を持つ。
            return collision_a == collision_b

        _require_budget(
            self._operator_bytes(0, 0) + self._operator_bytes(1, 1),
            self.max_work_bytes,
            "2 個の疎な軸縮約密度行列の比較",
        )
        left, right = self.integer_operator(0, 0), self.integer_operator(1, 1)
        return (
            np.array_equal(left.indptr, right.indptr)
            and np.array_equal(left.indices, right.indices)
            and _equal_scaled(left.data, right.data, n_a, n_b)
        )


@dataclass(frozen=True)
class ProductOperator:
    """2 次元縮約をテンソル積として保持し、必要なときだけ要素を展開する。"""

    reduction: "ProductReduction"
    left: str
    right: str

    @cached_property
    def factors(self) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        requests = tuple(
            (axis, AXIS_LABELS[a], AXIS_LABELS[b])
            for axis, a, b in zip(self.reduction.axes, self.left, self.right)
        )
        _require_budget(
            sum(axis._operator_bytes(a, b) for axis, a, b in requests),
            min(axis.max_work_bytes for axis in self.reduction.axes),
            "2 方向の疎な軸縮約演算子",
        )
        return tuple(
            axis.normalized_operator(a, b) for axis, a, b in requests
        )

    @property
    def active_dimension(self) -> int:
        return prod(axis.dimension for axis in self.reduction.axes)

    @cached_property
    def is_zero(self) -> bool:
        return any(
            a != b and axis.off_diagonal_zero
            for axis, a, b in zip(self.reduction.axes, self.left, self.right)
        )

    @property
    def nnz(self) -> int:
        return 0 if self.is_zero else prod(matrix.nnz for matrix in self.factors)

    @property
    def frobenius_norm(self) -> float:
        return 0.0 if self.is_zero else float(prod(np.linalg.norm(matrix.data) for matrix in self.factors))

    def site_entries(self, *, max_entries: int = 25_000) -> dict[tuple[bytes, bytes], float]:
        """小規模表示・照合用。行優先で選んだ実物理サイトの桁をキーにする。"""
        if self.nnz > max_entries:
            raise MemoryError(f"縮約演算子の {self.nnz:,} 個の非零要素が表示上限 {max_entries:,} を超えます。")
        if self.nnz == 0:
            return {}

        mask = self.reduction.mask
        _require_budget(
            self.nnz * (2 * self.reduction.site_count + 256),
            min(axis.max_work_bytes for axis in self.reduction.axes),
            "物理サイト基底での表示用展開",
        )
        sites = np.nonzero(mask)
        positions = []
        for actual, axis, rotation, length in zip(sites, self.reduction.axes, self.reduction.rotations, mask.shape):
            rank = {index: order for order, index in enumerate(axis.erased_positions)}
            positions.append(tuple(rank[(int(index) - rotation) % length] for index in actual))

        def digits(row_pattern: bytes, column_pattern: bytes) -> bytes:
            return bytes(2 * row_pattern[i] + column_pattern[j] for i, j in zip(*positions))

        factor_x, factor_y = (matrix.tocoo() for matrix in self.factors)
        patterns_x, patterns_y = (axis.erased_patterns for axis in self.reduction.axes)
        labels = {}

        def site_label(i: int, j: int) -> bytes:
            key = (i, j)
            if key not in labels:
                labels[key] = digits(patterns_x[i], patterns_y[j])
            return labels[key]

        entries = {}
        for row_x, col_x, val_x in zip(factor_x.row, factor_x.col, factor_x.data):
            for row_y, col_y, val_y in zip(factor_y.row, factor_y.col, factor_y.data):
                entries[site_label(row_x, row_y), site_label(col_x, col_y)] = float(val_x * val_y)
        return entries


@dataclass(frozen=True)
class ProductReduction:
    """マスクと、その 2 方向の縮約を独立に保持する。"""

    axes: tuple[AxisReduction, AxisReduction]
    rotations: tuple[int, int]
    mask: np.ndarray
    labels: tuple[str, ...]
    projection_key: tuple[bytes, bytes]

    @cached_property
    def site_count(self) -> int:
        return int(np.count_nonzero(self.mask))

    @property
    def physical_dimension(self) -> int:
        return 4**self.site_count

    def operator(self, left: str, right: str) -> ProductOperator:
        if left not in self.labels or right not in self.labels:
            raise ValueError("論理ラベルには AA、AB、BA、BB を指定してください。")
        return ProductOperator(self, left, right)

    def summary(self) -> list[dict]:
        rows = []
        for left in self.labels:
            for right in self.labels:
                operator = self.operator(left, right)
                try:
                    nnz, norm = operator.nnz, operator.frobenius_norm
                    status = "computed"
                except MemoryError:
                    nnz, norm, status = np.nan, np.nan, "memory limit"
                rows.append({
                    "alpha": left,
                    "beta": right,
                    "physical_dimension": f"4^{self.site_count}",
                    "active_dimension": operator.active_dimension,
                    "nnz": nnz,
                    "frobenius_norm": norm,
                    "status": status,
                })
        return rows


def direct_reductions(
    code, mask: np.ndarray, *, max_configurations: int = 2_048, max_pairs: int = 1_000_000
) -> dict[tuple[str, str], dict[tuple[bytes, bytes], float]]:
    """実配置の辞書を用いる小規模照合用の独立な部分トレース。"""
    shape = (code.axis_length, code.axis_length)
    mask = validate_mask(mask, shape=shape)
    configuration_bound = sum(len(orbit) for orbit in code.axis_orbits) ** 2
    estimated_bytes = configuration_bound * (mask.size + 256)
    if configuration_bound > max_configurations:
        raise MemoryError(f"直接計算の配置数 {configuration_bound:,} が上限を超えます。")
    _require_budget(estimated_bytes, 512 * 1024**2, "配置を展開する参照計算")

    grouped, sizes = {}, {}
    keep = ~mask
    for label in code.labels:
        groups = defaultdict(Counter)
        size = 0
        for placement in code.placements(label):
            dropped = np.asarray(placement[mask], dtype=np.uint8).tobytes()
            retained = np.asarray(placement[keep], dtype=np.uint8).tobytes()
            groups[retained][dropped] += 1
            size += 1
        grouped[label] = groups
        sizes[label] = size

    allowed_pairs = 0
    supports = {label: {key: sum(counts.values()) for key, counts in groups.items()}
                for label, groups in grouped.items()}
    for left in code.labels:
        for right in code.labels:
            a, b = supports[left], supports[right]
            allowed_pairs += sum(count * b.get(key, 0) for key, count in a.items())
    if allowed_pairs > max_pairs:
        raise MemoryError(f"直接計算の縮約対数 {allowed_pairs:,} が上限 {max_pairs:,} を超えます。")
    _require_budget(estimated_bytes + 384 * allowed_pairs, 512 * 1024**2, "直接計算の縮約演算子")

    reductions = {}
    for left in code.labels:
        for right in code.labels:
            entries = Counter()
            groups_left, groups_right = grouped[left], grouped[right]
            for key in groups_left.keys() & groups_right.keys():
                for pattern_a, count_a in groups_left[key].items():
                    for pattern_b, count_b in groups_right[key].items():
                        entries[pattern_a, pattern_b] += count_a * count_b
            denominator = sqrt(sizes[left] * sizes[right])
            reductions[left, right] = {key: count / denominator for key, count in entries.items()}
    return reductions
