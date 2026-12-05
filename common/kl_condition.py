"""整数の出現回数とデカルト積の分離可能性による KL 条件の評価。"""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations, permutations
from math import isfinite, prod, sqrt
from numbers import Integral

import numpy as np

from .erasure import project_mask, validate_mask
from .partial_trace import AXIS_LABELS, DEFAULT_WORK_BYTES, AxisReduction, ProductReduction, canonical_axis


@dataclass(frozen=True)
class KLResult:
    """表の対角は AA との一致、非対角はゼロを表す。"""

    diagonal_ok: bool
    off_diagonal_ok: bool
    table: np.ndarray

    @property
    def passed(self) -> bool:
        return self.diagonal_ok and self.off_diagonal_ok


class KLEvaluator:
    """1 個の符号空間を固定し、複数マスクの縮約と KL 条件を評価する。"""

    def __init__(
        self,
        code,
        *,
        tol: float = 1e-10,
        max_work_bytes: int = DEFAULT_WORK_BYTES,
        max_cache_bytes: int = 32 * 1024**2,
        cache_size: int = 256,
    ):
        if not code.is_orthonormal:
            raise ValueError("KL 条件の判定には直交規格化された 4 つの符号基底が必要です。")
        if not isfinite(tol) or tol <= 0:
            raise ValueError("tol は正かつ有限である必要があります。")
        for name, value, low in (
            ("max_work_bytes", max_work_bytes, 1),
            ("max_cache_bytes", max_cache_bytes, 0),
            ("cache_size", cache_size, 0),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool) or value < low:
                raise ValueError(f"{name} は {low} 以上の整数である必要があります。")

        self.code = code
        self.tol = float(tol)
        self.max_work_bytes = int(max_work_bytes)
        self.max_cache_bytes = int(max_cache_bytes)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[bytes, tuple[AxisReduction, int]] = OrderedDict()
        self._cache_bytes = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def cache_info(self) -> dict[str, int]:
        """周期移動で共有できる軸射影の再利用状況。"""
        return {
            "entries": len(self._cache),
            "estimated_bytes": self._cache_bytes,
            "hits": self._cache_hits,
            "misses": self._cache_misses,
        }

    def _reduce_axis(self, signature: bytes) -> AxisReduction:
        cached = self._cache.get(signature)
        if cached is not None:
            self._cache_hits += 1
            self._cache.move_to_end(signature)
            return cached[0]

        self._cache_misses += 1
        result = AxisReduction.build(self.code.axis_orbits, signature, self.max_work_bytes)
        nbytes = result.memory_bytes + len(signature) + 128
        if self.cache_size and nbytes <= self.max_cache_bytes:
            while self._cache and (
                len(self._cache) >= self.cache_size or self._cache_bytes + nbytes > self.max_cache_bytes
            ):
                _, (_, evicted_bytes) = self._cache.popitem(last=False)
                self._cache_bytes -= evicted_bytes
            self._cache[signature] = result, nbytes
            self._cache_bytes += nbytes
        return result

    def _project(self, mask: np.ndarray):
        length = self.code.axis_length
        mask = validate_mask(mask, shape=(length, length))
        projection = project_mask(mask)
        x, rotation_x = canonical_axis(length, projection.erased_rows, projection.remaining_rows)
        y, rotation_y = canonical_axis(length, projection.erased_columns, projection.remaining_columns)
        return mask, (self._reduce_axis(x), self._reduce_axis(y)), (rotation_x, rotation_y), (x, y)

    def reduce(self, mask: np.ndarray) -> ProductReduction:
        """全 16 種類の演算子を必要に応じて構成できる縮約を返す。"""
        mask, axes, rotations, key = self._project(mask)
        snapshot = mask.copy()
        snapshot.setflags(write=False)
        return ProductReduction(axes, rotations, snapshot, self.code.labels, key)

    def evaluate(self, mask: np.ndarray) -> KLResult:
        """浮動小数点の許容誤差によらず、整数で両方の条件を判定する。"""
        _, axes, _, _ = self._project(mask)
        diagonal = tuple(axis.diagonal_equal for axis in axes)
        off = tuple(axis.off_diagonal_zero for axis in axes)
        labels = self.code.labels
        reference = labels[0]

        # 対角因子は trace 1 なので、積の同一性と各因子の同一性が同値。
        # 非対角のテンソル積は、少なくとも一方の因子がゼロなら、かつその場合に限りゼロ。
        table = np.array([
            [
                all(a == b or equal for a, b, equal in zip(left, reference, diagonal))
                if left == right else any(a != b and zero for a, b, zero in zip(left, right, off))
                for right in labels
            ]
            for left in labels
        ], dtype=bool)
        table.setflags(write=False)
        # 基底に AB と BA があるので、一方向だけラベルを変えた演算子で個別に検査できる。
        return KLResult(all(diagonal), all(off), table)


@dataclass(frozen=True)
class _Interval:
    lower: float
    upper: float

    @property
    def value(self) -> float:
        return self.lower if self.lower == self.upper else np.nan

    @classmethod
    def computed(cls, value: float):
        value = float(np.clip(value, 0.0, 1.0))
        return cls(value, value)


@dataclass(frozen=True)
class LeakageResult:
    """縮約演算子のトレースノルム診断と、設定に応じたスペクトル。"""

    summary: dict[str, float]
    pairs: list[dict]
    spectra: list[dict]
    spectral_differences: list[dict]


def _dense_axis_allowed(rows: int, columns: int, axis: AxisReduction, max_dense_axis_dim: int) -> bool:
    # 密行列本体に加え LAPACK 内部のコピー・作業領域も見込む。
    estimate = 128 * max(rows, columns)**2
    return max(rows, columns) <= max_dense_axis_dim and estimate <= axis.max_work_bytes


def _axis_distance(axis: AxisReduction, probabilities, max_dense_axis_dim: int) -> _Interval:
    left, right = probabilities
    measured = 0.5 * np.abs(left - right).sum()
    if not np.any((left > 0) & (right > 0)):
        return _Interval.computed(1.0)
    if axis.computationally_diagonal:
        return _Interval.computed(measured)

    try:
        if axis.diagonal_equal:
            return _Interval.computed(0.0)
        if axis._operator_bytes(0, 0) + axis._operator_bytes(1, 1) > axis.max_work_bytes:
            return _Interval(float(measured), 1.0)
        difference = axis.normalized_operator(0, 0) - axis.normalized_operator(1, 1)
    except MemoryError:
        return _Interval(float(measured), 1.0)

    active = np.flatnonzero(np.diff(difference.indptr))
    if active.size and _dense_axis_allowed(active.size, active.size, axis, max_dense_axis_dim):
        dense = difference[active][:, active].toarray()
        return _Interval.computed(0.5 * np.abs(np.linalg.eigvalsh(dense)).sum())
    frobenius = float(np.linalg.norm(difference.data))
    lower = min(1.0, max(float(measured), frobenius / sqrt(2)))
    upper = max(lower, min(1.0, 0.5 * sqrt(active.size) * frobenius))
    return _Interval(lower, upper)


def _axis_coherence(axis: AxisReduction, max_dense_axis_dim: int) -> _Interval:
    if axis.off_diagonal_zero:
        return _Interval.computed(0.0)
    try:
        matrix = axis.normalized_operator(0, 1)
    except MemoryError:
        return _Interval(0.0, 1.0)
    rows = np.flatnonzero(np.diff(matrix.indptr))
    columns = np.unique(matrix.indices)
    if matrix.nnz == rows.size == columns.size:
        return _Interval.computed(np.abs(matrix.data).sum())
    if _dense_axis_allowed(rows.size, columns.size, axis, max_dense_axis_dim):
        active = matrix[rows][:, columns].toarray()
        return _Interval.computed(np.linalg.svd(active, compute_uv=False).sum())
    frobenius = min(1.0, float(np.linalg.norm(matrix.data)))
    return _Interval(frobenius, min(1.0, sqrt(min(rows.size, columns.size)) * frobenius))


def _product_distance(left, right, axes, radius, probabilities) -> _Interval:
    distances = [distance for a, b, distance in zip(left, right, radius) if a != b]
    significant = [distance for distance in distances if distance.upper != 0.0]
    if not significant:
        return _Interval.computed(0.0)
    if len(significant) == 1:
        return significant[0]
    if any(distance.lower == 1.0 for distance in significant):
        # 完全消失行があれば横方向 K は全軸となり、A・B の支持は互いに素になる。
        # 完全消失列の場合は縦方向で同じことが起こる。
        return _Interval.computed(1.0)
    if all(axis.computationally_diagonal for axis in axes):
        selected_left = [axis_probs[AXIS_LABELS[label]] for axis_probs, label in zip(probabilities, left)]
        selected_right = [axis_probs[AXIS_LABELS[label]] for axis_probs, label in zip(probabilities, right)]
        # 計算基底で対角の場合は、同じ基底の確率の差を直接足す。
        total = sum(np.abs(a * selected_left[1] - b * selected_right[1]).sum()
                    for a, b in zip(selected_left[0], selected_right[0]))
        return _Interval.computed(0.5 * total)

    # 下界は部分トレースの縮約性、上界はテンソル積差を二項に分けた三角不等式。
    lower = max(pair.lower for pair in significant)
    upper = min(1.0, sum(pair.upper for pair in significant))
    return _Interval(lower, upper)


def _axis_spectrum(axis, index, probabilities, max_dense_axis_dim, tol):
    if not np.any(axis.remaining_group_sizes[index] > 1):
        return np.sort(probabilities[probabilities > 0])[::-1]
    try:
        matrix = axis.normalized_operator(index, index)
    except MemoryError:
        return None
    active = np.flatnonzero(np.diff(matrix.indptr))
    if not _dense_axis_allowed(active.size, active.size, axis, max_dense_axis_dim):
        return None
    values = np.linalg.eigvalsh(matrix[active][:, active].toarray())
    if np.any(values < -tol):
        raise FloatingPointError("縮約密度行列の固有値が許容誤差を超えて負になりました。")
    return values[values > 0][::-1]


def _spectral_diagnostics(reduction, probabilities, max_dense_axis_dim, tol):
    axes = reduction.axes
    axis_values = [tuple(
        _axis_spectrum(axis, index, probs, max_dense_axis_dim, tol) for index, probs in enumerate(axis_probs)
    ) for axis, axis_probs in zip(axes, probabilities)]
    result = {}
    retained_bytes = 0
    max_bytes = min(axis.max_work_bytes for axis in axes)
    for label in reduction.labels:
        v_x, v_y = (values[AXIS_LABELS[letter]] for values, letter in zip(axis_values, label))
        if v_x is None or v_y is None or 32 * v_x.size * v_y.size + retained_bytes > max_bytes:
            result[label] = {"alpha": label, "eigenvalues": None, "numerical_rank": np.nan,
                             "entropy_bits": np.nan, "status": "memory or axis dimension limit"}
            continue
        values = np.sort(np.multiply.outer(v_x, v_y).ravel())[::-1]
        values = values[values > 0]
        retained_bytes += values.nbytes
        # S(A⊗B)=S(A)+S(B), so all numerical spectral tails are kept in the entropy.
        entropy = -float(np.dot(v_x, np.log2(v_x)) + np.dot(v_y, np.log2(v_y)))
        result[label] = {
            "alpha": label, "eigenvalues": values, "numerical_rank": int(np.count_nonzero(values > tol)),
            "entropy_bits": entropy, "status": "computed",
        }

    differences = []
    for left, right in combinations(reduction.labels, 2):
        a, b = result[left]["eigenvalues"], result[right]["eigenvalues"]
        if a is None or b is None:
            l1, maximum = np.nan, np.nan
        else:
            size = min(a.size, b.size)
            common = np.abs(a[:size] - b[:size])
            l1 = float(common.sum() + a[size:].sum() + b[size:].sum())
            maximum = float(max(common.max(initial=0.0), a[size:].max(initial=0.0), b[size:].max(initial=0.0)))
        differences.append({"alpha": left, "beta": right, "spectral_l1": l1, "spectral_max_difference": maximum})
    return list(result.values()), differences


def _metric_row(metric, left, right, interval):
    return {
        "metric": metric, "alpha": left, "beta": right, "value": interval.value,
        "lower_bound": interval.lower, "upper_bound": interval.upper,
        "status": "bounded" if np.isnan(interval.value) else "computed",
    }


def leakage(
    reduction: ProductReduction, *, include_spectra: bool = False, max_dense_axis_dim: int = 128, tol: float = 1e-10
) -> LeakageResult:
    """6 対の D、12 順序対の C と、必要なら計算したスペクトルを返す。

    対角距離の厳密な数値は可能な場合に得る。積状態の一般の差については
    2 次元の密行列を作らず、下界・上界を返し、value は NaN とする。
    """
    if not isinstance(max_dense_axis_dim, Integral) or isinstance(max_dense_axis_dim, bool) or max_dense_axis_dim < 0:
        raise ValueError("max_dense_axis_dim は 0 以上の整数である必要があります。")
    if not isfinite(tol) or tol <= 0:
        raise ValueError("tol は正かつ有限である必要があります。")
    axes = reduction.axes
    labels = reduction.labels
    probabilities = [tuple(axis.diagonal_distribution(index) for index in (0, 1)) for axis in axes]
    radius = [_axis_distance(axis, probs, max_dense_axis_dim) for axis, probs in zip(axes, probabilities)]
    coherence = [_axis_coherence(axis, max_dense_axis_dim) for axis in axes]
    distances = [(a, b, _product_distance(a, b, axes, radius, probabilities)) for a, b in combinations(labels, 2)]
    off_terms = []
    for a, b in permutations(labels, 2):
        intervals = [part for left, right, part in zip(a, b, coherence) if left != right]
        off_terms.append((a, b, _Interval(prod(part.lower for part in intervals), prod(part.upper for part in intervals))))

    summary = {}
    diag = [item[2] for item in distances]
    off = [item[2] for item in off_terms]
    for name, values in (("epsilon_diag", diag), ("epsilon_off", off), ("epsilon_kl", diag + off)):
        interval = _Interval(max(value.lower for value in values), max(value.upper for value in values))
        summary.update({name: interval.value, f"{name}_lower": interval.lower, f"{name}_upper": interval.upper})
    mean = _Interval(float(np.mean([value.lower for value in diag])), float(np.mean([value.upper for value in diag])))
    summary.update(mean_D=mean.value, mean_D_lower=mean.lower, mean_D_upper=mean.upper)
    pairs = [_metric_row("D", *item) for item in distances] + [_metric_row("C", *item) for item in off_terms]
    spectra, differences = _spectral_diagnostics(reduction, probabilities, max_dense_axis_dim, tol) if include_spectra else ([], [])
    return LeakageResult(summary, pairs, spectra, differences)
