"""周期格子上のサイト消失マスクと、その幾何学的特徴量。"""

from dataclasses import dataclass
from math import isfinite, lcm
from numbers import Integral, Real

import numpy as np


def _integer_pair(values, name: str) -> tuple[int, int]:
    try:
        row, column = values
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} は縦・横を表す2つの整数で指定してください。") from error
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in (row, column)):
        raise ValueError(f"{name} は縦・横を表す2つの整数で指定してください。")
    return int(row), int(column)


def _lattice_shape(shape) -> tuple[int, int]:
    rows, columns = _integer_pair(shape, "格子サイズ")
    if rows < 1 or columns < 1:
        raise ValueError("格子サイズは両方向とも1以上としてください。")
    return rows, columns


def _bounded_count(count: int, maximum: int, name: str) -> int:
    if not isinstance(count, Integral) or isinstance(count, bool) or not 0 <= count <= maximum:
        raise ValueError(f"{name} は0以上 {maximum} 以下の整数で指定してください。")
    return int(count)


def validate_mask(mask, shape=None) -> np.ndarray:
    """True が消失サイトを表す2次元 Boolean 配列を検証する。"""
    array = np.asarray(mask)
    if array.dtype != np.bool_ or array.ndim != 2 or array.size == 0:
        raise ValueError("消失マスクは空でない2次元の Boolean 配列で指定してください。")
    if shape is not None:
        expected = _lattice_shape(shape)
        if array.shape != expected:
            raise ValueError(f"マスク形状 {array.shape} と指定格子サイズ {expected} が一致しません。")
    return array


def empty_mask(shape) -> np.ndarray:
    """消失サイトが存在しないマスクを返す。"""
    return np.zeros(_lattice_shape(shape), dtype=bool)


def full_mask(shape) -> np.ndarray:
    """全サイトが消失したマスクを返す。"""
    return np.ones(_lattice_shape(shape), dtype=bool)


def rectangle_mask(shape, height: int, width: int, origin=(0, 0)) -> np.ndarray:
    """原点から正の縦・横方向へ伸びる周期長方形を返す。"""
    rows, columns = _lattice_shape(shape)
    height = _bounded_count(height, rows, "長方形の縦幅")
    width = _bounded_count(width, columns, "長方形の横幅")
    start_row, start_column = _integer_pair(origin, "原点")
    selected_rows = (start_row % rows + np.arange(height)) % rows
    selected_columns = (start_column % columns + np.arange(width)) % columns
    mask = empty_mask((rows, columns))
    mask[np.ix_(selected_rows, selected_columns)] = True
    return mask


def square_mask(shape, side: int, origin=(0, 0)) -> np.ndarray:
    """指定した一辺の長さの周期正方形を返す。"""
    return rectangle_mask(shape, side, side, origin)


def diagonal_mask(shape, count=None, origin=(0, 0)) -> np.ndarray:
    """原点から (+1,+1) に進む対角線を返す。既定の長さは短辺と同じ。"""
    rows, columns = _lattice_shape(shape)
    if count is None:
        count = min(rows, columns)
    count = _bounded_count(count, lcm(rows, columns), "対角線上の消失サイト数")
    start_row, start_column = _integer_pair(origin, "原点")
    steps = np.arange(count)
    mask = empty_mask((rows, columns))
    mask[(start_row % rows + steps) % rows, (start_column % columns + steps) % columns] = True
    return mask


def _neighbors(row: int, column: int, rows: int, columns: int):
    """周期境界をまたぐ上下左右の隣接サイトを返す。"""
    return (
        ((row - 1) % rows, column),
        ((row + 1) % rows, column),
        (row, (column - 1) % columns),
        (row, (column + 1) % columns),
    )


def connected_mask(shape, count: int, rng: np.random.Generator) -> np.ndarray:
    """一様な開始点から境界の1サイトずつを選び、連結領域を成長させる。

    各成長段階では候補サイトを等確率で選ぶ。連結形状全体での一様抽出ではない。
    """
    rows, columns = _lattice_shape(shape)
    count = _bounded_count(count, rows * columns, "消失サイト数")
    if count == rows * columns:
        return full_mask((rows, columns))
    mask = empty_mask((rows, columns))
    if count == 0:
        return mask

    discovered = empty_mask((rows, columns))
    start = (int(rng.integers(rows)), int(rng.integers(columns)))
    frontier = [start]
    discovered[start] = True
    for _ in range(count):
        chosen = int(rng.integers(len(frontier)))
        row, column = frontier[chosen]
        frontier[chosen] = frontier[-1]
        frontier.pop()
        mask[row, column] = True
        for neighbor in _neighbors(row, column, rows, columns):
            if not discovered[neighbor]:
                frontier.append(neighbor)
                discovered[neighbor] = True
    return mask


def fixed_count_mask(shape, count: int, rng: np.random.Generator) -> np.ndarray:
    """指定サイト数の部分集合から一様に1つを抽出する。"""
    mask = empty_mask(shape)
    count = _bounded_count(count, mask.size, "消失サイト数")
    if count == mask.size:
        mask.fill(True)
    elif count > 0:
        mask.flat[rng.choice(mask.size, size=count, replace=False)] = True
    return mask


def bernoulli_mask(shape, p: float, rng: np.random.Generator) -> np.ndarray:
    """各サイトを確率 p で独立に消失させる。"""
    if not isinstance(p, Real) or isinstance(p, bool) or not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Bernoulli 消失確率 p は0以上1以下の実数で指定してください。")
    return rng.random(_lattice_shape(shape)) < p


@dataclass(frozen=True)
class Projection:
    """消失 K と残存 K^c の縦横射影。各インデックスは0始まり。"""

    erased_rows: tuple[int, ...]
    erased_columns: tuple[int, ...]
    remaining_rows: tuple[int, ...]
    remaining_columns: tuple[int, ...]


def _indices(line: np.ndarray) -> tuple[int, ...]:
    return tuple(np.flatnonzero(line).tolist())


def project_mask(mask) -> Projection:
    """消失・残存を独立に射影する。同じ行または列が両方に属してよい。"""
    erased = validate_mask(mask)
    remaining = ~erased
    return Projection(
        _indices(erased.any(axis=1)),
        _indices(erased.any(axis=0)),
        _indices(remaining.any(axis=1)),
        _indices(remaining.any(axis=0)),
    )


def _longest_circular_run(line: np.ndarray) -> int:
    zeros = np.flatnonzero(~line)
    if zeros.size == 0:
        return line.size
    gaps = np.diff(zeros, append=zeros[0] + line.size)
    return int(gaps.max() - 1)


def _smallest_cover(line: np.ndarray) -> tuple[int | None, int]:
    """最長の非占有区間を除いた周期区間の (開始点, 長さ)。"""
    occupied = np.flatnonzero(line)
    if occupied.size == 0:
        return None, 0
    gaps = np.diff(occupied, append=occupied[0] + line.size)
    longest_gap = gaps.max()
    starts = np.roll(occupied, -1)[gaps == longest_gap]
    return int(starts.min()), int(line.size - longest_gap + 1)


def _component_count(mask: np.ndarray, count: int) -> int:
    if count <= 1:
        return count
    if count == mask.size:
        return 1
    rows, columns = mask.shape
    unseen = mask.copy()
    components = 0
    for row, column in np.argwhere(mask):
        if not unseen[row, column]:
            continue
        components += 1
        stack = [(row, column)]
        unseen[row, column] = False
        while stack:
            for candidate in _neighbors(*stack.pop(), rows, columns):
                if unseen[candidate]:
                    unseen[candidate] = False
                    stack.append(candidate)
    return components


def mask_features(mask) -> dict[str, int | float | None]:
    """周期境界を考慮した面積、射影、連続区間、包含区間および連結性を返す。

    最長連続消失区間は各方向の実サイトの最長長さと、射影上の最長長さを返す。
    周長は消失・残存の界面を横切る単位辺の数。縦横比は包含区間の縦幅 / 横幅。
    """
    mask = validate_mask(mask)
    count = int(mask.sum())
    occupied_rows = mask.any(axis=1)
    occupied_columns = mask.any(axis=0)
    row_start, row_span = _smallest_cover(occupied_rows)
    column_start, column_span = _smallest_cover(occupied_columns)
    perimeter = sum(np.count_nonzero(mask != np.roll(mask, 1, axis=axis)) for axis in (0, 1))
    return {
        "count": count,
        "erasure_rate": count / mask.size,
        "projected_rows": int(occupied_rows.sum()),
        "projected_columns": int(occupied_columns.sum()),
        "longest_vertical_run": max(map(_longest_circular_run, mask.T)),
        "longest_horizontal_run": max(map(_longest_circular_run, mask)),
        "projected_longest_row_run": _longest_circular_run(occupied_rows),
        "projected_longest_column_run": _longest_circular_run(occupied_columns),
        "covering_rows_start": row_start,
        "covering_rows_length": row_span,
        "covering_columns_start": column_start,
        "covering_columns_length": column_span,
        "aspect_ratio": row_span / column_span if column_span else float("nan"),
        "perimeter": perimeter,
        "components": _component_count(mask, count),
        "fully_erased_rows": int(mask.all(axis=1).sum()),
        "fully_erased_columns": int(mask.all(axis=0).sum()),
    }
