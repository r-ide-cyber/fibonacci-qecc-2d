"""東・北の辺量子ビットを頂点に組にしたトーリック符号の消失判定。"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .erasure import validate_mask


@dataclass(frozen=True)
class ToricErasureResult:
    """消失辺が支える格子・双対格子の非自明な巻き付き。"""

    primal_winding: bool
    dual_winding: bool

    @property
    def passed(self) -> bool:
        """消失辺に非自明な論理Pauliの台がなければ完全訂正可能。"""
        return not (self.primal_winding or self.dual_winding)


def _has_winding(sites, rows: int, columns: int, *, dual: bool) -> bool:
    adjacency = defaultdict(list)
    for row, column in sites:
        for dr, dc in ((0, 1), (1, 0)):
            # 双対セルのラベルは左下頂点。水平の双対辺は北向きの
            # 格子辺、垂直の双対辺は東向きの格子辺を横切る。
            if dual:
                start = ((row - dr) % rows, (column - dc) % columns)
            else:
                start = (row, column)
            stop = ((start[0] + dr) % rows, (start[1] + dc) % columns)
            seam = int(dc == 1 and stop[1] == 0) + 2 * int(dr == 1 and stop[0] == 0)
            adjacency[start].append((stop, seam))
            adjacency[stop].append((start, seam))

    # 連結成分内で、根からの水平・垂直継ぎ目通過数の偶奇を伝える。
    # 既訪問点で偶奇が矛盾すれば、二つの経路が非自明な閉路を作る。
    parity = {}
    for root in adjacency:
        if root in parity:
            continue
        parity[root] = 0
        stack = [root]
        while stack:
            node = stack.pop()
            for other, seam in adjacency[node]:
                expected = parity[node] ^ seam
                if other not in parity:
                    parity[other] = expected
                    stack.append(other)
                elif parity[other] != expected:
                    return True
    return False


def evaluate_toric(mask) -> ToricErasureResult:
    """既知のサイト全消失を厳密に判定する。

    サイト (row, column) は、その頂点から列 +1 と行 +1 に出る2辺を
    保持する。True のサイトでは両辺を消す。理想的な消失訂正のKL条件は、
    消失辺集合が格子・双対格子のいずれの非自明な1サイクルも支えないこと。
    両方向の周期境界を使う。複数辺や自己ループも偶奇で扱う。
    """
    erased = validate_mask(mask)
    sites = np.argwhere(erased).tolist()
    rows, columns = erased.shape
    return ToricErasureResult(
        primal_winding=_has_winding(sites, rows, columns, dual=False),
        dual_winding=_has_winding(sites, rows, columns, dual=True),
    )
