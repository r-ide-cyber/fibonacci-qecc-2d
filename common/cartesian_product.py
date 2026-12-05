"""Appendix E.2 の積配置。行が縦方向、列が横方向。"""

import numpy as np


def as_bits(word) -> np.ndarray:
    if isinstance(word, str):
        word = np.frombuffer(word.encode("ascii"), dtype=np.uint8) - ord("0")
    word = np.asarray(word)
    if word.ndim != 1 or not word.size or not np.all((word == 0) | (word == 1)):
        raise ValueError("軸を 0 と 1 の空でない一次元列で指定してください。")
    return word.astype(np.uint8, copy=False)


def product_pairs(vertical, horizontal) -> np.ndarray:
    """P[i,j]=(a_i,b_j) を末尾の長さ2の軸に格納する。"""
    a, b = as_bits(vertical), as_bits(horizontal)
    pairs = np.empty((a.size, b.size, 2), dtype=np.uint8)
    pairs[..., 0] = a[:, None]
    pairs[..., 1] = b[None, :]
    return pairs


def product_tiles(vertical, horizontal) -> np.ndarray:
    """各組を T[i,j]=2*a_i+b_j で 0,1,2,3 に写す。"""
    a, b = as_bits(vertical), as_bits(horizontal)
    return 2 * a[:, None] + b[None, :]
