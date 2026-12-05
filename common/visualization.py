"""周期格子とサイト消失マスクの表示。"""

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


TILE_COLORS = ("#f5edcb", "#699bb8", "#5e987f", "#a14b3b")
MASK_COLORS = ("#e4edf0", "#ac463c")


def plot_grid(ax, array, *, mask=False, title=None):
    colors = MASK_COLORS if mask else TILE_COLORS
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, cmap.N)
    image = ax.imshow(array, cmap=cmap, norm=norm, interpolation="nearest")
    ny, nx = array.shape
    ax.set_xticks(np.unique(np.linspace(0, nx - 1, min(nx, 4), dtype=int)))
    ax.set_yticks(np.unique(np.linspace(0, ny - 1, min(ny, 4), dtype=int)))
    ax.set(xlabel="Horizontal site index", ylabel="Vertical site index", title=title)
    return image


def grid_legend(*, mask=False):
    colors = MASK_COLORS if mask else TILE_COLORS
    labels = ("Remaining", "Erased") if mask else ("0 = 00", "1 = 01", "2 = 10", "3 = 11")
    return [Patch(facecolor=color, label=label) for color, label in zip(colors, labels)]
