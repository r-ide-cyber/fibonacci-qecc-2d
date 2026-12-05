"""消失性能、形状依存性、有限サイズ効果の集計と作図。"""

from collections import defaultdict
from math import lcm
from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .code_states import build_code
from .erasure import (
    bernoulli_mask,
    connected_mask,
    diagonal_mask,
    empty_mask,
    fixed_count_mask,
    mask_features,
    project_mask,
    rectangle_mask,
    square_mask,
)
from .experiment import wilson_interval
from .fibonacci import fibonacci_number
from .kl_condition import KLEvaluator
from .visualization import grid_legend, plot_grid


_PATTERNS = ("Square", "Rectangle", "Connected growth", "Fixed-count uniform", "Bernoulli")
_COLORS = dict(zip(_PATTERNS, ("#32628d", "#6a4186", "#a85832", "#248479", "#535a66")))


def _nearest_square(max_side, target):
    return min(range(max_side + 1), key=lambda side: (abs(side**2 - target), side))


def _rectangle_candidates(shape):
    rows, columns = shape
    return [(height, width) for height in range(1, rows + 1)
            for width in range(1, columns + 1) if height != width]


def _nearest_rectangle(candidates, target):
    # 同面積を優先し、その中では幅2 : 高さ1に近い形を使う。
    return min(candidates, key=lambda pair: (
        abs(pair[0] * pair[1] - target),
        abs(pair[1] - 2 * pair[0]) / (pair[1] + 2 * pair[0]),
        pair[0] * pair[1],
        pair,
    ))


def _flags(result):
    return {"kl_pass": bool(result.passed), "diagonal_ok": bool(result.diagonal_ok),
            "off_diagonal_ok": bool(result.off_diagonal_ok)}


def _trial(mask, result, *, axis_length, pattern, requested_count, requested_rate, trial):
    projections = project_mask(mask)
    count = int(mask.sum())
    return {
        "axis_length": axis_length,
        "pattern": pattern,
        "requested_count": requested_count,
        "requested_rate": requested_rate,
        "trial": trial,
        "count": count,
        "erasure_rate": count / mask.size,
        "projected_rows": len(projections.erased_rows),
        "projected_columns": len(projections.erased_columns),
        **_flags(result),
    }


def _summarize(items, *, sampled):
    n = len(items)
    successes = sum(row["kl_pass"] for row in items)
    lower, upper = wilson_interval(successes, n) if sampled else (np.nan, np.nan)
    first = items[0]
    return {
        "axis_length": first["axis_length"],
        "pattern": first["pattern"],
        "requested_count": first["requested_count"],
        "requested_rate": first["requested_rate"],
        "mean_count": sum(row["count"] for row in items) / n,
        "mean_erasure_rate": sum(row["erasure_rate"] for row in items) / n,
        "min_count": min(row["count"] for row in items),
        "max_count": max(row["count"] for row in items),
        "n_trials": n,
        "n_kl_pass": successes,
        "p_kl": successes / n,
        "diagonal_rate": sum(row["diagonal_ok"] for row in items) / n,
        "off_diagonal_rate": sum(row["off_diagonal_ok"] for row in items) / n,
        "ci_low": lower,
        "ci_high": upper,
        "sampled": sampled,
    }


def _performance_rows(code, evaluator, rates, n_trials, rng, on_progress, known_rectangles=None):
    axis_length = code.axis_length
    shape = code.shape
    site_count = axis_length**2
    rates = sorted({float(rate) for rate in rates})
    # 同じ個数に丸められた固定個数の条件は1回だけ標本を生成する。
    by_count = {}
    for rate in rates:
        target = int(np.floor(rate * site_count + 0.5))
        by_count.setdefault(target, []).append(rate)

    rectangle_candidates = _rectangle_candidates(shape)
    summaries = []
    trials = []
    evaluated_rectangles = dict(known_rectangles or {})
    for pattern in _PATTERNS[:2]:
        cases = defaultdict(list)
        if pattern == "Square":
            for side in range(axis_length + 1):
                cases[side, side] = [(side**2, side**2 / site_count)]
        else:
            for target, target_rates in by_count.items():
                if target in (0, site_count):
                    dims = (0, 0) if target == 0 else shape
                else:
                    dims = _nearest_rectangle(rectangle_candidates, target)
                cases[dims].extend((target, rate) for rate in target_rates)
        for (height, width), targets in cases.items():
            mask = rectangle_mask(shape, height, width)
            if (height, width) not in evaluated_rectangles:
                evaluated_rectangles[height, width] = evaluator.evaluate(mask)
            target, rate = min(targets, key=lambda item: (abs(item[0] - height * width), item[1]))
            row = _trial(mask, evaluated_rectangles[height, width], axis_length=axis_length,
                         pattern=pattern, requested_count=target, requested_rate=rate, trial=0)
            metadata = {"height": height, "width": width,
                        "requested_rates": ",".join(str(value) for _, value in targets)}
            trials.append(dict(row, **metadata))
            summaries.append(dict(_summarize([row], sampled=False), **metadata))
        on_progress(summaries, trials, pattern)

    for pattern, sampler in (("Connected growth", connected_mask), ("Fixed-count uniform", fixed_count_mask),
                             ("Bernoulli", bernoulli_mask)):
        conditions = [(None, rate, [rate]) for rate in rates] if pattern == "Bernoulli" else [
            (count, target_rates[0], target_rates) for count, target_rates in by_count.items()
        ]
        for count, rate, target_rates in conditions:
            rows = []
            for trial in range(n_trials):
                mask = sampler(shape, rate if count is None else count, rng)
                rows.append(_trial(mask, evaluator.evaluate(mask), axis_length=axis_length,
                                   pattern=pattern, requested_count=count, requested_rate=rate, trial=trial))
            trials.extend(rows)
            summaries.append(dict(_summarize(rows, sampled=True),
                                  requested_rates=",".join(map(str, target_rates))))
        on_progress(summaries, trials, pattern)
    return summaries, trials


def _performance_plot(frame, x, xlabel, title):
    figure, axis = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    for pattern, rows in frame.groupby("pattern", sort=False):
        rows = rows.sort_values(x)
        color = _COLORS[pattern]
        if rows["sampled"].iloc[0]:
            axis.plot(rows[x], rows["p_kl"], ".-", color=color, label=pattern)
            axis.fill_between(rows[x], rows["ci_low"], rows["ci_high"], color=color, alpha=0.12)
        else:
            axis.scatter(rows[x], rows["p_kl"], s=30, marker="s" if pattern == "Square" else "D",
                         facecolor="none", edgecolor=color, label=pattern)
    axis.set(xlabel=xlabel, ylabel="KL correctable fraction", ylim=(-0.07, 1.07), title=title)
    axis.legend(loc="best", fontsize="small")
    axis.grid(alpha=0.25)
    return figure


def run_performance(code, evaluator, run, rates, n_trials, rng):
    """定形領域と3種類の標本分布を、同じ KL 判定で比較する。"""
    run.settings.update(
        sampling={"fixed_count": "floor(p * sites + 0.5)",
                  "connected_growth": "uniform start and uniform frontier site per growth step",
                  "bernoulli": "independent site p", "confidence_interval": "Wilson 95%",
                  "fixed_shapes": "all integer square sides; rectangles prioritize nearest area then width:height = 2:1"},
    )

    def checkpoint(rows, trials, pattern):
        run.checkpoint("summary", rows, f"{pattern} 完了（累計 {len(trials):,} 評価）")

    summary, trials = _performance_rows(code, evaluator, rates, n_trials, rng, checkpoint)
    frame = run.table("summary", summary)
    trial_frame = run.table("trials", trials)
    run.figure("performance_by_sites", _performance_plot(
        frame, "mean_count", "Realized erasure count [sites]", "Erasure performance by site count"))
    run.figure("performance_by_rate", _performance_plot(
        frame, "mean_erasure_rate", "Realized erasure fraction", "Erasure performance by fraction"))
    return {"summary": frame, "trials": trial_frame}


def _balanced_lengths(total, row_range, column_range):
    """指定面積の L 字／十字に最も近い縦横の長さを選ぶ。"""
    return min(((row, column) for row in row_range for column in column_range),
               key=lambda lengths: (abs(sum(lengths) - 1 - total), abs(lengths[0] - lengths[1])))


def _separated_patches(shape, count):
    """2本の空行でトーラス上の2領域を分離する。"""
    rows, columns = shape
    transposed = rows < columns
    height, width = max(shape), min(shape)
    if height < 4 or count < 2:
        return None
    split = height // 2
    capacities = ((split - 1) * width, (height - split - 1) * width)
    target = min(count, sum(capacities))
    first = min(capacities[0], (target + 1) // 2)
    second = target - first
    mask = empty_mask((height, width))
    for start, size in ((1, first), (split + 1, second)):
        indices = np.arange(size)
        mask[start + indices // width, indices % width] = True
    return mask.T.copy() if transposed else mask


def _representative_masks(shape, count):
    rows, columns = shape
    side = _nearest_square(min(shape), count)
    candidates = _rectangle_candidates(shape)
    masks = {
        "Square": square_mask(shape, side),
    }
    if candidates:
        # 両辺を2以上とした形が可能なら、直線とは異なる長方形を選ぶ。
        interiors = [(h, w) for h, w in candidates if min(h, w) >= 2]
        height, width = _nearest_rectangle(interiors or candidates, count) if count else (0, 0)
        masks["Rectangle"] = rectangle_mask(shape, height, width)
    masks.update({
        "Horizontal line": rectangle_mask(shape, int(count > 0), min(columns, count)),
        "Vertical line": rectangle_mask(shape, min(rows, count), int(count > 0)),
        "Diagonal": diagonal_mask(shape, min(lcm(*shape), count)),
    })
    if count >= 3 and min(shape) >= 2:
        height, width = _balanced_lengths(count, range(2, rows + 1), range(2, columns + 1))
        masks["L shape"] = rectangle_mask(shape, height, 1) | rectangle_mask(shape, 1, width)
    if count >= 5 and min(shape) >= 3:
        height, width = _balanced_lengths(count, range(3, rows + 1), range(3, columns + 1))
        row, column = rows // 2, columns // 2
        masks["Cross"] = (rectangle_mask(shape, height, 1, (row - height // 2, column)) |
                          rectangle_mask(shape, 1, width, (row, column - width // 2)))
    disconnected = _separated_patches(shape, count)
    if disconnected is not None:
        masks["Separated patches"] = disconnected
    bands = ([(height, columns) for height in range(1, rows + 1)] +
             [(rows, width) for width in range(1, columns + 1)])
    if count:
        height, width = min(bands, key=lambda dims: (
            abs(dims[0] * dims[1] - count), dims[0] * dims[1], dims,
        ))
        masks["Wrapped band"] = rectangle_mask(shape, height, width, origin=(-1, -1))
    return masks


def _shape_row(pattern, mask, result, target, trial, *, sampled):
    features = mask_features(mask)
    return {
        "axis_length": mask.shape[0], "pattern": pattern, "trial": trial,
        "requested_count": target, "count_matches": features["count"] == target, "sampled": sampled,
        **features, **_flags(result),
    }


def _shape_gallery(masks, summaries):
    columns = 3
    n_rows = (len(masks) + columns - 1) // columns
    figure, axes = plt.subplots(n_rows, columns, figsize=(10.2, n_rows * 3 + 0.6), squeeze=False,
                               layout="constrained")
    for axis, (label, mask) in zip(axes.flat, masks.items()):
        p = summaries[label]["p_kl"]
        title = f"{label}\n{int(mask.sum())} sites | {'sample p' if label == 'Random' else 'KL'} = {p:.2f}"
        plot_grid(axis, mask, mask=True, title=title)
    for axis in list(axes.flat)[len(masks):]:
        axis.set_visible(False)
    figure.legend(handles=grid_legend(mask=True), loc="outside upper center", ncol=2)
    return figure


def _shape_rates(summary):
    figure, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    colors = np.where(summary["count_matches"], "#2f6a8e", "#b1773c")
    positions = np.arange(len(summary))
    axis.bar(positions, summary["p_kl"], color=colors, alpha=0.88, width=0.58)
    for index, row in enumerate(summary.to_dict("records")):
        if row["sampled"]:
            axis.vlines(index, row["ci_low"], row["ci_high"], color="#191e25", lw=2)
        axis.text(index, 0.035 if row["p_kl"] == 0 else row["p_kl"] + 0.035,
                  f'{row["count"]} sites', ha="center", fontsize=8)
    axis.set(ylim=(0, 1.15), ylabel="KL correctable fraction", title="Comparison by erasure shape")
    axis.set_xticks(positions, summary["pattern"], rotation=35, ha="right")
    axis.grid(axis="y", alpha=0.24)
    if not summary["count_matches"].all():
        axis.legend(handles=[Patch(facecolor="#2f6a8e", label="Requested site count"),
                             Patch(facecolor="#b1773c", label="Different site count")], fontsize="small")
    return figure


def _heatmap(values, *, xlabel, ylabel, title, colorbar, extent, support=None):
    figure, axis = plt.subplots(figsize=(6.2, 4.8), layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#ececee")
    image = axis.imshow(values, origin="lower", extent=extent, aspect="equal", interpolation="none",
                        vmin=0, vmax=1, cmap=cmap)
    if support is not None:
        for x, y, samples, fraction in support:
            axis.text(x, y, str(samples), color="black" if fraction > 0.60 else "white",
                      fontsize=7, ha="center", va="center")
    axis.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    figure.colorbar(image, ax=axis, label=colorbar, ticks=[0, 0.5, 1])
    return figure


def _projection_rows(frame, groups):
    return (frame.groupby(groups + ["projected_rows", "projected_columns"], as_index=False)
            .agg(observations=("kl_pass", "size"), successes=("kl_pass", "sum"), p_kl=("kl_pass", "mean")))


def _projection_heatmap(projection, title):
    min_rows = int(projection["projected_rows"].min())
    max_rows = int(projection["projected_rows"].max())
    min_columns = int(projection["projected_columns"].min())
    max_columns = int(projection["projected_columns"].max())
    grid = np.full((max_rows - min_rows + 1, max_columns - min_columns + 1), np.nan)
    support = []
    for row in projection.itertuples():
        grid[row.projected_rows - min_rows, row.projected_columns - min_columns] = row.p_kl
        support.append((row.projected_columns, row.projected_rows, row.observations, row.p_kl))
    if max(grid.shape) > 24 or len(support) > 150:
        support = None
    return _heatmap(grid, xlabel="Horizontal projection [columns]", ylabel="Vertical projection [rows]",
                    title=title, colorbar="Observed KL correctable fraction", support=support,
                    extent=(min_columns - 0.5, max_columns + 0.5, min_rows - 0.5, max_rows + 0.5))


def _feature_plot(frame):
    figure, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
    definitions = (("count", "Erasure count [sites]"), ("perimeter", "Boundary length [edges]"),
                   ("components", "Four-neighbor components"), ("projected_rows", "Vertical projection [rows]"))
    for axis, (key, label) in zip(axes.flat, definitions):
        for (passed, sampled), rows in frame.groupby(["kl_pass", "sampled"]):
            axis.scatter(rows[key], rows["kl_pass"].astype(int), marker="o" if sampled else "D", alpha=0.48,
                         color="#2f6a8e" if passed else "#a44838", label="Random" if sampled else "Fixed")
        axis.set(xlabel=label, ylabel="KL judgment", ylim=(-0.22, 1.22), yticks=(0, 1),
                 yticklabels=("Fail", "Pass"))
        axis.grid(alpha=0.23)
    handles, names = axes.flat[0].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    figure.legend(unique.values(), unique.keys(), loc="outside upper center", ncol=len(unique))
    return figure


def run_shapes(code, evaluator, run, n_trials, rng):
    """同面積の代表形と固定個数標本を調べ、全長方形を走査する。"""
    targets = run.settings.get("shape_count", min(9, code.axis_length**2))
    if not isinstance(targets, Integral) or isinstance(targets, bool) or not 0 <= targets <= code.axis_length**2:
        raise ValueError("SHAPE_COUNT は0以上、格子サイト数以下の整数で指定してください。")
    target = int(targets)
    run.settings.update(
        shape_count=target, projection_pool="fixed-count uniform, one realized erasure count",
        rectangular_shape="prefer distinct sides both ≥ 2; minimize area difference within those candidates",
    )
    masks = _representative_masks(code.shape, target)
    unavailable = run.table("unavailable_shapes", pd.DataFrame([
        {"pattern": name, "reason": reason}
        for name, reason in (
            ("Rectangle", "no distinct valid pair of side lengths"),
            ("L shape", "requires requested count ≥ 3 and both dimensions ≥ 2"),
            ("Cross", "requires requested count ≥ 5 and both dimensions ≥ 3"),
            ("Separated patches", "two separated strips require requested count ≥ 2 and a dimension ≥ 4"),
            ("Wrapped band", "requires positive requested count"),
        ) if name not in masks
    ], columns=("pattern", "reason")))
    fixed_evaluations = {}
    rows = []
    for name, mask in masks.items():
        key = np.packbits(mask, axis=None).tobytes()
        if key not in fixed_evaluations:
            fixed_evaluations[key] = evaluator.evaluate(mask)
        rows.append(_shape_row(name, mask, fixed_evaluations[key], target, 0, sampled=False))
    for trial in range(n_trials):
        mask = fixed_count_mask(code.shape, target, rng)
        if trial == 0:
            masks["Random"] = mask
        rows.append(_shape_row("Random", mask, evaluator.evaluate(mask), target, trial, sampled=True))
    frame = run.table("trials", rows)
    summary = []
    for pattern, observations in frame.groupby("pattern", sort=False):
        n = len(observations)
        p = observations["kl_pass"].mean()
        sampled = bool(observations["sampled"].iloc[0])
        lower, upper = wilson_interval(observations["kl_pass"].sum(), n) if sampled else (np.nan, np.nan)
        summary.append({"pattern": pattern, "count": observations["count"].iloc[0],
                        "requested_count": target, "count_matches": observations["count_matches"].all(),
                        "n_trials": n, "p_kl": p, "sampled": sampled, "ci_low": lower, "ci_high": upper})
    summary_frame = run.table("summary", summary)
    run.checkpoint("summary", summary_frame, "代表形状と固定サイト数標本の評価完了")

    rectangle_rows = []
    grid = np.empty(code.shape, dtype=bool)
    for height in range(1, code.shape[0] + 1):
        for width in range(1, code.shape[1] + 1):
            mask = rectangle_mask(code.shape, height, width)
            key = np.packbits(mask, axis=None).tobytes()
            result = fixed_evaluations[key] if key in fixed_evaluations else evaluator.evaluate(mask)
            flags = _flags(result)
            grid[height - 1, width - 1] = flags["kl_pass"]
            rectangle_rows.append({"height": height, "width": width, "count": height * width, **flags})
    rectangle_frame = run.table("rectangle_grid", rectangle_rows)
    size = code.axis_length
    axis_symmetry = run.table("axis_symmetry", [{
        "rectangle_shapes": grid.size, "transpose_kl_mismatches": int(np.count_nonzero(grid != grid.T)),
    }])
    projection = run.table("projection_summary", _projection_rows(frame.loc[frame["sampled"]], []))
    run.checkpoint("rectangle_grid", rectangle_frame, "長方形の縦幅・横幅の走査完了")

    run.figure("shape_masks", _shape_gallery(masks, {row["pattern"]: row for row in summary}))
    run.figure("shape_rates", _shape_rates(summary_frame))
    run.figure("rectangle_heatmap", _heatmap(grid.astype(float), xlabel="Rectangle width [columns]",
                                              ylabel="Rectangle height [rows]", title="KL condition by rectangle size",
                                              colorbar="KL judgment (0 = fail, 1 = pass)",
                                              extent=(0.5, size + 0.5, 0.5, size + 0.5)))
    run.figure("projection_heatmap", _projection_heatmap(projection, "Projection size at fixed erasure count"))
    run.figure("feature_associations", _feature_plot(frame))
    return {"summary": summary_frame, "trials": frame, "rectangle_grid": rectangle_frame,
            "projection_summary": projection, "axis_symmetry": axis_symmetry,
            "unavailable_shapes": unavailable}


def _size_performance_plot(frame, x, xlabel, title):
    patterns = ("Connected growth", "Fixed-count uniform", "Bernoulli")
    figure, axes = plt.subplots(1, len(patterns), figsize=(12, 3.95), sharey=True, layout="constrained")
    for axis, pattern in zip(axes, patterns):
        for length, rows in frame.loc[frame["pattern"] == pattern].groupby("axis_length"):
            rows = rows.sort_values(x)
            line, = axis.plot(rows[x], rows["p_kl"], ".-", label=f"L = {length}")
            axis.fill_between(rows[x], rows["ci_low"], rows["ci_high"], color=line.get_color(), alpha=0.12)
        axis.set(title=pattern, xlabel=xlabel, ylim=(-0.06, 1.07))
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("KL correctable fraction")
    axes[-1].legend(fontsize="small")
    figure.suptitle(title)
    return figure


def _square_comparison_plot(frame):
    figure, axes = plt.subplots(1, 2, figsize=(9.3, 4.1), layout="constrained")
    first, second = axes
    first.plot(frame["inflations"], frame["maximum_square_side"], "o-", label="KL observed maximum")
    first.plot(frame["inflations"], frame["theory_guaranteed_side"], "s--", label="Guarantee applies")
    excluded = frame.loc[~frame["guarantee_applicable"]]
    if not excluded.empty:
        first.scatter(excluded["inflations"], excluded["paper_nominal_side"], marker="x", color="#a44838",
                      label="Nominal expression outside hypotheses")
    first.set(xlabel="Number of inflations", ylabel="Square side length [sites]", title="Absolute square size")
    first.xaxis.set_major_locator(MaxNLocator(integer=True))
    first.yaxis.set_major_locator(MaxNLocator(integer=True))
    second.plot(frame["axis_length"], frame["maximum_area_fraction"], "o-", label="KL observed maximum")
    second.plot(frame["axis_length"], frame["theory_area_fraction"], "s--", label="Guaranteed")
    second.set(xlabel="Axis length [sites]", ylabel="Square area / lattice area", title="Relative square size")
    for axis in axes:
        axis.legend(fontsize="small")
        axis.grid(alpha=0.25)
    return figure


def _finite_projection_plot(projection):
    lengths = projection["axis_length"].unique()
    figure, axes = plt.subplots(1, len(lengths), figsize=(max(4.3, 4.2 * len(lengths)), 4), squeeze=False,
                               layout="constrained")
    images = []
    for axis, length in zip(axes.flat, lengths):
        subset = projection.loc[projection["axis_length"] == length]
        grid = np.full((length + 1, length + 1), np.nan)
        grid[subset["projected_rows"], subset["projected_columns"]] = subset["p_kl"]
        images.append(axis.imshow(grid, origin="lower", interpolation="none", vmin=0, vmax=1,
                                  cmap=plt.get_cmap("viridis").with_extremes(bad="#ececee")))
        axis.set(xlabel="Horizontal projection [columns]", title=f"L = {length}")
    axes.flat[0].set_ylabel("Vertical projection [rows]")
    figure.colorbar(images[0], ax=list(axes.flat), label="Observed KL correctable fraction")
    figure.suptitle("Fixed-count uniform masks pooled over sampled sizes")
    return figure


def run_finite_size(seed_a, seed_b, scan_sizes, run, tol, rates, n_trials, random_seed):
    """同じ seed の異なるインフレーション段階で正方形と標本訂正率を比較する。"""
    scan_sizes = tuple(scan_sizes)
    if not scan_sizes:
        raise ValueError("比較する格子サイズを1つ以上指定してください。")
    run.settings.update(
        scan_sizes=[{"target": size.target, "axis_length": size.axis_length,
                     "inflations": size.inflations, "sites": size.sites} for size in scan_sizes],
        projection_pool="fixed-count uniform, pooled across the listed site counts",
        random_stream="SeedSequence([random_seed, inflations, axis_length])",
        confidence_interval="Wilson 95% within each sampling condition",
    )
    sizes = {}
    for size in scan_sizes:
        sizes.setdefault(size.axis_length, size)
    size_summary, square_scan, performance, trials = [], [], [], []
    budget = len(rates) * (3 * n_trials + 1)
    for length, size in sorted(sizes.items()):
        retained_bytes = 1536 * (len(trials) + len(performance) + len(square_scan) + len(size_summary))
        run.preflight(length, budget + length + 1, extra_bytes=retained_bytes)
        code = build_code(seed_a, seed_b, size.inflations)
        evaluator = KLEvaluator(code, tol=tol)
        successful_sides = []
        evaluated_squares = {}
        for side in range(length + 1):
            result = evaluator.evaluate(square_mask(code.shape, side))
            evaluated_squares[side, side] = result
            square_scan.append({"axis_length": length, "inflations": code.inflations,
                                "side": side, "area": side**2, **_flags(result)})
            if result.passed:
                successful_sides.append(side)
        maximum = max(successful_sides) if successful_sides else np.nan
        nominal = fibonacci_number(code.inflations) + 1
        applicable = code.inflations >= 1 and code.seed_conditions.meets_paper_conditions
        size_summary.append({
            "axis_length": length, "lattice_sites": length**2, "inflations": code.inflations,
            "maximum_square_side": maximum, "maximum_square_area": maximum**2,
            "maximum_area_fraction": maximum**2 / length**2,
            "paper_nominal_side": nominal, "guarantee_applicable": applicable,
            "theory_guaranteed_side": nominal if applicable else np.nan,
            "theory_area_fraction": nominal**2 / length**2 if applicable else np.nan,
            "guaranteed_square_kl_pass": nominal in successful_sides if applicable else None,
        })
        run.checkpoint("size_summary", size_summary, f"L={length} 正方形の走査完了")
        rng = np.random.default_rng(np.random.SeedSequence([int(random_seed), code.inflations, length]))

        def checkpoint(rows, current_trials, pattern):
            run.checkpoint("performance", performance + rows,
                           f"L={length} {pattern} 完了（当該サイズ累計 {len(current_trials):,} 評価）")

        sampled_summary, sampled_trials = _performance_rows(
            code, evaluator, rates, n_trials, rng, checkpoint, known_rectangles=evaluated_squares,
        )
        performance.extend(sampled_summary)
        trials.extend(sampled_trials)
    sizes_frame = run.table("size_summary", size_summary)
    square_frame = run.table("square_scan", square_scan)
    performance_frame = run.table("performance", performance)
    trials_frame = run.table("trials", trials)
    projection = run.table("projection_summary", _projection_rows(
        trials_frame.loc[trials_frame["pattern"] == "Fixed-count uniform"], ["axis_length"]))

    run.figure("finite_performance_rate", _size_performance_plot(
        performance_frame, "mean_erasure_rate", "Realized erasure fraction", "Performance across finite lattice sizes"))
    run.figure("finite_performance_count", _size_performance_plot(
        performance_frame, "mean_count", "Realized erasure count [sites]", "Performance at comparable erasure counts"))
    run.figure("finite_square_comparison", _square_comparison_plot(sizes_frame))
    run.figure("finite_projection", _finite_projection_plot(projection))
    return {"size_summary": sizes_frame, "square_scan": square_frame, "performance": performance_frame,
            "trials": trials_frame, "projection_summary": projection}
