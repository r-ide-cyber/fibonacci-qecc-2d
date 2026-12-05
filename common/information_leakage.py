"""消失率・形状・射影に対する縮約演算子の情報漏洩診断。"""

from collections import OrderedDict
from math import isqrt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .erasure import diagonal_mask, empty_mask, fixed_count_mask, full_mask, rectangle_mask, square_mask
from .fibonacci import fibonacci_number
from .kl_condition import leakage


_METRICS = ("mean_D", "epsilon_diag", "epsilon_off", "epsilon_kl")
_MAX_DENSE_AXIS_DIM = 128
_CACHE_SIZE = 128


def _record_mask(mask):
    n_erased = int(mask.sum())
    return {
        "n_erased": n_erased,
        "erasure_rate": n_erased / mask.size,
        "projected_rows": int(np.count_nonzero(mask.any(axis=1))),
        "projected_columns": int(np.count_nonzero(mask.any(axis=0))),
    }


def _average_columns(frame, columns):
    row = {"n_masks": len(frame)}
    for name in columns:
        known = frame[name].notna()
        row[f"{name}_computed"] = int(known.sum())
        row[f"{name}_mean"] = float(frame[name].mean()) if known.all() else np.nan
        row[f"{name}_mean_lower"] = float(frame[f"{name}_lower"].mean())
        row[f"{name}_mean_upper"] = float(frame[f"{name}_upper"].mean())
    return row


def _shape_masks(shape, n, rng):
    length = shape[0]
    side = max(1, isqrt(length))
    area = side**2
    large_side = min(length, 2 * (fibonacci_number(n) + 1))
    shapes = {
        "Square": square_mask(shape, side),
        "Horizontal line": rectangle_mask(shape, 1, area),
        "Diagonal": diagonal_mask(shape, area),
        "Uniform random": fixed_count_mask(shape, area, rng),
        "Larger square": square_mask(shape, large_side),
    }
    if length >= 3:
        shapes["Rectangle"] = rectangle_mask(shape, 2, min(length, max(side + 1, (area + 1) // 2)))
    return shapes


def _plot_rate(run, summary):
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 8), sharex=True, layout="constrained")
    summary = summary.sort_values("erasure_rate", kind="stable")
    groups = (
        (axes[0], "Trace distance", (("mean_D", "Mean over 6 pairs", "#256879"),
                                    ("epsilon_diag", "Maximum over 6 pairs", "#a0443e"))),
        (axes[1], "Coherence trace norm", (("epsilon_off", "Maximum over 12 ordered pairs", "#675098"),)),
        (axes[2], "KL deviation", (("epsilon_kl", "Maximum deviation", "#3f734e"),)),
    )
    erasure_rate = summary["erasure_rate"].to_numpy()
    for ax, ylabel, metrics in groups:
        for name, label, color in metrics:
            lower = summary[f"{name}_mean_lower"].to_numpy()
            upper = summary[f"{name}_mean_upper"].to_numpy()
            exact = summary[f"{name}_mean"].to_numpy()
            ax.plot(erasure_rate, exact, "o-", color=color, markersize=3, label=label)
            if np.any(upper > lower + 1e-12):
                ax.fill_between(erasure_rate, lower, upper, color=color, alpha=0.18, label=f"{label}: bounds")
        ax.set(ylabel=ylabel, ylim=(-0.045, 1.075))
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left", fontsize="small")
    axes[-1].set(xlabel="Erased site fraction", xlim=(-0.02, 1.02))
    run.figure("leakage_by_erasure_rate", figure)


def _plot_shapes(run, shapes):
    figure, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    y = np.arange(len(shapes))
    lower = shapes["epsilon_kl_lower"].to_numpy()
    upper = shapes["epsilon_kl_upper"].to_numpy()
    middle = (lower + upper) / 2
    ax.errorbar(middle, y, xerr=(upper - lower) / 2, fmt="o", capsize=4, color="#256879",
                label="Value or bound interval")
    labels = [f"{row.shape} (m={row.n_erased})" for row in shapes.itertuples()]
    ax.set(yticks=y, yticklabels=labels, xlabel="KL deviation", xlim=(-0.04, 1.05))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="best")
    run.figure("leakage_by_shape", figure)


def _plot_projection(run, projection):
    figure, ax = plt.subplots(figsize=(6.0, 4.7), layout="constrained")
    points = ax.scatter(projection["projected_columns"], projection["projected_rows"],
                        c=projection["epsilon_kl_mean_lower"], vmin=0, vmax=1, cmap="viridis",
                        s=28 + 12 * np.log1p(projection["n_masks"]), edgecolor="#31363b", linewidth=0.35)
    figure.colorbar(points, ax=ax, label="Mean lower bound of KL deviation")
    ax.set(xlabel="Erased column projection [sites]", ylabel="Erased row projection [sites]")
    ax.grid(alpha=0.2)
    run.figure("leakage_by_projection", figure)


def _plot_spectrum(run, spectrum):
    figure, ax = plt.subplots(figsize=(6.7, 4.0), layout="constrained")
    for (label, group), linestyle in zip(spectrum.groupby("alpha", sort=False), ("-", "--", "-.", ":")):
        ax.step(group["index"], group["eigenvalue"], where="mid", label=label, linestyle=linestyle)
    ax.set(xlabel="Eigenvalue index (descending)", ylabel="Density operator eigenvalue")
    ax.grid(alpha=0.2)
    if not spectrum.empty:
        ax.legend(title="Logical basis")
    else:
        ax.text(0.5, 0.5, "Spectrum unavailable at the configured limit", ha="center", transform=ax.transAxes)
    run.figure("reduced_density_spectrum", figure)


def run_leakage(code, evaluator, run, rates, n_trials, rng):
    """許容されたマスク数で実行し、Notebook に表示する DataFrame 群を返す。"""
    run.settings.update(
        erasure_sampling="uniform fixed count without replacement within each mask; floor(p * site_count + 0.5)",
        leakage_max_dense_axis_dim=_MAX_DENSE_AXIS_DIM,
        leakage_pair_counts={"unordered_diagonal": 6, "ordered_off_diagonal": 12},
    )
    shape = code.shape
    total_sites = shape[0] * shape[1]
    cached = OrderedDict()

    def diagnose(mask):
        reduction = evaluator.reduce(mask)
        key = reduction.projection_key
        if key not in cached:
            cached[key] = leakage(reduction, max_dense_axis_dim=_MAX_DENSE_AXIS_DIM, tol=evaluator.tol)
            if len(cached) > _CACHE_SIZE:
                cached.popitem(last=False)
        cached.move_to_end(key)
        return cached[key]

    for label, mask in (("empty", empty_mask(shape)), ("one site", square_mask(shape, 1)), ("full", full_mask(shape))):
        check = diagnose(mask)
        flags = evaluator.evaluate(mask)
        print(f"動作確認 {label}: KL={flags.passed}, ε_KL={check.summary['epsilon_kl']:.4g}", flush=True)
        if label != "one site" and flags.passed != (label == "empty"):
            raise RuntimeError("消失なし・全消失の対照条件が期待と一致しません。")

    trial_rows, pair_rows = [], []
    for rate_index, target in enumerate(rates):
        count = int(np.floor(float(target) * total_sites + 0.5))
        endpoint_mask = fixed_count_mask(shape, count, rng) if count in (0, total_sites) else None
        for trial in range(n_trials):
            mask = endpoint_mask if endpoint_mask is not None else fixed_count_mask(shape, count, rng)
            diagnostic = diagnose(mask)
            sample = {"rate_index": rate_index, "target_erasure_rate": float(target), "trial": trial + 1}
            features = _record_mask(mask)
            trial_rows.append({**sample, **features, "kl_pass": evaluator.evaluate(mask).passed, **diagnostic.summary})
            pair_rows.extend({**sample, **features, **pair} for pair in diagnostic.pairs)
        run.checkpoint("leakage_trials", trial_rows, f"消失率 {rate_index + 1}/{len(rates)} の計算完了")

    trials = run.table("leakage_trials", trial_rows)
    pairs = run.table("leakage_pairs", pair_rows)
    summary = run.table("leakage_rate_summary", [
        {"target_erasure_rate": float(group["target_erasure_rate"].iloc[0]),
         "n_erased": int(group["n_erased"].iloc[0]), "erasure_rate": float(group["erasure_rate"].iloc[0]),
         "kl_rate": float(group["kl_pass"].mean()),
         **_average_columns(group, _METRICS)}
        for _, group in trials.groupby("rate_index", sort=False)
    ])

    illustration_masks = _shape_masks(shape, code.inflations, rng)
    shape_rows = [{"shape": label, **_record_mask(mask), **diagnose(mask).summary}
                  for label, mask in illustration_masks.items()]
    shapes = run.table("leakage_shapes", shape_rows)
    projection = run.table("leakage_projection", [
        {"projected_rows": int(nx), "projected_columns": int(ny), **_average_columns(group, _METRICS)}
        for (nx, ny), group in trials.groupby(["projected_rows", "projected_columns"])
    ])

    spectral_mask = illustration_masks["Larger square"]
    diagnostic = leakage(evaluator.reduce(spectral_mask), include_spectra=True,
                         max_dense_axis_dim=_MAX_DENSE_AXIS_DIM, tol=evaluator.tol)
    spectral_metadata = _record_mask(spectral_mask)
    spectral_summary = run.table("leakage_spectral_summary", [
        {**spectral_metadata, **{key: value for key, value in row.items() if key != "eigenvalues"}}
        for row in diagnostic.spectra
    ])
    spectral_differences = run.table("leakage_spectral_differences", diagnostic.spectral_differences)
    spectrum = run.table("leakage_spectrum", pd.DataFrame([
        {"alpha": row["alpha"], "index": index, "eigenvalue": float(value)}
        for row in diagnostic.spectra if row["eigenvalues"] is not None
        for index, value in enumerate(row["eigenvalues"], start=1)
    ], columns=["alpha", "index", "eigenvalue"]))

    _plot_rate(run, summary)
    _plot_shapes(run, shapes)
    _plot_projection(run, projection)
    _plot_spectrum(run, spectrum)
    return {"summary": summary, "trials": trials, "pairs": pairs, "shapes": shapes, "projection": projection,
            "spectrum": spectrum, "spectral_summary": spectral_summary, "spectral_differences": spectral_differences}
