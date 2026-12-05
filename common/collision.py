"""消失・残存領域の局所パターンが一致する異なる完全配置を数える。"""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np

from .cartesian_product import product_tiles
from .erasure import diagonal_mask, empty_mask, fixed_count_mask, full_mask, project_mask, square_mask, validate_mask
from .recoverability import axis_pattern_groups, candidate_recovery
from .visualization import grid_legend, plot_grid


MAX_PATTERNS_PER_REGION = 2000


def _label_indices(label):
    return tuple(int(a == "B") for a in label)


def _group_counts(members):
    return tuple(sum(bool(labels & (1 << i)) for labels in members.values()) for i in range(2))


def _region_groups(code, projection, region):
    if region == "K":
        indices = projection.erased_rows, projection.erased_columns
    else:
        indices = projection.remaining_rows, projection.remaining_columns
    return tuple(axis_pattern_groups(code.axis_orbits, coords) for coords in indices)


def _ordered_axis_pairs(groups):
    counts = [_group_counts(members) for members in groups.values()]
    return tuple(tuple(sum(n[i] * n[j] for n in counts) for j in range(2)) for i in range(2))


def _rate(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def collision_pairs(code, mask, region):
    """10 組のラベル対について局所一致数と異なる完全配置ペア数を返す。"""
    if region not in ("K", "Kc"):
        raise ValueError("領域は K または Kc を指定してください。")
    projection = project_mask(validate_mask(mask, code.shape))
    return _pair_rows(code, _region_groups(code, projection, region), region)


def _pair_rows(code, groups, region):
    x_pairs, y_pairs = map(_ordered_axis_pairs, groups)
    rows = []
    for i, a in enumerate(code.labels):
        ax, ay = _label_indices(a)
        size_a = code.support_size(a)
        for b in code.labels[i:]:
            bx, by = _label_indices(b)
            size_b = code.support_size(b)
            # For these cyclic orbits, complete supports are either identical or disjoint.
            shared = size_a if a == b or not code.is_orthonormal else 0
            pairs = size_a * size_b - shared
            collisions = x_pairs[ax][bx] * y_pairs[ay][by] - shared
            if a == b:
                pairs //= 2
                collisions //= 2
            rows.append({"region": region, "alpha": a, "beta": b, "classification": "within" if a == b else "between",
                         "collision_pairs": collisions, "possible_pairs": pairs, "collision_rate": _rate(collisions, pairs)})
    return rows


def _summarize_region(groups, pairs, region):
    summary = {}
    for relation in ("within", "between"):
        selected = [row for row in pairs if row["classification"] == relation]
        hits = sum(row["collision_pairs"] for row in selected)
        total = sum(row["possible_pairs"] for row in selected)
        summary.update({f"{region}_{relation}_collision_pairs": hits, f"{region}_{relation}_possible_pairs": total,
                        f"{region}_{relation}_collision_rate": _rate(hits, total)})
    x_groups, y_groups = groups
    summary[f"{region}_patterns"] = len(x_groups) * len(y_groups)
    summary[f"{region}_max_configurations_per_pattern"] = max(map(len, x_groups.values())) * max(map(len, y_groups.values()))
    return summary


def _frequency_rows(code, groups, region, example):
    x_groups, y_groups = groups
    total_patterns = len(x_groups) * len(y_groups)
    if total_patterns > MAX_PATTERNS_PER_REGION:
        return [{"example": example, "region": region, "number_of_patterns": total_patterns, "status": "pattern limit"}]
    rows = []
    label_sizes = {label: code.support_size(label) for label in code.labels}
    x_counts = {pattern: _group_counts(members) for pattern, members in x_groups.items()}
    y_counts = {pattern: _group_counts(members) for pattern, members in y_groups.items()}
    for xp, yp in product(sorted(x_counts), sorted(y_counts)):
        counts, fractions = {}, {}
        for label in code.labels:
            x, y = _label_indices(label)
            counts[label] = x_counts[xp][x] * y_counts[yp][y]
            fractions[label] = counts[label] / label_sizes[label]
        rows.append({"example": example, "region": region, "vertical_pattern": "".join(map(str, xp)),
                     "horizontal_pattern": "".join(map(str, yp)), "status": "exact", "number_of_patterns": total_patterns,
                     "configurations_sharing_pattern": len(x_groups[xp]) * len(y_groups[yp]),
                     **{f"count_{label}": count for label, count in counts.items()},
                     **{f"frequency_{label}": value for label, value in fractions.items()},
                     "frequency_range": max(fractions.values()) - min(fractions.values())})
    return rows


def _trial_metrics(code, evaluator, mask):
    result = evaluator.evaluate(mask)
    recovery = candidate_recovery(code, mask)
    trial = {"erased_sites": int(mask.sum()), "erasure_rate": float(mask.mean()), "kl_pass": result.passed,
             "kl_diagonal": result.diagonal_ok, "kl_off_diagonal": result.off_diagonal_ok,
             "candidate_recovery_rate": recovery.recovery_rate}
    projection = project_mask(mask)
    details = []
    for region in ("K", "Kc"):
        groups = _region_groups(code, projection, region)
        pairs = _pair_rows(code, groups, region)
        trial.update(_summarize_region(groups, pairs, region))
        details.append((region, groups, pairs))
    return trial, details


def _matching_axis_pair(groups, left, right):
    fallback = None
    for members in groups.values():
        options_left = [word for word, labels in members.items() if labels & (1 << left)]
        options_right = [word for word, labels in members.items() if labels & (1 << right)]
        if options_left and options_right:
            a, b = options_left[0], options_right[0]
            if a != b:
                return a, b
            if len(options_right) > 1:
                return a, options_right[1]
            if len(options_left) > 1:
                return options_left[1], b
            fallback = a, b
    return fallback


def _collision_example(code, mask):
    groups = _region_groups(code, project_mask(mask), "Kc")
    pair_order = [(a, b) for i, a in enumerate(code.labels) for b in code.labels[i + 1:]]
    pair_order.extend((a, a) for a in code.labels)
    for a, b in pair_order:
        axis_pairs = [_matching_axis_pair(axis_groups, left, right)
                      for axis_groups, left, right in zip(groups, _label_indices(a), _label_indices(b))]
        if all(pair is not None for pair in axis_pairs) and any(p != q for p, q in axis_pairs):
            x, y = axis_pairs
            first = product_tiles(list(x[0]), list(y[0]))
            second = product_tiles(list(x[1]), list(y[1]))
            np.testing.assert_array_equal(first[~mask], second[~mask])
            return a, b, first, second
    return None


def _plot_collisions(run, code, summary, pair_table, comparison, example_mask):
    fig, panels = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, region, title in zip(panels, ("K", "Kc"), ("Erased region K", "Remaining region Kc")):
        for relation in ("within", "between"):
            axis.plot(summary.erasure_rate, summary[f"{region}_{relation}_collision_rate"], "o-", ms=3, label=f"{relation.title()} labels")
        axis.plot(summary.erasure_rate, summary.kl_rate, "--", label="KL pass")
        axis.set(xlabel="Erasure fraction", ylabel="Pair fraction / KL rate", title=title)
        axis.legend(fontsize=8)
    run.figure("collision_and_kl_rates", fig)

    fig, panels = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, x, y, xlabel, ylabel in (
        (panels[0], "K_between_collision_rate", "epsilon_diag", "Between-label K collision fraction", "Max trace distance"),
        (panels[1], "Kc_between_collision_rate", "epsilon_off", "Between-label Kc collision fraction", "Max off-diagonal trace norm"),
        (panels[2], "Kc_between_collision_rate", "candidate_recovery_rate", "Between-label Kc collision fraction", "Candidate recovery fraction"),
    ):
        axis.scatter(comparison[x], comparison[y], s=16, alpha=0.62)
        axis.set(xlabel=xlabel, ylabel=ylabel)
    run.figure("collision_leakage_recovery", fig)

    fig, panels = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    selected = pair_table[pair_table["example"] == "one survivor"]
    for axis, region in zip(panels, ("K", "Kc")):
        table = np.full((4, 4), np.nan)
        for row in selected[selected["region"] == region].itertuples(index=False):
            i, j = code.labels.index(row.alpha), code.labels.index(row.beta)
            table[i, j] = table[j, i] = row.collision_rate
        image = axis.imshow(table, vmin=0, vmax=1, cmap="viridis")
        axis.set(xticks=range(4), yticks=range(4), xticklabels=code.labels, yticklabels=code.labels,
                 xlabel="Second logical label", ylabel="First logical label", title=f"Local region {region}")
        for i, j in product(range(4), repeat=2):
            shown = "–" if np.isnan(table[i, j]) else f"{table[i, j]:.2f}"
            axis.text(j, i, shown, ha="center", va="center", color="black" if table[i, j] > 0.55 else "white", fontsize=8)
    fig.colorbar(image, ax=panels, label="Collision pair fraction", shrink=0.8)
    run.figure("collision_matrix", fig)

    instance = _collision_example(code, example_mask)
    title = "One surviving site"
    if instance is None and code.axis_length == 1:
        example_mask = full_mask(code.shape)
        instance = _collision_example(code, example_mask)
        title = "Full erasure"
    if instance is not None:
        a, b, first, second = instance
        fig, panels = plt.subplots(1, 4, figsize=(13, 4), layout="constrained")
        plot_grid(panels[0], example_mask, mask=True, title=title)
        plot_grid(panels[1], first, title=f"Configuration {a}")
        plot_grid(panels[2], second, title=f"Configuration {b}")
        plot_grid(panels[3], np.ma.masked_where(example_mask, first), title="Shared retained pattern")
        panels[0].legend(handles=grid_legend(mask=True), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2)
        panels[1].legend(handles=grid_legend(), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2)
        run.figure("collision_example", fig)


def run_collision(code, evaluator, run, rates, n_trials, rng):
    """固定サイト数の標本と代表例について Collision・KL・漏洩・復元を比較する。"""
    from .kl_condition import leakage

    trials, compare_rows = [], []
    for index, rate in enumerate(rates):
        count = int(np.floor(float(rate) * code.axis_length**2 + 0.5))
        for trial in range(n_trials):
            mask = fixed_count_mask(code.shape, count, rng)
            metrics, _ = _trial_metrics(code, evaluator, mask)
            row = {"requested_erasure_rate": float(rate), "trial": trial, **metrics}
            trials.append(row)
            if trial < 3:
                compare_rows.append({"example": "fixed count", **row, **leakage(evaluator.reduce(mask)).summary})
        if (index + 1) % 5 == 0 or index + 1 == len(rates):
            run.checkpoint("trials", trials, f"Collision {index + 1}/{len(rates)} 条件")

    trial_table = run.table("trials", trials)
    aggregations = {column: (column, "mean") for column in trials[0]
                    if column.endswith(("_collision_rate", "_collision_pairs", "_possible_pairs", "_patterns", "_per_pattern"))}
    summary = trial_table.groupby("requested_erasure_rate").agg(
        **aggregations, erasure_rate=("erasure_rate", "mean"), trials=("trial", "size"),
        kl_rate=("kl_pass", "mean"), mean_candidate_recovery_rate=("candidate_recovery_rate", "mean"),
    )
    summary = run.table("summary", summary.reset_index())

    examples = {
        "empty": empty_mask(code.shape), "square": square_mask(code.shape, min(2, code.axis_length)),
        "diagonal": diagonal_mask(code.shape), "one survivor": ~square_mask(code.shape, 1), "full": full_mask(code.shape),
    }
    example_rows, pair_rows, frequency_rows = [], [], []
    for label, mask in examples.items():
        metrics, details = _trial_metrics(code, evaluator, mask)
        example_rows.append({"example": label, **metrics})
        compare_rows.append({"example": label, **metrics, **leakage(evaluator.reduce(mask)).summary})
        for region, groups, pairs in details:
            pair_rows.extend({"example": label, **row} for row in pairs)
            frequency_rows.extend(_frequency_rows(code, groups, region, label))

    example_table = run.table("example_masks", example_rows)
    pair_table = run.table("collision_pairs", pair_rows)
    frequency_table = run.table("pattern_frequencies", frequency_rows)
    comparison = run.table("leakage_and_recovery", compare_rows)
    _plot_collisions(run, code, summary, pair_table, comparison, examples["one survivor"])
    return {"summary": summary, "trials": trial_table, "pairs": pair_table, "frequencies": frequency_table,
            "examples": example_table, "leakage": comparison}
