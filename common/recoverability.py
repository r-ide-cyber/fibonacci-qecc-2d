"""残存サイトからの古典的配置復元と量子的な KL 訂正可能性の比較。"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cartesian_product import product_tiles
from .erasure import diagonal_mask, empty_mask, fixed_count_mask, full_mask, project_mask, rectangle_mask, validate_mask
from .visualization import grid_legend, plot_grid


CLASSIFICATIONS = {(True, True): 1, (True, False): 2, (False, True): 3, (False, False): 4}


def axis_pattern_groups(orbits, positions):
    """パターンごとに異なる完全軸列と、それぞれが属するラベル集合を保持する。"""
    groups = {}
    for label_index, orbit in enumerate(orbits):
        for word, pattern in zip(orbit, orbit[:, positions]):
            members = groups.setdefault(pattern.tobytes(), {})
            key = word.tobytes()
            members[key] = members.get(key, 0) | (1 << label_index)
    return groups


def _axis_uniqueness(groups):
    complete_unique = logical_unique = both_unique = 0
    for members in groups.values():
        labels = {index for membership in members.values() for index in (0, 1) if membership & (1 << index)}
        single_word = len(members) == 1
        single_label = len(labels) == 1
        complete_unique += single_word
        logical_unique += len(members) if single_label else 0
        both_unique += single_word and single_label
    return complete_unique, logical_unique, both_unique


def reconstruct_row_column(tiles, mask):
    """各行・列から観測できる軸ビットを抽出し、未確定サイトは -1 で返す。"""
    mask = validate_mask(mask)
    tiles = np.asarray(tiles)
    if tiles.shape != mask.shape or not np.all(np.isin(tiles[~mask], (0, 1, 2, 3))):
        raise ValueError("残存領域に 0–3 のサイト値を持つ同じ形状の配置を指定してください。")
    observed = ~mask
    known_rows = observed.any(axis=1)
    known_cols = observed.any(axis=0)
    vertical = np.full(mask.shape[0], -1, dtype=np.int8)
    horizontal = np.full(mask.shape[1], -1, dtype=np.int8)
    vertical[known_rows] = tiles[np.flatnonzero(known_rows), observed.argmax(axis=1)[known_rows]] // 2
    horizontal[known_cols] = tiles[observed.argmax(axis=0)[known_cols], np.flatnonzero(known_cols)] % 2
    if (not np.array_equal(np.broadcast_to(vertical[:, None], mask.shape)[observed], tiles[observed] // 2)
            or not np.array_equal(np.broadcast_to(horizontal, mask.shape)[observed], tiles[observed] % 2)):
        raise ValueError("同じ行または列の観測値が積配置と整合しません。")
    known = known_rows[:, None] & known_cols[None, :]
    recovered = np.where(known, 2 * vertical[:, None] + horizontal, -1)
    return vertical, horizontal, recovered


@dataclass(frozen=True)
class CandidateRecovery:
    total_configurations: int
    unique_configurations: int
    uniquely_labeled_configurations: int
    logical_only_configurations: int
    row_column_complete: bool

    @property
    def recovery_rate(self):
        return self.unique_configurations / self.total_configurations

    @property
    def all_recovered(self):
        return self.unique_configurations == self.total_configurations


def candidate_recovery(code, mask):
    """全ラベルの異なる完全配置を等しく数え、残存パターンの一意性を判定する。"""
    projection = project_mask(validate_mask(mask, code.shape))
    remaining = (projection.remaining_rows, projection.remaining_columns)
    axis_total = len(code.axis_orbits[0]) + len(code.axis_orbits[1]) if code.is_orthonormal else len(code.axis_orbits[0])
    total = axis_total**2
    row_column_complete = all(len(indices) == code.axis_length for indices in remaining)
    if row_column_complete:
        return CandidateRecovery(total, total, total if code.is_orthonormal else 0, 0, True)
    x, y = (axis_pattern_groups(code.axis_orbits, indices) for indices in remaining)
    cx, lx, bx = _axis_uniqueness(x)
    cy, ly, by = _axis_uniqueness(y)
    return CandidateRecovery(total, cx * cy, lx * ly, lx * ly - bx * by, False)


def _result_row(code, evaluator, mask, rate, trial, pattern):
    recovery = candidate_recovery(code, mask)
    kl = evaluator.evaluate(mask)
    success = recovery.all_recovered
    return {
        "pattern": pattern, "requested_erasure_rate": rate, "trial": trial,
        "erased_sites": int(mask.sum()), "erasure_rate": float(mask.mean()),
        "candidate_recovery_rate": recovery.recovery_rate, "classical_all_recovered": success,
        "configurations": recovery.total_configurations, "unique_configurations": recovery.unique_configurations,
        "uniquely_labeled_configurations": recovery.uniquely_labeled_configurations,
        "logical_only_configurations": recovery.logical_only_configurations,
        "row_column_complete": recovery.row_column_complete, "kl_pass": kl.passed,
        "kl_diagonal": kl.diagonal_ok, "kl_off_diagonal": kl.off_diagonal_ok,
        "classification": CLASSIFICATIONS[success, kl.passed],
    }


def _demonstrate(code, mask, name):
    original = code.placement("AA")
    vertical, horizontal, recovered = reconstruct_row_column(original, mask)
    projection = project_mask(mask)
    axis_sets = []
    for indices, true_line in zip((projection.remaining_rows, projection.remaining_columns),
                                  (original[:, 0] // 2, original[0, :] % 2)):
        groups = axis_pattern_groups(code.axis_orbits, indices)
        key = bytes(int(true_line[i]) for i in indices)
        axis_sets.append(tuple(groups[key]))
    steps = []
    for axis_name, readings, matches in zip(("vertical", "horizontal"), (vertical, horizontal), axis_sets):
        for index, value in enumerate(readings):
            steps.append({"example": name, "axis": axis_name, "index": index,
                          "row_column_value": int(value) if value >= 0 else None,
                          "candidate_values": "/".join(map(str, sorted({word[index] for word in matches}))),
                          "axis_candidates": len(matches)})

    fig, panels = plt.subplots(1, 4, figsize=(14, 4), layout="constrained")
    plot_grid(panels[0], original, title="Original AA configuration")
    plot_grid(panels[1], mask, mask=True, title=f"Erasure: {name}")
    plot_grid(panels[2], np.ma.masked_less(recovered, 0), title="Rows / columns")
    if all(len(matches) == 1 for matches in axis_sets):
        recovered_candidate = product_tiles(list(axis_sets[0][0]), list(axis_sets[1][0]))
        plot_grid(panels[3], recovered_candidate, title="Unique candidate")
    else:
        observed = np.where(mask, -1, original.astype(np.int8))
        n_options = len(axis_sets[0]) * len(axis_sets[1])
        plot_grid(panels[3], np.ma.masked_less(observed, 0), title=f"{n_options} candidates")
    panels[0].legend(handles=grid_legend(), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2)
    panels[1].legend(handles=grid_legend(mask=True), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=2)
    return steps, fig


def run_recoverability(code, evaluator, run, rates, n_trials, rng):
    """固定サイト数標本と代表マスクについて二つの復元法と KL を比較する。"""
    rows = []
    for index, rate in enumerate(rates):
        count = int(np.floor(float(rate) * code.axis_length**2 + 0.5))
        for trial in range(n_trials):
            mask = fixed_count_mask(code.shape, count, rng)
            rows.append(_result_row(code, evaluator, mask, float(rate), trial, "uniform fixed count"))
        if (index + 1) % 5 == 0 or index + 1 == len(rates):
            run.checkpoint("trials", rows, f"回復可能性 {index + 1}/{len(rates)} 条件")
    trials = run.table("trials", rows)
    by_rate = trials.groupby("requested_erasure_rate", sort=True)
    summary = by_rate.agg(
        erasure_rate=("erasure_rate", "mean"), trials=("kl_pass", "size"),
        mean_candidate_rate=("candidate_recovery_rate", "mean"),
        candidate_all_rate=("classical_all_recovered", "mean"),
        row_column_complete_rate=("row_column_complete", "mean"),
        kl_rate=("kl_pass", "mean"),
    )
    categories = (pd.crosstab(trials["requested_erasure_rate"], trials["classification"], normalize="index")
                  .reindex(columns=(1, 2, 3, 4), fill_value=0))
    categories.columns = [f"class_{number}_rate" for number in categories.columns]
    summary = run.table("summary", summary.join(categories).reset_index())

    examples = {
        "empty": empty_mask(code.shape), "diagonal": diagonal_mask(code.shape),
        "full row": rectangle_mask(code.shape, 1, code.axis_length), "full": full_mask(code.shape),
    }
    example_rows = [_result_row(code, evaluator, mask, float(mask.mean()), 0, name) for name, mask in examples.items()]
    examples_table = run.table("examples", example_rows)
    steps = []
    for name in ("diagonal", "full row"):
        inference, fig = _demonstrate(code, examples[name], name)
        steps.extend(inference)
        run.figure(f"reconstruction_{name.replace(' ', '_')}", fig)
    steps_table = run.table("reconstruction_steps", steps)

    fig, panels = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for column, label in (("mean_candidate_rate", "Mean candidate recovery"),
                          ("candidate_all_rate", "All candidates recoverable"),
                          ("row_column_complete_rate", "Rows / columns complete"), ("kl_rate", "KL pass")):
        panels[0].plot(summary.erasure_rate, summary[column], "o-", ms=3, label=label)
    panels[0].legend(fontsize=8)
    panels[0].set(xlabel="Erasure fraction", ylabel="Probability", ylim=(-0.04, 1.04))
    panels[1].stackplot(summary.erasure_rate, *(summary[f"class_{number}_rate"] for number in range(1, 5)),
                        labels=["1: Classical yes / KL yes", "2: Classical yes / KL no",
                                "3: Classical no / KL yes", "4: Classical no / KL no"], alpha=0.85)
    panels[1].legend(fontsize=7, loc="upper right")
    panels[1].set(xlabel="Erasure fraction", ylabel="Mask fraction", ylim=(0, 1))
    run.figure("recovery_and_kl", fig)
    return {"summary": summary, "trials": trials, "examples": examples_table, "steps": steps_table}
