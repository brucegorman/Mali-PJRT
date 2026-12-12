"""Paired ABBA inference for the difference and ratio of pooled arm medians."""

from itertools import product

import numpy as np


def paired_median_intervals(trials, mode, control, treatment):
    groups = {}
    for row in trials:
        groups.setdefault(row["pair"], []).append(row)
    arms = []
    for pair, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["pos_in_abba"])
        if ([row["pos_in_abba"] for row in rows] != [1, 2, 3, 4]
                or [row[mode] for row in rows] != [control, treatment, treatment, control]):
            raise ValueError(f"Invalid ABBA quartet {pair}")
        a, b, c, d = (row["examples_per_s"] for row in rows)
        arms.append(((a, d), (b, c)))
    if not arms:
        raise ValueError("No ABBA quartets")
    n = len(arms)
    if n <= 5:
        indices = np.array(list(product(range(n), repeat=n)))
        method = "enumerated paired ABBA quartet percentile bootstrap"
    else:
        indices = np.random.default_rng(47).integers(n, size=(10000, n))
        method = "paired ABBA quartet percentile bootstrap (10000 draws; seed 47)"
    a, b = np.array(arms).transpose(1, 0, 2)
    x = np.median(a[indices].reshape(len(indices), 2 * n), axis=1)
    y = np.median(b[indices].reshape(len(indices), 2 * n), axis=1)
    block_diffs = b.mean(axis=1) - a.mean(axis=1)
    paired_diffs = block_diffs[indices].mean(axis=1)
    return {
        "paired_quartet_median_diff": float(np.median(block_diffs)),
        "paired_quartet_median_diff_ci95": np.percentile(np.median(block_diffs[indices], axis=1), [2.5, 97.5]).tolist(),
        "paired_quartet_mean_diff": float(block_diffs.mean()),
        "paired_quartet_mean_diff_ci95": np.percentile(paired_diffs, [2.5, 97.5]).tolist(),
        "control_ci95": np.percentile(x, [2.5, 97.5]).tolist(),
        "treatment_ci95": np.percentile(y, [2.5, 97.5]).tolist(),
        "diff_ci95": np.percentile(y - x, [2.5, 97.5]).tolist(),
        "ratio_ci95": np.percentile(y / x, [2.5, 97.5]).tolist(),
        "ci_method": method,
        "n_quartets": n,
    }


def update_intervals(batch, mode, control, treatment, treatment_name):
    ci = paired_median_intervals(batch["trials"], mode, control, treatment)
    batch["off_median_ci95"] = ci.pop("control_ci95")
    batch[f"{treatment_name}_median_ci95"] = ci.pop("treatment_ci95")
    batch["comparison"].update(ci)
