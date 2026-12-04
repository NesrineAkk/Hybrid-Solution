"""Analyze and plot the recorded HCSP study without rerunning either search."""

import csv
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

from batch_experiment import INSTANCE_NAMES
from visualization import (
    HYBRID_COLOR, MIN_MIN_COLOR, TABU_COLOR, plot_suite_rpd, plt, write_csv,
)


MIN_MIN = "Min-Min"
LOCAL = "Min-Min + Local Search"
TABU = "Min-Min + Tabu Search"
METHODS = (MIN_MIN, LOCAL, TABU)
SHORT_LABEL = {MIN_MIN: MIN_MIN, LOCAL: "Local Search", TABU: "Tabu Search"}
COLORS = dict(zip(METHODS, (MIN_MIN_COLOR, HYBRID_COLOR, TABU_COLOR)))
ORIGINAL_INSTANCE = "B.u_c_lolo"
ACCEPTED = ("improving", "equal", "worsening")
GROUPS = ("consistency", "task_heterogeneity", "machine_heterogeneity", "generator")


def read_rows(path):
    """Read one study CSV using its header as the field names."""
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def etc_hundredths(value):
    """Express an HCSP makespan at ETC precision as an integer."""
    return round(float(value) * 100)


def instance_groups(instance):
    """Read the benchmark factors encoded in an HCSP instance name."""
    generation, consistency, heterogeneity = instance.split("_")
    levels = {"lo": "Low", "hi": "High"}
    return {
        "generator": {"A": "Ali", "B": "Braun"}[generation[0]],
        "consistency": {"c": "Consistent", "i": "Inconsistent", "s": "Semi-consistent"}[consistency],
        "task_heterogeneity": levels[heterogeneity[:2]],
        "machine_heterogeneity": levels[heterogeneity[2:]],
    }


def group_rows(rows, field):
    """Collect result records by a single field while preserving their order."""
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def field_values(rows, field):
    """Return the numeric values of one CSV field as a NumPy array."""
    return np.array([float(row[field]) for row in rows])


def method_summary(rows):
    """Summarize normalized quality, runtime and effort across instances."""
    rpd = field_values(rows, "rpd_percent")
    gain = field_values(rows, "improvement_percent")
    runtime = field_values(rows, "runtime_seconds")
    search_time = field_values(rows, "search_runtime_seconds")
    neighbors = field_values(rows, "evaluated_neighbors")
    return {
        "instances": len(rows),
        "mean_rpd_percent": np.mean(rpd),
        "median_rpd_percent": np.median(rpd),
        "sample_sd_rpd_percent": np.std(rpd, ddof=1) if len(rpd) > 1 else None,
        "mean_improvement_percent": np.mean(gain),
        "min_improvement_percent": np.min(gain),
        "max_improvement_percent": np.max(gain),
        "mean_runtime_seconds": np.mean(runtime),
        "median_runtime_seconds": np.median(runtime),
        "mean_search_runtime_seconds": np.mean(search_time),
        "median_search_runtime_seconds": np.median(search_time),
        "mean_evaluated_neighbors": np.mean(neighbors),
    }


def paired_differences(rows):
    """Pair like instances and return exact normalized Local-minus-Tabu RPD gaps."""
    for methods in group_rows(rows, "instance").values():
        by_algorithm = {row["algorithm"]: row for row in methods}
        if LOCAL in by_algorithm and TABU in by_algorithm:
            local, tabu = by_algorithm[LOCAL], by_algorithm[TABU]
            local_cents = round(float(local["makespan"]) * 200)
            tabu_cents = round(float(tabu["makespan"]) * 200)
            reference = etc_hundredths(local["reference_makespan"])
            if reference != etc_hundredths(tabu["reference_makespan"]):
                raise ValueError(f"Mismatched references for {local['instance']}.")
            # Use half-hundredths to preserve medians of an even number of runs.
            yield local, tabu, Fraction(100 * (local_cents - tabu_cents), 2 * reference)


def exact_signed_rank(differences, test=True):
    """Use average ranks and the exact conditional null over nonzero rank signs."""
    ranked = sorted((abs(delta), delta > 0) for delta in differences if delta)
    count = len(ranked)
    if not count:
        return {"wilcoxon_status": "All paired RPD differences are zero."}

    doubled_ranks = []
    positive = 0
    first = 0
    for index, (magnitude, _) in enumerate(ranked):
        if index + 1 == count or ranked[index + 1][0] != magnitude:
            # The one-based ranks first+1 to index+1 share their average.
            doubled_rank = first + index + 2
            doubled_ranks.extend([doubled_rank] * (index + 1 - first))
            positive += doubled_rank * sum(favors_tabu for _, favors_tabu in ranked[first:index + 1])
            first = index + 1

    total = sum(doubled_ranks)
    smaller_rank = min(positive, total - positive)
    results = {"rank_biserial_tabu_positive": (2 * positive - total) / total}
    if not test:
        return dict(results, wilcoxon_status="Descriptive comparison.")

    counts = [1] + [0] * total
    largest_reachable = 0
    for rank in doubled_ranks:
        for subtotal in range(largest_reachable, -1, -1):
            counts[subtotal + rank] += counts[subtotal]
        largest_reachable += rank
    p_value = min(1.0, 2 * sum(counts[:smaller_rank + 1]) / (2 ** count))
    wins = sum(delta > 0 for delta in differences)
    sign_p = min(1.0, 2 * sum(comb(count, k) for k in range(min(wins, count - wins) + 1)) / 2**count)
    return dict(
        results, wilcoxon_statistic=smaller_rank / 2,
        wilcoxon_p_value=p_value, sign_test_p_value=sign_p,
        wilcoxon_status=(
            "Exploratory two-sided exact test; nonzero paired RPD gaps require independent, "
            "symmetric signs under the null. The exact sign test is a sensitivity check."
        ),
    )


def paired_summary(rows, test=False):
    """Calculate paired wins, gaps and the signed-rank effect for the two hybrids."""
    gaps = [gap for _, _, gap in paired_differences(rows)]
    if not gaps:
        return {}
    values = np.array(gaps, dtype=float)
    return {
        "instances": len(gaps),
        "tabu_wins": sum(gap > 0 for gap in gaps),
        "ties": sum(gap == 0 for gap in gaps),
        "tabu_losses": sum(gap < 0 for gap in gaps),
        "nonzero_pairs": sum(gap != 0 for gap in gaps),
        "mean_rpd_gap_pp_tabu_positive": np.mean(values),
        "median_rpd_gap_pp_tabu_positive": np.median(values),
        "q1_rpd_gap_pp_tabu_positive": np.quantile(values, 0.25),
        "q3_rpd_gap_pp_tabu_positive": np.quantile(values, 0.75),
        **exact_signed_rank(gaps, test),
    }


def collapse_repeats(rows):
    """Take per-instance medians across timing repeats at one budget."""
    per_method = defaultdict(list)
    for row in rows:
        per_method[row["instance"], row["algorithm"]].append(row)
    fields = (
        "makespan", "rpd_percent", "improvement_percent", "runtime_seconds",
        "search_runtime_seconds", "evaluated_neighbors",
    )
    return [
        dict(repeats[0], **{field: np.median(field_values(repeats, field)) for field in fields})
        for repeats in per_method.values()
    ]


def statistics(output_dir, final, timed, evaluated):
    """Export overall, grouped and budgeted comparisons with one held-out test."""
    records = []

    def summarize(rows, **scope):
        tabu = next(row for row in rows if row["algorithm"] == TABU)
        scope.update(tabu_tenure=tabu["tabu_tenure"], iteration_limit=tabu["iteration_limit"])
        for method, method_rows in group_rows(rows, "algorithm").items():
            records.append(dict(scope, comparison=method, **method_summary(method_rows)))
        test = scope["cohort"] == "held_out" and scope["protocol"] == "natural" and scope["group_by"] == "overall"
        paired = paired_summary(rows, test)
        if paired:
            records.append(dict(scope, comparison="Paired Local vs Tabu", **paired))

    for cohort in ("held_out", "all"):
        rows = [row for row in final if cohort == "all" or row["split"] == cohort]
        summarize(rows, protocol="natural", cohort=cohort, group_by="overall", group="All")
        for group in GROUPS:
            by_level = defaultdict(list)
            for row in rows:
                by_level[instance_groups(row["instance"])[group]].append(row)
            for level, level_rows in by_level.items():
                summarize(level_rows, protocol="natural", cohort=cohort, group_by=group, group=level)

    for budget, rows in group_rows(timed, "budget_seconds").items():
        summarize(collapse_repeats(rows), protocol="equal_runtime", cohort="held_out",
                  group_by="budget_seconds", group=budget)
    by_budget = defaultdict(list)
    for row in evaluated:
        budget = row["evaluation_budget"] if row["budget_kind"] == "fixed" else "Local Search natural cap"
        by_budget[budget].append(row)
    for budget, rows in by_budget.items():
        summarize(collapse_repeats(rows), protocol="equal_evaluations", cohort="held_out",
                  group_by="evaluation_budget", group=budget)

    fields = tuple(dict.fromkeys(field for row in records for field in row))
    write_csv(output_dir / "statistical_analysis.csv", fields,
              ([row.get(field) for field in fields] for row in records))
    write_csv(output_dir / "paired_differences.csv", (
        "instance", "split", "local_iteration_limit", "tabu_iteration_limit", "tabu_tenure",
        "local_rpd_percent", "tabu_rpd_percent", "local_minus_tabu_rpd_pp", "outcome",
    ), (
        (local["instance"], local["split"], local["iteration_limit"], tabu["iteration_limit"],
         tabu["tabu_tenure"], local["rpd_percent"], tabu["rpd_percent"], float(gap),
         "Tabu win" if gap > 0 else "Tabu loss" if gap < 0 else "Tie")
        for local, tabu, gap in paired_differences(final)
    ))


def find_escapes(final, convergence):
    """Find observed Tabu crossings of a plateau where Local Search naturally stopped."""
    histories = group_rows(convergence, "instance")
    escapes = []
    for local, tabu, gap in paired_differences(final):
        if gap <= 0 or local["stop_reason"] != "no_improving_neighbor":
            continue
        instance = local["instance"]
        trajectory = [row for row in histories[instance] if row["algorithm"] == TABU]
        trajectory.sort(key=lambda row: int(row["sweep"]))
        threshold = etc_hundredths(local["makespan"])
        prior_steps = Counter()
        last_non_improving = None
        for row in trajectory:
            if etc_hundredths(row["best_makespan"]) < threshold:
                escapes.append({
                    "instance": instance, "split": local["split"], "local_sweeps": local["search_iterations"],
                    "local_optimum_makespan": local["makespan"], "local_iteration_limit": local["iteration_limit"],
                    "tabu_tenure": tabu["tabu_tenure"], "tabu_iteration_limit": tabu["iteration_limit"],
                    "first_better_tabu_sweep": row["sweep"], "first_better_tabu_makespan": row["best_makespan"],
                    "tabu_final_makespan": tabu["makespan"], "final_rpd_gap_pp": float(gap),
                    "earlier_equal_steps": prior_steps["equal"], "earlier_worsening_steps": prior_steps["worsening"],
                    "last_prior_non_improving_sweep": last_non_improving["sweep"] if last_non_improving else None,
                    "last_prior_non_improving_current_makespan": last_non_improving["current_makespan"] if last_non_improving else None,
                })
                break
            quality = row["step_quality"]
            prior_steps[quality] += 1
            if quality in ("equal", "worsening"):
                last_non_improving = row
    return escapes


def save_figure(figure, directory, name):
    """Write a PNG study figure and release its Matplotlib resources."""
    figure.savefig(directory / f"{name}.png", dpi=170)
    plt.close(figure)


def plot_quality_and_runtime(directory, final):
    """Show per-instance normalized quality, runtimes and the paired trade-off."""
    instances = sorted({row["instance"] for row in final})
    by_key = {(row["instance"], row["algorithm"]): row for row in final}
    available = [method for method in METHODS if all((case, method) in by_key for case in instances)]
    plot_suite_rpd(directory / "rpd_comparison.png", instances, {
        method: [float(by_key[case, method]["rpd_percent"]) for case in instances] for method in available
    })

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for axis, field, methods, title in (
        (axes[0], "runtime_seconds", available, "Total algorithm runtime"),
        (axes[1], "search_runtime_seconds", [method for method in available if method != MIN_MIN],
         "Improvement phase runtime"),
    ):
        for index, method in enumerate(methods):
            values = [float(by_key[case, method][field]) for case in instances]
            axis.scatter(values, np.full(len(values), index), color=COLORS[method], s=20, alpha=0.48)
            axis.scatter(np.median(values), index, marker="D", color=COLORS[method], edgecolor="black", zorder=3)
        axis.set(xscale="log", xlabel="Seconds (log scale)", title=title,
                 yticks=range(len(methods)), yticklabels=[SHORT_LABEL[method] for method in methods])
        axis.grid(axis="x", alpha=0.25)
    figure.suptitle("Per-instance median runtimes; diamonds show the median across instances")
    save_figure(figure, directory, "runtime_comparison")

    figure, axis = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    for method in available:
        rows = [by_key[case, method] for case in instances]
        axis.scatter(field_values(rows, "runtime_seconds"), field_values(rows, "rpd_percent"),
                     alpha=0.72, color=COLORS[method], label=SHORT_LABEL[method])
    axis.axhline(0, color="0.5", linewidth=0.8)
    axis.set(xscale="log", xlabel="Total algorithm runtime (seconds, log scale)",
             ylabel="RPD from reference (%)", title="Normalized solution quality and runtime")
    axis.grid(alpha=0.25)
    axis.legend()
    save_figure(figure, directory, "quality_vs_runtime")


def plot_sensitivity(directory, summary):
    """Plot the complete parameter grid and show the selected setting."""
    tenures = sorted({int(row["tabu_tenure"]) for row in summary})
    limits = sorted({int(row["iteration_limit"]) for row in summary})
    table = {(int(row["tabu_tenure"]), int(row["iteration_limit"])): row for row in summary}
    selected = {(int(row["tabu_tenure"]), int(row["iteration_limit"])) for row in summary
                if row["selected"].lower() in ("true", "1")}
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    for axis, field, label, fmt, scale in (
        (axes[0], "mean_rpd_percent", "Mean RPD (%)", ".2f", 1),
        (axes[1], "median_search_runtime_seconds", "Median search seconds", ".3g", 1),
        (axes[2], "median_evaluated_neighbors", "Median neighbor evaluations (millions)", ".1f", 1e6),
    ):
        values = np.array([[float(table[tenure, limit][field]) / scale for limit in limits] for tenure in tenures])
        pixels = axis.imshow(values, cmap="viridis", aspect="auto")
        for i, tenure in enumerate(tenures):
            for j, limit in enumerate(limits):
                shade = "black" if pixels.norm(values[i, j]) > 0.48 else "white"
                label_text = format(values[i, j], fmt) + ("*" if (tenure, limit) in selected else "")
                axis.text(j, i, label_text, ha="center", va="center", color=shade, fontsize=8)
        axis.set(title=label, xlabel="Iteration limit", ylabel="Tabu tenure (sweeps)",
                 xticks=range(len(limits)), xticklabels=limits,
                 yticks=range(len(tenures)), yticklabels=tenures)
        figure.colorbar(pixels, ax=axis, shrink=0.8)
    figure.suptitle("Tabu Search sensitivity on the tuning subset (* selected)")
    save_figure(figure, directory, "parameter_sensitivity_heatmaps")

    for name, x_values, line_values, lookup, xlabel, line_label in (
        ("tabu_tenure_sensitivity", tenures, limits, lambda x, line: table[x, line], "Tabu tenure (sweeps)", "Limit"),
        ("iteration_limit_sensitivity", limits, tenures, lambda x, line: table[line, x], "Iteration limit", "Tenure"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
        for index, line in enumerate(line_values):
            rows = [lookup(x, line) for x in x_values]
            color = plt.get_cmap("tab10")(index)
            for axis, field, ylabel in (
                (axes[0], "mean_rpd_percent", "Mean RPD (%)"),
                (axes[1], "median_search_runtime_seconds", "Median search seconds"),
            ):
                axis.plot(x_values, field_values(rows, field), "o-", linewidth=1.4, markersize=3,
                          color=color, label=f"{line_label} {line}")
                axis.set(xlabel=xlabel, ylabel=ylabel, xticks=x_values)
                axis.grid(alpha=0.25)
        axes[0].legend(fontsize=8, ncol=2)
        save_figure(figure, directory, name)


def plot_behavior(directory, rows):
    """Compare repeat rates and accepted step directions on the held-out cases."""
    held_out = [row for row in rows if row["split"] == "held_out"]
    instances = sorted({row["instance"] for row in held_out})
    by_key = {(row["instance"], row["algorithm"]): row for row in held_out}
    positions = np.arange(len(instances))
    for name, numerator, denominator, label in (
        ("repeated_candidates", "repeated_candidates", "evaluated_neighbors",
         "Repeated candidate evaluations (%)"),
        ("repeated_accepted", "repeated_accepted", None, "Repeated accepted states (%)"),
    ):
        figure, axis = plt.subplots(figsize=(9, 6), layout="constrained")
        any_repeats = False
        for method, offset in ((LOCAL, -0.16), (TABU, 0.16)):
            rates = []
            for instance in instances:
                row = by_key[instance, method]
                total = int(row[denominator]) if denominator else int(row["accepted_moves"]) + int(row["accepted_swaps"])
                rates.append(100 * int(row[numerator]) / total if total else 0)
            any_repeats |= any(rates)
            axis.barh(positions + offset, rates, 0.30, color=COLORS[method], label=SHORT_LABEL[method])
        axis.set(yticks=positions, yticklabels=instances, xlabel=label, title="Held-out instances")
        axis.invert_yaxis()
        if not any_repeats:
            axis.set_xlim(0, 1)
            axis.text(0.5, 0.5, "Zero repeats observed", transform=axis.transAxes, ha="center", va="center")
        axis.legend()
        axis.grid(axis="x", alpha=0.22)
        save_figure(figure, directory, name)

    figure, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained", sharey=True)
    for axis, method in zip(axes, (LOCAL, TABU)):
        left = np.zeros(len(instances))
        for quality, color in zip(ACCEPTED, ("#00796b", "#667b90", "#b0672c")):
            values = np.array([int(by_key[case, method][f"{quality}_steps"]) for case in instances])
            axis.barh(positions, values, height=0.75, left=left, color=color, label=quality.capitalize())
            left += values
        axis.set(title=SHORT_LABEL[method], xlabel="Accepted steps", yticks=positions, yticklabels=instances)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right")
    save_figure(figure, directory, "accepted_step_quality")


def plot_configuration(directory, final):
    """Show normalized results by the four factors encoded in the benchmark names."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    for axis, factor in zip(axes.flat, GROUPS):
        group_names = sorted({instance_groups(row["instance"])[factor] for row in final})
        positions = np.arange(len(group_names))
        for index, method in enumerate(METHODS):
            means = []
            for group in group_names:
                rows = [row for row in final if row["algorithm"] == method
                        and instance_groups(row["instance"])[factor] == group]
                means.append(np.mean(field_values(rows, "rpd_percent")))
            axis.bar(positions + (index - 1) * 0.24, means, 0.22, label=SHORT_LABEL[method], color=COLORS[method])
        axis.set(title=factor.replace("_", " ").capitalize(), xticks=positions, xticklabels=group_names,
                 ylabel="Mean RPD (%)")
        axis.grid(axis="y", alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Benchmark configuration comparison across all instances")
    save_figure(figure, directory, "benchmark_configuration")


def plot_budget_comparisons(directory, final, timed, evaluated):
    """Show held-out quality at the requested ceilings and pairwise win counts."""
    natural = [row for row in final if row["split"] == "held_out"]
    comparisons = [("Natural", natural)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for axis, records, field, name in (
        (axes[0], timed, "budget_seconds", "Time ceiling (seconds, log scale)"),
        (axes[1], [row for row in evaluated if row["budget_kind"] == "fixed"],
         "evaluation_budget", "Evaluation ceiling (millions)"),
    ):
        grouped = group_rows(records, field)
        budgets = sorted(grouped, key=float)
        data = [collapse_repeats(grouped[budget]) for budget in budgets]
        for method in (LOCAL, TABU):
            means = [np.mean(field_values([row for row in rows if row["algorithm"] == method], "rpd_percent"))
                     for rows in data]
            values = [float(value) / (1e6 if field == "evaluation_budget" else 1) for value in budgets]
            axis.plot(values, means, "o-", color=COLORS[method], label=SHORT_LABEL[method])
        axis.set(xlabel=name, ylabel="Held-out mean RPD (%)", xticks=values)
        if field == "budget_seconds":
            axis.set_xscale("log")
            axis.set_xticks(values, labels=[f"{value:g}" for value in values])
        axis.grid(alpha=0.25)
        axis.legend()
        comparisons.extend((f"{float(budget):g} s" if field == "budget_seconds" else f"{float(budget)/1e6:g}M evaluations", rows)
                           for budget, rows in zip(budgets, data))
    save_figure(figure, directory, "equal_budget_quality")

    matched = [row for row in evaluated if row["budget_kind"] == "local_cap"]
    if matched:
        comparisons.append(("Local work matched", collapse_repeats(matched)))
    figure, axis = plt.subplots(figsize=(8, 5.8), layout="constrained")
    labels, counts = zip(*[(name, paired_summary(rows)) for name, rows in comparisons])
    positions = np.arange(len(labels))
    left = np.zeros(len(labels))
    for key, label, color in (("tabu_wins", "Tabu wins", TABU_COLOR), ("ties", "Ties", "#a7b5bd"),
                              ("tabu_losses", "Local wins", HYBRID_COLOR)):
        values = np.array([row[key] for row in counts])
        axis.barh(positions, values, left=left, label=label, color=color)
        left += values
    axis.set(title="Paired outcomes on held-out instances", xlabel="Number of cases", yticks=positions, yticklabels=labels)
    axis.invert_yaxis()
    axis.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    save_figure(figure, directory, "wins_ties_losses")


def plot_convergence(directory, convergence, cases):
    """Compare current and best quality against iterations, time, and evaluated neighbors."""
    groups = group_rows(convergence, "instance")
    for instance in cases:
        rows = groups[instance]
        figure, axes = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained", sharey=True)
        reference = float(rows[0]["reference_makespan"])
        for axis, field, xlabel, scale in (
            (axes[0], "sweep", "Accepted sweep", 1),
            (axes[1], "elapsed_seconds", "Search seconds (timing run)", 1),
            (axes[2], "evaluated_neighbors", "Evaluated neighbors (millions)", 1e6),
        ):
            local_end = None
            for method, method_rows in group_rows(rows, "algorithm").items():
                x = field_values(method_rows, field) / scale
                best = (field_values(method_rows, "best_makespan") / reference - 1) * 100
                axis.step(x, best, where="post", color=COLORS[method], label=f"{SHORT_LABEL[method]} best")
                if method == LOCAL:
                    local_end = (x[-1], best[-1])
                if method == TABU:
                    current = (field_values(method_rows, "current_makespan") / reference - 1) * 100
                    axis.plot(x, current, color=MIN_MIN_COLOR, alpha=0.6, label="Tabu Search current")
            if local_end is not None:
                axis.axhline(local_end[1], color=HYBRID_COLOR, linestyle=":", alpha=0.75, label="Local final RPD")
                axis.scatter(*local_end, color=HYBRID_COLOR, s=19, zorder=4)
            axis.set(xlabel=xlabel)
            axis.grid(alpha=0.25)
        axes[0].set(ylabel="RPD from reference (%)")
        axes[0].legend(fontsize=8)
        figure.suptitle(f"Search convergence on {instance}")
        save_figure(figure, directory, f"convergence_{instance}")


def plot_workloads(directory, loads):
    """Compare the original case's loads and the normalized held-out workload distribution."""
    rows = [row for row in loads if row["instance"] == ORIGINAL_INSTANCE]
    figure, (axis, distribution) = plt.subplots(2, 1, figsize=(12, 7.3), layout="constrained")
    for offset, method in zip((-0.26, 0, 0.26), METHODS):
        data = [row for row in rows if row["algorithm"] == method]
        machines = field_values(data, "machine")
        axis.bar(machines + offset, field_values(data, "load"), 0.25, color=COLORS[method], label=SHORT_LABEL[method])
    axis.set(title=f"Machine workload on {ORIGINAL_INSTANCE}", xlabel="Machine index",
             ylabel="Scheduled load (ETC units)", xticks=range(32))
    axis.legend(ncol=3)
    axis.grid(axis="y", alpha=0.22)

    fractions = {method: [] for method in METHODS}
    held_out = [row for row in loads if row["split"] == "held_out"]
    for instance_rows in group_rows(held_out, "instance").values():
        groups = group_rows(instance_rows, "algorithm")
        baseline = max(field_values(groups[MIN_MIN], "load"))
        for method, method_rows in groups.items():
            fractions[method].extend(field_values(method_rows, "load") / baseline)
    distribution.boxplot([fractions[method] for method in METHODS], showfliers=False)
    distribution.set(xticks=(1, 2, 3), xticklabels=[SHORT_LABEL[method] for method in METHODS],
                     ylabel="Load / Min-Min makespan", title="Machine load distribution across held-out instances")
    distribution.grid(axis="y", alpha=0.22)
    save_figure(figure, directory, "machine_workloads")


def analyze(output_dir):
    """Read completed experiment CSVs, then export the statistical and visual comparison."""
    directory = Path(output_dir)
    final = read_rows(directory / "final_benchmark.csv")
    expected = {(name, method) for name in INSTANCE_NAMES for method in METHODS}
    if len(final) != len(expected) or {(row["instance"], row["algorithm"]) for row in final} != expected:
        raise ValueError("Complete the 24-case evaluation before running analysis.")
    timed = read_rows(directory / "equal_runtime.csv")
    evaluated = read_rows(directory / "equal_evaluations.csv")
    behavior = read_rows(directory / "search_behavior.csv")
    convergence = read_rows(directory / "convergence.csv")
    workloads = read_rows(directory / "machine_loads.csv")
    summary = read_rows(directory / "parameter_sensitivity_summary.csv")
    statistics(directory, final, timed, evaluated)
    escapes = find_escapes(final, convergence)
    fields = (
        "instance", "split", "local_sweeps", "local_optimum_makespan", "local_iteration_limit",
        "tabu_tenure", "tabu_iteration_limit", "first_better_tabu_sweep", "first_better_tabu_makespan",
        "tabu_final_makespan", "final_rpd_gap_pp", "earlier_equal_steps", "earlier_worsening_steps",
        "last_prior_non_improving_sweep", "last_prior_non_improving_current_makespan",
    )
    write_csv(directory / "local_optimum_escapes.csv", fields, ([row[field] for field in fields] for row in escapes))

    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    plot_quality_and_runtime(figures, final)
    plot_sensitivity(figures, summary)
    plot_budget_comparisons(figures, final, timed, evaluated)
    plot_behavior(figures, behavior)
    plot_configuration(figures, final)
    cases = [ORIGINAL_INSTANCE]
    held_out_escapes = [row for row in escapes if row["split"] == "held_out"]
    if held_out_escapes:
        largest_escape = max(held_out_escapes, key=lambda row: row["final_rpd_gap_pp"])
        cases.append(largest_escape["instance"])
    plot_convergence(figures, convergence, cases)
    plot_workloads(figures, workloads)
