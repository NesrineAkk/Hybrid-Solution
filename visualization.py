"""Export scheduling results to CSV and plot the experiment."""

import csv

import matplotlib
import numpy as np

from tabu_search import TabuSearchResult

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


REFERENCE_MAKESPAN = 2085.0
MIN_MIN_COLOR = "#496780"
HYBRID_COLOR = "#00796b"
TABU_COLOR = "#ae5a23"


def write_csv(path, header, rows):
    """Write a header and an iterable of rows to a CSV file."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def export_results(output_dir, initial, search):
    """Export the comparison, machine loads, convergence and both assignments."""
    final = search.schedule
    is_tabu = isinstance(search, TabuSearchResult)
    hybrid_name = "Min-Min + Tabu Search" if is_tabu else "Hybrid"
    initial_rpd = 100 * (initial.makespan - REFERENCE_MAKESPAN) / REFERENCE_MAKESPAN
    final_rpd = 100 * (final.makespan - REFERENCE_MAKESPAN) / REFERENCE_MAKESPAN
    improvement = None
    if initial.makespan:
        improvement = 100 * (initial.makespan - final.makespan) / initial.makespan

    summary_header = [
        "algorithm", "makespan", "runtime_seconds", "local_search_runtime_seconds",
        "reference_makespan", "rpd_percent", "improvement_percent", "accepted_moves",
        "accepted_swaps", "local_search_iterations", "stop_reason",
    ]
    initial_row = [
        "Min-Min", initial.makespan, initial.runtime_seconds, 0,
        REFERENCE_MAKESPAN, initial_rpd, 0, 0, 0, 0, "",
    ]
    hybrid_row = [
        hybrid_name, final.makespan, initial.runtime_seconds + final.runtime_seconds,
        final.runtime_seconds, REFERENCE_MAKESPAN, final_rpd, improvement,
        search.accepted_moves, search.accepted_swaps, search.iterations, search.stop_reason,
    ]
    if is_tabu:
        summary_header.append("tabu_tenure")
        initial_row.append(None)
        hybrid_row.append(search.tabu_tenure)
    write_csv(output_dir / "summary.csv", summary_header, [initial_row, hybrid_row])
    write_csv(
        output_dir / "machine_loads.csv",
        ("machine", "min_min_load", "hybrid_load"),
        zip(range(initial.loads.size), initial.loads, final.loads),
    )
    convergence_path = output_dir / "convergence.csv"
    if is_tabu:
        write_csv(
            convergence_path, ("accepted_step", "current_makespan", "best_makespan"),
            zip(range(len(search.history)), search.history, search.best_history),
        )
    else:
        write_csv(convergence_path, ("accepted_step", "makespan"), enumerate(search.history))
    write_csv(
        output_dir / "assignments.csv",
        ("task", "min_min_machine", "hybrid_machine"),
        zip(range(initial.assignment.size), initial.assignment, final.assignment),
    )


def plot_results(output_dir, initial, search):
    """Save the makespan comparison, paired machine loads and convergence as PNGs."""
    final = search.schedule
    is_tabu = isinstance(search, TabuSearchResult)
    hybrid_name = "Min-Min + Tabu Search" if is_tabu else "Hybrid"
    figure, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    bars = ax.bar(
        ["Min-Min", hybrid_name], [initial.makespan, final.makespan],
        color=[MIN_MIN_COLOR, HYBRID_COLOR], width=0.55,
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.axhline(
        REFERENCE_MAKESPAN, color="#80572a", linestyle="--",
        label=f"HCSP reference ({REFERENCE_MAKESPAN:g})",
    )
    ax.set_ylim(0, max(initial.makespan, REFERENCE_MAKESPAN) * 1.16)
    ax.set(title="Makespan on B.u_c_lolo", ylabel="Makespan (ETC units)")
    ax.legend(loc="upper center")
    figure.savefig(output_dir / "makespan.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    machines = np.arange(initial.loads.size)
    ax.bar(machines - 0.2, initial.loads, width=0.4, label="Min-Min", color=MIN_MIN_COLOR)
    ax.bar(machines + 0.2, final.loads, width=0.4, label=hybrid_name, color=HYBRID_COLOR)
    ax.set(
        title=f"Machine loads before and after {'Tabu Search' if is_tabu else 'local search'}",
        xlabel="Machine index",
        ylabel="Load (ETC units)", xticks=machines,
    )
    ax.legend()
    figure.savefig(output_dir / "machine_loads.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    steps = range(len(search.history))
    if is_tabu:
        ax.plot(steps, search.history, color=MIN_MIN_COLOR, alpha=0.65, label="Current schedule")
        ax.step(steps, search.best_history, where="post", color=HYBRID_COLOR, label="Best so far")
        ax.set(title="Tabu Search convergence", xlabel="Accepted Tabu Search steps")
        ax.legend()
    else:
        ax.plot(steps, search.history, color=HYBRID_COLOR, marker="o", markersize=3, linewidth=1.5)
        ax.set(title="Local search convergence", xlabel="Accepted local search steps")
    ax.set_ylabel("Makespan (ETC units)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)
    figure.savefig(output_dir / "convergence.png", dpi=160)
    plt.close(figure)


def plot_comparison(output_dir, initial, local, tabu):
    """Plot makespan, machine loads, and convergence for the shared-start comparison."""
    schedules = (initial, local.schedule, tabu.schedule)
    colors = (MIN_MIN_COLOR, HYBRID_COLOR, TABU_COLOR)
    labels = ("Min-Min", "Min-Min + Local Search", "Min-Min + Tabu Search")

    figure, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    bars = ax.bar(labels, [schedule.makespan for schedule in schedules], color=colors, width=0.55)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.axhline(
        REFERENCE_MAKESPAN, color="#80572a", linestyle="--",
        label=f"HCSP reference ({REFERENCE_MAKESPAN:g})",
    )
    ax.set_ylim(0, max(initial.makespan, REFERENCE_MAKESPAN) * 1.16)
    ax.set(title="Makespan on B.u_c_lolo", ylabel="Makespan (ETC units)")
    ax.legend(loc="upper center")
    figure.savefig(output_dir / "makespan.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    machines = np.arange(initial.loads.size)
    for offset, schedule, color, label in zip((-0.26, 0, 0.26), schedules, colors, labels):
        ax.bar(machines + offset, schedule.loads, width=0.26, label=label, color=color)
    ax.set(
        title="Machine loads by scheduling method", xlabel="Machine index",
        ylabel="Load (ETC units)", xticks=machines,
    )
    ax.legend()
    figure.savefig(output_dir / "machine_loads.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.step(
        range(len(local.history)), local.history, where="post", color=HYBRID_COLOR,
        label="Local Search", marker="o", markersize=2,
    )
    tabu_steps = range(len(tabu.history))
    ax.plot(tabu_steps, tabu.history, color=MIN_MIN_COLOR, alpha=0.55, label="Tabu Search current")
    ax.step(tabu_steps, tabu.best_history, where="post", color=TABU_COLOR, label="Tabu Search best")
    ax.set(title="Search convergence", xlabel="Accepted search steps", ylabel="Makespan (ETC units)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    figure.savefig(output_dir / "convergence.png", dpi=160)
    plt.close(figure)


def plot_suite_rpd(path, instances, rpd_by_algorithm):
    """Compare the percentage deviations from the case-specific references."""
    figure, ax = plt.subplots(figsize=(10, max(3.5, len(instances) * 0.36 + 1.7)), layout="constrained")
    positions = np.arange(len(instances))
    colors = (MIN_MIN_COLOR, HYBRID_COLOR, TABU_COLOR)
    for index, (algorithm, deviations) in enumerate(rpd_by_algorithm.items()):
        ax.barh(positions + 0.24 * (index - 1), deviations, height=0.22,
                color=colors[index], label=algorithm)

    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set(
        title="HCSP 1024×32 benchmark comparison", xlabel="Relative percentage deviation from reference (%)",
        yticks=positions, yticklabels=instances,
    )
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False)
    figure.savefig(path, dpi=160)
    plt.close(figure)
