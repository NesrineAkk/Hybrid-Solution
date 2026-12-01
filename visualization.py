"""Export scheduling results to CSV and plot the experiment."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


REFERENCE_MAKESPAN = 2085.0
MIN_MIN_COLOR = "#496780"
HYBRID_COLOR = "#00796b"


def write_csv(path, header, rows):
    """Write a header and an iterable of rows to a CSV file."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def export_results(output_dir, initial, search):
    """Export the comparison, machine loads, convergence and both assignments."""
    final = search.schedule
    initial_rpd = 100 * (initial.makespan - REFERENCE_MAKESPAN) / REFERENCE_MAKESPAN
    final_rpd = 100 * (final.makespan - REFERENCE_MAKESPAN) / REFERENCE_MAKESPAN
    improvement = None
    if initial.makespan:
        improvement = 100 * (initial.makespan - final.makespan) / initial.makespan

    write_csv(
        output_dir / "summary.csv",
        (
            "algorithm", "makespan", "runtime_seconds", "local_search_runtime_seconds",
            "reference_makespan", "rpd_percent", "improvement_percent", "accepted_moves",
            "accepted_swaps", "local_search_iterations", "stop_reason",
        ),
        [
            (
                "Min-Min", initial.makespan, initial.runtime_seconds, 0,
                REFERENCE_MAKESPAN, initial_rpd, 0, 0, 0, 0, "",
            ),
            (
                "Hybrid", final.makespan, initial.runtime_seconds + final.runtime_seconds,
                final.runtime_seconds, REFERENCE_MAKESPAN, final_rpd, improvement,
                search.accepted_moves, search.accepted_swaps, search.iterations, search.stop_reason,
            ),
        ],
    )
    write_csv(
        output_dir / "machine_loads.csv",
        ("machine", "min_min_load", "hybrid_load"),
        zip(range(initial.loads.size), initial.loads, final.loads),
    )
    write_csv(
        output_dir / "convergence.csv", ("accepted_step", "makespan"), enumerate(search.history)
    )
    write_csv(
        output_dir / "assignments.csv",
        ("task", "min_min_machine", "hybrid_machine"),
        zip(range(initial.assignment.size), initial.assignment, final.assignment),
    )


def plot_results(output_dir, initial, search):
    """Save the makespan comparison, paired machine loads and convergence as PNGs."""
    final = search.schedule
    figure, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    bars = ax.bar(
        ["Min-Min", "Hybrid"], [initial.makespan, final.makespan],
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
    ax.bar(machines + 0.2, final.loads, width=0.4, label="Hybrid", color=HYBRID_COLOR)
    ax.set(
        title="Machine loads before and after local search", xlabel="Machine index",
        ylabel="Load (ETC units)", xticks=machines,
    )
    ax.legend()
    figure.savefig(output_dir / "machine_loads.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    ax.plot(
        range(len(search.history)), search.history, color=HYBRID_COLOR,
        marker="o", markersize=3, linewidth=1.5,
    )
    ax.set(
        title="Local search convergence", xlabel="Accepted local search steps",
        ylabel="Makespan (ETC units)",
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)
    figure.savefig(output_dir / "convergence.png", dpi=160)
    plt.close(figure)
