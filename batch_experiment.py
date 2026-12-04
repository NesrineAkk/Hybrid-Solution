"""Compare both Min-Min hybrids across the HCSP 1024×32 benchmark suite."""

import argparse
from pathlib import Path

import numpy as np

from evaluation import calculate_machine_loads, calculate_makespan
from hybrid import run_comparison
from loader import load_hcsp_instance
from local_search import DEFAULT_MAX_ITERATIONS
from tabu_search import DEFAULT_TABU_TENURE
from visualization import plot_suite_rpd, write_csv


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "1024x32"
INSTANCE_NAMES = tuple(
    f"{model}.u_{consistency}_{heterogeneity}"
    for model in ("A", "B")
    for consistency in ("c", "i", "s")
    for heterogeneity in ("hihi", "hilo", "lohi", "lolo")
)
ALGORITHMS = ("Min-Min", "Min-Min + Local Search", "Min-Min + Tabu Search")


def load_case(instance):
    """Load one case and evaluate its published assignment at ETC precision."""
    etc = load_hcsp_instance(DATA_DIR / instance)
    if etc.shape != (1024, 32):
        raise ValueError(f"{instance} must have 1024 tasks and 32 machines.")
    solution_paths = list(DATA_DIR.glob(f"{instance}_CPR_*.sol"))
    if len(solution_paths) != 1:
        raise ValueError(f"Expected one published reference assignment for {instance}.")
    solution_path = solution_paths[0]
    assignment = np.loadtxt(solution_path, dtype=int, ndmin=1)
    reference = round(calculate_makespan(calculate_machine_loads(etc, assignment)), 2)
    if reference <= 0:
        raise ValueError(f"{instance} must have a positive reference makespan.")
    return etc, reference, solution_path.name


def run_cases(cases, output_dir, max_iterations, tabu_tenure):
    """Compare the methods on loaded cases, export their metrics, and return the results."""
    summary_rows, assignment_rows, load_rows, convergence_rows = [], [], [], []
    rpd_by_algorithm = {algorithm: [] for algorithm in ALGORITHMS}
    results_by_instance = {}

    for instance, etc, reference, reference_file in cases:
        initial, local, tabu = run_comparison(etc, max_iterations, tabu_tenure)
        results_by_instance[instance] = (initial, local, tabu)
        schedules = (initial, local.schedule, tabu.schedule)
        initial_makespan = round(initial.makespan, 2)
        task_count, machine_count = etc.shape
        case_makespans = []

        for algorithm, schedule, search in zip(ALGORITHMS, schedules, (None, local, tabu)):
            loads = calculate_machine_loads(etc, schedule.assignment)
            makespan = round(calculate_makespan(loads), 2)
            loads_match = np.allclose(loads, schedule.loads, rtol=0, atol=0.005)
            if not loads_match or makespan != round(schedule.makespan, 2):
                raise RuntimeError(f"Reported and recomputed loads differ for {instance}, {algorithm}.")
            if makespan > initial_makespan:
                raise RuntimeError(f"{algorithm} returned a worse schedule for {instance}.")
            rpd = 100 * (makespan - reference) / reference
            improvement = None
            if initial_makespan:
                improvement = 100 * (initial_makespan - makespan) / initial_makespan
            rpd_by_algorithm[algorithm].append(rpd)
            case_makespans.append(makespan)
            if search is None:
                search_seconds, moves, swaps, sweeps, stop_reason, limit = 0, 0, 0, 0, "", None
            else:
                search_seconds = schedule.runtime_seconds
                moves, swaps = search.accepted_moves, search.accepted_swaps
                sweeps, stop_reason, limit = search.iterations, search.stop_reason, max_iterations
                best_history = tabu.best_history if search is tabu else search.history
                convergence_rows.extend(
                    (instance, algorithm, step, round(current, 2), round(best, 2))
                    for step, (current, best) in enumerate(zip(search.history, best_history))
                )

            summary_rows.append((
                instance, task_count, machine_count, algorithm, makespan, reference, rpd, improvement,
                initial.runtime_seconds + search_seconds, search_seconds, moves, swaps, sweeps,
                stop_reason, limit, tabu_tenure if search is tabu else None, reference_file,
            ))

        assignment_rows.extend(
            (instance, task, before, after_local, after_tabu)
            for task, (before, after_local, after_tabu) in enumerate(
                zip(initial.assignment, local.schedule.assignment, tabu.schedule.assignment)
            )
        )
        load_rows.extend(
            (instance, machine, round(float(before), 2), round(float(after_local), 2), round(float(after_tabu), 2))
            for machine, (before, after_local, after_tabu) in enumerate(
                zip(initial.loads, local.schedule.loads, tabu.schedule.loads)
            )
        )
        print(f"{instance:12} " + " / ".join(f"{value:.2f}" for value in case_makespans), flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary.csv", (
        "instance", "tasks", "machines", "algorithm", "makespan", "reference_makespan", "rpd_percent",
        "improvement_percent", "runtime_seconds", "search_runtime_seconds", "accepted_moves",
        "accepted_swaps", "search_iterations", "stop_reason", "iteration_limit", "tabu_tenure",
        "reference_solution",
    ), summary_rows)
    write_csv(output_dir / "assignments.csv", (
        "instance", "task", "min_min_machine", "local_search_machine", "tabu_search_machine",
    ), assignment_rows)
    write_csv(output_dir / "machine_loads.csv", (
        "instance", "machine", "min_min_load", "local_search_load", "tabu_search_load",
    ), load_rows)
    write_csv(output_dir / "convergence.csv", (
        "instance", "algorithm", "accepted_step", "current_makespan", "best_makespan",
    ), convergence_rows)
    plot_suite_rpd(output_dir / "rpd_comparison.png", tuple(results_by_instance), rpd_by_algorithm)
    return results_by_instance


def run_suite(instances, output_dir, max_iterations, tabu_tenure):
    """Load the selected suite cases and run the three methods on each."""
    cases = ((instance, *load_case(instance)) for instance in instances)
    run_cases(cases, output_dir, max_iterations, tabu_tenure)


def main():
    """Read suite options and run all cases or a selected subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance", action="append", choices=INSTANCE_NAMES,
        help="Test an individual case. Repeat to test multiple cases. Defaults to all 24.",
    )
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--tabu-tenure", type=int, default=DEFAULT_TABU_TENURE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results_suite")
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative.")
    if args.tabu_tenure < 1:
        parser.error("--tabu-tenure must be positive.")

    instances = sorted(set(args.instance)) if args.instance else INSTANCE_NAMES
    print("Instance     Min-Min / Local Search / Tabu Search makespan", flush=True)
    run_suite(instances, args.output_dir, args.max_iterations, args.tabu_tenure)
    print(f"Results saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
