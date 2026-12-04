"""Run the B.u_c_lolo experiment and save its CSV tables and plots."""

import argparse
from pathlib import Path

from batch_experiment import run_cases
from hybrid import run_hybrid, run_tabu_hybrid
from loader import load_hcsp_instance
from local_search import DEFAULT_MAX_ITERATIONS
from tabu_search import DEFAULT_TABU_TENURE
from visualization import REFERENCE_MAKESPAN, export_results, plot_comparison, plot_results


PROJECT_DIR = Path(__file__).resolve().parent
INSTANCE_NAME = "B.u_c_lolo"
REFERENCE_SOLUTION = "B.u_c_lolo_CPR_2085,0.sol"


def main(default_search="all"):
    """Load the benchmark and report the results of the selected search methods."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance", type=Path, default=PROJECT_DIR / "data" / INSTANCE_NAME,
        help="Path to a copy of the original B.u_c_lolo file.",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
        help="Maximum number of search sweeps (default: %(default)s).",
    )
    parser.add_argument(
        "--search", choices=("all", "local", "tabu"), default=default_search,
        help="Search methods to run after Min-Min (default: %(default)s).",
    )
    parser.add_argument(
        "--tabu-tenure", type=int, default=DEFAULT_TABU_TENURE,
        help="Number of following sweeps for which a return is tabu (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Directory for CSVs and plots (default: results_comparison, results, or results_tabu).",
    )
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative.")
    if args.tabu_tenure < 1:
        parser.error("--tabu-tenure must be positive.")

    etc = load_hcsp_instance(args.instance)
    if etc.shape != (1024, 32):
        parser.error("B.u_c_lolo must have 1024 tasks and 32 machines.")
    if args.search == "all":
        output_dir = args.output_dir or PROJECT_DIR / "results_comparison"
        cases = [(INSTANCE_NAME, etc, REFERENCE_MAKESPAN, REFERENCE_SOLUTION)]
        print("Instance     Min-Min / Local Search / Tabu Search makespan", flush=True)
        comparisons = run_cases(cases, output_dir, args.max_iterations, args.tabu_tenure)
        initial, local, tabu = comparisons[INSTANCE_NAME]
        plot_comparison(output_dir, initial, local, tabu)
        print(f"Results saved to {output_dir.resolve()}")
        return

    if args.search == "tabu":
        initial, search = run_tabu_hybrid(etc, args.max_iterations, args.tabu_tenure)
        default_output_name = "results_tabu"
        search_name = "Tabu Search"
        hybrid_name = "Min-Min + Tabu Search"
    else:
        initial, search = run_hybrid(etc, args.max_iterations)
        default_output_name = "results"
        search_name = "Local search"
        hybrid_name = "Hybrid"

    output_dir = args.output_dir or PROJECT_DIR / default_output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    export_results(output_dir, initial, search)
    plot_results(output_dir, initial, search)
    print(f"Min-Min makespan {initial.makespan:.2f}")
    print(f"{hybrid_name} makespan {search.schedule.makespan:.2f}")
    print(
        f"{search_name} accepted {search.accepted_moves} Moves and {search.accepted_swaps} Swaps "
        f"in {search.iterations} sweeps ({search.stop_reason.replace('_', ' ')})."
    )
    print(f"Results saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
