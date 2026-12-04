"""Run the B.u_c_lolo experiment and save its CSV tables and plots."""

import argparse
from pathlib import Path

from hybrid import run_hybrid, run_tabu_hybrid
from loader import load_hcsp_instance
from local_search import DEFAULT_MAX_ITERATIONS
from tabu_search import DEFAULT_TABU_TENURE
from visualization import export_results, plot_results


PROJECT_DIR = Path(__file__).resolve().parent


def main():
    """Load the benchmark, run the two phases, and report their results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance", type=Path, default=PROJECT_DIR / "data" / "B.u_c_lolo",
        help="Path to a copy of the original B.u_c_lolo file.",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS,
        help="Maximum number of search sweeps (default: %(default)s).",
    )
    parser.add_argument(
        "--search", choices=("local", "tabu"), default="local",
        help="Search method to run after Min-Min (default: %(default)s).",
    )
    parser.add_argument(
        "--tabu-tenure", type=int, default=DEFAULT_TABU_TENURE,
        help="Number of following sweeps for which a return is tabu (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Directory for CSV files and PNG plots (default: results or results_tabu).",
    )
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative.")
    if args.tabu_tenure < 1:
        parser.error("--tabu-tenure must be positive.")

    etc = load_hcsp_instance(args.instance)
    if etc.shape != (1024, 32):
        parser.error("B.u_c_lolo must have 1024 tasks and 32 machines.")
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
