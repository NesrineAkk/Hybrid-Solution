"""Run the B.u_c_lolo experiment and save its CSV tables and plots."""

import argparse
from pathlib import Path

from hybrid import run_hybrid
from loader import load_hcsp_instance
from local_search import DEFAULT_MAX_ITERATIONS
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
        help="Maximum number of local search sweeps (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_DIR / "results",
        help="Directory for CSV files and PNG plots.",
    )
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative.")

    etc = load_hcsp_instance(args.instance)
    if etc.shape != (1024, 32):
        parser.error("B.u_c_lolo must have 1024 tasks and 32 machines.")
    initial, search = run_hybrid(etc, args.max_iterations)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_results(args.output_dir, initial, search)
    plot_results(args.output_dir, initial, search)
    print(f"Min-Min makespan {initial.makespan:.2f}")
    print(f"Hybrid makespan {search.schedule.makespan:.2f}")
    print(
        f"Local search accepted {search.accepted_moves} Moves and {search.accepted_swaps} Swaps "
        f"in {search.iterations} sweeps ({search.stop_reason.replace('_', ' ')})."
    )
    print(f"Results saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
