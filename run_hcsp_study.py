"""Run the staged HCSP tuning, held-out comparison, and analysis."""

import argparse
import json
import math
from pathlib import Path
import platform


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TIME_BUDGETS = (0.5, 1.0, 2.0, 5.0, 10.0)
DEFAULT_EVALUATION_BUDGETS = (1_000_000, 5_000_000, 10_000_000, 25_000_000)


def save_configuration(path, configuration):
    """Record a completed tuning decision without publishing a partial file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "tune", "evaluate", "analyze"), default="all",
                        help="Run one stage or the complete study.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "results_study",
                        help="Directory for new study results (default: results_study).")
    parser.add_argument("--repeats", type=int, default=2, help="Serial timing repetitions per case.")
    parser.add_argument("--time-budgets", nargs="+", type=float, default=DEFAULT_TIME_BUDGETS, metavar="SECONDS")
    parser.add_argument("--evaluation-budgets", nargs="+", type=int, default=DEFAULT_EVALUATION_BUDGETS, metavar="COUNT")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    if any(not math.isfinite(budget) or budget <= 0 for budget in args.time_budgets):
        parser.error("--time-budgets must be finite positive seconds.")
    if any(budget <= 0 for budget in args.evaluation_budgets):
        parser.error("--evaluation-budgets must be positive candidate counts.")

    output_dir = args.output_dir.resolve()
    configuration_path = output_dir / "study_config.json"
    if args.stage in ("all", "tune"):
        from study_experiments import run_sensitivity

        output_dir.mkdir(parents=True, exist_ok=True)
        tenure, limit = run_sensitivity(output_dir)
        configuration = {"tabu_tenure": int(tenure), "max_iterations": int(limit)}
        save_configuration(configuration_path, configuration)
        print(f"Selected tenure {tenure} and sweep limit {limit}", flush=True)

    if args.stage in ("all", "evaluate"):
        from study_experiments import run_evaluation

        if not configuration_path.is_file():
            parser.error("Run --stage tune in this output directory before evaluating.")
        configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
        time_budgets = sorted(set(args.time_budgets))
        evaluation_budgets = sorted(set(args.evaluation_budgets))
        run_evaluation(
            output_dir,
            configuration["tabu_tenure"],
            configuration["max_iterations"],
            repeats=args.repeats,
            time_budgets=time_budgets,
            evaluation_budgets=evaluation_budgets,
        )
        configuration.update({
            "timing_repeats": args.repeats,
            "time_budgets_seconds": time_budgets,
            "evaluation_budgets": evaluation_budgets,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        })
        save_configuration(configuration_path, configuration)

    if args.stage in ("all", "analyze"):
        from study_analysis import analyze

        analyze(output_dir)

    print(f"Study output directory {output_dir}")


if __name__ == "__main__":
    main()
