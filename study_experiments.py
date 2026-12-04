"""Reproducible tuning and held-out comparison of the HCSP search methods."""

from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from sys import maxsize
from time import perf_counter

import numpy as np

from batch_experiment import ALGORITHMS, INSTANCE_NAMES, load_case
from evaluation import calculate_machine_loads, calculate_makespan
from local_search import critical_machine_local_search, improvement_threshold
from min_min import min_min
from search_measurement import SearchMeasurement
from tabu_search import tabu_search
from visualization import write_csv


# This split and selection rule were fixed before the study was run.
TUNING_INSTANCES = (
    "A.u_c_hihi", "B.u_c_lolo", "A.u_i_hilo",
    "B.u_i_lohi", "A.u_s_lohi", "B.u_s_hilo",
)
HELD_OUT_INSTANCES = tuple(name for name in INSTANCE_NAMES if name not in TUNING_INSTANCES)
TABU_TENURES = (3, 5, 7, 10, 15, 20)
ITERATION_LIMITS = (100, 250, 500, 1000, 2000)
TIME_BUDGETS = (0.5, 1, 2, 5, 10)
EVALUATION_BUDGETS = (1_000_000, 5_000_000, 10_000_000, 25_000_000)
TUNING_RPD_TOLERANCE = 0.50
MIN_MIN, LOCAL, TABU = ALGORITHMS

RESULT_FIELDS = (
    "instance", "split", "algorithm", "reference_makespan", "min_min_makespan",
    "makespan", "rpd_percent", "improvement_percent", "min_min_runtime_seconds",
    "search_runtime_seconds", "runtime_seconds", "search_iterations", "evaluated_neighbors",
    "stop_reason", "first_best_sweep", "tabu_tenure", "iteration_limit",
)
PREFIX_FIELDS = ("checkpoint_elapsed_seconds", "censored_prefix")
TUNING_SUMMARY_FIELDS = (
    "tabu_tenure", "iteration_limit", "tuning_instances", "mean_rpd_percent",
    "median_rpd_percent", "mean_search_runtime_seconds", "median_search_runtime_seconds",
    "median_evaluated_neighbors", "eligible", "selected",
)


@dataclass
class MeasuredSearch:
    """A search outcome and its measured history."""

    result: object
    measurement: SearchMeasurement


@dataclass
class Snapshot:
    """Quality and resources at a completed search state or sampled budget."""

    makespan: float
    search_seconds: float
    sweep: int
    evaluated_neighbors: int
    stop_reason: str
    first_best_sweep: int
    checkpoint_seconds: float
    censored: bool


def _write(path, fields, rows):
    write_csv(path, fields, ([row[field] for field in fields] for row in rows))


def _measured_search(
    algorithm, etc, assignment, limit, tenure, *, time_limit=None, evaluation_limit=None,
    track_signatures=False,
):
    measurement = SearchMeasurement(track_signatures=track_signatures)
    options = dict(measurement=measurement, time_limit_seconds=time_limit, evaluation_limit=evaluation_limit)
    if algorithm == LOCAL:
        result = critical_machine_local_search(etc, assignment, limit, **options)
    else:
        result = tabu_search(etc, assignment, limit, tenure, **options)
    return MeasuredSearch(result, measurement)


def _snapshot(search, sweep, evaluated_neighbors, stop_reason, search_seconds, censored):
    checkpoints = search.measurement.checkpoints
    last = next(point for point in reversed(checkpoints) if point.sweep <= sweep)
    first_best = next(point.sweep for point in checkpoints if point.best_makespan == last.best_makespan)
    return Snapshot(
        last.best_makespan, search_seconds, sweep, evaluated_neighbors, stop_reason,
        first_best, last.elapsed_seconds, censored,
    )


def _completed(search):
    result = search.result
    return _snapshot(
        search, result.iterations, search.measurement.evaluated_neighbors, result.stop_reason,
        result.schedule.runtime_seconds, False,
    )


def _by_sweep(search, limit):
    """Sample an independently reproducible iteration cap from a longer run."""
    if search.result.iterations <= limit:
        return _completed(search)
    sweep = next(point for point in reversed(search.measurement.sweeps) if point.sweep <= limit)
    return _snapshot(search, sweep.sweep, sweep.evaluated_neighbors, "iteration_limit",
                     sweep.elapsed_seconds, True)


def _result_row(instance, algorithm, reference, initial, snapshot, limit=None, tenure=None):
    baseline = round(initial.makespan, 2)
    makespan = round(snapshot.makespan, 2)
    return dict(
        instance=instance, split="tuning" if instance in TUNING_INSTANCES else "held_out",
        algorithm=algorithm, reference_makespan=reference, min_min_makespan=baseline,
        makespan=makespan, rpd_percent=100 * (makespan - reference) / reference,
        improvement_percent=100 * (baseline - makespan) / baseline if baseline else None,
        min_min_runtime_seconds=initial.runtime_seconds, search_runtime_seconds=snapshot.search_seconds,
        runtime_seconds=initial.runtime_seconds + snapshot.search_seconds,
        search_iterations=snapshot.sweep, evaluated_neighbors=snapshot.evaluated_neighbors,
        stop_reason=snapshot.stop_reason, first_best_sweep=snapshot.first_best_sweep,
        tabu_tenure=tenure if algorithm == TABU else None, iteration_limit=limit,
    )


def _prefix_row(row, snapshot):
    return dict(row, checkpoint_elapsed_seconds=snapshot.checkpoint_seconds,
                censored_prefix=int(snapshot.censored))


def _choose_configuration(rows):
    summary = []
    for tenure in TABU_TENURES:
        for limit in ITERATION_LIMITS:
            selected = [row for row in rows if row["tabu_tenure"] == tenure and row["iteration_limit"] == limit]
            rpds = [row["rpd_percent"] for row in selected]
            runtimes = [row["search_runtime_seconds"] for row in selected]
            summary.append(dict(
                tabu_tenure=tenure, iteration_limit=limit, tuning_instances=len(selected),
                mean_rpd_percent=mean(rpds), median_rpd_percent=median(rpds),
                mean_search_runtime_seconds=mean(runtimes), median_search_runtime_seconds=median(runtimes),
                median_evaluated_neighbors=median(row["evaluated_neighbors"] for row in selected),
                eligible=0, selected=0,
            ))
    cutoff = min(row["mean_rpd_percent"] for row in summary) + TUNING_RPD_TOLERANCE
    for row in summary:
        row["eligible"] = int(row["mean_rpd_percent"] <= cutoff)
    order = ("median_evaluated_neighbors", "median_search_runtime_seconds", "iteration_limit", "tabu_tenure")
    winner = min((row for row in summary if row["eligible"]), key=lambda row: tuple(row[key] for key in order))
    winner["selected"] = 1
    return summary, (winner["tabu_tenure"], winner["iteration_limit"])


def run_sensitivity(output_dir):
    """Tune on six fixed cases using prefixes of the 2,000-sweep runs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for instance in TUNING_INSTANCES:
        etc, reference, _ = load_case(instance)
        initial = min_min(etc)
        for tenure in TABU_TENURES:
            search = _measured_search(TABU, etc, initial.assignment, max(ITERATION_LIMITS), tenure)
            for limit in ITERATION_LIMITS:
                snapshot = _by_sweep(search, limit)
                row = _result_row(instance, TABU, reference, initial, snapshot, limit, tenure)
                rows.append(_prefix_row(row, snapshot))
            _write(output_dir / "parameter_sensitivity.csv", RESULT_FIELDS + PREFIX_FIELDS, rows)
            print(f"Sensitivity {instance}, tenure {tenure}: {search.result.iterations} sweeps", flush=True)

    summary, winner = _choose_configuration(rows)
    _write(output_dir / "parameter_sensitivity_summary.csv", TUNING_SUMMARY_FIELDS, summary)
    return winner


NATURAL_STOPS = {"no_improving_neighbor", "no_admissible_neighbor"}
ACCEPTANCE_FIELDS = ("accepted_moves", "accepted_swaps", "timing_repeats")
BEHAVIOR_FIELDS = (
    "unique_candidates", "repeated_candidates", "repeated_accepted", "improving_steps",
    "equal_steps", "worsening_steps", "tabu_rejections", "aspiration_activations",
    "instrumented_search_seconds", "hash_aggregation_seconds",
)
CONVERGENCE_FIELDS = (
    "instance", "split", "algorithm", "tabu_tenure", "iteration_limit", "reference_makespan",
    "sweep", "elapsed_seconds", "evaluated_neighbors", "current_makespan", "best_makespan", "step_quality",
)
LOAD_FIELDS = ("instance", "split", "algorithm", "tabu_tenure", "iteration_limit", "machine", "load")


def _finished_sweeps(search):
    return [point for point in search.measurement.sweeps if point.stop_reason != "time_limit"]


def _by_time(search, budget, longest_budget):
    """Use completed sweeps at a smaller deadline and the measured run at the longest deadline."""
    if budget == longest_budget or search.result.schedule.runtime_seconds <= budget:
        return _completed(search)
    sweeps = [point for point in _finished_sweeps(search) if point.elapsed_seconds <= budget]
    sweep = sweeps[-1] if sweeps else None
    return _snapshot(search, sweep.sweep if sweep else 0, sweep.evaluated_neighbors if sweep else 0,
                     "time_limit", budget, True)


def _covers_evaluation_budget(search, budget):
    if search.result.stop_reason in NATURAL_STOPS:
        return True
    sweeps = _finished_sweeps(search)
    return bool(sweeps and sweeps[-1].evaluated_neighbors >= budget)


def _by_evaluations(search, budget):
    """Use the prefix ending before the first full sweep that would exceed the budget."""
    if (search.result.stop_reason in NATURAL_STOPS | {"evaluation_limit"}
            and search.measurement.evaluated_neighbors <= budget):
        return _completed(search)
    sweeps = [point for point in _finished_sweeps(search) if point.evaluated_neighbors <= budget]
    sweep = sweeps[-1] if sweeps else None
    return _snapshot(search, sweep.sweep if sweep else 0, sweep.evaluated_neighbors if sweep else 0,
                     "evaluation_limit", sweep.elapsed_seconds if sweep else 0.0, True)


def _natural_sample(algorithm, etc, assignment, limit, tenure, deadline_search):
    """Reuse a timed trajectory for the natural comparison only when it covers the cap or a natural stop."""
    if deadline_search is not None:
        if deadline_search.result.stop_reason in NATURAL_STOPS:
            return deadline_search, "deadline_trajectory"
        if any(point.sweep >= limit for point in _finished_sweeps(deadline_search)):
            return deadline_search, "deadline_trajectory"
    return _measured_search(algorithm, etc, assignment, limit, tenure), "natural_run"


def _baseline_snapshot(initial):
    return Snapshot(initial.makespan, 0, 0, 0, "baseline", 0, 0, False)


def _step_quality(previous, current, task_count):
    if current < improvement_threshold(previous, task_count):
        return "improving"
    if previous < improvement_threshold(current, task_count):
        return "worsening"
    return "equal"


def _check_schedule(etc, schedule, initial):
    loads = calculate_machine_loads(etc, schedule.assignment)
    score = round(calculate_makespan(loads), 2)
    if not np.allclose(loads, schedule.loads, rtol=0, atol=0.005) or score != round(schedule.makespan, 2):
        raise RuntimeError("A search outcome disagrees with independent load aggregation.")
    if score > round(initial.makespan, 2):
        raise RuntimeError("A search returned a schedule worse than its starting assignment.")


def _study_case(instance, tenure, limit, repeats, time_budgets, evaluation_budgets):
    etc, reference, _ = load_case(instance)
    held_out = instance in HELD_OUT_INSTANCES
    samples = {algorithm: [] for algorithm in ALGORITHMS}
    first_timed = {}
    first_natural = {}
    raw_times, timed_rows, evaluated_rows = [], [], []
    starting_assignment = None

    for repeat in range(1, repeats + 1):
        baseline = min_min(etc)
        if starting_assignment is None:
            starting_assignment = baseline.assignment.copy()
        if not np.array_equal(starting_assignment, baseline.assignment):
            raise RuntimeError(f"Min-Min assignment changed between repetitions for {instance}.")
        baseline_row = _result_row(instance, MIN_MIN, reference, baseline, _baseline_snapshot(baseline))
        samples[MIN_MIN].append(baseline_row)
        raw_times.append(dict(_prefix_row(baseline_row, _baseline_snapshot(baseline)), repeat=repeat,
                              timing_source="baseline"))

        for algorithm in (LOCAL, TABU):
            timed = None
            if held_out:
                timed = _measured_search(algorithm, etc, baseline.assignment, maxsize, tenure,
                                          time_limit=max(time_budgets))
                _check_schedule(etc, timed.result.schedule, baseline)
                for budget in time_budgets:
                    sample = _by_time(timed, budget, max(time_budgets))
                    row = _result_row(instance, algorithm, reference, baseline, sample, tenure=tenure)
                    timed_rows.append(dict(_prefix_row(row, sample), budget_seconds=budget, repeat=repeat))

            natural, source = _natural_sample(algorithm, etc, baseline.assignment, limit, tenure, timed)
            snapshot = _by_sweep(natural, limit)
            row = _result_row(instance, algorithm, reference, baseline, snapshot, limit, tenure)
            samples[algorithm].append(row)
            raw_times.append(dict(_prefix_row(row, snapshot), repeat=repeat, timing_source=source))
            if repeat == 1:
                first_timed[algorithm] = timed
                first_natural[algorithm] = natural

    if held_out:
        local_budget = samples[LOCAL][0]["evaluated_neighbors"]
        budgets = [("fixed", budget) for budget in evaluation_budgets] + [("local_cap", local_budget)]
        largest = max(budget for _, budget in budgets)
        # A trajectory that already spans the budget is sufficient because future sweeps
        # cannot influence the deterministic decisions in its prefix.
        for algorithm in (LOCAL, TABU):
            prior_runs = (first_timed[algorithm], first_natural[algorithm])
            search = next((trial for trial in prior_runs if _covers_evaluation_budget(trial, largest)), None)
            if search is None:
                search = _measured_search(algorithm, etc, baseline.assignment, maxsize, tenure,
                                          evaluation_limit=largest)
                _check_schedule(etc, search.result.schedule, baseline)
            for kind, budget in budgets:
                prefix = _by_evaluations(search, budget)
                row = _result_row(instance, algorithm, reference, baseline, prefix, tenure=tenure)
                evaluated_rows.append(dict(_prefix_row(row, prefix), budget_kind=kind, evaluation_budget=budget))

    final, behavior, convergence, load_rows = [], [], [], []
    for algorithm, runs in samples.items():
        row = runs[0].copy()
        if any(run["makespan"] != row["makespan"] for run in runs):
            raise RuntimeError(f"Natural comparison is inconsistent across repeats for {instance}, {algorithm}.")
        for field in ("min_min_runtime_seconds", "search_runtime_seconds", "runtime_seconds"):
            row[field] = median(run[field] for run in runs)
        row.update(timing_repeats=repeats, accepted_moves=0, accepted_swaps=0)
        schedule = baseline
        if algorithm != MIN_MIN:
            detailed = _measured_search(algorithm, etc, baseline.assignment, limit, tenure, track_signatures=True)
            result, measure = detailed.result, detailed.measurement
            schedule = result.schedule
            _check_schedule(etc, schedule, baseline)
            if (round(schedule.makespan, 2) != row["makespan"] or measure.evaluated_neighbors != row["evaluated_neighbors"]):
                raise RuntimeError(f"Signature tracking changed one of the outcomes for {instance}, {algorithm}.")
            row.update(accepted_moves=result.accepted_moves, accepted_swaps=result.accepted_swaps)
            start_sort = perf_counter()
            unique = measure.unique_candidates
            sorting = perf_counter() - start_sort
            behavior.append(dict(
                row, unique_candidates=unique, repeated_candidates=measure.repeated_candidates,
                repeated_accepted=measure.repeated_accepted, improving_steps=measure.improving_steps,
                equal_steps=measure.equal_steps, worsening_steps=measure.worsening_steps,
                tabu_rejections=measure.tabu_rejections, aspiration_activations=measure.aspiration_activations,
                instrumented_search_seconds=schedule.runtime_seconds, hash_aggregation_seconds=sorting,
            ))

            previous = baseline.makespan
            timing = {point.sweep: point.elapsed_seconds for point in first_natural[algorithm].measurement.checkpoints}
            for point in measure.checkpoints:
                convergence.append(dict(
                    instance=instance, split=row["split"], algorithm=algorithm,
                    tabu_tenure=row["tabu_tenure"], iteration_limit=limit, reference_makespan=reference,
                    sweep=point.sweep, elapsed_seconds=timing[point.sweep], evaluated_neighbors=point.evaluated_neighbors,
                    current_makespan=round(point.current_makespan, 2), best_makespan=round(point.best_makespan, 2),
                    step_quality=_step_quality(previous, point.current_makespan, len(schedule.assignment)) if point.sweep else "initial",
                ))
                previous = point.current_makespan

        final.append(row)
        load_rows.extend(dict(
            instance=instance, split=row["split"], algorithm=algorithm,
            tabu_tenure=row["tabu_tenure"], iteration_limit=row["iteration_limit"],
            machine=machine, load=round(float(load), 2),
        ) for machine, load in enumerate(schedule.loads))

    return final, behavior, convergence, load_rows, raw_times, timed_rows, evaluated_rows


def run_evaluation(
    output_dir, tenure, limit, repeats=3, *, time_budgets=TIME_BUDGETS,
    evaluation_budgets=EVALUATION_BUDGETS,
):
    """Run the three protocols serially and keep the earlier suite outputs intact."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = (
        ("final_benchmark.csv", RESULT_FIELDS + ACCEPTANCE_FIELDS),
        ("search_behavior.csv", RESULT_FIELDS + ACCEPTANCE_FIELDS + BEHAVIOR_FIELDS),
        ("convergence.csv", CONVERGENCE_FIELDS),
        ("machine_loads.csv", LOAD_FIELDS),
        ("runtime_repetitions.csv", RESULT_FIELDS + PREFIX_FIELDS + ("repeat", "timing_source")),
        ("equal_runtime.csv", RESULT_FIELDS + PREFIX_FIELDS + ("budget_seconds", "repeat")),
        ("equal_evaluations.csv", RESULT_FIELDS + PREFIX_FIELDS + ("budget_kind", "evaluation_budget")),
    )
    totals = [[] for _ in files]
    for index, instance in enumerate(INSTANCE_NAMES, 1):
        results = _study_case(instance, tenure, limit, repeats, time_budgets, evaluation_budgets)
        for (name, fields), accumulated, new_rows in zip(files, totals, results):
            accumulated.extend(new_rows)
            _write(output_dir / name, fields, accumulated)
        print(f"Evaluation {index}/{len(INSTANCE_NAMES)}: {instance}", flush=True)
