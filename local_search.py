"""Improve a schedule with critical-machine Moves and Swaps."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from evaluation import Schedule, calculate_machine_loads, calculate_makespan
from loader import validate_etc
from search_measurement import improvement_threshold, make_search_control


DEFAULT_MAX_ITERATIONS = 1000


@dataclass
class LocalSearchResult:
    """The final schedule and a record of the local search run."""

    schedule: Schedule
    accepted_moves: int
    accepted_swaps: int
    iterations: int
    history: list[float]
    stop_reason: str


def move_makespans(etc, loads, source, destination, source_tasks, unchanged_max):
    """Score moving each source task to the destination using two new loads."""
    new_source = loads[source] - etc[source_tasks, source]
    new_destination = loads[destination] + etc[source_tasks, destination]
    return np.maximum(np.maximum(new_source, new_destination), unchanged_max)


def swap_makespans(
    etc, loads, source, destination, source_tasks, destination_tasks, unchanged_max
):
    """Score every source/destination task pair by exchanging their execution times."""
    # Rows index source tasks and columns index destination tasks.
    new_source = (
        loads[source] - etc[source_tasks, source][:, None] + etc[destination_tasks, source]
    )
    new_destination = (
        loads[destination]
        - etc[destination_tasks, destination]
        + etc[source_tasks, destination][:, None]
    )
    return np.maximum(np.maximum(new_source, new_destination), unchanged_max)


def critical_neighborhoods(etc, assignment, loads, critical, *, control=None):
    """Yield each destination, its task lists, and all Move and Swap scores."""
    source_tasks = np.flatnonzero(assignment == critical)
    if not source_tasks.size:
        return

    machines = np.arange(loads.size)
    for destination in machines:
        if destination == critical:
            continue
        if control is not None and control.deadline_reached():
            break
        unchanged_max = loads[(machines != critical) & (machines != destination)].max(
            initial=0.0
        )
        destination_tasks = np.flatnonzero(assignment == destination)
        moves = move_makespans(etc, loads, critical, destination, source_tasks, unchanged_max)
        swaps = swap_makespans(
            etc, loads, critical, destination, source_tasks, destination_tasks, unchanged_max
        )
        if control is not None:
            control.record_batch(critical, destination, source_tasks, destination_tasks)
        yield destination, source_tasks, destination_tasks, moves, swaps


def find_best_neighbor(etc, assignment, loads, critical, *, control=None):
    """Return (destination, task, exchange task, makespan) for the best improvement."""
    best_makespan = improvement_threshold(float(loads[critical]), assignment.size)
    best = None

    for destination, source_tasks, destination_tasks, moves, swaps in critical_neighborhoods(
        etc, assignment, loads, critical, control=control
    ):
        move_index = moves.argmin()
        if moves[move_index] < best_makespan:
            best_makespan = float(moves[move_index])
            best = (destination, source_tasks[move_index], None, best_makespan)

        if swaps.size:
            row, column = np.unravel_index(swaps.argmin(), swaps.shape)
            if swaps[row, column] < best_makespan:
                best_makespan = float(swaps[row, column])
                best = (destination, source_tasks[row], destination_tasks[column], best_makespan)
    return best


def apply_neighbor(etc, assignment, loads, critical, neighbor):
    """Apply one scored Move or Swap to the assignment and the two affected loads."""
    destination, task, exchange_task, _ = neighbor
    loads[critical] -= etc[task, critical]
    if exchange_task is not None:
        loads[destination] -= etc[exchange_task, destination]
        loads[critical] += etc[exchange_task, critical]
        assignment[exchange_task] = critical
    loads[destination] += etc[task, destination]
    assignment[task] = destination


def critical_machine_local_search(
    etc, initial_assignment, max_iterations=DEFAULT_MAX_ITERATIONS, *,
    measurement=None, time_limit_seconds=None, evaluation_limit=None,
):
    """Improve a copy of the initial schedule using strict best-improvement steps."""
    etc = validate_etc(etc)
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise ValueError("The iteration limit must be a nonnegative integer.")

    start = perf_counter()
    assignment = np.array(initial_assignment, copy=True)
    loads = calculate_machine_loads(etc, assignment)
    history = [calculate_makespan(loads)]
    control = make_search_control(
        measurement, time_limit_seconds, evaluation_limit, perf_counter, start,
        assignment, loads.size, history[0],
    )
    accepted_moves = accepted_swaps = iterations = 0
    stop_reason = "iteration_limit"

    for sweep in range(1, int(max_iterations) + 1):
        critical = int(loads.argmax())
        if control is not None:
            limit = control.sweep_limit(assignment, loads.size, critical)
            if limit is not None:
                stop_reason = limit
                break

        iterations = sweep
        best = find_best_neighbor(etc, assignment, loads, critical, control=control)
        timed_out = control is not None and control.deadline_reached()
        if timed_out or best is None:
            stop_reason = "time_limit" if timed_out else "no_improving_neighbor"
            if control is not None:
                control.reject_sweep(sweep, stop_reason)
            break

        destination, task, exchange_task, makespan = best
        timed = control is not None and control.has_deadline
        if timed:
            old_source, old_destination = loads[critical], loads[destination]
        apply_neighbor(etc, assignment, loads, critical, best)
        elapsed = control.elapsed() if timed else None
        if timed and control.deadline_reached(elapsed):
            assignment[task] = critical
            if exchange_task is not None:
                assignment[exchange_task] = destination
            loads[critical], loads[destination] = old_source, old_destination
            stop_reason = "time_limit"
            control.reject_sweep(sweep, stop_reason)
            break
        if exchange_task is None:
            accepted_moves += 1
        else:
            accepted_swaps += 1
        history.append(makespan)
        if control is not None:
            reason = "iteration_limit" if sweep == max_iterations else None
            control.accept(sweep, critical, best, makespan, makespan, reason, elapsed)

    if control is not None:
        control.finish()
    schedule = Schedule(assignment, loads, history[-1], perf_counter() - start)
    return LocalSearchResult(schedule, accepted_moves, accepted_swaps, iterations, history, stop_reason)
