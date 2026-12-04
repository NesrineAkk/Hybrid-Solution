"""Tabu Search using critical-machine Moves and Swaps."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from evaluation import Schedule, calculate_machine_loads, calculate_makespan
from loader import validate_etc
from search_measurement import make_search_control
from local_search import (
    DEFAULT_MAX_ITERATIONS,
    LocalSearchResult,
    apply_neighbor,
    critical_neighborhoods,
    improvement_threshold,
)


DEFAULT_TABU_TENURE = 7


@dataclass
class TabuSearchResult(LocalSearchResult):
    """The best schedule, the current trajectory, and the best makespan at each step."""

    best_history: list[float]
    tabu_tenure: int


def find_best_admissible_neighbor(
    etc, assignment, loads, critical, tabu_until, iteration, incumbent, *, control=None,
):
    """Pick the lowest-scoring neighbor allowed by tabu memory or aspiration."""
    aspiration_cutoff = improvement_threshold(incumbent, assignment.size)
    best_makespan = np.inf
    best = None

    for destination, source_tasks, destination_tasks, moves, swaps in critical_neighborhoods(
        etc, assignment, loads, critical, control=control
    ):
        tabu_moves = tabu_until[source_tasks, destination] >= iteration
        aspirational_moves = moves < aspiration_cutoff
        if control is not None:
            control.record_tabu(tabu_moves, aspirational_moves)
        allowed_moves = np.where(~tabu_moves | aspirational_moves, moves, np.inf)
        move_index = allowed_moves.argmin()
        if allowed_moves[move_index] < best_makespan:
            best_makespan = float(allowed_moves[move_index])
            best = (destination, source_tasks[move_index], None, best_makespan)

        if swaps.size:
            tabu_returns = tabu_until[destination_tasks, critical] >= iteration
            tabu_swaps = tabu_moves[:, None] | tabu_returns
            aspirational_swaps = swaps < aspiration_cutoff
            if control is not None:
                control.record_tabu(tabu_swaps, aspirational_swaps)
            allowed_swaps = np.where(~tabu_swaps | aspirational_swaps, swaps, np.inf)
            row, column = np.unravel_index(allowed_swaps.argmin(), swaps.shape)
            if allowed_swaps[row, column] < best_makespan:
                best_makespan = float(allowed_swaps[row, column])
                best = (destination, source_tasks[row], destination_tasks[column], best_makespan)

    return best


def tabu_search(
    etc, initial_assignment, max_iterations=DEFAULT_MAX_ITERATIONS, tabu_tenure=DEFAULT_TABU_TENURE, *,
    measurement=None, time_limit_seconds=None, evaluation_limit=None,
):
    """Explore possibly worse neighbors and return the best schedule visited."""
    etc = validate_etc(etc)
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise ValueError("The iteration limit must be a nonnegative integer.")
    if not isinstance(tabu_tenure, (int, np.integer)) or tabu_tenure < 1:
        raise ValueError("Tabu tenure must be a positive integer.")

    start = perf_counter()
    assignment = np.array(initial_assignment, copy=True)
    loads = calculate_machine_loads(etc, assignment)
    best_assignment, best_loads = assignment.copy(), loads.copy()
    history = [calculate_makespan(loads)]
    best_history = history.copy()
    # tabu_until[task, machine] is the last sweep where returning there is tabu.
    tabu_until = np.zeros(etc.shape, dtype=np.int64)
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
        neighbor = find_best_admissible_neighbor(
            etc, assignment, loads, critical, tabu_until, sweep, best_history[-1], control=control,
        )
        timed_out = control is not None and control.deadline_reached()
        if timed_out or neighbor is None:
            stop_reason = "time_limit" if timed_out else "no_admissible_neighbor"
            if control is not None:
                control.reject_sweep(sweep, stop_reason)
            break

        destination, task, exchange_task, _ = neighbor
        apply_neighbor(etc, assignment, loads, critical, neighbor)
        # Re-sum the two changed loads after acceptance so repeated moves do not
        # carry accumulated roundoff into the reported schedules.
        for machine in (critical, destination):
            loads[machine] = etc[assignment == machine, machine].sum()
        makespan = calculate_makespan(loads)
        elapsed = control.elapsed() if control is not None and control.has_deadline else None
        if elapsed is not None and control.deadline_reached(elapsed):
            # The saved incumbent still describes the best admissible state before the cutoff.
            stop_reason = "time_limit"
            control.reject_sweep(sweep, stop_reason)
            break
        expires = min(sweep + int(tabu_tenure), int(max_iterations))
        tabu_until[task, critical] = expires
        if exchange_task is None:
            accepted_moves += 1
        else:
            tabu_until[exchange_task, destination] = expires
            accepted_swaps += 1

        history.append(makespan)
        best_makespan = best_history[-1]
        if makespan < improvement_threshold(best_makespan, assignment.size):
            best_assignment, best_loads = assignment.copy(), loads.copy()
            best_makespan = makespan
        best_history.append(best_makespan)
        if control is not None:
            reason = "iteration_limit" if sweep == max_iterations else None
            control.accept(sweep, critical, neighbor, makespan, best_makespan, reason, elapsed)

    if control is not None:
        control.finish()
    schedule = Schedule(best_assignment, best_loads, best_history[-1], perf_counter() - start)
    return TabuSearchResult(
        schedule, accepted_moves, accepted_swaps, iterations, history, stop_reason,
        best_history, int(tabu_tenure),
    )
