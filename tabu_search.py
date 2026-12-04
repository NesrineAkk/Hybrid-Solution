"""Tabu Search using critical-machine Moves and Swaps."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from evaluation import Schedule, calculate_machine_loads, calculate_makespan
from loader import validate_etc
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


def find_best_admissible_neighbor(etc, assignment, loads, critical, tabu_until, iteration, incumbent):
    """Pick the lowest-scoring neighbor allowed by tabu memory or aspiration."""
    aspiration_cutoff = improvement_threshold(incumbent, assignment.size)
    best_makespan = np.inf
    best = None

    for destination, source_tasks, destination_tasks, moves, swaps in critical_neighborhoods(
        etc, assignment, loads, critical
    ):
        tabu_moves = tabu_until[source_tasks, destination] >= iteration
        allowed_moves = np.where(~tabu_moves | (moves < aspiration_cutoff), moves, np.inf)
        move_index = allowed_moves.argmin()
        if allowed_moves[move_index] < best_makespan:
            best_makespan = float(allowed_moves[move_index])
            best = (destination, source_tasks[move_index], None, best_makespan)

        if swaps.size:
            tabu_returns = tabu_until[destination_tasks, critical] >= iteration
            tabu_swaps = tabu_moves[:, None] | tabu_returns
            allowed_swaps = np.where(~tabu_swaps | (swaps < aspiration_cutoff), swaps, np.inf)
            row, column = np.unravel_index(allowed_swaps.argmin(), swaps.shape)
            if allowed_swaps[row, column] < best_makespan:
                best_makespan = float(allowed_swaps[row, column])
                best = (destination, source_tasks[row], destination_tasks[column], best_makespan)

    return best


def tabu_search(
    etc, initial_assignment, max_iterations=DEFAULT_MAX_ITERATIONS, tabu_tenure=DEFAULT_TABU_TENURE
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
    accepted_moves = accepted_swaps = iterations = 0
    stop_reason = "iteration_limit"

    for iterations in range(1, int(max_iterations) + 1):
        critical = int(loads.argmax())
        neighbor = find_best_admissible_neighbor(
            etc, assignment, loads, critical, tabu_until, iterations, best_history[-1]
        )
        if neighbor is None:
            stop_reason = "no_admissible_neighbor"
            break

        destination, task, exchange_task, _ = neighbor
        apply_neighbor(etc, assignment, loads, critical, neighbor)
        # Re-sum the two changed loads after acceptance so repeated moves do not
        # carry accumulated roundoff into the reported schedules.
        for machine in (critical, destination):
            loads[machine] = etc[assignment == machine, machine].sum()
        makespan = calculate_makespan(loads)
        expires = min(iterations + int(tabu_tenure), int(max_iterations))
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

    schedule = Schedule(best_assignment, best_loads, best_history[-1], perf_counter() - start)
    return TabuSearchResult(
        schedule, accepted_moves, accepted_swaps, iterations, history, stop_reason,
        best_history, int(tabu_tenure),
    )
