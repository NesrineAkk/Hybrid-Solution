"""Construct an initial schedule using Min-Min."""

from time import perf_counter

import numpy as np

from evaluation import Schedule, calculate_ect, calculate_machine_loads, calculate_makespan
from loader import validate_etc


def min_min(etc):
    """Construct a schedule by assigning the task with the earliest possible finish."""
    etc = validate_etc(etc)
    start = perf_counter()
    task_count, machine_count = etc.shape
    remaining = np.arange(task_count)
    assignment = np.empty(task_count, dtype=int)
    loads = np.zeros(machine_count)

    while remaining.size:
        ect = calculate_ect(etc[remaining], loads)
        best_machines = ect.argmin(axis=1)
        best_completion_times = ect[np.arange(remaining.size), best_machines]
        row = int(best_completion_times.argmin())
        task = remaining[row]
        machine = best_machines[row]
        assignment[task] = machine
        loads[machine] += etc[task, machine]
        remaining = np.delete(remaining, row)

    loads = calculate_machine_loads(etc, assignment)
    makespan = calculate_makespan(loads)
    return Schedule(assignment, loads, makespan, perf_counter() - start)
