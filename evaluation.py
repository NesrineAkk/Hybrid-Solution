"""Represent schedules and calculate their loads and makespan."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Schedule:
    """A feasible assignment with its machine loads, objective value, and phase runtime."""

    assignment: np.ndarray
    loads: np.ndarray
    makespan: float
    runtime_seconds: float


def calculate_machine_loads(etc, assignment):
    """Sum the assigned execution times on each machine, including empty ones."""
    etc = np.asarray(etc)
    task_count, machine_count = etc.shape
    assignment = np.asarray(assignment)
    if assignment.shape != (task_count,) or not np.issubdtype(assignment.dtype, np.integer):
        raise ValueError("Assignment must contain one integer machine index per task.")
    if (assignment < 0).any() or (assignment >= machine_count).any():
        raise ValueError("Assignment contains an out-of-range machine index.")
    assignment = assignment.astype(np.intp, copy=False)
    execution_times = etc[np.arange(task_count), assignment]
    return np.bincount(assignment, weights=execution_times, minlength=machine_count)


def calculate_ect(etc, loads):
    """Add each machine's existing load to its column of execution times."""
    return np.add(etc, loads)


def calculate_makespan(loads):
    """Return the load of the most heavily loaded machine."""
    return float(np.max(loads))
