"""Run Min-Min followed by critical-machine local search."""

from local_search import DEFAULT_MAX_ITERATIONS, critical_machine_local_search
from min_min import min_min


def run_hybrid(etc, max_iterations=DEFAULT_MAX_ITERATIONS):
    """Return the initial Min-Min schedule and its local search result."""
    initial = min_min(etc)
    search = critical_machine_local_search(etc, initial.assignment, max_iterations)
    return initial, search
