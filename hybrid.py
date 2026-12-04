"""Run Min-Min followed by either or both search methods."""

from local_search import DEFAULT_MAX_ITERATIONS, critical_machine_local_search
from min_min import min_min
from tabu_search import DEFAULT_TABU_TENURE, tabu_search


def run_hybrid(etc, max_iterations=DEFAULT_MAX_ITERATIONS):
    """Return the initial Min-Min schedule and its local search result."""
    initial = min_min(etc)
    search = critical_machine_local_search(etc, initial.assignment, max_iterations)
    return initial, search


def run_tabu_hybrid(
    etc, max_iterations=DEFAULT_MAX_ITERATIONS, tabu_tenure=DEFAULT_TABU_TENURE
):
    """Return the initial Min-Min schedule and the result of Tabu Search."""
    initial = min_min(etc)
    search = tabu_search(etc, initial.assignment, max_iterations, tabu_tenure)
    return initial, search


def run_comparison(
    etc, max_iterations=DEFAULT_MAX_ITERATIONS, tabu_tenure=DEFAULT_TABU_TENURE
):
    """Return Min-Min and both search results built from its assignment."""
    initial = min_min(etc)
    local = critical_machine_local_search(etc, initial.assignment, max_iterations)
    tabu = tabu_search(etc, initial.assignment, max_iterations, tabu_tenure)
    return initial, local, tabu
