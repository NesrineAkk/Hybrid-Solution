"""Hand-calculated checks for the scheduling phases and their load formulas."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from evaluation import calculate_ect, calculate_machine_loads, calculate_makespan
from hybrid import run_comparison
from local_search import critical_machine_local_search, move_makespans, swap_makespans
from min_min import min_min


class SchedulingTests(unittest.TestCase):
    def test_comparison_shares_one_min_min_start(self):
        """Both searches start from the original schedule rather than from each other."""
        etc = np.array([[2, 5], [3, 4], [7, 3], [6, 7]])
        with patch("hybrid.min_min", wraps=min_min) as baseline:
            initial, local, tabu = run_comparison(etc, max_iterations=1)
        baseline.assert_called_once()
        assert_array_equal(initial.assignment, [0, 0, 1, 1])
        self.assertEqual(local.history, [10, 8])
        self.assertEqual(tabu.history, [10, 8])

    def test_min_min_and_ect(self):
        """Check ECT and the Min-Min assignment order on a four-task matrix."""
        etc = np.array([[2, 5], [3, 4], [7, 3], [6, 7]])
        assert_array_equal(calculate_ect(etc, [2, 3]), [[4, 8], [5, 7], [9, 6], [8, 10]])
        # Placements in Min-Min order: 0→0, 2→1, 1→0, 3→1.
        initial = min_min(etc)
        assert_array_equal(initial.assignment, [0, 0, 1, 1])
        assert_array_equal(initial.loads, [2 + 3, 3 + 7])
        assert_array_equal(calculate_machine_loads(etc, initial.assignment), initial.loads)
        self.assertEqual(calculate_makespan(initial.loads), 10)
        self.assertEqual(initial.makespan, 10)

    def test_move_best_improvement_and_iteration_limit(self):
        """Check all three Move scores and the best Move into an empty machine."""
        etc = np.array([[2, 3], [4, 5], [6, 4]])
        assignment = np.array([0, 0, 0])
        loads = calculate_machine_loads(etc, assignment)
        assert_array_equal(loads, [12, 0])
        scores = move_makespans(etc, loads, 0, 1, np.arange(3), 0)
        assert_array_equal(scores, [max(10, 3), max(8, 5), max(6, 4)])

        result = critical_machine_local_search(etc, assignment, max_iterations=1)
        assert_array_equal(assignment, [0, 0, 0])
        assert_array_equal(result.schedule.assignment, [0, 0, 1])
        assert_array_equal(result.schedule.loads, [6, 4])
        self.assertEqual(result.history, [12, 6])
        self.assertEqual((result.accepted_moves, result.accepted_swaps, result.iterations), (1, 0, 1))
        self.assertEqual(result.stop_reason, "iteration_limit")

    def test_swap_improves_when_no_move_does(self):
        """Check all four Swaps from Min-Min and the stop at a local optimum."""
        etc = np.array([[2, 5], [3, 4], [7, 3], [6, 7]])
        initial = min_min(etc)
        source_tasks = np.array([2, 3])
        destination_tasks = np.array([0, 1])
        assert_array_equal(move_makespans(etc, initial.loads, 1, 0, source_tasks, 0), [12, 11])
        scores = swap_makespans(etc, initial.loads, 1, 0, source_tasks, destination_tasks, 0)
        assert_array_equal(scores, [[12, 11], [9, 8]])

        result = critical_machine_local_search(etc, initial.assignment)
        assert_array_equal(result.schedule.assignment, [0, 1, 1, 0])
        assert_array_equal(result.schedule.loads, [2 + 6, 4 + 3])
        assert_array_equal(calculate_machine_loads(etc, result.schedule.assignment), result.schedule.loads)
        self.assertEqual(result.history, [10, 8])
        self.assertEqual((result.accepted_moves, result.accepted_swaps, result.iterations), (0, 1, 2))
        self.assertEqual(result.stop_reason, "no_improving_neighbor")

    def test_tied_critical_loads(self):
        """Check that an unchanged critical load prevents an apparent improvement."""
        etc = np.array([[5, 4, 1], [4, 5, 100], [100, 100, 1]])
        assignment = np.array([0, 1, 2])
        loads = calculate_machine_loads(etc, assignment)
        # Moving task 0 to machine 2 yields [0, 5, 2]. Machine 1 stays critical.
        assert_array_equal(move_makespans(etc, loads, 0, 2, np.array([0]), 5), [5])
        result = critical_machine_local_search(etc, assignment)
        assert_array_equal(result.schedule.assignment, [1, 0, 2])
        assert_array_equal(result.schedule.loads, [4, 4, 1])
        self.assertEqual(result.history, [5, 4])
        self.assertEqual((result.accepted_moves, result.accepted_swaps), (0, 1))


if __name__ == "__main__":
    unittest.main()
