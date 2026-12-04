"""Hand-calculated checks for Tabu Search and its Min-Min integration."""

import unittest

from numpy.testing import assert_array_equal

from evaluation import calculate_machine_loads, calculate_makespan
from hybrid import run_tabu_hybrid
from tabu_search import tabu_search


class TabuSearchTests(unittest.TestCase):
    def test_worsening_move_can_lead_to_a_better_schedule(self):
        etc = [[5, 11, 5], [12, 12, 3], [4, 7, 12]]
        initial, result = run_tabu_hybrid(etc, max_iterations=1)
        assert_array_equal(initial.assignment, [2, 2, 0])
        assert_array_equal(result.schedule.assignment, [2, 2, 0])
        self.assertEqual(result.history, [8, 9])
        self.assertEqual(result.best_history, [8, 8])
        self.assertEqual(result.schedule.makespan, 8)

        _, result = run_tabu_hybrid(etc, max_iterations=2)
        # Moving task 0 to machine 0 raises the load to 9, then moving task 2 to
        # machine 1 gives the loads [5, 7, 3], better than the original [4, 0, 8].
        self.assertEqual(result.history, [8, 9, 7])
        self.assertEqual(result.best_history, [8, 8, 7])
        assert_array_equal(result.schedule.assignment, [0, 2, 1])
        assert_array_equal(result.schedule.loads, [5, 7, 3])
        self.assertEqual((result.accepted_moves, result.accepted_swaps), (2, 0))

    def test_aspiration_requires_a_new_global_best(self):
        etc = [[2, 3, 6], [6, 10, 4], [8, 7, 3]]
        initial, result = run_tabu_hybrid(etc, max_iterations=3, tabu_tenure=2)
        assert_array_equal(initial.assignment, [0, 2, 2])
        # Returning task 2 to machine 2 at sweep 2 ties the incumbent and is
        # blocked. At sweep 3, swapping it back with task 1 gives a new best of 6.
        self.assertEqual(result.history, [7, 7, 8, 6])
        self.assertEqual(result.best_history, [7, 7, 7, 6])
        assert_array_equal(result.schedule.assignment, [1, 0, 2])
        assert_array_equal(result.schedule.loads, [6, 3, 3])
        self.assertEqual((result.accepted_moves, result.accepted_swaps), (1, 2))

    def test_reverse_swap_is_tabu_and_no_admissible_neighbor_stops_search(self):
        etc = [[1, 6], [1, 5], [6, 6], [3, 2]]
        initial, result = run_tabu_hybrid(etc)
        assert_array_equal(initial.assignment, [0, 0, 0, 1])
        # After swapping tasks 2 and 3 the only critical task cannot return to
        # machine 0. All its candidate moves or swaps have makespan above 6.
        assert_array_equal(result.schedule.assignment, [0, 0, 1, 0])
        self.assertEqual(result.history, [8, 6])
        self.assertEqual((result.accepted_moves, result.accepted_swaps, result.iterations), (0, 1, 2))
        self.assertEqual(result.stop_reason, "no_admissible_neighbor")

    def test_tabu_entry_expires_after_the_configured_number_of_sweeps(self):
        etc = [[9, 10, 7], [9, 6, 3], [8, 4, 4]]
        _, shorter = run_tabu_hybrid(etc, max_iterations=3, tabu_tenure=1)
        _, longer = run_tabu_hybrid(etc, max_iterations=3, tabu_tenure=2)
        self.assertEqual(shorter.history, [9, 9, 8, 9])
        self.assertEqual(longer.history, [9, 9, 8, 11])
        self.assertEqual(shorter.best_history, longer.best_history)

    def test_zero_iteration_budget(self):
        result = tabu_search([[1, 2]], [0], max_iterations=0)
        self.assertEqual(result.history, [1])
        self.assertEqual(result.best_history, [1])
        self.assertEqual((result.accepted_moves, result.accepted_swaps, result.iterations), (0, 0, 0))
        self.assertEqual(result.stop_reason, "iteration_limit")

    def test_reported_loads_match_the_incumbent_after_large_load_changes(self):
        etc = [[10, 1e18, 2], [4, 1, 1e18], [9, 8, 6]]
        result = tabu_search(etc, [1, 0, 1], max_iterations=12, tabu_tenure=2)
        expected_loads = calculate_machine_loads(etc, result.schedule.assignment)
        assert_array_equal(result.schedule.loads, expected_loads)
        self.assertEqual(result.schedule.makespan, calculate_makespan(expected_loads))
