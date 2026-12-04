"""Independent tests of candidate scores, cycling counts and search budgets."""

from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from evaluation import calculate_machine_loads, calculate_makespan
from local_search import apply_neighbor, critical_machine_local_search, critical_neighborhoods
from min_min import min_min
from search_measurement import SearchMeasurement
from study_analysis import exact_signed_rank
from study_experiments import _by_evaluations, _by_sweep, _measured_search, LOCAL, TABU
from tabu_search import tabu_search


class SearchMeasurementTests(unittest.TestCase):
    def test_every_candidate_score_matches_recomputation(self):
        # Including a destination that starts empty exercises Move and empty Swap arrays.
        etc = np.array([[8, 2, 4, 3], [6, 9, 4, 7], [2, 11, 6, 5], [3, 8, 7, 9], [4, 2, 5, 3]])
        assignment = np.array([0, 0, 1, 2, 2])
        loads = calculate_machine_loads(etc, assignment)
        critical = int(loads.argmax())
        for destination, sources, targets, moves, swaps in critical_neighborhoods(
            etc, assignment, loads, critical
        ):
            for i, task in enumerate(sources):
                candidates = [(None, moves[i]), *zip(targets, swaps[i])]
                for exchange, score in candidates:
                    updated = assignment.copy()
                    updated_loads = loads.copy()
                    apply_neighbor(etc, updated, updated_loads, critical, (destination, task, exchange, score))
                    expected = assignment.copy()
                    expected[task] = destination
                    if exchange is not None:
                        expected[exchange] = critical
                    assert_array_equal(updated, expected)
                    rebuilt = calculate_machine_loads(etc, expected)
                    assert_array_equal(updated_loads, rebuilt)
                    self.assertEqual(score, calculate_makespan(rebuilt))

    def test_local_counts_repeated_candidates_but_no_repeated_acceptance(self):
        etc = [[2, 5], [3, 4], [7, 3], [6, 7]]
        initial = min_min(etc)
        measurement = SearchMeasurement(track_signatures=True)
        result = critical_machine_local_search(etc, initial.assignment, measurement=measurement)
        self.assertEqual(result.history, [10, 8])
        self.assertEqual(measurement.evaluated_neighbors, 12)
        self.assertEqual(measurement.unique_candidates, 10)
        self.assertEqual(measurement.repeated_candidates, 2)
        self.assertEqual(measurement.repeated_accepted, 0)
        self.assertEqual((measurement.improving_steps, measurement.equal_steps, measurement.worsening_steps), (1, 0, 0))
        self.assertEqual(measurement.checkpoints[-1].evaluated_neighbors, 6)

    def test_tabu_memory_delays_return_but_allows_later_cycles(self):
        # The only task rotates through machines 0, 1, 2, 0, 1, and 2.
        measurement = SearchMeasurement(track_signatures=True)
        result = tabu_search([[1, 1, 1]], [0], max_iterations=5, tabu_tenure=1, measurement=measurement)
        self.assertEqual(result.history, [1] * 6)
        self.assertEqual(measurement.evaluated_neighbors, 10)
        self.assertEqual(measurement.unique_candidates, 3)
        self.assertEqual(measurement.repeated_candidates, 7)
        self.assertEqual(measurement.repeated_accepted, 3)
        self.assertEqual(measurement.equal_steps, 5)
        self.assertEqual(measurement.tabu_rejections, 4)
        self.assertEqual(measurement.aspiration_activations, 0)
        assert_array_equal(result.schedule.assignment, [0])

    def test_evaluation_budget_only_starts_sweeps_that_fit(self):
        etc = [[2, 5], [3, 4], [7, 3], [6, 7]]
        initial = min_min(etc)
        for search in (critical_machine_local_search, tabu_search):
            for limit, cost in ((5, 0), (6, 8), (7, 8)):
                with self.subTest(search=search.__name__, limit=limit):
                    measurement = SearchMeasurement()
                    result = search(etc, initial.assignment, measurement=measurement, evaluation_limit=limit)
                    self.assertEqual(result.stop_reason, "evaluation_limit")
                    expected = initial.makespan if not cost else cost
                    self.assertEqual(result.schedule.makespan, expected)
                    self.assertEqual(measurement.evaluated_neighbors, 6 if cost else 0)
                    self.assertIsNone(measurement.unique_candidates)

    def test_aspiration_recounts_forbidden_candidates_that_improve_incumbent(self):
        etc = [[2, 3, 6], [6, 10, 4], [8, 7, 3]]
        initial = min_min(etc)
        measurement = SearchMeasurement()
        result = tabu_search(etc, initial.assignment, max_iterations=3, tabu_tenure=2, measurement=measurement)
        self.assertEqual(result.history, [7, 7, 8, 6])
        self.assertEqual(measurement.aspiration_activations, 1)
        self.assertGreater(measurement.tabu_rejections, 0)
        self.assertEqual(measurement.first_best_sweep, 3)
        self.assertEqual((measurement.improving_steps, measurement.equal_steps, measurement.worsening_steps), (1, 1, 1))

    def test_deadline_during_application_preserves_the_previous_incumbent(self):
        etc = [[2, 5], [3, 4], [7, 3], [6, 7]]
        initial = min_min(etc)
        for search in (critical_machine_local_search, tabu_search):
            with self.subTest(search=search.__name__):
                measurement = SearchMeasurement()
                ticks = [0.0, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8]
                with patch(f"{search.__module__}.perf_counter", side_effect=ticks):
                    result = search(etc, initial.assignment, measurement=measurement, time_limit_seconds=0.5)
                self.assertEqual(result.stop_reason, "time_limit")
                self.assertEqual(result.history, [10])
                self.assertEqual(result.iterations, 1)
                self.assertEqual(measurement.evaluated_neighbors, 6)
                self.assertEqual(len(measurement.checkpoints), 1)
                self.assertFalse(measurement.sweeps[-1].accepted)
                assert_array_equal(result.schedule.assignment, initial.assignment)
                assert_array_equal(result.schedule.loads, initial.loads)

    def test_sampled_evaluation_budgets_reproduce_independent_runs(self):
        etc = [[2, 5], [3, 4], [7, 3], [6, 7]]
        assignment = min_min(etc).assignment
        for algorithm in (LOCAL, TABU):
            longer = _measured_search(algorithm, etc, assignment, 20, 2, evaluation_limit=40)
            for budget in (1, 6, 11, 12, 19, 40):
                with self.subTest(algorithm=algorithm, budget=budget):
                    sampled = _by_evaluations(longer, budget)
                    actual = _measured_search(algorithm, etc, assignment, 20, 2, evaluation_limit=budget)
                    self.assertEqual(sampled.makespan, actual.result.schedule.makespan)
                    self.assertEqual(sampled.evaluated_neighbors, actual.measurement.evaluated_neighbors)

    def test_tuning_prefix_matches_a_separate_shorter_tabu_run(self):
        etc = [[2, 3, 6], [6, 10, 4], [8, 7, 3]]
        assignment = min_min(etc).assignment
        for tenure in (1, 2, 5):
            longer = _measured_search(TABU, etc, assignment, 12, tenure)
            for cap in (1, 2, 3, 5):
                with self.subTest(tenure=tenure, cap=cap):
                    prefix = _by_sweep(longer, cap)
                    direct = _measured_search(TABU, etc, assignment, cap, tenure)
                    self.assertEqual(prefix.makespan, direct.result.schedule.makespan)
                    self.assertEqual(prefix.evaluated_neighbors, direct.measurement.evaluated_neighbors)
                    self.assertEqual(prefix.first_best_sweep, direct.measurement.first_best_sweep)

    def test_exact_conditional_signed_rank_with_zeros_and_tied_ranks(self):
        results = exact_signed_rank([Fraction(1), Fraction(-1), Fraction(2), Fraction(0)])
        self.assertEqual(results["wilcoxon_statistic"], 1.5)
        self.assertEqual(results["wilcoxon_p_value"], 0.75)
        self.assertEqual(results["rank_biserial_tabu_positive"], 0.5)
