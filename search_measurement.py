"""Optional controls and measurements shared by the two critical-machine searches."""

from __future__ import annotations

from math import isfinite
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np


class SearchCheckpoint(NamedTuple):
    """Cumulative search measurements at the initial and accepted states."""

    sweep: int
    elapsed_seconds: float
    evaluated_neighbors: int
    current_makespan: float
    best_makespan: float


class SweepMeasurement(NamedTuple):
    """Cumulative work when an attempted sweep accepts an edit or ends."""

    sweep: int
    elapsed_seconds: float
    evaluated_neighbors: int
    accepted: bool
    stop_reason: str | None


def improvement_threshold(makespan, task_count):
    """Return the cutoff for a strict improvement after floating-point roundoff."""
    return makespan - np.finfo(float).eps * task_count * makespan


class SearchMeasurement:
    """Collect work and trajectory diagnostics for one invocation of a search."""

    def __init__(self, track_signatures=False):
        self.checkpoints = []
        self.sweeps = []
        self.evaluated_neighbors = 0
        self.first_best_sweep = 0
        self.improving_steps = 0
        self.equal_steps = 0
        self.worsening_steps = 0
        self.tabu_rejections = 0
        self.aspiration_activations = 0
        self.repeated_accepted = 0 if track_signatures else None
        self._track_signatures = track_signatures
        self._unique_candidates = None
        self._finished = False

    def _start(self, assignment, machine_count, makespan):
        if self.checkpoints:
            raise ValueError("Use a fresh SearchMeasurement for each search.")
        self.checkpoints.append(SearchCheckpoint(0, 0.0, 0, makespan, makespan))
        self._task_count = assignment.size
        if self._track_signatures:
            rng = np.random.Generator(np.random.PCG64(0))
            self._tokens = rng.bit_generator.random_raw((assignment.size, machine_count))
            self._current_signature = np.bitwise_xor.reduce(
                self._tokens[np.arange(assignment.size), assignment]
            )
            self._visited_signatures = {int(self._current_signature)}
            self._candidate_hashes = np.empty(0, dtype=np.uint64)

    def _record_batch(self, critical, destination, source_tasks, destination_tasks):
        moves = (
            self._current_signature
            ^ self._tokens[source_tasks, critical]
            ^ self._tokens[source_tasks, destination]
        )
        returns = self._tokens[destination_tasks, destination] ^ self._tokens[destination_tasks, critical]
        offset = self.evaluated_neighbors
        end = offset + moves.size * (1 + returns.size)
        capacity = self._candidate_hashes.size
        if end > capacity:
            self._candidate_hashes.resize(max(end, 1024, capacity + capacity // 4), refcheck=False)

        move_end = offset + moves.size
        self._candidate_hashes[offset:move_end] = moves
        # Broadcast directly into the packed array to avoid a second swap matrix.
        swap_hashes = self._candidate_hashes[move_end:end].reshape(moves.size, returns.size)
        np.bitwise_xor(moves[:, None], returns, out=swap_hashes)
        self._unique_candidates = None

    def _accept(self, checkpoint, critical, neighbor):
        previous = self.checkpoints[-1]
        current = checkpoint.current_makespan
        if current < improvement_threshold(previous.current_makespan, self._task_count):
            self.improving_steps += 1
        elif previous.current_makespan < improvement_threshold(current, self._task_count):
            self.worsening_steps += 1
        else:
            self.equal_steps += 1
        if checkpoint.best_makespan < previous.best_makespan:
            self.first_best_sweep = checkpoint.sweep
        self.checkpoints.append(checkpoint)

        if self._track_signatures:
            destination, task, exchange_task, _ = neighbor
            self._current_signature ^= self._tokens[task, critical] ^ self._tokens[task, destination]
            if exchange_task is not None:
                self._current_signature ^= (
                    self._tokens[exchange_task, destination] ^ self._tokens[exchange_task, critical]
                )
            signature = int(self._current_signature)
            if signature in self._visited_signatures:
                self.repeated_accepted += 1
            self._visited_signatures.add(signature)

    @property
    def unique_candidates(self):
        """Count distinct 64-bit candidate fingerprints when tracking was enabled."""
        if not self._track_signatures:
            return None
        if not self.evaluated_neighbors:
            return 0
        if self._unique_candidates is None:
            hashes = self._candidate_hashes[:self.evaluated_neighbors]
            hashes.sort()
            # Count adjacent changes in chunks so the comparison stays small.
            chunk_size = 1_000_000
            self._unique_candidates = 1
            for start in range(1, hashes.size, chunk_size):
                end = min(start + chunk_size, hashes.size)
                self._unique_candidates += int(np.count_nonzero(hashes[start:end] != hashes[start - 1:end - 1]))
            if self._finished:
                self._candidate_hashes = None
        return self._unique_candidates

    @property
    def repeated_candidates(self):
        """Count scored occurrences beyond the first of each fingerprint."""
        unique = self.unique_candidates
        return None if unique is None else self.evaluated_neighbors - unique


class SearchControl:
    """Apply optional limits and relay scoring and sweep events to a measurement."""

    def __init__(self, measurement, time_limit_seconds, evaluation_limit, clock, start,
                 assignment, machine_count, makespan):
        if time_limit_seconds is not None and (
            not isinstance(time_limit_seconds, Real)
            or not isfinite(time_limit_seconds)
            or time_limit_seconds < 0
        ):
            raise ValueError("The search time limit must be finite and nonnegative.")
        if evaluation_limit is not None and (
            not isinstance(evaluation_limit, Integral) or evaluation_limit < 0
        ):
            raise ValueError("The evaluation limit must be a nonnegative integer.")
        if measurement is not None and not isinstance(measurement, SearchMeasurement):
            raise TypeError("measurement must be a SearchMeasurement.")

        self.measurement = measurement
        self.evaluated_neighbors = 0
        self._time_limit = time_limit_seconds
        self._evaluation_limit = evaluation_limit
        self._clock = clock
        self._start = start
        if measurement is not None:
            measurement._start(assignment, machine_count, makespan)

    def elapsed(self):
        """Read the wall clock relative to the start of this search."""
        return self._clock() - self._start

    @property
    def has_deadline(self):
        return self._time_limit is not None

    def deadline_reached(self, elapsed=None):
        """Check the same wall clock used for the reported phase runtime."""
        return self.has_deadline and (self.elapsed() if elapsed is None else elapsed) >= self._time_limit

    def sweep_limit(self, assignment, machine_count, critical):
        """Return the reason a whole new sweep cannot start, if there is one."""
        if self.deadline_reached():
            return "time_limit"
        if self._evaluation_limit is not None:
            critical_tasks = int(np.count_nonzero(assignment == critical))
            needed = critical_tasks * (machine_count - 1 + assignment.size - critical_tasks)
            if self.evaluated_neighbors + needed > self._evaluation_limit:
                return "evaluation_limit"
        return None

    def record_batch(self, critical, destination, source_tasks, destination_tasks):
        """Count every scored Move and Swap, including candidates masked by Tabu."""
        if self.measurement is not None and self.measurement._track_signatures:
            self.measurement._record_batch(critical, destination, source_tasks, destination_tasks)
        self.evaluated_neighbors += source_tasks.size * (1 + destination_tasks.size)
        if self.measurement is not None:
            self.measurement.evaluated_neighbors = self.evaluated_neighbors

    def record_tabu(self, tabu, aspiration):
        """Distinguish rejected candidates from forbidden ones admitted by aspiration."""
        if self.measurement is not None:
            forbidden = int(np.count_nonzero(tabu))
            if forbidden:
                admitted = int(np.count_nonzero(tabu & aspiration))
                self.measurement.tabu_rejections += forbidden - admitted
                self.measurement.aspiration_activations += admitted

    def reject_sweep(self, sweep, reason):
        """Record a terminal attempted sweep that applied no candidate."""
        if self.measurement is not None:
            elapsed = self.elapsed()
            self.measurement.sweeps.append(
                SweepMeasurement(sweep, elapsed, self.evaluated_neighbors, False, reason)
            )

    def accept(self, sweep, critical, neighbor, current, best, reason=None, elapsed=None):
        """Record the accepted state and the completed sweep at the same checkpoint."""
        if self.measurement is not None:
            if elapsed is None:
                elapsed = self.elapsed()
            checkpoint = SearchCheckpoint(sweep, elapsed, self.evaluated_neighbors, current, best)
            self.measurement._accept(checkpoint, critical, neighbor)
            self.measurement.sweeps.append(
                SweepMeasurement(sweep, elapsed, self.evaluated_neighbors, True, reason)
            )

    def finish(self):
        """Permit the packed signature buffer to be released after its lazy count."""
        if self.measurement is not None:
            self.measurement._finished = True


def make_search_control(measurement, time_limit_seconds, evaluation_limit, clock, start,
                        assignment, machine_count, makespan):
    """Skip instrumentation entirely when no optional search feature was requested."""
    if measurement is None and time_limit_seconds is None and evaluation_limit is None:
        return None
    return SearchControl(
        measurement, time_limit_seconds, evaluation_limit, clock, start,
        assignment, machine_count, makespan,
    )
