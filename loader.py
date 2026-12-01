"""Load the original HCSP file and validate ETC matrices."""

from pathlib import Path

import numpy as np


def validate_etc(etc):
    """Return a float ETC matrix with at least one task and one machine."""
    matrix = np.asarray(etc, dtype=float)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("ETC must be a nonempty task-by-machine matrix.")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("ETC entries must be finite and nonnegative.")
    return matrix


def load_hcsp_instance(path):
    """Read the HCSP header and its task-major sequence of ETC values."""
    with Path(path).open(encoding="ascii") as source:
        try:
            task_count, machine_count, _ = map(int, source.readline().split())
        except ValueError as error:
            raise ValueError("HCSP header must contain three integers.") from error
        if task_count <= 0 or machine_count <= 0:
            raise ValueError("HCSP task and machine counts must be positive.")
        entries = np.loadtxt(source, dtype=float, ndmin=2)

    if entries.shape != (task_count * machine_count, 1):
        raise ValueError("Expected one ETC value per line and one value per task-machine pair.")
    return validate_etc(entries.reshape(task_count, machine_count))
