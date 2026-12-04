"""Support the original experiment command and helper imports."""

from loader import load_hcsp_instance
from main import PROJECT_DIR, main
from visualization import (
    HYBRID_COLOR,
    MIN_MIN_COLOR,
    REFERENCE_MAKESPAN,
    export_results,
    plot_results,
    write_csv,
)


__all__ = [
    "PROJECT_DIR",
    "REFERENCE_MAKESPAN",
    "MIN_MIN_COLOR",
    "HYBRID_COLOR",
    "load_hcsp_instance",
    "write_csv",
    "export_results",
    "plot_results",
    "main",
]


if __name__ == "__main__":
    main(default_search="local")
