from __future__ import annotations

from .framework_count_helpers import FrameworkCountHelperMixin
from .framework_count_solver import FrameworkCountSolverMixin


class FrameworkCountSolversMixin(
    FrameworkCountSolverMixin,
    FrameworkCountHelperMixin,
):
    """Combined count-related solver mixins."""

    pass
