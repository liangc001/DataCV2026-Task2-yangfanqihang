from __future__ import annotations

from .framework_color_gi import FrameworkColorGISolversMixin
from .framework_count import FrameworkCountSolversMixin
from .framework_numeric import FrameworkNumericSolversMixin


class FrameworkSolversMixin(
    FrameworkNumericSolversMixin,
    FrameworkColorGISolversMixin,
    FrameworkCountSolversMixin,
):
    """Combined specialized solver mixins."""

    pass
