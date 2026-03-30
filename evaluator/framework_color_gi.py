from __future__ import annotations

from .framework_color_solver import FrameworkColorSolverMixin
from .framework_gi_solver import FrameworkGISolverMixin


class FrameworkColorGISolversMixin(
    FrameworkGISolverMixin,
    FrameworkColorSolverMixin,
):
    """Combined color and GI solver mixins."""

    pass
