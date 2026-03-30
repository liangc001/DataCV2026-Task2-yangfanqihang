from __future__ import annotations

from .framework_base import FrameworkBase
from .framework_pipeline import FrameworkPipelineMixin
from .framework_solvers import FrameworkSolversMixin


class IllusionBusterFramework(FrameworkPipelineMixin, FrameworkSolversMixin, FrameworkBase):
    """Four-phase inference-only framework for illusion QA."""

    pass
