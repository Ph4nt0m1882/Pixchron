"""Procedural curriculum generators."""

from pixchron.curriculum.stage0_canvas import (
    CATEGORIES,
    NAMED_COLORS,
    OOD_ALIAS_IDENTIFIERS,
    CanvasTask,
    Stage0CanvasCurriculum,
    build_fixed_eval_suite,
    build_ood_eval_suite,
    build_showcase_tasks,
    synthesize_stage0_program,
    trace_program_fsm_masks,
)

__all__ = [
    "CATEGORIES",
    "CanvasTask",
    "NAMED_COLORS",
    "OOD_ALIAS_IDENTIFIERS",
    "Stage0CanvasCurriculum",
    "build_fixed_eval_suite",
    "build_ood_eval_suite",
    "build_showcase_tasks",
    "synthesize_stage0_program",
    "trace_program_fsm_masks",
]
