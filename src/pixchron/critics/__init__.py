"""Critic interfaces and implementations (Stage 0, Stage 1A Geometric, and Stage 2 VLM stub)."""

from pixchron.critics.base import BaseCritic, CriticOutput
from pixchron.critics.deterministic import (
    DeterministicStage0Config,
    DeterministicStage0Critic,
    recommended_palette_range,
    rgb_to_oklab,
    rgba_oklab_distance,
    srgb_to_linear,
)
from pixchron.critics.geometric import DeterministicStage1ACritic, GeometricStage1AConfig
from pixchron.critics.vlm_gemma import GemmaVLMConfig, GemmaVLMCritic

__all__ = [
    "BaseCritic",
    "CriticOutput",
    "DeterministicStage0Config",
    "DeterministicStage0Critic",
    "DeterministicStage1ACritic",
    "GemmaVLMConfig",
    "GemmaVLMCritic",
    "GeometricStage1AConfig",
    "recommended_palette_range",
    "rgb_to_oklab",
    "rgba_oklab_distance",
    "srgb_to_linear",
]
