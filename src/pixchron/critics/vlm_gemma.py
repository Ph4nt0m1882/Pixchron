"""Interface stub for the Stage 2+ multimodal semantic critic (gemma-4-26B-A4B).

Intentionally unimplemented during Stage 0–1; adheres strictly to `BaseCritic` so plugging
in a micro-batched vLLM/SGLang client at Stage 2 requires zero refactoring of the RL loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pixchron.critics.base import BaseCritic, CriticOutput
from pixchron.rasterizer.renderer import RasterizedBatch


@dataclass(frozen=True)
class GemmaVLMConfig:
    """Configuration for micro-batched Gemma 4 VLM critic inference."""

    endpoint_url: str = "http://127.0.0.1:8000/v1/chat/completions"
    model_name: str = "gemma-4-26B-A4B"
    micro_batch_size: int = 8
    contact_sheet_scale: int = 8  # Must be integer aligned to ViT patch size (8 or 16)
    disable_thinking: bool = True
    timeout_seconds: float = 30.0


class GemmaVLMCritic(BaseCritic):
    """Asynchronous micro-batched VLM critic stub (enabled from Stage 2 onward)."""

    def __init__(self, config: GemmaVLMConfig | None = None) -> None:
        self.config = config or GemmaVLMConfig()

    def evaluate(
        self,
        batch: RasterizedBatch,
        tasks: list[Any],
    ) -> CriticOutput:
        raise NotImplementedError(
            "GemmaVLMCritic is a Stage 2+ interface stub. "
            "Use DeterministicStage0Critic during Stage 0 validation."
        )
