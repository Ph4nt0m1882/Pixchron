"""Abstract critic interface shared by deterministic and VLM critics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch

from pixchron.rasterizer.renderer import RasterizedBatch


@dataclass
class CriticOutput:
    """Structured reward output returned by any Pixchron critic."""

    rewards: torch.Tensor  # (B,) float32 scalar reward per rollout
    components: dict[str, torch.Tensor] = field(default_factory=dict)
    # Optional semantic-slot reward breakdown for Process-Reward GRPO credit assignment:
    # maps slot name (e.g. "w", "h", "r", "g", "b", "a", "pal_open", "solid", "layer") -> (B,)
    slot_rewards: dict[str, torch.Tensor] | None = None


class BaseCritic(ABC):
    """Common interface allowing deterministic and VLM critics to swap seamlessly."""

    @abstractmethod
    def evaluate(
        self,
        batch: RasterizedBatch,
        tasks: list[Any],
    ) -> CriticOutput:
        """Score a GPU-rasterized batch against its corresponding task specs."""
