"""Abstract critic interface shared by deterministic, geometric, and VLM critics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from pixchron.rasterizer.renderer import RasterizedBatch
from pixchron.tokenizer.grammar import PixchronVocab

if TYPE_CHECKING:
    from pixchron.model.generator import RolloutBatch


@dataclass
class CriticOutput:
    """Structured reward output returned by any Pixchron critic."""

    rewards: torch.Tensor  # (B,) float32 scalar reward per rollout
    components: dict[str, torch.Tensor] = field(default_factory=dict)
    slot_rewards: dict[str, torch.Tensor] | None = None
    aux: dict[str, Any] = field(default_factory=dict)


class BaseCritic(ABC):
    """Common interface allowing deterministic and VLM critics to swap seamlessly."""

    @abstractmethod
    def evaluate(
        self,
        batch: RasterizedBatch,
        tasks: list[Any],
    ) -> CriticOutput:
        """Score a GPU-rasterized batch against its corresponding task specs."""

    def compute_token_advantages(
        self,
        rollout: RolloutBatch,
        batch: RasterizedBatch,
        critic_out: CriticOutput,
        tasks: list[Any],
        group_size: int,
        vocab: PixchronVocab,
        *,
        global_weight: float = 0.25,
        eps: float = 1e-6,
    ) -> torch.Tensor | None:
        """Optional critic-specific per-token Process-Reward advantage tensor `(B, L_gen)`.

        Returning `None` delegates to `GRPOTrainer`'s standard `slot_rewards` or group-scalar path.
        """
        return None
