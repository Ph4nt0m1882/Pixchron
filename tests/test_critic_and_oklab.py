"""Unit tests for OKLab color distance, alpha=0 edge cases, and Stage 0 v3 nibble critic."""

from __future__ import annotations

import pytest
import torch

from pixchron.critics import (
    BaseCritic,
    DeterministicStage0Critic,
    GemmaVLMCritic,
    recommended_palette_range,
    rgb_to_oklab,
    rgba_oklab_distance,
)
from pixchron.curriculum import CanvasTask
from pixchron.rasterizer import rasterize_batch
from pixchron.tokenizer import DEFAULT_VOCAB
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    LAYER_TOKEN,
    MODE_NORMAL_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
)


def _flat_seq(
    w: int,
    h: int,
    rgba: tuple[int, int, int, int] | None,
    layers: int = 1,
) -> list[int]:
    v = DEFAULT_VOCAB
    seq = [v.tid(CANVAS_TOKEN), v.val_id(w), v.val_id(h), v.tid(PALETTE_TOKEN)]
    slot = 0
    if rgba is not None:
        seq.extend(v.rgba_to_hex_ids(rgba))
        slot = 1
    seq.append(v.tid(END_PALETTE_TOKEN))
    for _ in range(layers):
        seq.extend(
            [
                v.tid(LAYER_TOKEN),
                v.tid(MODE_NORMAL_TOKEN),
                v.tid(QUAD_FULL_TOKEN),
                v.solid_id(slot),
                v.tid(END_QUAD_TOKEN),
                v.tid(END_LAYER_TOKEN),
            ]
        )
    seq.append(v.tid(END_IMAGE_TOKEN))
    return seq


def test_oklab_reference_values() -> None:
    srgb = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    lab = rgb_to_oklab(srgb)
    expected = torch.tensor(
        [
            [0.0000, 0.0000, 0.0000],
            [1.0000, 0.0000, 0.0000],
            [0.627955, 0.224863, 0.125846],
            [0.866440, -0.233887, 0.179498],
            [0.452014, -0.032457, -0.311528],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(lab, expected, atol=1e-4)


def test_oklab_alpha_zero_ignores_rgb_completely() -> None:
    a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    b = torch.tensor([0.0, 1.0, 1.0, 0.0])
    assert rgba_oklab_distance(a, b).item() == pytest.approx(0.0, abs=1e-7)

    opaque = torch.tensor([1.0, 0.0, 0.0, 1.0])
    assert rgba_oklab_distance(a, opaque).item() == pytest.approx(1.0, abs=1e-6)
    assert rgba_oklab_distance(opaque, b).item() == pytest.approx(1.0, abs=1e-6)

    red = torch.tensor([0.9, 0.1, 0.1, 1.0])
    orange = torch.tensor([0.95, 0.4, 0.1, 1.0])
    blue = torch.tensor([0.1, 0.2, 0.9, 1.0])
    assert rgba_oklab_distance(red, orange) < rgba_oklab_distance(red, blue)


def test_stage0_critic_penalizes_second_layer_and_rewards_exact_match() -> None:
    critic = DeterministicStage0Critic()
    task = CanvasTask(
        prompt="Generate a 16x16 #4A7C59 background",
        target_width=16,
        target_height=16,
        target_rgba=(74, 124, 89, 255),
        category="hex",
    )

    seq_1layer = _flat_seq(16, 16, (74, 124, 89, 255), layers=1)
    seq_2layer = _flat_seq(16, 16, (74, 124, 89, 255), layers=2)
    seq_wrong_dim = _flat_seq(8, 16, (74, 124, 89, 255), layers=1)

    batch = rasterize_batch([seq_1layer, seq_2layer, seq_wrong_dim], max_layers=4)
    out = critic.evaluate(batch, [task, task, task])

    assert out.components["success"].tolist() == [1.0, 0.0, 0.0]
    assert out.components["rgba_hi_exact"][0].item() == pytest.approx(1.0)
    assert out.components["rgba_lo_exact"][0].item() == pytest.approx(1.0)
    assert out.rewards[0] > out.rewards[1] + 1.0
    assert out.rewards[0] > out.rewards[2]
    assert out.components["layer_penalty"][0].item() == pytest.approx(0.0)
    assert out.components["layer_penalty"][1].item() < -0.5


def test_stage0_critic_transparent_canvas_exact_match() -> None:
    critic = DeterministicStage0Critic()
    task = CanvasTask(
        prompt="Generate a 12x8 blank transparent canvas",
        target_width=12,
        target_height=8,
        target_rgba=(0, 0, 0, 0),
        category="transparent",
    )
    seq_ok = _flat_seq(12, 8, None, layers=1)
    seq_opaque = _flat_seq(12, 8, (0, 0, 0, 255), layers=1)

    batch = rasterize_batch([seq_ok, seq_opaque], max_layers=4)
    out = critic.evaluate(batch, [task, task])

    assert out.components["success"].tolist() == [1.0, 0.0]
    assert out.components["oklab_score"][0].item() == pytest.approx(1.0, abs=1e-6)
    assert out.rewards[0] > out.rewards[1]


def test_recommended_palette_range_heuristic() -> None:
    assert recommended_palette_range(32, 32) == (8, 16)
    assert recommended_palette_range(64, 64) == (16, 32)
    assert recommended_palette_range(256, 256) == (64, 128)


def test_gemma_vlm_stub_conforms_to_base_critic() -> None:
    stub = GemmaVLMCritic()
    assert isinstance(stub, BaseCritic)
    batch = rasterize_batch([_flat_seq(4, 4, None, layers=1)], max_layers=4)
    with pytest.raises(NotImplementedError):
        stub.evaluate(batch, [])
