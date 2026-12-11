"""GPU-vectorized deterministic mathematical critic (OKLab, hex-nibble slots, alpha=0, layers)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from pixchron.critics.base import BaseCritic, CriticOutput
from pixchron.curriculum.stage0_canvas import CanvasTask
from pixchron.rasterizer.renderer import RasterizedBatch


def recommended_palette_range(width: int, height: int) -> tuple[int, int]:
    """Pixel-art palette size guideline: [floor(sqrt(W*H)/4), floor(sqrt(W*H)/2)]."""
    root = math.sqrt(max(1, width * height))
    lo = max(1, int(root) // 4)
    hi = max(lo, int(root) // 2)
    return lo, hi


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB in [0, 1] to linear RGB (vectorized, exact IEC 61966-2-1 transfer)."""
    return torch.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055).clamp(min=0.0) ** 2.4,
    )


def rgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor in [0, 1] with channel dim=-1 (shape (..., 3)) to OKLab (..., 3)."""
    lin = srgb_to_linear(rgb.clamp(0.0, 1.0))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l_cone = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).clamp(min=0.0)
    m_cone = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).clamp(min=0.0)
    s_cone = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).clamp(min=0.0)

    l_cbrt = torch.pow(l_cone, 1.0 / 3.0)
    m_cbrt = torch.pow(m_cone, 1.0 / 3.0)
    s_cbrt = torch.pow(s_cone, 1.0 / 3.0)

    L = 0.2104542553 * l_cbrt + 0.7936177850 * m_cbrt - 0.0040720468 * s_cbrt
    a = 1.9779984951 * l_cbrt - 2.4285922050 * m_cbrt + 0.4505937099 * s_cbrt
    b_ok = 0.0259040371 * l_cbrt + 0.7827717662 * m_cbrt - 0.8086757660 * s_cbrt
    return torch.stack((L, a, b_ok), dim=-1)


def rgba_oklab_distance(pred_rgba: torch.Tensor, target_rgba: torch.Tensor) -> torch.Tensor:
    """Compute alpha-aware perceptual OKLab distance between RGBA tensors in [0, 1]."""
    pred_rgb = pred_rgba[..., :3]
    pred_a = pred_rgba[..., 3]
    tgt_rgb = target_rgba[..., :3]
    tgt_a = target_rgba[..., 3]

    alpha_dist = (pred_a - tgt_a).abs()
    shared_alpha = torch.minimum(pred_a, tgt_a)

    pred_lab = rgb_to_oklab(pred_rgb)
    tgt_lab = rgb_to_oklab(tgt_rgb)
    lab_dist = torch.linalg.vector_norm(pred_lab - tgt_lab, dim=-1)

    return alpha_dist + shared_alpha * lab_dist


@dataclass
class DeterministicStage0Config:
    """Reward weights and tolerances for Stage 0 deterministic evaluation."""

    color_weight: float = 1.0
    color_sharpness: float = 4.0
    dim_weight: float = 0.75
    dim_sharpness: float = 4.0
    exact_match_bonus: float = 0.50
    extra_layer_penalty: float = 0.75
    extra_palette_penalty: float = 0.05
    invalid_penalty: float = -2.0
    color_match_tolerance: float = 0.03


class DeterministicStage0Critic(BaseCritic):
    """GPU-vectorized deterministic critic for Stage 0 with per-nibble Process-Reward slots."""

    def __init__(self, config: DeterministicStage0Config | None = None) -> None:
        self.config = config or DeterministicStage0Config()

    @torch.no_grad()
    def evaluate(
        self,
        batch: RasterizedBatch,
        tasks: list[CanvasTask],
    ) -> CriticOutput:
        cfg = self.config
        comp = batch.composite_rgba  # (B, 4, MaxH, MaxW) uint8
        dev = comp.device
        bsz, _, max_h, max_w = comp.shape

        if len(tasks) != bsz:
            raise ValueError(f"Batch size mismatch: {bsz} renders vs {len(tasks)} tasks")

        tgt_w = torch.tensor([t.target_width for t in tasks], dtype=torch.long, device=dev)
        tgt_h = torch.tensor([t.target_height for t in tasks], dtype=torch.long, device=dev)
        exp_layers = torch.tensor([t.expected_layers for t in tasks], dtype=torch.long, device=dev)
        tgt_u8 = torch.tensor([t.target_rgba for t in tasks], dtype=torch.long, device=dev)
        tgt_rgba = tgt_u8.to(torch.float32) / 255.0  # (B, 4)

        # 1. Per-pixel OKLab + alpha distance averaged strictly over each render's active W x H box
        pred_rgba = comp.permute(0, 2, 3, 1).to(torch.float32) / 255.0
        pixel_dist = rgba_oklab_distance(pred_rgba, tgt_rgba[:, None, None, :])

        ys = torch.arange(max_h, device=dev)[None, :, None]
        xs = torch.arange(max_w, device=dev)[None, None, :]
        active_mask = (ys < batch.heights[:, None, None]) & (xs < batch.widths[:, None, None])
        active_count = active_mask.sum(dim=(1, 2)).clamp(min=1).to(torch.float32)

        mean_color_dist = (
            (pixel_dist * active_mask.to(torch.float32)).sum(dim=(1, 2)) / active_count
        )
        oklab_score = torch.exp(-cfg.color_sharpness * mean_color_dist)

        # 2. Continuous dimension accuracy score
        w_f = batch.widths.to(torch.float32)
        h_f = batch.heights.to(torch.float32)
        tw_f = tgt_w.to(torch.float32)
        th_f = tgt_h.to(torch.float32)

        w_err = (w_f - tw_f).abs() / torch.maximum(w_f, tw_f).clamp(min=1.0)
        h_err = (h_f - th_f).abs() / torch.maximum(h_f, th_f).clamp(min=1.0)
        dim_err = 0.5 * (w_err + h_err)
        dim_score = torch.exp(-cfg.dim_sharpness * dim_err)

        w_exact_b = batch.widths == tgt_w
        h_exact_b = batch.heights == tgt_h
        dim_exact = w_exact_b & h_exact_b

        # 3. Single-layer discipline & extra-layer penalty
        layer_excess = (batch.num_layers - exp_layers).clamp(min=0).to(torch.float32)
        layer_missing = (exp_layers - batch.num_layers).clamp(min=0).to(torch.float32)
        layer_penalty = -cfg.extra_layer_penalty * (layer_excess + layer_missing)
        layer_exact = batch.num_layers == exp_layers

        # 4. Palette parsimony penalty (0 declared colors for alpha=0, 1 for non-transparent)
        needed_colors = torch.tensor(
            [0 if t.is_transparent else 1 for t in tasks], dtype=torch.long, device=dev
        )
        palette_excess = (batch.num_declared_colors - needed_colors).clamp(min=0).to(torch.float32)
        palette_penalty = -cfg.extra_palette_penalty * palette_excess
        pal_count_exact = batch.num_declared_colors == needed_colors

        # 5. Exact match bonus & graduation success flag
        color_exact = mean_color_dist <= cfg.color_match_tolerance
        success = batch.valid & dim_exact & layer_exact & color_exact
        exact_bonus = torch.where(
            success,
            torch.full((bsz,), cfg.exact_match_bonus, dtype=torch.float32, device=dev),
            torch.zeros(bsz, dtype=torch.float32, device=dev),
        )

        # 6. Process-level per-slot rewards (W, H, and hierarchical coarse->fine RGBA hex nibbles)
        w_slot = torch.exp(-cfg.dim_sharpness * w_err) + 0.6 * w_exact_b.to(torch.float32)
        h_slot = torch.exp(-cfg.dim_sharpness * h_err) + 0.6 * h_exact_b.to(torch.float32)

        has_c1 = batch.num_declared_colors >= 1
        c1_u8_cpu = torch.zeros((bsz, 4), dtype=torch.long)
        for idx, prog in enumerate(batch.programs):
            if prog.valid and len(prog.raw_palette) >= 2:
                r_c1, g_c1, b_c1, a_c1 = prog.raw_palette[1]
                c1_u8_cpu[idx, 0] = r_c1
                c1_u8_cpu[idx, 1] = g_c1
                c1_u8_cpu[idx, 2] = b_c1
                c1_u8_cpu[idx, 3] = a_c1
        c1_u8 = c1_u8_cpu.to(dev, non_blocking=True)

        pred_hi = (c1_u8 >> 4) & 0xF  # (B, 4)
        pred_lo = c1_u8 & 0xF  # (B, 4)
        tgt_hi = (tgt_u8 >> 4) & 0xF  # (B, 4)
        tgt_lo = tgt_u8 & 0xF  # (B, 4)

        hi_exact = (pred_hi == tgt_hi).to(torch.float32)  # (B, 4)
        lo_exact = (pred_lo == tgt_lo).to(torch.float32)  # (B, 4)
        hi_err = (pred_hi - tgt_hi).abs().to(torch.float32) / 15.0
        lo_err = (pred_lo - tgt_lo).abs().to(torch.float32) / 15.0
        full_ch_err = (c1_u8 - tgt_u8).abs().to(torch.float32) / 255.0

        # Coarse high-nibble score + fine low-nibble score gated on matching high nibble
        hi_scores = torch.exp(-4.0 * hi_err) + 0.6 * hi_exact + 0.25 * oklab_score[:, None]
        lo_scores = hi_exact * (torch.exp(-4.0 * lo_err) + 0.6 * lo_exact) + 0.2 * torch.exp(
            -5.0 * full_ch_err
        )

        is_trans = torch.tensor([t.is_transparent for t in tasks], dtype=torch.bool, device=dev)
        has_c1_f = has_c1.to(torch.float32)
        inactive = is_trans | ~has_c1

        pal_open_slot = torch.where(
            is_trans,
            torch.where(has_c1, torch.full_like(has_c1_f, -1.0), torch.full_like(has_c1_f, 1.0)),
            torch.where(has_c1, 0.5 + hi_scores[:, 0], torch.full_like(has_c1_f, -1.0)),
        )
        r_lo_slot = torch.where(inactive, torch.zeros_like(has_c1_f), lo_scores[:, 0])
        g_hi_slot = torch.where(inactive, torch.zeros_like(has_c1_f), hi_scores[:, 1])
        g_lo_slot = torch.where(inactive, torch.zeros_like(has_c1_f), lo_scores[:, 1])
        b_hi_slot = torch.where(inactive, torch.zeros_like(has_c1_f), hi_scores[:, 2])
        b_lo_slot = torch.where(inactive, torch.zeros_like(has_c1_f), lo_scores[:, 2])
        a_hi_slot = torch.where(inactive, torch.zeros_like(has_c1_f), hi_scores[:, 3])
        a_lo_slot = torch.where(inactive, torch.zeros_like(has_c1_f), lo_scores[:, 3])

        pal_close_slot = torch.where(
            batch.num_declared_colors <= needed_colors,
            torch.full_like(has_c1_f, 0.5),
            -0.5 * palette_excess,
        )
        solid_slot = oklab_score + 0.5 * color_exact.to(torch.float32)
        layer_slot = torch.where(layer_exact, torch.full_like(has_c1_f, 0.5), layer_penalty)

        # Diagnostics: per-slot accuracy (transparent counts 1.0 when palette empty)
        rgba_hi_acc = torch.where(
            is_trans,
            (~has_c1).to(torch.float32),
            torch.where(has_c1, hi_exact.mean(dim=-1), torch.zeros_like(has_c1_f)),
        )
        rgba_lo_acc = torch.where(
            is_trans,
            (~has_c1).to(torch.float32),
            torch.where(has_c1, (hi_exact * lo_exact).mean(dim=-1), torch.zeros_like(has_c1_f)),
        )

        # Total scalar reward
        raw_reward = (
            cfg.color_weight * oklab_score
            + cfg.dim_weight * dim_score
            + layer_penalty
            + palette_penalty
            + exact_bonus
        )
        rewards = torch.where(
            batch.valid,
            raw_reward,
            torch.full((bsz,), cfg.invalid_penalty, dtype=torch.float32, device=dev),
        )

        return CriticOutput(
            rewards=rewards,
            components={
                "oklab_score": oklab_score,
                "mean_color_dist": mean_color_dist,
                "dim_score": dim_score,
                "w_exact": w_exact_b.to(torch.float32),
                "h_exact": h_exact_b.to(torch.float32),
                "dim_exact": dim_exact.to(torch.float32),
                "pal_count_exact": pal_count_exact.to(torch.float32),
                "rgba_hi_exact": rgba_hi_acc,
                "rgba_lo_exact": rgba_lo_acc,
                "layer_exact": layer_exact.to(torch.float32),
                "layer_penalty": layer_penalty,
                "palette_penalty": palette_penalty,
                "exact_bonus": exact_bonus,
                "success": success.to(torch.float32),
            },
            slot_rewards={
                "w": w_slot,
                "h": h_slot,
                "pal_open": pal_open_slot,
                "r_lo": r_lo_slot,
                "g_hi": g_hi_slot,
                "g_lo": g_lo_slot,
                "b_hi": b_hi_slot,
                "b_lo": b_lo_slot,
                "a_hi": a_hi_slot,
                "a_lo": a_lo_slot,
                "pal_close": pal_close_slot,
                "solid": solid_slot,
                "layer": layer_slot,
            },
        )
