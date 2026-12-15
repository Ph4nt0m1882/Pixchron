"""Stage 1A GPU-vectorized geometric critic: multi-layer IoU, OKLab, hygiene & quadrant PRM."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from pixchron.critics.base import BaseCritic, CriticOutput
from pixchron.critics.deterministic import rgb_to_oklab, rgba_oklab_distance
from pixchron.curriculum.stage1a_shapes import ShapeTask, render_target_shape_mask
from pixchron.rasterizer.renderer import QuadOp, RasterizedBatch
from pixchron.tokenizer.grammar import (
    DITHER_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    LAYER_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    SPLIT_TOKEN,
    PixchronVocab,
    next_pow2,
)

if TYPE_CHECKING:
    from pixchron.model.generator import RolloutBatch


def _group_norm(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    grouped = rewards.view(-1, group_size)
    if valid_mask is None:
        mean = grouped.mean(dim=-1, keepdim=True)
        std = grouped.std(dim=-1, unbiased=False, keepdim=True)
        return ((grouped - mean) / (std + eps)).reshape(-1)
    m = valid_mask.view(-1, group_size).to(grouped.dtype)
    cnt = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (grouped * m).sum(dim=-1, keepdim=True) / cnt
    std = torch.sqrt((((grouped - mean) ** 2) * m).sum(dim=-1, keepdim=True) / cnt)
    return torch.where(m > 0.5, (grouped - mean) / (std + eps), torch.zeros_like(grouped)).reshape(
        -1
    )


@dataclass
class GeometricStage1AConfig:
    """Reward weights and thresholds for Stage 1A Freehand Geometric Shapes."""

    iou_weight: float = 1.40
    centroid_weight: float = 0.25
    fg_color_weight: float = 0.95
    bg_color_weight: float = 0.80
    dim_weight: float = 0.50
    dim_sharpness: float = 4.0
    color_sharpness: float = 4.0
    hygiene_weight: float = 0.35
    split_tax_per_excess: float = 0.0015
    split_free_budget: int = 48
    extra_layer_penalty: float = 0.75
    extra_palette_penalty: float = 0.05
    exact_match_bonus: float = 0.50
    invalid_penalty: float = -2.0
    iou_success_threshold: float = 0.78
    color_match_tolerance: float = 0.045
    named_color_tolerance: float = 0.092
    chameleon_penalty_weight: float = 0.45
    min_bg_fg_contrast: float = 0.20


def _nibble_scores_for_slot(
    pred_u8: torch.Tensor,
    tgt_u8: torch.Tensor,
    oklab_ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(hi_scores, lo_scores)` each `(B, 4)` for an RGBA uint8 prediction vs target."""
    pred_hi = (pred_u8 >> 4) & 0xF
    pred_lo = pred_u8 & 0xF
    tgt_hi = (tgt_u8 >> 4) & 0xF
    tgt_lo = tgt_u8 & 0xF

    hi_exact = (pred_hi == tgt_hi).to(torch.float32)
    lo_exact = (pred_lo == tgt_lo).to(torch.float32)
    hi_err = (pred_hi - tgt_hi).abs().to(torch.float32) / 15.0
    lo_err = (pred_lo - tgt_lo).abs().to(torch.float32) / 15.0
    full_err = (pred_u8 - tgt_u8).abs().to(torch.float32) / 255.0

    hi_s = torch.exp(-4.0 * hi_err) + 0.6 * hi_exact + 0.25 * oklab_ref[:, None]
    lo_s = hi_exact * (torch.exp(-4.0 * lo_err) + 0.6 * lo_exact) + 0.2 * torch.exp(
        -5.0 * full_err
    )
    return hi_s, lo_s


class DeterministicStage1ACritic(BaseCritic):
    """GPU-vectorized geometric critic with per-quadrant BFS Process-Reward credit assignment."""

    def __init__(self, config: GeometricStage1AConfig | None = None) -> None:
        self.config = config or GeometricStage1AConfig()
        kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32)
        kernel[0, 0, 1, 1] = 0.0
        self._nbr_kernel = kernel

    @torch.no_grad()
    def evaluate(
        self,
        batch: RasterizedBatch,
        tasks: list[ShapeTask],
    ) -> CriticOutput:
        cfg = self.config
        dev = batch.composite_rgba.device
        bsz, max_l, _, max_h, max_w = batch.layers_rgba.shape

        if len(tasks) != bsz:
            raise ValueError(f"Batch size mismatch: {bsz} renders vs {len(tasks)} tasks")

        # 1. Dimension evaluation (constrained on Rungs 0/2/3, logical [12, 32] range on Rung 1)
        has_fixed_dim = torch.tensor(
            [t.target_width is not None for t in tasks], dtype=torch.bool, device=dev
        )
        tgt_w = torch.tensor(
            [t.target_width if t.target_width is not None else 20 for t in tasks],
            dtype=torch.long,
            device=dev,
        )
        tgt_h = torch.tensor(
            [t.target_height if t.target_height is not None else 20 for t in tasks],
            dtype=torch.long,
            device=dev,
        )

        w_f = batch.widths.to(torch.float32)
        h_f = batch.heights.to(torch.float32)
        tw_f = tgt_w.to(torch.float32)
        th_f = tgt_h.to(torch.float32)

        fixed_w_err = (w_f - tw_f).abs() / torch.maximum(w_f, tw_f).clamp(min=1.0)
        fixed_h_err = (h_f - th_f).abs() / torch.maximum(h_f, th_f).clamp(min=1.0)

        # Free-size Rung 1: reward logical [12, 32] size + balanced aspect ratio
        free_w_err = torch.where(
            w_f < 12.0,
            (12.0 - w_f) / 12.0,
            torch.where(w_f > 32.0, (w_f - 32.0) / 32.0, torch.zeros_like(w_f)),
        )
        free_h_err = torch.where(
            h_f < 12.0,
            (12.0 - h_f) / 12.0,
            torch.where(h_f > 32.0, (h_f - 32.0) / 32.0, torch.zeros_like(h_f)),
        )
        aspect = torch.minimum(w_f, h_f) / torch.maximum(w_f, h_f).clamp(min=1.0)
        aspect_pen = (0.75 - aspect).clamp(min=0.0)

        w_err = torch.where(has_fixed_dim, fixed_w_err, free_w_err + 0.5 * aspect_pen)
        h_err = torch.where(has_fixed_dim, fixed_h_err, free_h_err + 0.5 * aspect_pen)
        dim_score = torch.exp(-cfg.dim_sharpness * 0.5 * (w_err + h_err))

        free_dim_ok = (
            (batch.widths >= 12)
            & (batch.widths <= 32)
            & (batch.heights >= 12)
            & (batch.heights <= 32)
            & (aspect >= 0.65)
        )
        w_ok = torch.where(has_fixed_dim, batch.widths == tgt_w, free_dim_ok)
        h_ok = torch.where(has_fixed_dim, batch.heights == tgt_h, free_dim_ok)
        dim_exact = w_ok & h_ok

        # 2. Layer discipline & palette parsimony
        exp_layers = torch.tensor([t.expected_layers for t in tasks], dtype=torch.long, device=dev)
        layer_diff = (batch.num_layers - exp_layers).abs().to(torch.float32)
        layer_penalty = -cfg.extra_layer_penalty * layer_diff
        layer_exact = batch.num_layers == exp_layers

        needed_colors = torch.tensor(
            [
                0
                if t.is_transparent_canvas
                else (2 if (t.has_shape and t.bg_rgba is not None) else 1)
                for t in tasks
            ],
            dtype=torch.long,
            device=dev,
        )
        pal_excess = (batch.num_declared_colors - needed_colors).clamp(min=0).to(torch.float32)
        palette_penalty = -cfg.extra_palette_penalty * pal_excess

        # 3. Build exact target masks on `(eval_h, eval_w)`
        eval_w_cpu = [
            t.target_width if t.target_width is not None else max(4, int(batch.widths[i].item()))
            for i, t in enumerate(tasks)
        ]
        eval_h_cpu = [
            t.target_height if t.target_height is not None else max(4, int(batch.heights[i].item()))
            for i, t in enumerate(tasks)
        ]
        box_h = max(max_h, max(eval_h_cpu, default=1))
        box_w = max(max_w, max(eval_w_cpu, default=1))

        tgt_masks_cpu = torch.zeros((bsz, box_h, box_w), dtype=torch.bool)
        for i, t in enumerate(tasks):
            if t.has_shape:
                m = render_target_shape_mask(t, eval_w_cpu[i], eval_h_cpu[i], device="cpu")
                tgt_masks_cpu[i, : eval_h_cpu[i], : eval_w_cpu[i]] = m
        tgt_masks = tgt_masks_cpu.to(dev, non_blocking=True)

        # Pad rendered layers to `(box_h, box_w)` if target exceeded predicted canvas
        layers_pad = torch.zeros((bsz, max_l, 4, box_h, box_w), dtype=torch.uint8, device=dev)
        layers_pad[:, :, :, :max_h, :max_w] = batch.layers_rgba
        comp_pad = torch.zeros((bsz, 4, box_h, box_w), dtype=torch.uint8, device=dev)
        comp_pad[:, :, :max_h, :max_w] = batch.composite_rgba

        ys = torch.arange(box_h, device=dev)[None, :, None]
        xs = torch.arange(box_w, device=dev)[None, None, :]
        pred_active = (ys < batch.heights[:, None, None]) & (xs < batch.widths[:, None, None])
        pred_count = pred_active.sum(dim=(1, 2)).clamp(min=1).to(torch.float32)

        has_shape_t = torch.tensor([t.has_shape for t in tasks], dtype=torch.bool, device=dev)
        has_bg_t = torch.tensor(
            [t.bg_rgba is not None and t.bg_rgba[3] > 0 for t in tasks],
            dtype=torch.bool,
            device=dev,
        )
        has_fixed_fg = torch.tensor(
            [t.fg_rgba is not None for t in tasks], dtype=torch.bool, device=dev
        )
        bg_u8 = torch.tensor(
            [t.bg_rgba if t.bg_rgba is not None else (0, 0, 0, 0) for t in tasks],
            dtype=torch.long,
            device=dev,
        )
        fg_u8 = torch.tensor(
            [t.fg_rgba if t.fg_rgba is not None else (220, 38, 38, 255) for t in tasks],
            dtype=torch.long,
            device=dev,
        )
        bg_f = bg_u8.to(torch.float32) / 255.0
        fg_f = fg_u8.to(torch.float32) / 255.0

        bg_tol = torch.tensor(
            [
                cfg.named_color_tolerance if t.bg_is_named else cfg.color_match_tolerance
                for t in tasks
            ],
            dtype=torch.float32,
            device=dev,
        )
        fg_tol = torch.tensor(
            [
                cfg.named_color_tolerance if t.fg_is_named else cfg.color_match_tolerance
                for t in tasks
            ],
            dtype=torch.float32,
            device=dev,
        )

        # 4. Background / Stage 0 Replay evaluation (Layer 0 must cover full canvas without holes!)
        layer0_rgba = layers_pad[:, 0].permute(0, 2, 3, 1).to(torch.float32) / 255.0
        comp_rgba = comp_pad.permute(0, 2, 3, 1).to(torch.float32) / 255.0
        bg_src = torch.where(has_shape_t[:, None, None, None], layer0_rgba, comp_rgba)
        bg_dist_map = rgba_oklab_distance(bg_src, bg_f[:, None, None, :])
        mean_bg_dist = (bg_dist_map * pred_active.to(torch.float32)).sum(dim=(1, 2)) / pred_count
        bg_score_raw = torch.exp(-cfg.color_sharpness * mean_bg_dist)
        # On 1-layer shape tasks (transparent background), background cleanliness is captured by IoU
        bg_score = torch.where(has_shape_t & ~has_bg_t, torch.ones_like(bg_score_raw), bg_score_raw)
        bg_exact = torch.where(
            has_shape_t & ~has_bg_t,
            torch.ones_like(has_shape_t),
            mean_bg_dist <= bg_tol,
        )

        # 5. Shape layer extraction (`Layer 0` if 1-layer shape, `Layer 1` if 2-layer shape)
        shape_layer_idx = torch.where(
            has_bg_t,
            torch.ones(bsz, dtype=torch.long, device=dev),
            torch.zeros(bsz, dtype=torch.long, device=dev),
        )
        has_req_shape_layer = batch.num_layers > shape_layer_idx
        gather_l = shape_layer_idx.clamp(max=max(0, max_l - 1))[:, None, None, None, None].expand(
            bsz, 1, 4, box_h, box_w
        )
        shape_layer_u8 = layers_pad.gather(1, gather_l).squeeze(1)  # (B, 4, box_h, box_w)
        shape_layer_f = shape_layer_u8.permute(0, 2, 3, 1).to(torch.float32) / 255.0

        pred_mask = (shape_layer_u8[:, 3] > 127) & pred_active & has_req_shape_layer[:, None, None]

        # Exact IoU + smooth centroid guide
        inter = (pred_mask & tgt_masks).sum(dim=(1, 2)).to(torch.float32)
        union = (pred_mask | tgt_masks).sum(dim=(1, 2)).clamp(min=1).to(torch.float32)
        iou = torch.where(has_shape_t, inter / union, torch.ones_like(inter))

        pred_mass = pred_mask.sum(dim=(1, 2)).to(torch.float32)
        tgt_mass = tgt_masks.sum(dim=(1, 2)).clamp(min=1).to(torch.float32)
        norm_y = ys.to(torch.float32) / th_f[:, None, None].clamp(min=1.0)
        norm_x = xs.to(torch.float32) / tw_f[:, None, None].clamp(min=1.0)
        p_cx = (pred_mask.to(torch.float32) * norm_x).sum(dim=(1, 2)) / pred_mass.clamp(min=1.0)
        p_cy = (pred_mask.to(torch.float32) * norm_y).sum(dim=(1, 2)) / pred_mass.clamp(min=1.0)
        t_cx = (tgt_masks.to(torch.float32) * norm_x).sum(dim=(1, 2)) / tgt_mass
        t_cy = (tgt_masks.to(torch.float32) * norm_y).sum(dim=(1, 2)) / tgt_mass
        c_dist = torch.hypot(p_cx - t_cx, p_cy - t_cy)
        centroid_score = torch.where(
            ~has_shape_t,
            torch.ones_like(iou),
            torch.where(pred_mass > 0.5, torch.exp(-3.0 * c_dist), torch.zeros_like(iou)),
        )

        # 6. Foreground color evaluation on lit shape pixels
        fg_dist_map = rgba_oklab_distance(shape_layer_f, fg_f[:, None, None, :])
        mean_fg_dist = (fg_dist_map * pred_mask.to(torch.float32)).sum(
            dim=(1, 2)
        ) / pred_mass.clamp(min=1.0)

        # Compute actual predicted fg vs bg contrast (also blocks C2 chameleon copy of C1 bg!)
        mean_fg_rgba = (
            shape_layer_f * pred_mask[:, :, :, None].to(torch.float32)
        ).sum(dim=(1, 2)) / pred_mass[:, None].clamp(min=1.0)
        mean_fg_lab = rgb_to_oklab(mean_fg_rgba[:, :3])
        bg_lab = rgb_to_oklab(bg_f[:, :3])
        bg_contrast = torch.linalg.vector_norm(mean_fg_lab - bg_lab, dim=-1)
        contrast_score = torch.where(
            has_bg_t,
            (bg_contrast / cfg.min_bg_fg_contrast).clamp(0.0, 1.0),
            torch.ones_like(iou),
        )
        fixed_contrast_gate = torch.where(
            has_bg_t,
            (bg_contrast / 0.12).clamp(0.0, 1.0),
            torch.ones_like(iou),
        )
        fixed_fg_score = torch.where(
            pred_mass > 0.5,
            torch.exp(-cfg.color_sharpness * mean_fg_dist) * fixed_contrast_gate,
            torch.zeros_like(iou),
        )
        fixed_fg_ok = (
            (pred_mass > 0.5)
            & (mean_fg_dist <= fg_tol)
            & (~has_bg_t | (bg_contrast >= 0.08))
        )
        chameleon_penalty = torch.where(
            has_shape_t & has_bg_t & has_fixed_fg & (pred_mass > 0.5) & (bg_contrast < 0.08),
            torch.full_like(iou, -cfg.chameleon_penalty_weight),
            torch.zeros_like(iou),
        )

        # Unconstrained fg color (Rungs 1 & 2): require high opacity, uniformity & bg contrast
        opacity_score = mean_fg_rgba[:, 3].clamp(0.0, 1.0)
        free_fg_score = torch.where(
            pred_mass > 0.5,
            opacity_score * contrast_score,
            torch.zeros_like(iou),
        )
        free_fg_ok = (
            (pred_mass > 0.5)
            & (opacity_score >= 0.94)
            & (~has_bg_t | (bg_contrast >= cfg.min_bg_fg_contrast))
        )

        fg_score = torch.where(
            ~has_shape_t,
            torch.ones_like(iou),
            torch.where(has_fixed_fg, fixed_fg_score, free_fg_score),
        )
        fg_exact = torch.where(
            ~has_shape_t,
            torch.ones_like(has_shape_t),
            torch.where(has_fixed_fg, fixed_fg_ok, free_fg_ok),
        )

        # 7. Vectorized pixel-art contour hygiene (orphan specks & 1px pinholes via 3x3 conv)
        nbr_k = self._nbr_kernel.to(dev)
        m_f = pred_mask[:, None, :, :].to(torch.float32)
        nbrs = F.conv2d(m_f, nbr_k, padding=1).squeeze(1)
        orphans = pred_mask & (nbrs < 0.5)
        pinholes = (~pred_mask) & pred_active & (nbrs > 7.5)
        bad_px = (orphans | pinholes).sum(dim=(1, 2)).to(torch.float32)
        bad_ratio = (bad_px / pred_mass.clamp(min=8.0)).clamp(0.0, 1.0)
        hygiene_penalty = torch.where(
            has_shape_t,
            -cfg.hygiene_weight * bad_ratio,
            torch.zeros_like(iou),
        )

        # Split parsimony (gentle preference against redundant splitting of uniform areas)
        splits_counts = []
        for i, prog in enumerate(batch.programs):
            s_idx = int(shape_layer_idx[i].item())
            n_sp = 0
            if prog.valid and s_idx < len(prog.layers):
                for op in prog.layers[s_idx].ops:
                    if isinstance(op, QuadOp):
                        # Leaves = 1 + 3 * splits on full tree; upper-bound estimate from fills
                        n_sp += max(0, (len(op.fills) - 1) // 3)
            splits_counts.append(n_sp)
        splits_t = torch.tensor(splits_counts, dtype=torch.float32, device=dev)
        split_penalty = -cfg.split_tax_per_excess * (
            splits_t - cfg.split_free_budget
        ).clamp(min=0.0)

        # 8. Graduation success criterion & total reward
        shape_success = (
            batch.valid
            & dim_exact
            & layer_exact
            & bg_exact
            & fg_exact
            & (iou >= cfg.iou_success_threshold)
            & (bad_px <= 1.0)
        )
        replay_success = batch.valid & dim_exact & layer_exact & bg_exact
        success = torch.where(has_shape_t, shape_success, replay_success)

        exact_bonus = torch.where(
            success,
            torch.full((bsz,), cfg.exact_match_bonus, dtype=torch.float32, device=dev),
            torch.zeros(bsz, dtype=torch.float32, device=dev),
        )

        shape_reward = (
            cfg.iou_weight * iou
            + cfg.centroid_weight * centroid_score
            + cfg.fg_color_weight * fg_score
            + cfg.bg_color_weight * bg_score
            + cfg.dim_weight * dim_score
            + hygiene_penalty
            + chameleon_penalty
            + split_penalty
            + layer_penalty
            + palette_penalty
            + exact_bonus
        )
        replay_reward = (
            (cfg.fg_color_weight + cfg.bg_color_weight) * bg_score
            + cfg.dim_weight * dim_score
            + layer_penalty
            + palette_penalty
            + exact_bonus
        )
        raw_reward = torch.where(has_shape_t, shape_reward, replay_reward)
        rewards = torch.where(
            batch.valid,
            raw_reward,
            torch.full((bsz,), cfg.invalid_penalty, dtype=torch.float32, device=dev),
        )

        oklab_combined = torch.where(has_shape_t, 0.5 * (bg_score + fg_score), bg_score)

        return CriticOutput(
            rewards=rewards,
            components={
                "oklab_score": oklab_combined,
                "iou": iou,
                "centroid_score": centroid_score,
                "bg_score": bg_score,
                "fg_score": fg_score,
                "dim_score": dim_score,
                "w_exact": w_ok.to(torch.float32),
                "h_exact": h_ok.to(torch.float32),
                "dim_exact": dim_exact.to(torch.float32),
                "pal_count_exact": (batch.num_declared_colors == needed_colors).to(torch.float32),
                "rgba_hi_exact": fg_exact.to(torch.float32),
                "rgba_lo_exact": bg_exact.to(torch.float32),
                "layer_exact": layer_exact.to(torch.float32),
                "hygiene_penalty": hygiene_penalty,
                "bad_pixels": bad_px,
                "layer_penalty": layer_penalty,
                "palette_penalty": palette_penalty,
                "exact_bonus": exact_bonus,
                "success": success.to(torch.float32),
            },
            aux={
                "tgt_masks_cpu": tgt_masks_cpu,
                "eval_w_cpu": eval_w_cpu,
                "eval_h_cpu": eval_h_cpu,
                "w_slot": torch.exp(-cfg.dim_sharpness * w_err) + 0.5 * w_ok.to(torch.float32),
                "h_slot": torch.exp(-cfg.dim_sharpness * h_err) + 0.5 * h_ok.to(torch.float32),
                "bg_u8": bg_u8,
                "fg_u8": fg_u8,
                "bg_score": bg_score,
                "fg_score": fg_score,
                "shape_quality": iou + 0.25 * centroid_score + hygiene_penalty,
                "layer_slot": torch.where(
                    layer_exact, torch.full_like(iou, 0.5), layer_penalty
                ),
            },
        )

    @torch.no_grad()
    def compute_token_advantages(
        self,
        rollout: RolloutBatch,
        batch: RasterizedBatch,
        critic_out: CriticOutput,
        tasks: list[ShapeTask],
        group_size: int,
        vocab: PixchronVocab,
        *,
        global_weight: float = 0.25,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Assign exact per-token Process-Reward advantages including per-quadrant BFS feedback."""
        bsz, gen_len = rollout.gen_ids.shape
        dev = critic_out.rewards.device
        aux = critic_out.aux

        adv_total = _group_norm(critic_out.rewards, group_size, eps=eps)
        adv_w = _group_norm(aux["w_slot"], group_size, eps=eps)
        adv_h = _group_norm(aux["h_slot"], group_size, eps=eps)
        adv_bg = _group_norm(aux["bg_score"], group_size, eps=eps)
        adv_fg = _group_norm(aux["fg_score"], group_size, eps=eps)
        adv_shape = _group_norm(aux["shape_quality"], group_size, eps=eps)
        adv_layer = _group_norm(aux["layer_slot"], group_size, eps=eps)

        # Compute C1 and C2 raw RGBA nibble slot advantages
        c1_u8 = torch.zeros((bsz, 4), dtype=torch.long, device=dev)
        c2_u8 = torch.zeros((bsz, 4), dtype=torch.long, device=dev)
        has_c1 = torch.zeros(bsz, dtype=torch.bool, device=dev)
        has_c2 = torch.zeros(bsz, dtype=torch.bool, device=dev)
        for i, p in enumerate(batch.programs):
            if p.valid and len(p.raw_palette) >= 2:
                c1_u8[i] = torch.tensor(p.raw_palette[1], dtype=torch.long, device=dev)
                has_c1[i] = True
            if p.valid and len(p.raw_palette) >= 3:
                c2_u8[i] = torch.tensor(p.raw_palette[2], dtype=torch.long, device=dev)
                has_c2[i] = True

        # Determine what C1 target is: on 1-layer shape (no bg) C1 is fg; otherwise C1 is bg
        is_1l_shape = torch.tensor(
            [t.has_shape and (t.bg_rgba is None or t.bg_rgba[3] == 0) for t in tasks],
            dtype=torch.bool,
            device=dev,
        )
        c1_has_fixed_tgt = torch.tensor(
            [
                (t.fg_rgba is not None)
                if (t.has_shape and (t.bg_rgba is None or t.bg_rgba[3] == 0))
                else (t.bg_rgba is not None and t.bg_rgba[3] > 0)
                for t in tasks
            ],
            dtype=torch.bool,
            device=dev,
        )
        c2_has_fixed_tgt = torch.tensor(
            [
                t.has_shape and t.bg_rgba is not None and t.bg_rgba[3] > 0 and t.fg_rgba is not None
                for t in tasks
            ],
            dtype=torch.bool,
            device=dev,
        )

        c1_tgt = torch.where(is_1l_shape[:, None], aux["fg_u8"], aux["bg_u8"])
        c1_ref = torch.where(is_1l_shape, aux["fg_score"], aux["bg_score"])
        c1_hi, c1_lo = _nibble_scores_for_slot(c1_u8, c1_tgt, c1_ref)
        c2_hi, c2_lo = _nibble_scores_for_slot(c2_u8, aux["fg_u8"], aux["fg_score"])

        # Normalize C1 & C2 8-nibble scores across groups
        c1_nib_adv: list[torch.Tensor] = []
        c2_nib_adv: list[torch.Tensor] = []
        for ch in range(4):
            s_hi_1 = torch.where(c1_has_fixed_tgt, c1_hi[:, ch], aux["fg_score"])
            s_lo_1 = torch.where(c1_has_fixed_tgt, c1_lo[:, ch], aux["fg_score"])
            c1_nib_adv.append(
                _group_norm(s_hi_1, group_size, eps=eps, valid_mask=has_c1)
            )
            c1_nib_adv.append(
                _group_norm(s_lo_1, group_size, eps=eps, valid_mask=has_c1)
            )

            s_hi_2 = torch.where(c2_has_fixed_tgt, c2_hi[:, ch], aux["fg_score"])
            s_lo_2 = torch.where(c2_has_fixed_tgt, c2_lo[:, ch], aux["fg_score"])
            c2_nib_adv.append(
                _group_norm(s_hi_2, group_size, eps=eps, valid_mask=has_c2)
            )
            c2_nib_adv.append(
                _group_norm(s_lo_2, group_size, eps=eps, valid_mask=has_c2)
            )

        tok_adv = global_weight * adv_total[:, None].expand(bsz, gen_len).clone()

        pal_id = vocab.tid(PALETTE_TOKEN)
        end_pal_id = vocab.tid(END_PALETTE_TOKEN)
        layer_id = vocab.tid(LAYER_TOKEN)
        end_layer_id = vocab.tid(END_LAYER_TOKEN)
        end_img_id = vocab.tid(END_IMAGE_TOKEN)
        quad_full_id = vocab.tid(QUAD_FULL_TOKEN)
        end_quad_id = vocab.tid(END_QUAD_TOKEN)
        split_id = vocab.tid(SPLIT_TOKEN)
        dither_id = vocab.tid(DITHER_TOKEN)

        tgt_masks_cpu: torch.Tensor = aux["tgt_masks_cpu"]
        eval_w_cpu: list[int] = aux["eval_w_cpu"]
        eval_h_cpu: list[int] = aux["eval_h_cpu"]

        # First pass: collect per-quadrant local spatial scores `(b, token_pos, score)` per group
        num_groups = bsz // group_size
        group_quad_entries: list[list[tuple[int, int, float]]] = [[] for _ in range(num_groups)]

        for b, seq in enumerate(rollout.sequences):
            task = tasks[b]
            seq_len = min(len(seq), gen_len)
            if seq_len > 1:
                tok_adv[b, 1] += adv_w[b]
            if seq_len > 2:
                tok_adv[b, 2] += adv_h[b]

            # Walk [PALETTE]
            t = 4
            needed_pal = (
                0 if task.is_transparent_canvas else (2 if task.expected_layers == 2 else 1)
            )
            if t < seq_len and seq[3] == pal_id:
                if seq[t] == end_pal_id:
                    tok_adv[b, t] += 0.8 if needed_pal == 0 else -1.0
                    t += 1
                else:
                    # C1 nibbles
                    c1_scale = 1.25 if bool(c1_has_fixed_tgt[b].item()) else 1.0
                    for k in range(8):
                        if t + k < seq_len:
                            tok_adv[b, t + k] += c1_scale * c1_nib_adv[k][b]
                    t += 8
                    if t < seq_len and seq[t] != end_pal_id:
                        # C2 nibbles (extra weight on Rung 3 + anti-chameleon C2==C1 penalty)
                        if needed_pal >= 2:
                            c2_scale = 1.60 if bool(c2_has_fixed_tgt[b].item()) else 1.0
                            is_chameleon = (
                                bool(c2_has_fixed_tgt[b].item())
                                and bool(has_c1[b].item())
                                and bool(has_c2[b].item())
                                and int((c2_u8[b] - c1_u8[b]).abs().sum().item()) <= 16
                            )
                            cham_pen = -0.80 if is_chameleon else 0.0
                            for k in range(8):
                                if t + k < seq_len:
                                    tok_adv[b, t + k] += c2_scale * c2_nib_adv[k][b] + cham_pen
                        else:
                            for k in range(min(8, seq_len - t)):
                                tok_adv[b, t + k] -= 0.4
                        t += 8
                    while t < seq_len:
                        is_end = seq[t] == end_pal_id
                        if not is_end and batch.num_declared_colors[b].item() > needed_pal:
                            tok_adv[b, t] -= 0.3
                        t += 1
                        if is_end:
                            break

            # Walk layers and trace BFS Quadtree nodes against target mask
            pw = max(1, int(batch.programs[b].width))
            ph = max(1, int(batch.programs[b].height))
            tw_mask = min(pw, eval_w_cpu[b])
            th_mask = min(ph, eval_h_cpu[b])
            t_mask = tgt_masks_cpu[b]

            cur_layer = -1
            shape_l_idx = 1 if (task.has_shape and task.expected_layers == 2) else 0
            fg_slot_expected = 2 if (task.has_shape and task.expected_layers == 2) else 1
            g_idx = b // group_size

            while t < seq_len:
                tid = seq[t]
                if tid == layer_id:
                    cur_layer += 1
                    if cur_layer >= task.expected_layers:
                        tok_adv[b, t] += adv_layer[b] - 0.6
                    t += 1
                elif tid == end_img_id:
                    tok_adv[b, t] += adv_layer[b]
                    t += 1
                elif tid == quad_full_id:
                    t += 1
                    bfs: deque[tuple[int, int, int]] = deque([(0, 0, next_pow2(max(pw, ph)))])
                    while bfs and t < seq_len:
                        qx, qy, qsz = bfs.popleft()
                        ntok = seq[t]

                        # Score Layer 0 background flat fill on 2-layer tasks
                        if task.has_shape and task.expected_layers == 2 and cur_layer == 0:
                            if vocab.is_solid(ntok) and vocab.decode_solid(ntok) == 1:
                                tok_adv[b, t] += adv_bg[b] + 0.3
                            elif ntok == split_id:
                                tok_adv[b, t] -= 0.5
                            else:
                                tok_adv[b, t] += adv_bg[b] - 0.6
                        # Score Shape layer BFS nodes with exact local quadrant Process Reward!
                        elif task.has_shape and cur_layer == shape_l_idx:
                            x1 = min(tw_mask, qx + qsz)
                            y1 = min(th_mask, qy + qsz)
                            if qx < x1 and qy < y1:
                                p = float(t_mask[qy:y1, qx:x1].to(torch.float32).mean().item())
                            else:
                                p = 0.0

                            if p <= 0.0:
                                if vocab.is_solid(ntok) and vocab.decode_solid(ntok) == 0:
                                    q_score = 1.0
                                elif ntok == split_id:
                                    q_score = -0.35
                                else:
                                    q_score = -1.0
                            elif p >= 1.0:
                                if (
                                    vocab.is_solid(ntok)
                                    and vocab.decode_solid(ntok) == fg_slot_expected
                                ):
                                    q_score = 1.0
                                elif vocab.is_solid(ntok) and vocab.decode_solid(ntok) > 0:
                                    q_score = 0.4
                                elif ntok == split_id:
                                    q_score = -0.35
                                else:
                                    q_score = -1.0
                            else:
                                # Mixed boundary quadrant -> [SPLIT] is the canonical right stroke!
                                if ntok == split_id:
                                    q_score = 1.0
                                elif vocab.is_solid(ntok) and vocab.decode_solid(ntok) == 0:
                                    q_score = 0.4 - 2.4 * p
                                elif vocab.is_solid(ntok) and vocab.decode_solid(ntok) > 0:
                                    q_score = 0.4 - 2.4 * (1.0 - p)
                                else:
                                    q_score = -0.5

                            group_quad_entries[g_idx].append((b, t, q_score))
                        elif not task.has_shape and cur_layer == 0:
                            if vocab.is_solid(ntok):
                                tok_adv[b, t] += adv_bg[b]
                            elif ntok == split_id:
                                tok_adv[b, t] -= 0.5

                        # Advance BFS queue mirroring FSM
                        if ntok == split_id and qsz > 1:
                            half = qsz // 2
                            for cx, cy in (
                                (qx, qy),
                                (qx + half, qy),
                                (qx, qy + half),
                                (qx + half, qy + half),
                            ):
                                if cx < pw and cy < ph:
                                    bfs.append((cx, cy, half))
                            t += 1
                        elif ntok == dither_id:
                            t += 3
                        else:
                            t += 1

                    if t < seq_len and seq[t] == end_quad_id:
                        t += 1
                elif tid == end_layer_id:
                    t += 1
                else:
                    t += 1

        # Normalize per-quadrant scores within each prompt group and scatter onto `tok_adv`
        for entries in group_quad_entries:
            if not entries:
                continue
            vals = torch.tensor([e[2] for e in entries], dtype=torch.float32)
            mean_v = float(vals.mean().item())
            std_v = float(vals.std(unbiased=False).item())
            denom = std_v + 1e-4
            for b_row, t_col, raw_q in entries:
                norm_q = max(-3.0, min(3.0, (raw_q - mean_v) / denom))
                tok_adv[b_row, t_col] += (
                    0.80 * norm_q + 0.45 * adv_shape[b_row] + 0.20 * adv_fg[b_row]
                )

        return tok_adv
