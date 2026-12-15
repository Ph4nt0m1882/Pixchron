"""Stage 1A curriculum: 26 canonical pixel-art geometric shapes with 3-rung hysteresis ladder."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

import torch

from pixchron.curriculum.stage0_canvas import (
    ALIAS_NOUNS,
    ALIAS_PREFIXES,
    NAMED_COLORS,
    _fmt_hex,
    _sample_random_rgba,
)
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    DEFAULT_VOCAB,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    LAYER_TOKEN,
    MODE_NORMAL_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    SPLIT_TOKEN,
    PixchronVocab,
    next_pow2,
)

# Full canonical pixel-art vocabulary from `notes/formes_canoniques.md`
# (deliberately avoids ambiguous "crown"/"couronne" wording for `ring`)
SHAPE_KINDS: tuple[str, ...] = (
    # 1. Orthogonales pleines & découpées
    "square",
    "rectangle",
    "plus_cross",
    "l_shape",
    "t_shape",
    "hollow_rect",
    # 2. Pentes rationnelles strictes (1:1, 2:1, 1:2)
    "right_triangle",
    "triangle",
    "diamond",
    "iso_tile",
    "trapezoid",
    "parallelogram",
    "octagon",
    "hexagon",
    # 3. Courbes monotones
    "circle",
    "ellipse",
    "capsule",
    "semicircle",
    # 4. Concavités & booléens
    "ring",
    "crescent",
    "teardrop",
    "pixel_heart",
    "star_4pt",
    "star_npt",
    # 5. Filaires 1px & contours vides
    "line",
    "hollow_diamond",
)

STAGE1A_CATEGORIES: tuple[str, ...] = ("replay_s0", *SHAPE_KINDS)

SHAPE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "square": ("square", "filled square", "solid square"),
    "rectangle": ("rectangle", "filled rectangle", "solid bar", "rectangular block"),
    "plus_cross": ("cross", "swiss cross", "plus sign", "plus shape"),
    "l_shape": ("L-shape", "L-bracket", "corner bracket"),
    "t_shape": ("T-shape", "T-bracket", "T-bar"),
    "hollow_rect": ("hollow rectangle", "rectangular frame", "border box", "outline rectangle"),
    "right_triangle": ("right triangle", "right-angled triangle", "corner triangle"),
    "triangle": ("triangle", "isosceles triangle", "filled triangle"),
    "diamond": ("diamond", "rhombus", "45-degree diamond"),
    "iso_tile": ("isometric diamond", "isometric tile", "2:1 isometric rhombus"),
    "trapezoid": ("trapezoid", "pixel trapezoid"),
    "parallelogram": ("parallelogram", "slanted rectangle"),
    "octagon": ("octagon", "chamfered octagon"),
    "hexagon": ("hexagon", "pixel hexagon"),
    "circle": ("circle", "filled disk", "round disk", "solid circle"),
    "ellipse": ("ellipse", "oval", "filled ellipse"),
    "capsule": ("capsule", "pill shape", "rounded bar"),
    "semicircle": ("semicircle", "half-disk", "dome"),
    "ring": ("ring", "hollow circle", "circular ring", "annulus"),
    "crescent": ("crescent", "crescent moon", "lunar crescent"),
    "teardrop": ("teardrop", "water drop", "droplet"),
    "pixel_heart": ("heart", "pixel heart", "heart icon"),
    "star_4pt": ("4-pointed star", "sparkle", "4-point star"),
    "star_npt": ("star",),  # Formatted dynamically as "{n}-pointed star"
    "line": ("1px line", "pixel line", "crisp line"),
    "hollow_diamond": ("hollow diamond", "diamond outline", "empty diamond contour"),
}

POSITION_PRESETS: dict[str, tuple[float, float]] = {
    "centered": (0.50, 0.50),
    "top-left": (0.30, 0.30),
    "top-right": (0.70, 0.30),
    "bottom-left": (0.30, 0.70),
    "bottom-right": (0.70, 0.70),
    "top": (0.50, 0.28),
    "bottom": (0.50, 0.72),
    "left": (0.28, 0.50),
    "right": (0.72, 0.50),
}

SIZE_PRESETS: dict[str, float] = {
    "small": 0.20,
    "medium": 0.30,
    "large": 0.40,
}

ORIENTATION_LABELS: tuple[str, ...] = ("up", "right", "down", "left")
LINE_ORIENTATIONS: tuple[str, ...] = ("horizontal", "vertical", "diagonal", "anti-diagonal")


@dataclass(frozen=True)
class ShapeTask:
    """Procedural Stage 1A task (covers Rungs 1, 2, 3 plus Stage 0 replay)."""

    prompt: str
    rung: int  # 0 = Stage 0 replay, 1 = shape only, 2 = shape + bg + WxH, 3 = full attributes
    shape_kind: str  # "none" or one of SHAPE_KINDS
    category: str  # "replay_s0" or shape_kind
    target_width: int | None
    target_height: int | None
    bg_rgba: tuple[int, int, int, int] | None
    fg_rgba: tuple[int, int, int, int] | None
    expected_layers: int
    rel_cx: float = 0.50
    rel_cy: float = 0.50
    rel_rx: float = 0.32
    rel_ry: float = 0.32
    px_cx: int | None = None
    px_cy: int | None = None
    px_rx: int | None = None
    px_ry: int | None = None
    orientation: int = 0  # 0..3 (up/right/down/left or H/V/diag/anti-diag)
    star_points: int = 5  # Used for `star_npt` (5, 6, or 8)
    palette_aliases: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    bg_is_named: bool = False
    fg_is_named: bool = False

    @property
    def has_shape(self) -> bool:
        return self.shape_kind != "none"

    @property
    def is_transparent_canvas(self) -> bool:
        return not self.has_shape and (self.bg_rgba is None or self.bg_rgba[3] == 0)


def resolve_shape_box(
    task: ShapeTask,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Resolve integer `(cx, cy, rx, ry)` clamped cleanly within `(width, height)`."""
    w = max(4, width)
    h = max(4, height)
    rx = task.px_rx if task.px_rx is not None else max(2, round(task.rel_rx * w))
    ry = task.px_ry if task.px_ry is not None else max(2, round(task.rel_ry * h))
    rx = min(rx, max(1, (w - 2) // 2))
    ry = min(ry, max(1, (h - 2) // 2))

    # Enforce canonical aspect ratios for square / iso_tile when unconstrained
    if task.shape_kind == "square" and task.px_rx is None and task.px_ry is None:
        r = min(rx, ry)
        rx, ry = r, r
    elif task.shape_kind == "iso_tile":
        ry = max(2, min(ry, rx // 2))
        rx = min(rx, 2 * ry)

    cx = task.px_cx if task.px_cx is not None else round(task.rel_cx * (w - 1))
    cy = task.px_cy if task.px_cy is not None else round(task.rel_cy * (h - 1))
    cx = max(rx, min(w - 1 - rx, cx))
    cy = max(ry, min(h - 1 - ry, cy))
    return cx, cy, rx, ry


def _bresenham_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> torch.Tensor:
    mask = torch.zeros((h, w), dtype=torch.bool)
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        if 0 <= x < w and 0 <= y < h:
            mask[y, x] = True
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return mask


def _rot90_in_box(mask: torch.Tensor, x0: int, y0: int, x1: int, y1: int, k: int) -> torch.Tensor:
    """Rotate the boolean sub-box `[y0..y1, x0..x1]` by `k * 90°` clockwise when square."""
    k = k % 4
    if k == 0:
        return mask
    sub = mask[y0 : y1 + 1, x0 : x1 + 1]
    if sub.shape[0] == sub.shape[1]:
        out = mask.clone()
        out[y0 : y1 + 1, x0 : x1 + 1] = torch.rot90(sub, k=-k, dims=(0, 1))
        return out
    if k == 2:
        out = mask.clone()
        out[y0 : y1 + 1, x0 : x1 + 1] = torch.flip(sub, dims=(0, 1))
        return out
    return mask


def render_target_shape_mask(
    task: ShapeTask,
    width: int,
    height: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Render exact crisp `(H, W)` boolean foreground mask for any of the 26 canonical shapes."""
    dev = torch.device(device)
    h, w = max(1, height), max(1, width)
    if not task.has_shape:
        return torch.zeros((h, w), dtype=torch.bool, device=dev)

    cx, cy, rx, ry = resolve_shape_box(task, w, h)
    yy = torch.arange(h, device=dev)[:, None]
    xx = torch.arange(w, device=dev)[None, :]
    x0, x1 = max(0, cx - rx), min(w - 1, cx + rx)
    y0, y1 = max(0, cy - ry), min(h - 1, cy + ry)
    dx = xx.float() - float(cx)
    dy = yy.float() - float(cy)
    in_box = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    ori = task.orientation % 4

    kind = task.shape_kind
    if kind in ("square", "rectangle"):
        mask = in_box
    elif kind == "hollow_rect":
        t = max(1, min(rx, ry) // 3)
        inner = (xx >= x0 + t) & (xx <= x1 - t) & (yy >= y0 + t) & (yy <= y1 - t)
        mask = in_box & ~inner
    elif kind == "plus_cross":
        bar = max(1, min(rx, ry) // 3)
        mask = (((xx - cx).abs() <= bar) | ((yy - cy).abs() <= bar)) & in_box
    elif kind == "l_shape":
        arm = max(2, min(rx, ry) // 2 + 1)
        if ori == 0:
            mask = in_box & ((xx < x0 + arm) | (yy > y1 - arm))
        elif ori == 1:
            mask = in_box & ((xx < x0 + arm) | (yy < y0 + arm))
        elif ori == 2:
            mask = in_box & ((xx > x1 - arm) | (yy < y0 + arm))
        else:
            mask = in_box & ((xx > x1 - arm) | (yy > y1 - arm))
    elif kind == "t_shape":
        arm = max(1, min(rx, ry) // 3)
        bar = max(2, min(rx, ry) // 2)
        if ori == 0:  # Top bar + vertical stem
            mask = in_box & ((yy < y0 + bar) | ((xx - cx).abs() <= arm))
        elif ori == 1:  # Right bar + horizontal stem
            mask = in_box & ((xx > x1 - bar) | ((yy - cy).abs() <= arm))
        elif ori == 2:  # Bottom bar + vertical stem
            mask = in_box & ((yy > y1 - bar) | ((xx - cx).abs() <= arm))
        else:  # Left bar + horizontal stem
            mask = in_box & ((xx < x0 + bar) | ((yy - cy).abs() <= arm))
    elif kind == "right_triangle":
        ux = (xx.float() - x0) / max(1.0, float(x1 - x0))
        uy = (yy.float() - y0) / max(1.0, float(y1 - y0))
        if ori == 0:  # Bottom-left right angle
            mask = in_box & (ux <= uy + 1e-4)
        elif ori == 1:  # Top-left right angle
            mask = in_box & (ux + uy <= 1.0 + 1e-4)
        elif ori == 2:  # Top-right right angle
            mask = in_box & (uy <= ux + 1e-4)
        else:  # Bottom-right right angle
            mask = in_box & (ux + uy >= 1.0 - 1e-4)
    elif kind == "triangle":
        if ori in (0, 2):
            span = max(1.0, float(y1 - y0))
            rel = (yy.float() - y0) / span if ori == 0 else (y1 - yy.float()) / span
            half_w = torch.round(float(rx) * rel.clamp(0.0, 1.0))
            mask = in_box & (dx.abs() <= half_w)
        else:
            span = max(1.0, float(x1 - x0))
            rel = (x1 - xx.float()) / span if ori == 1 else (xx.float() - x0) / span
            half_h = torch.round(float(ry) * rel.clamp(0.0, 1.0))
            mask = in_box & (dy.abs() <= half_h)
    elif kind in ("diamond", "iso_tile"):
        l1 = dx.abs() / max(1.0, float(rx)) + dy.abs() / max(1.0, float(ry))
        mask = l1 <= 1.0 + 1e-5
    elif kind == "hollow_diamond":
        l1 = dx.abs() / max(1.0, float(rx)) + dy.abs() / max(1.0, float(ry))
        step = 1.0 / max(1.0, float(min(rx, ry)))
        mask = (l1 <= 1.0 + 1e-5) & (l1 >= 1.0 - 1.35 * step)
    elif kind == "trapezoid":
        span = max(1.0, float(y1 - y0))
        rel = (yy.float() - y0) / span if (ori % 2 == 0) else (y1 - yy.float()) / span
        half_w = torch.round(float(rx) * (0.45 + 0.55 * rel.clamp(0.0, 1.0)))
        mask = in_box & (dx.abs() <= half_w)
    elif kind == "parallelogram":
        span = max(1.0, float(y1 - y0))
        rel = (yy.float() - y0) / span
        shear = (rel - 0.5) * float(rx) * 0.70
        if ori % 2 == 1:
            shear = -shear
        mask = in_box & ((dx - shear).abs() <= float(rx) * 0.65)
    elif kind == "octagon":
        ux = dx.abs() / max(1.0, float(rx))
        uy = dy.abs() / max(1.0, float(ry))
        mask = in_box & ((ux + uy) <= 1.42)
    elif kind == "hexagon":
        ux = dx.abs() / max(1.0, float(rx))
        uy = dy.abs() / max(1.0, float(ry))
        mask = in_box & (uy <= 1.0) & ((ux + 0.5 * uy) <= 1.05)
    elif kind in ("circle", "ellipse"):
        rx_f = max(1.0, float(rx) + 0.35)
        ry_f = max(1.0, float(ry) + 0.35)
        mask = ((dx / rx_f) ** 2 + (dy / ry_f) ** 2) <= 1.0
    elif kind == "capsule":
        if rx >= ry:
            cap_r = max(1.0, float(ry) + 0.35)
            core = max(0.0, float(rx - ry))
            qx = (dx.abs() - core).clamp(min=0.0)
            mask = (qx**2 + dy**2) <= cap_r**2
        else:
            cap_r = max(1.0, float(rx) + 0.35)
            core = max(0.0, float(ry - rx))
            qy = (dy.abs() - core).clamp(min=0.0)
            mask = (dx**2 + qy**2) <= cap_r**2
    elif kind == "semicircle":
        rx_f = max(1.0, float(rx) + 0.35)
        ry_f = max(1.0, float(ry) + 0.35)
        disk = ((dx / rx_f) ** 2 + (dy / ry_f) ** 2) <= 1.0
        if ori == 0:  # Upper dome
            mask = disk & (yy <= cy)
        elif ori == 1:  # Right half
            mask = disk & (xx >= cx)
        elif ori == 2:  # Lower bowl
            mask = disk & (yy >= cy)
        else:  # Left half
            mask = disk & (xx <= cx)
    elif kind == "ring":
        rx_f = max(1.5, float(rx) + 0.35)
        ry_f = max(1.5, float(ry) + 0.35)
        t = max(1.25, 0.36 * min(rx_f, ry_f))
        d_out = (dx / rx_f) ** 2 + (dy / ry_f) ** 2
        d_in = (dx / max(0.5, rx_f - t)) ** 2 + (dy / max(0.5, ry_f - t)) ** 2
        mask = (d_out <= 1.0) & (d_in > 1.0)
    elif kind == "crescent":
        r = max(2.0, float(min(rx, ry)) + 0.35)
        shift = max(1.5, 0.45 * r)
        outer = (dx**2 + dy**2) <= r**2
        if ori == 0:
            cut = ((dx - shift) ** 2 + dy**2) <= (0.88 * r) ** 2
        elif ori == 1:
            cut = ((dx + shift) ** 2 + dy**2) <= (0.88 * r) ** 2
        elif ori == 2:
            cut = (dx**2 + (dy - shift) ** 2) <= (0.88 * r) ** 2
        else:
            cut = (dx**2 + (dy + shift) ** 2) <= (0.88 * r) ** 2
        mask = outer & ~cut
    elif kind == "teardrop":
        # Rounded lower bulb + pointed upper tip (1:2 taper)
        r_bulb = max(1.5, float(min(rx, ry)) * 0.65)
        bulb_cy = float(y1) - r_bulb
        bulb = (dx**2 + (yy.float() - bulb_cy) ** 2) <= (r_bulb + 0.35) ** 2
        cone_h = max(1.0, bulb_cy - float(y0))
        rel = ((yy.float() - float(y0)) / cone_h).clamp(0.0, 1.0)
        cone = (yy >= y0) & (yy.float() <= bulb_cy) & (dx.abs() <= (r_bulb * rel + 0.35))
        mask = bulb | cone
    elif kind == "pixel_heart":
        # Symmetric pixel-art heart: 2 upper circular lobes + lower 1:1 V-triangle
        r_lobe = max(1.5, float(rx) * 0.52)
        lobe_y = float(y0) + r_lobe
        left_lobe = ((dx + 0.48 * float(rx)) ** 2 + (yy.float() - lobe_y) ** 2) <= (
            r_lobe + 0.3
        ) ** 2
        right_lobe = ((dx - 0.48 * float(rx)) ** 2 + (yy.float() - lobe_y) ** 2) <= (
            r_lobe + 0.3
        ) ** 2
        v_span = max(1.0, float(y1) - lobe_y)
        v_rel = ((float(y1) - yy.float()) / v_span).clamp(0.0, 1.0)
        lower_v = (yy.float() >= lobe_y) & (yy <= y1) & (dx.abs() <= (float(rx) * v_rel + 0.35))
        mask = left_lobe | right_lobe | lower_v
    elif kind == "star_4pt":
        ux = (dx.abs() / max(1.0, float(rx))).clamp(min=0.0)
        uy = (dy.abs() / max(1.0, float(ry))).clamp(min=0.0)
        mask = in_box & ((ux.pow(0.62) + uy.pow(0.62)) <= 1.02)
    elif kind == "star_npt":
        n_pts = max(4, min(8, task.star_points))
        ang = torch.atan2(dy, dx) + math.pi / 2.0
        rad = torch.hypot(dx / max(1.0, float(rx)), dy / max(1.0, float(ry)))
        # Crisp polar star envelope alternating outer radius 1.0 and inner radius 0.45
        wave = 0.5 * (1.0 + torch.cos(float(n_pts) * ang))
        r_lim = 0.45 + 0.55 * wave
        mask = in_box & (rad <= r_lim)
    elif kind == "line":
        if ori == 0:  # Horizontal
            mask = _bresenham_mask(h, w, x0, cy, x1, cy).to(dev)
        elif ori == 1:  # Vertical
            mask = _bresenham_mask(h, w, cx, y0, cx, y1).to(dev)
        elif ori == 2:  # Diagonal TL -> BR
            mask = _bresenham_mask(h, w, x0, y0, x1, y1).to(dev)
        else:  # Anti-diagonal BL -> TR
            mask = _bresenham_mask(h, w, x0, y1, x1, y0).to(dev)
    else:
        raise ValueError(f"Unknown shape_kind: {kind!r}")

    if not mask.any():
        mask[min(h - 1, max(0, cy)), min(w - 1, max(0, cx))] = True
    return mask


def encode_mask_to_bfs_quadtree(
    mask: torch.Tensor,
    fg_slot: int,
    bg_slot: int,
    *,
    max_quad_splits: int = 96,
    vocab: PixchronVocab = DEFAULT_VOCAB,
) -> list[int]:
    """Compile a 2D boolean `(H, W)` mask into minimal BFS `[QUAD_FULL] ... [END_QUAD]` tokens."""
    h, w = int(mask.shape[0]), int(mask.shape[1])
    mask_cpu = mask.detach().to("cpu", dtype=torch.bool)
    root_sz = next_pow2(max(w, h))

    tokens: list[int] = [vocab.tid(QUAD_FULL_TOKEN)]
    bfs: deque[tuple[int, int, int]] = deque([(0, 0, root_sz)])
    splits_used = 0

    while bfs:
        qx, qy, qsz = bfs.popleft()
        sub = mask_cpu[qy : min(h, qy + qsz), qx : min(w, qx + qsz)]
        if sub.numel() == 0 or not bool(sub.any()):
            tokens.append(vocab.solid_id(bg_slot))
        elif bool(sub.all()):
            tokens.append(vocab.solid_id(fg_slot))
        elif qsz > 1 and splits_used < max_quad_splits:
            tokens.append(vocab.tid(SPLIT_TOKEN))
            splits_used += 1
            half = qsz // 2
            for cx, cy in (
                (qx, qy),
                (qx + half, qy),
                (qx, qy + half),
                (qx + half, qy + half),
            ):
                if cx < w and cy < h:
                    bfs.append((cx, cy, half))
        else:
            fill = fg_slot if float(sub.float().mean().item()) >= 0.5 else bg_slot
            tokens.append(vocab.solid_id(fill))

    tokens.append(vocab.tid(END_QUAD_TOKEN))
    return tokens


def _pick_high_contrast_fg(bg_rgba: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    from pixchron.critics.deterministic import rgb_to_oklab

    if bg_rgba is None or bg_rgba[3] == 0:
        return NAMED_COLORS["crimson"]
    bg_t = torch.tensor([bg_rgba[:3]], dtype=torch.float32) / 255.0
    bg_L = float(rgb_to_oklab(bg_t)[0, 0].item())
    return NAMED_COLORS["ivory"] if bg_L < 0.58 else NAMED_COLORS["charcoal"]


def synthesize_stage1a_program(
    task: ShapeTask,
    *,
    max_quad_splits: int = 96,
    vocab: PixchronVocab = DEFAULT_VOCAB,
) -> list[int]:
    """Synthesize the canonical minimal Pixchron v3 multi-layer program for `task`."""
    # On unconstrained Rung 1, vary demo canvas sizes cleanly based on prompt hash so 2D scaling
    # is practiced across sizes right from Rung 1!
    default_dim = 16 + (abs(hash(task.prompt)) % 5) * 2  # 16, 18, 20, 22, or 24
    w = task.target_width if task.target_width is not None else default_dim
    h = task.target_height if task.target_height is not None else default_dim

    seq: list[int] = [
        vocab.tid(CANVAS_TOKEN),
        vocab.val_id(w),
        vocab.val_id(h),
        vocab.tid(PALETTE_TOKEN),
    ]

    if not task.has_shape:
        if task.bg_rgba is None or task.bg_rgba[3] == 0:
            fill_slot = 0
        else:
            seq.extend(vocab.rgba_to_hex_ids(task.bg_rgba))
            fill_slot = 1
        seq.extend(
            [
                vocab.tid(END_PALETTE_TOKEN),
                vocab.tid(LAYER_TOKEN),
                vocab.tid(MODE_NORMAL_TOKEN),
                vocab.tid(QUAD_FULL_TOKEN),
                vocab.solid_id(fill_slot),
                vocab.tid(END_QUAD_TOKEN),
                vocab.tid(END_LAYER_TOKEN),
                vocab.tid(END_IMAGE_TOKEN),
            ]
        )
        return seq

    fg_rgba = task.fg_rgba if task.fg_rgba is not None else _pick_high_contrast_fg(task.bg_rgba)
    mask = render_target_shape_mask(task, w, h, device="cpu")

    if task.bg_rgba is None or task.bg_rgba[3] == 0:
        seq.extend(vocab.rgba_to_hex_ids(fg_rgba))
        seq.append(vocab.tid(END_PALETTE_TOKEN))
        seq.extend([vocab.tid(LAYER_TOKEN), vocab.tid(MODE_NORMAL_TOKEN)])
        seq.extend(
            encode_mask_to_bfs_quadtree(
                mask,
                fg_slot=1,
                bg_slot=0,
                max_quad_splits=max_quad_splits,
                vocab=vocab,
            )
        )
        seq.extend([vocab.tid(END_LAYER_TOKEN), vocab.tid(END_IMAGE_TOKEN)])
        return seq

    seq.extend(vocab.rgba_to_hex_ids(task.bg_rgba))  # C1 = background
    seq.extend(vocab.rgba_to_hex_ids(fg_rgba))  # C2 = foreground shape
    seq.append(vocab.tid(END_PALETTE_TOKEN))

    seq.extend(
        [
            vocab.tid(LAYER_TOKEN),
            vocab.tid(MODE_NORMAL_TOKEN),
            vocab.tid(QUAD_FULL_TOKEN),
            vocab.solid_id(1),
            vocab.tid(END_QUAD_TOKEN),
            vocab.tid(END_LAYER_TOKEN),
        ]
    )
    seq.extend([vocab.tid(LAYER_TOKEN), vocab.tid(MODE_NORMAL_TOKEN)])
    seq.extend(
        encode_mask_to_bfs_quadtree(
            mask,
            fg_slot=2,
            bg_slot=0,
            max_quad_splits=max_quad_splits,
            vocab=vocab,
        )
    )
    seq.extend([vocab.tid(END_LAYER_TOKEN), vocab.tid(END_IMAGE_TOKEN)])
    return seq


def _colors_contrast_ok(c1: tuple[int, int, int, int], c2: tuple[int, int, int, int]) -> bool:
    from pixchron.critics.deterministic import rgb_to_oklab

    t = torch.tensor([c1[:3], c2[:3]], dtype=torch.float32) / 255.0
    lab = rgb_to_oklab(t)
    dist = float(torch.linalg.vector_norm(lab[0] - lab[1]).item())
    return dist >= 0.25


def _sample_color_spec(
    rng: random.Random,
    color_names: tuple[str, ...],
    aliases: dict[str, tuple[int, int, int, int]],
    used_aliases: set[str],
    *,
    avoid_rgba: tuple[int, int, int, int] | None = None,
) -> tuple[str, tuple[int, int, int, int]]:
    mode = rng.choices(("named", "hex", "alias"), weights=(0.40, 0.35, 0.25), k=1)[0]
    for _ in range(20):
        if mode == "named":
            name = rng.choice(color_names)
            rgba = NAMED_COLORS[name]
            label = name
        elif mode == "hex":
            rgba = _sample_random_rgba(rng, allow_semi_transparent=False)
            label = _fmt_hex(rgba)
        else:
            alias = f"{rng.choice(ALIAS_PREFIXES)}_{rng.choice(ALIAS_NOUNS)}"
            if alias in used_aliases:
                continue
            rgba = _sample_random_rgba(rng, allow_semi_transparent=False)
            label = alias
        if avoid_rgba is None or _colors_contrast_ok(rgba, avoid_rgba):
            if mode == "alias":
                aliases[label] = rgba
                used_aliases.add(label)
                if len(aliases) < 3 and rng.random() < 0.5:
                    dist_alias = f"{rng.choice(ALIAS_PREFIXES)}_{rng.choice(ALIAS_NOUNS)}"
                    if dist_alias not in used_aliases and dist_alias not in aliases:
                        aliases[dist_alias] = _sample_random_rgba(rng, allow_semi_transparent=False)
            return label, rgba

    fallback = _pick_high_contrast_fg(avoid_rgba)
    return _fmt_hex(fallback), fallback


def _prepend_alias_header(
    prompt: str,
    aliases: dict[str, tuple[int, int, int, int]],
    rng: random.Random,
) -> str:
    if not aliases:
        return prompt
    items = list(aliases.items())
    rng.shuffle(items)
    sep = rng.choice((", ", "; "))
    pal_body = sep.join(f"{k} = {_fmt_hex(v)}" for k, v in items)
    prefix = rng.choice(
        (
            f"Palette: [{pal_body}]. ",
            f"Artist palette ({pal_body}) -> ",
            f"Colors [{pal_body}] | ",
        )
    )
    return prefix + prompt


def _format_shape_noun(
    kind: str,
    rng: random.Random,
    *,
    allow_orientations: bool = False,
) -> tuple[str, int, int, float, float]:
    """Return `(noun_phrase, orientation, star_points, rel_rx, rel_ry)` for `kind`."""
    ori = 0
    star_pts = 5
    rel_rx, rel_ry = 0.32, 0.32

    if kind == "star_npt":
        star_pts = rng.choice((5, 6, 8))
        return f"{star_pts}-pointed star", 0, star_pts, 0.35, 0.35

    noun = rng.choice(SHAPE_SYNONYMS[kind])
    if kind == "rectangle":
        if rng.random() < 0.5:
            rel_rx, rel_ry = 0.38, 0.18
            noun = rng.choice(("horizontal bar", "wide rectangle", noun))
        else:
            rel_rx, rel_ry = 0.18, 0.38
            noun = rng.choice(("vertical bar", "tall rectangle", noun))
    elif kind == "ellipse":
        if rng.random() < 0.5:
            rel_rx, rel_ry = 0.38, 0.22
            noun = f"horizontal {noun}"
        else:
            rel_rx, rel_ry = 0.22, 0.38
            noun = f"vertical {noun}"
    elif kind == "capsule":
        if rng.random() < 0.5:
            rel_rx, rel_ry = 0.38, 0.18
            noun = f"horizontal {noun}"
        else:
            rel_rx, rel_ry = 0.18, 0.38
            noun = f"vertical {noun}"
    elif kind == "iso_tile":
        rel_rx, rel_ry = 0.40, 0.20
    elif kind == "line":
        ori = rng.randint(0, 3) if allow_orientations else rng.choice((0, 1, 2))
        noun = f"{LINE_ORIENTATIONS[ori]} {noun}"
        rel_rx, rel_ry = 0.36, 0.36
    elif kind in ("triangle", "semicircle", "l_shape", "t_shape", "right_triangle", "crescent"):
        if allow_orientations:
            ori = rng.randint(0, 3)
            if ori != 0:
                noun = f"{noun} pointing {ORIENTATION_LABELS[ori]}"

    return noun, ori, star_pts, rel_rx, rel_ry


class Stage1AMasteryCurriculum:
    """3-Rung bidirectional mastery curriculum across 26 canonical pixel-art shapes."""

    def __init__(
        self,
        min_shape_dim: int = 12,
        max_shape_dim: int = 32,
        max_replay_dim: int = 64,
        start_rung: int = 1,
        advance_threshold: float = 0.80,
        rollback_prior_threshold: float = 0.62,
        rollback_current_floor: float = 0.0,
        grace_steps: int = 400,
        plateau_steps: int = 1200,
        min_replay_floor: float = 0.15,
        seed: int | None = None,
    ) -> None:
        self.min_shape_dim = min_shape_dim
        self.max_shape_dim = max_shape_dim
        self.max_replay_dim = max_replay_dim
        self.active_rung = max(1, min(3, start_rung))
        self.advance_threshold = advance_threshold
        self.rollback_prior_threshold = rollback_prior_threshold
        self.rollback_current_floor = rollback_current_floor
        self.grace_steps = grace_steps
        self.plateau_steps = plateau_steps
        self.rung_entered_step = 0
        self.transitions: list[dict[str, int | float | str]] = []

        self.categories = STAGE1A_CATEGORIES
        self.min_replay_floor = min_replay_floor
        self.category_ema: dict[str, float] = {c: 0.0 for c in self.categories}
        self.shape_weights: list[float] = [1.0 / len(SHAPE_KINDS)] * len(SHAPE_KINDS)

        self.rng = random.Random(seed)
        self._color_names = tuple(NAMED_COLORS.keys())

    def rung_mix_probabilities(self) -> dict[int, float]:
        if self.active_rung == 1:
            return {0: 0.20, 1: 0.80, 2: 0.00, 3: 0.00}
        if self.active_rung == 2:
            return {0: 0.20, 1: 0.15, 2: 0.65, 3: 0.00}
        return {0: 0.10, 1: 0.08, 2: 0.22, 3: 0.60}

    def update_adaptive_weights(
        self,
        category_success: dict[str, float],
        ema_alpha: float = 0.10,
    ) -> dict[str, float]:
        for cat, val in category_success.items():
            if cat in self.category_ema:
                self.category_ema[cat] = (1.0 - ema_alpha) * self.category_ema[cat] + (
                    ema_alpha * float(val)
                )
        raw = [max(0.0, 1.0 - self.category_ema[s]) + self.min_replay_floor for s in SHAPE_KINDS]
        total = sum(raw)
        self.shape_weights = [w / total for w in raw]
        return dict(zip(SHAPE_KINDS, self.shape_weights, strict=True))

    def maybe_transition_rung(
        self,
        step: int,
        rung_greedy_scores: dict[int, float],
    ) -> str | None:
        cur = self.active_rung
        cur_score = rung_greedy_scores.get(cur, 0.0)
        steps_here = step - self.rung_entered_step

        if cur < 3 and cur_score >= self.advance_threshold:
            self.active_rung = cur + 1
            self.rung_entered_step = step
            evt = f"PROMOTED rung {cur} -> {self.active_rung} (score={cur_score:.1%})"
            self.transitions.append(
                {"step": step, "from": cur, "to": self.active_rung, "reason": evt}
            )
            return evt

        if cur > 1 and steps_here >= self.grace_steps:
            prior_score = rung_greedy_scores.get(cur - 1, 1.0)
            forgot_prior = prior_score < self.rollback_prior_threshold
            stalled_here = (
                self.rollback_current_floor > 0.0
                and steps_here >= self.plateau_steps
                and cur_score < self.rollback_current_floor
            )
            if forgot_prior or stalled_here:
                self.active_rung = cur - 1
                self.rung_entered_step = step
                why = (
                    f"prior rung {cur - 1} dropped to {prior_score:.1%}"
                    if forgot_prior
                    else f"rung {cur} stalled at {cur_score:.1%}"
                )
                evt = f"ROLLED_BACK rung {cur} -> {self.active_rung} ({why})"
                self.transitions.append(
                    {"step": step, "from": cur, "to": self.active_rung, "reason": evt}
                )
                return evt

        return None

    def _sample_replay_stage0(self) -> ShapeTask:
        rng = self.rng
        w = rng.randint(2, self.max_replay_dim)
        h = rng.randint(2, self.max_replay_dim)
        sep = rng.choice(("x", "*"))
        sub = rng.choices(("named", "hex", "alias", "trans"), weights=(0.25, 0.25, 0.25, 0.25))[0]

        if sub == "trans":
            prompt = rng.choice(
                (
                    f"Generate a {w}{sep}{h} blank transparent canvas",
                    f"Transparent {w}{sep}{h} sprite sheet background (alpha = 0)",
                    f"Empty {w}{sep}{h} canvas with #00000000 transparency",
                )
            )
            return ShapeTask(
                prompt=prompt,
                rung=0,
                shape_kind="none",
                category="replay_s0",
                target_width=w,
                target_height=h,
                bg_rgba=None,
                fg_rgba=None,
                expected_layers=1,
            )

        aliases: dict[str, tuple[int, int, int, int]] = {}
        used: set[str] = set()
        if sub == "named":
            label = rng.choice(self._color_names)
            rgba = NAMED_COLORS[label]
        elif sub == "hex":
            rgba = _sample_random_rgba(rng, allow_semi_transparent=True)
            label = _fmt_hex(rgba, include_alpha=(rgba[3] != 255))
        else:
            label = f"{rng.choice(ALIAS_PREFIXES)}_{rng.choice(ALIAS_NOUNS)}"
            rgba = _sample_random_rgba(rng, allow_semi_transparent=True)
            aliases[label] = rgba
            used.add(label)
            for _ in range(rng.randint(0, 2)):
                d_name = f"{rng.choice(ALIAS_PREFIXES)}_{rng.choice(ALIAS_NOUNS)}"
                if d_name not in used:
                    aliases[d_name] = _sample_random_rgba(rng, allow_semi_transparent=True)
                    used.add(d_name)

        body = rng.choice(
            (
                f"Generate a {w}{sep}{h} {label} background",
                f"Pixel art canvas ({w}{sep}{h}), flat {label} fill",
                f"fill {w}{sep}{h} with {label}",
                f"Create a {w}{sep}{h} solid {label} canvas",
            )
        )
        prompt = _prepend_alias_header(body, aliases, rng)
        return ShapeTask(
            prompt=prompt,
            rung=0,
            shape_kind="none",
            category="replay_s0",
            target_width=w,
            target_height=h,
            bg_rgba=rgba,
            fg_rgba=None,
            expected_layers=1,
            palette_aliases=aliases,
            bg_is_named=(sub == "named"),
        )

    def sample_rung1(self, shape_kind: str | None = None) -> ShapeTask:
        """Rung 1: Standard centered shape alone on transparent canvas (1 layer)."""
        rng = self.rng
        kind = shape_kind or rng.choices(SHAPE_KINDS, weights=self.shape_weights, k=1)[0]
        noun, ori, star_pts, rel_rx, rel_ry = _format_shape_noun(
            kind, rng, allow_orientations=False
        )
        prompt = rng.choice(
            (
                f"Draw a pixel art {noun}",
                f"Generate a centered {noun}",
                f"Sketch a standard {noun} on a transparent canvas",
                f"Render a clean {noun}",
            )
        )
        return ShapeTask(
            prompt=prompt,
            rung=1,
            shape_kind=kind,
            category=kind,
            target_width=None,
            target_height=None,
            bg_rgba=None,
            fg_rgba=None,
            expected_layers=1,
            rel_cx=0.50,
            rel_cy=0.50,
            rel_rx=rel_rx,
            rel_ry=rel_ry,
            orientation=ori,
            star_points=star_pts,
        )

    def sample_rung2(self, shape_kind: str | None = None) -> ShapeTask:
        """Rung 2: Shape + explicit colored background + explicit WxH (2 constructive layers)."""
        rng = self.rng
        kind = shape_kind or rng.choices(SHAPE_KINDS, weights=self.shape_weights, k=1)[0]
        noun, ori, star_pts, rel_rx, rel_ry = _format_shape_noun(
            kind, rng, allow_orientations=True
        )
        w = rng.randint(self.min_shape_dim, self.max_shape_dim)
        h = rng.randint(self.min_shape_dim, self.max_shape_dim)
        sep = rng.choice(("x", "*"))

        aliases: dict[str, tuple[int, int, int, int]] = {}
        used: set[str] = set()
        bg_label, bg_rgba = _sample_color_spec(rng, self._color_names, aliases, used)

        body = rng.choice(
            (
                f"On a {w}{sep}{h} {bg_label} background, draw a {noun}",
                f"Generate a {w}{sep}{h} canvas with a {bg_label} background and a centered {noun}",
                f"Create a {w}{sep}{h} {bg_label} backdrop featuring a {noun}",
                f"Draw a {noun} over a {w}{sep}{h} {bg_label} background",
            )
        )
        prompt = _prepend_alias_header(body, aliases, rng)
        return ShapeTask(
            prompt=prompt,
            rung=2,
            shape_kind=kind,
            category=kind,
            target_width=w,
            target_height=h,
            bg_rgba=bg_rgba,
            fg_rgba=None,
            expected_layers=2,
            rel_cx=0.50,
            rel_cy=0.50,
            rel_rx=rel_rx,
            rel_ry=rel_ry,
            orientation=ori,
            star_points=star_pts,
            palette_aliases=aliases,
            bg_is_named=(bg_label in NAMED_COLORS),
        )

    def sample_rung3(self, shape_kind: str | None = None) -> ShapeTask:
        """Rung 3: Full control over shape color, size, position, orientation, bg & WxH."""
        rng = self.rng
        kind = shape_kind or rng.choices(SHAPE_KINDS, weights=self.shape_weights, k=1)[0]
        noun, ori, star_pts, base_rx, base_ry = _format_shape_noun(
            kind, rng, allow_orientations=True
        )
        w = rng.randint(max(14, self.min_shape_dim), self.max_shape_dim)
        h = rng.randint(max(14, self.min_shape_dim), self.max_shape_dim)
        sep = rng.choice(("x", "*"))

        aliases: dict[str, tuple[int, int, int, int]] = {}
        used: set[str] = set()

        has_bg = rng.random() < 0.75
        if has_bg:
            bg_label, bg_rgba = _sample_color_spec(rng, self._color_names, aliases, used)
            expected_layers = 2
        else:
            bg_label, bg_rgba = "transparent", None
            expected_layers = 1

        fg_label, fg_rgba = _sample_color_spec(
            rng,
            self._color_names,
            aliases,
            used,
            avoid_rgba=bg_rgba,
        )

        size_name = rng.choice(tuple(SIZE_PRESETS.keys()))
        scale_f = SIZE_PRESETS[size_name] / 0.32
        rel_rx = max(0.14, min(0.42, base_rx * scale_f))
        rel_ry = max(0.14, min(0.42, base_ry * scale_f))
        pos_name = rng.choice(tuple(POSITION_PRESETS.keys()))
        rel_cx, rel_cy = POSITION_PRESETS[pos_name]

        use_explicit_coords = rng.random() < 0.40
        px_rx = max(2, min((w - 4) // 2, round(rel_rx * w)))
        px_ry = max(2, min((h - 4) // 2, round(rel_ry * h)))
        px_cx = max(px_rx + 1, min(w - 2 - px_rx, round(rel_cx * (w - 1))))
        px_cy = max(px_ry + 1, min(h - 2 - px_ry, round(rel_cy * (h - 1))))

        if use_explicit_coords:
            box_w, box_h = 2 * px_rx + 1, 2 * px_ry + 1
            loc_desc = f"of size {box_w}x{box_h} centered at ({px_cx}, {px_cy})"
            shape_phrase = f"a {fg_label} {noun} {loc_desc}"
        else:
            loc_desc = "in the center" if pos_name == "centered" else f"at the {pos_name}"
            shape_phrase = f"a {size_name} {fg_label} {noun} {loc_desc}"

        if has_bg:
            body = rng.choice(
                (
                    f"On a {w}{sep}{h} {bg_label} background, draw {shape_phrase}",
                    f"Generate a {w}{sep}{h} canvas ({bg_label} background) with {shape_phrase}",
                    f"Create a {w}{sep}{h} pixel canvas: {bg_label} backdrop, {shape_phrase}",
                )
            )
        else:
            body = rng.choice(
                (
                    f"On a {w}{sep}{h} transparent canvas, draw {shape_phrase}",
                    f"Generate a {w}{sep}{h} alpha = 0 canvas with {shape_phrase}",
                )
            )

        prompt = _prepend_alias_header(body, aliases, rng)
        return ShapeTask(
            prompt=prompt,
            rung=3,
            shape_kind=kind,
            category=kind,
            target_width=w,
            target_height=h,
            bg_rgba=bg_rgba,
            fg_rgba=fg_rgba,
            expected_layers=expected_layers,
            rel_cx=rel_cx,
            rel_cy=rel_cy,
            rel_rx=rel_rx,
            rel_ry=rel_ry,
            px_cx=px_cx if use_explicit_coords else None,
            px_cy=px_cy if use_explicit_coords else None,
            px_rx=px_rx if use_explicit_coords else None,
            px_ry=px_ry if use_explicit_coords else None,
            orientation=ori,
            star_points=star_pts,
            palette_aliases=aliases,
            bg_is_named=(has_bg and bg_label in NAMED_COLORS),
            fg_is_named=(fg_label in NAMED_COLORS),
        )

    def sample_one(self, rung: int | None = None, shape_kind: str | None = None) -> ShapeTask:
        if rung is None:
            mix = self.rung_mix_probabilities()
            r_ids = list(mix.keys())
            r_probs = [mix[k] for k in r_ids]
            rung = self.rng.choices(r_ids, weights=r_probs, k=1)[0]

        if rung == 0:
            return self._sample_replay_stage0()
        if rung == 1:
            return self.sample_rung1(shape_kind=shape_kind)
        if rung == 2:
            return self.sample_rung2(shape_kind=shape_kind)
        if rung == 3:
            return self.sample_rung3(shape_kind=shape_kind)
        raise ValueError(f"Unsupported rung: {rung}")

    def sample_batch(self, batch_size: int) -> list[ShapeTask]:
        return [self.sample_one() for _ in range(batch_size)]


def build_stage1a_eval_suites(
    per_shape: int = 3,
    replay_count: int = 40,
    seed: int = 2027,
) -> dict[int, list[ShapeTask]]:
    """Build fixed greedy eval suites across all 26 canonical shapes (78 tasks/rung + 40 S0)."""
    gen = Stage1AMasteryCurriculum(seed=seed)
    suites: dict[int, list[ShapeTask]] = {0: [], 1: [], 2: [], 3: []}
    for _ in range(replay_count):
        suites[0].append(gen._sample_replay_stage0())
    for kind in SHAPE_KINDS:
        for _ in range(per_shape):
            suites[1].append(gen.sample_rung1(shape_kind=kind))
            suites[2].append(gen.sample_rung2(shape_kind=kind))
            suites[3].append(gen.sample_rung3(shape_kind=kind))
    return suites


def build_stage1a_showcase_tasks(seed: int = 31415) -> list[ShapeTask]:
    """Fixed 16-task showcase spanning diverse canonical shapes across Rungs 1, 2, 3."""
    gen = Stage1AMasteryCurriculum(seed=seed)
    tasks: list[ShapeTask] = []
    for kind in ("circle", "triangle", "iso_tile", "pixel_heart", "crescent"):
        tasks.append(gen.sample_rung1(shape_kind=kind))
    for kind in ("square", "hexagon", "teardrop", "star_4pt", "ring"):
        tasks.append(gen.sample_rung2(shape_kind=kind))
    for kind in ("capsule", "semicircle", "star_npt", "l_shape", "hollow_diamond", "line"):
        tasks.append(gen.sample_rung3(shape_kind=kind))
    return tasks
