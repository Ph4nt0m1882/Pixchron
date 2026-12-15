"""PyTorch GPU/CPU rasterizer translating Pixchron token sequences to multi-layer RGBA tensors."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from pixchron.rasterizer.fonts import get_glyph_pixels
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    DEFAULT_VOCAB,
    DITHER_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    END_TEXT_TOKEN,
    KEEP_TOKEN,
    LAYER_TOKEN,
    MODE_MIRROR_X_TOKEN,
    MODE_NORMAL_TOKEN,
    MODE_WRAP_XY_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    QUAD_ROI_TOKEN,
    SPLIT_TOKEN,
    TOOL_ELLIPSE_FILL_TOKEN,
    TOOL_ELLIPSE_OUTLINE_TOKEN,
    TOOL_LINE_TOKEN,
    TOOL_RECT_FILL_TOKEN,
    TOOL_RECT_OUTLINE_TOKEN,
    TOOL_TEXT_TOKEN,
    TOOL_TRI_FILL_TOKEN,
    TOOL_TRI_OUTLINE_TOKEN,
    PixchronVocab,
    next_pow2,
)


@dataclass
class QuadOp:
    """Decoded BFS Quadtree operation (either QUAD_FULL or QUAD_ROI)."""

    x: int
    y: int
    size: int
    # List of leaf commands: ("SOLID", x, y, sz, c) or ("DITHER", x, y, sz, ca, cb)
    fills: list[tuple[str, int, int, int, int, int]] = field(default_factory=list)


@dataclass
class ToolOp:
    """Decoded procedural drawing primitive."""

    kind: str
    args: tuple[int, ...] = ()
    color: int = 0
    font: str = ""
    text: str = ""


@dataclass
class DecodedLayer:
    mode: str = MODE_NORMAL_TOKEN
    ops: list[QuadOp | ToolOp] = field(default_factory=list)


@dataclass
class DecodedProgram:
    """Structured representation of a Pixchron visual token sequence."""

    width: int
    height: int
    palette: list[tuple[int, int, int, int]]  # index 0 is always (0, 0, 0, 0)
    raw_palette: list[tuple[int, int, int, int]]  # un-canonicalized RGBA nibbles for fine RL credit
    layers: list[DecodedLayer]
    num_tokens: int
    valid: bool = True
    error: str | None = None

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def num_declared_colors(self) -> int:
        return max(0, len(self.palette) - 1)


@dataclass
class RasterizedImage:
    """Multi-layer RGBA tensor output for one decoded program."""

    width: int
    height: int
    num_layers: int
    palette: list[tuple[int, int, int, int]]
    layers_rgba: torch.Tensor  # (num_layers, 4, H, W) uint8
    composite_rgba: torch.Tensor  # (4, H, W) uint8
    valid: bool = True
    error: str | None = None


@dataclass
class RasterizedBatch:
    """GPU-padded batch of multi-layer RGBA renders for vectorized critic evaluation."""

    layers_rgba: torch.Tensor  # (B, MaxLayers, 4, MaxH, MaxW) uint8
    composite_rgba: torch.Tensor  # (B, 4, MaxH, MaxW) uint8
    widths: torch.Tensor  # (B,) int64
    heights: torch.Tensor  # (B,) int64
    num_layers: torch.Tensor  # (B,) int64
    num_declared_colors: torch.Tensor  # (B,) int64
    valid: torch.Tensor  # (B,) bool
    programs: list[DecodedProgram]


def parse_token_sequence(
    token_ids: list[int],
    vocab: PixchronVocab = DEFAULT_VOCAB,
) -> DecodedProgram:
    """Parse a Pixchron output token sequence (starting at [CANVAS]) into a DecodedProgram."""
    n = len(token_ids)
    palette: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]
    raw_palette: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]
    layers: list[DecodedLayer] = []

    def fail(msg: str, w: int = 1, h: int = 1) -> DecodedProgram:
        return DecodedProgram(
            width=w,
            height=h,
            palette=palette,
            raw_palette=raw_palette,
            layers=layers,
            num_tokens=n,
            valid=False,
            error=msg,
        )

    i = 0
    # Allow optional leading prompt tokens if caller passes full sequence
    canvas_id = vocab.tid(CANVAS_TOKEN)
    while i < n and token_ids[i] != canvas_id:
        i += 1
    if i >= n:
        return fail("Missing [CANVAS] token")

    start_idx = i
    i += 1
    if i + 1 >= n:
        return fail("Truncated [CANVAS] dimensions")
    try:
        width = vocab.decode_val(token_ids[i])
        height = vocab.decode_val(token_ids[i + 1])
    except ValueError as exc:
        return fail(f"Invalid canvas dimensions: {exc}")
    if width < 1 or height < 1:
        return fail(f"Non-positive canvas dimensions: {width}x{height}")
    i += 2

    if i >= n or token_ids[i] != vocab.tid(PALETTE_TOKEN):
        return fail("Missing [PALETTE] token", width, height)
    i += 1

    end_pal_id = vocab.tid(END_PALETTE_TOKEN)
    while i < n and token_ids[i] != end_pal_id:
        if i + 7 >= n:
            return fail("Truncated 8-nibble RGBA entry in [PALETTE]", width, height)
        try:
            nibs = [vocab.decode_hex(token_ids[i + k]) for k in range(8)]
        except ValueError as exc:
            return fail(f"Invalid palette hex nibble token: {exc}", width, height)
        r = (nibs[0] << 4) | nibs[1]
        g = (nibs[2] << 4) | nibs[3]
        b = (nibs[4] << 4) | nibs[5]
        a = (nibs[6] << 4) | nibs[7]
        raw_palette.append((r, g, b, a))
        # Canonicalize alpha == 0 to (0, 0, 0, 0) for rendering
        palette.append((0, 0, 0, 0) if a == 0 else (r, g, b, a))
        i += 8

    if i >= n or token_ids[i] != end_pal_id:
        return fail("Missing [END_PALETTE] token", width, height)
    i += 1

    layer_id = vocab.tid(LAYER_TOKEN)
    end_layer_id = vocab.tid(END_LAYER_TOKEN)
    end_img_id = vocab.tid(END_IMAGE_TOKEN)
    quad_full_id = vocab.tid(QUAD_FULL_TOKEN)
    quad_roi_id = vocab.tid(QUAD_ROI_TOKEN)
    split_id = vocab.tid(SPLIT_TOKEN)
    keep_id = vocab.tid(KEEP_TOKEN)
    dither_id = vocab.tid(DITHER_TOKEN)
    end_quad_id = vocab.tid(END_QUAD_TOKEN)

    while i < n and token_ids[i] == layer_id:
        i += 1
        if i >= n:
            return fail("Truncated [LAYER] mode", width, height)
        mode_tok = vocab.id_to_token[token_ids[i]]
        if mode_tok not in (MODE_NORMAL_TOKEN, MODE_MIRROR_X_TOKEN, MODE_WRAP_XY_TOKEN):
            return fail(f"Invalid layer mode {mode_tok}", width, height)
        i += 1
        layer = DecodedLayer(mode=mode_tok)
        active_w = (width + 1) // 2 if mode_tok == MODE_MIRROR_X_TOKEN else width

        while i < n and token_ids[i] != end_layer_id:
            op_id = token_ids[i]
            i += 1

            if op_id in (quad_full_id, quad_roi_id):
                if op_id == quad_full_id:
                    qx, qy, qsz = 0, 0, next_pow2(max(width, height))
                else:
                    if i + 2 >= n:
                        return fail("Truncated [QUAD_ROI] header", width, height)
                    qx = vocab.decode_val(token_ids[i])
                    qy = vocab.decode_val(token_ids[i + 1])
                    qsz = vocab.decode_size(token_ids[i + 2])
                    i += 3

                quad_op = QuadOp(x=qx, y=qy, size=qsz)
                bfs: deque[tuple[int, int, int]] = deque([(qx, qy, qsz)])
                while bfs:
                    if i >= n:
                        return fail("Truncated quadtree node stream", width, height)
                    cx, cy, csz = bfs.popleft()
                    node_id = token_ids[i]
                    i += 1
                    if node_id == split_id:
                        if csz <= 1:
                            return fail("Illegal [SPLIT] on 1x1 quadrant", width, height)
                        half = csz // 2
                        for nx, ny in (
                            (cx, cy),
                            (cx + half, cy),
                            (cx, cy + half),
                            (cx + half, cy + half),
                        ):
                            if nx < active_w and ny < height:
                                bfs.append((nx, ny, half))
                    elif vocab.is_solid(node_id):
                        cidx = vocab.decode_solid(node_id)
                        if cidx >= len(palette):
                            return fail(f"Undefined palette slot C{cidx}", width, height)
                        quad_op.fills.append(("SOLID", cx, cy, csz, cidx, 0))
                    elif node_id == keep_id:
                        continue
                    elif node_id == dither_id:
                        if i + 1 >= n:
                            return fail("Truncated [DITHER] arguments", width, height)
                        ca = vocab.decode_color(token_ids[i])
                        cb = vocab.decode_color(token_ids[i + 1])
                        i += 2
                        if ca >= len(palette) or cb >= len(palette):
                            return fail("Undefined palette slot in [DITHER]", width, height)
                        quad_op.fills.append(("DITHER", cx, cy, csz, ca, cb))
                    else:
                        return fail(
                            f"Unexpected quad node {vocab.id_to_token[node_id]}",
                            width,
                            height,
                        )

                if i >= n or token_ids[i] != end_quad_id:
                    return fail("Missing [END_QUAD] token", width, height)
                i += 1
                layer.ops.append(quad_op)

            elif op_id in (
                vocab.tid(TOOL_LINE_TOKEN),
                vocab.tid(TOOL_RECT_FILL_TOKEN),
                vocab.tid(TOOL_RECT_OUTLINE_TOKEN),
                vocab.tid(TOOL_ELLIPSE_FILL_TOKEN),
                vocab.tid(TOOL_ELLIPSE_OUTLINE_TOKEN),
            ):
                if i + 4 >= n:
                    return fail("Truncated 2-point tool args", width, height)
                x0 = vocab.decode_val(token_ids[i])
                y0 = vocab.decode_val(token_ids[i + 1])
                x1 = vocab.decode_val(token_ids[i + 2])
                y1 = vocab.decode_val(token_ids[i + 3])
                cidx = vocab.decode_color(token_ids[i + 4])
                i += 5
                if cidx >= len(palette):
                    return fail(f"Undefined palette slot C{cidx}", width, height)
                layer.ops.append(
                    ToolOp(kind=vocab.id_to_token[op_id], args=(x0, y0, x1, y1), color=cidx)
                )

            elif op_id in (vocab.tid(TOOL_TRI_FILL_TOKEN), vocab.tid(TOOL_TRI_OUTLINE_TOKEN)):
                if i + 6 >= n:
                    return fail("Truncated triangle tool args", width, height)
                coords = tuple(vocab.decode_val(token_ids[i + k]) for k in range(6))
                cidx = vocab.decode_color(token_ids[i + 6])
                i += 7
                if cidx >= len(palette):
                    return fail(f"Undefined palette slot C{cidx}", width, height)
                layer.ops.append(ToolOp(kind=vocab.id_to_token[op_id], args=coords, color=cidx))

            elif op_id == vocab.tid(TOOL_TEXT_TOKEN):
                if i + 3 >= n:
                    return fail("Truncated [TOOL:TEXT] header", width, height)
                font_tok = vocab.id_to_token[token_ids[i]]
                tx = vocab.decode_val(token_ids[i + 1])
                ty = vocab.decode_val(token_ids[i + 2])
                cidx = vocab.decode_color(token_ids[i + 3])
                i += 4
                chars: list[str] = []
                end_text_id = vocab.tid(END_TEXT_TOKEN)
                while i < n and token_ids[i] != end_text_id:
                    chars.append(vocab.decode_glyph(token_ids[i]))
                    i += 1
                if i >= n or token_ids[i] != end_text_id:
                    return fail("Missing [END_TEXT]", width, height)
                i += 1
                layer.ops.append(
                    ToolOp(
                        kind=TOOL_TEXT_TOKEN,
                        args=(tx, ty),
                        color=cidx,
                        font=font_tok,
                        text="".join(chars),
                    )
                )
            else:
                return fail(f"Unknown layer op {vocab.id_to_token[op_id]}", width, height)

        if i >= n or token_ids[i] != end_layer_id:
            return fail("Missing [END_LAYER] token", width, height)
        i += 1
        layers.append(layer)

    if i >= n or token_ids[i] != end_img_id:
        return fail("Missing [END_IMAGE] token", width, height)

    return DecodedProgram(
        width=width,
        height=height,
        palette=palette,
        raw_palette=raw_palette,
        layers=layers,
        num_tokens=(i + 1) - start_idx,
        valid=True,
    )


def _bresenham_points(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        pts.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return pts


def _plot_points(
    buf: torch.Tensor,
    points: list[tuple[int, int]],
    rgba: torch.Tensor,
    w: int,
    h: int,
    mode: str,
) -> None:
    if not points:
        return
    xs: list[int] = []
    ys: list[int] = []
    for px, py in points:
        if mode == MODE_WRAP_XY_TOKEN:
            xs.append(px % w)
            ys.append(py % h)
        elif 0 <= px < w and 0 <= py < h:
            xs.append(px)
            ys.append(py)
    if not xs:
        return
    x_t = torch.tensor(xs, dtype=torch.long, device=buf.device)
    y_t = torch.tensor(ys, dtype=torch.long, device=buf.device)
    buf[:, y_t, x_t] = rgba[:, None]


def composite_layers_rgba(layers_rgba: torch.Tensor) -> torch.Tensor:
    """Porter-Duff source-over compositing for (..., L, 4, H, W) uint8 tensors.

    Returns (..., 4, H, W) uint8 tensor with alpha == 0 canonicalized to (0, 0, 0, 0).
    """
    if layers_rgba.shape[-4] == 0:
        out_shape = list(layers_rgba.shape[:-4]) + list(layers_rgba.shape[-3:])
        return torch.zeros(out_shape, dtype=torch.uint8, device=layers_rgba.device)

    lf = layers_rgba.to(torch.float32) / 255.0
    rgb_out = torch.zeros_like(lf[..., 0, :3, :, :])
    a_out = torch.zeros_like(lf[..., 0, 3:4, :, :])

    num_l = lf.shape[-4]
    for idx in range(num_l):
        src_rgb = lf[..., idx, :3, :, :]
        src_a = lf[..., idx, 3:4, :, :]
        inv_src_a = 1.0 - src_a
        new_a = src_a + a_out * inv_src_a
        # Premultiplied source-over then un-premultiply safely
        prem = src_rgb * src_a + rgb_out * a_out * inv_src_a
        rgb_out = torch.where(new_a > 1e-6, prem / new_a.clamp(min=1e-6), torch.zeros_like(prem))
        a_out = new_a

    rgba_f = torch.cat([rgb_out, a_out], dim=-3).clamp(0.0, 1.0)
    rgba_u8 = torch.round(rgba_f * 255.0).to(torch.uint8)
    # Canonicalize alpha == 0 pixels to (0, 0, 0, 0)
    transparent = rgba_u8[..., 3:4, :, :] == 0
    rgba_u8 = torch.where(transparent.expand_as(rgba_u8), torch.zeros_like(rgba_u8), rgba_u8)
    return rgba_u8


def rasterize_program(
    program: DecodedProgram,
    device: torch.device | str = "cpu",
) -> RasterizedImage:
    """Rasterize a single DecodedProgram into per-layer and composited RGBA uint8 tensors."""
    dev = torch.device(device)
    w, h = program.width, program.height
    if not program.valid or program.num_layers == 0:
        empty_layers = torch.zeros((0, 4, h, w), dtype=torch.uint8, device=dev)
        empty_comp = torch.zeros((4, h, w), dtype=torch.uint8, device=dev)
        return RasterizedImage(
            width=w,
            height=h,
            num_layers=0,
            palette=program.palette,
            layers_rgba=empty_layers,
            composite_rgba=empty_comp,
            valid=program.valid,
            error=program.error,
        )

    pal_t = torch.tensor(program.palette, dtype=torch.uint8, device=dev)  # (P, 4)
    rendered_layers: list[torch.Tensor] = []

    for layer in program.layers:
        buf = torch.zeros((4, h, w), dtype=torch.uint8, device=dev)
        for op in layer.ops:
            if isinstance(op, QuadOp):
                for kind, qx, qy, qsz, c1, c2 in op.fills:
                    x0 = max(0, qx)
                    y0 = max(0, qy)
                    x1 = min(w, qx + qsz)
                    y1 = min(h, qy + qsz)
                    if x0 >= x1 or y0 >= y1:
                        continue
                    if kind == "SOLID":
                        buf[:, y0:y1, x0:x1] = pal_t[c1][:, None, None]
                    elif kind == "DITHER":
                        yy = torch.arange(y0, y1, device=dev)[:, None]
                        xx = torch.arange(x0, x1, device=dev)[None, :]
                        checker = ((yy + xx) & 1) == 0  # (dy, dx)
                        ca_col = pal_t[c1][:, None, None]
                        cb_col = pal_t[c2][:, None, None]
                        buf[:, y0:y1, x0:x1] = torch.where(checker[None, :, :], ca_col, cb_col)
            elif isinstance(op, ToolOp):
                rgba = pal_t[op.color]
                if op.kind == TOOL_LINE_TOKEN:
                    x0, y0, x1, y1 = op.args
                    _plot_points(buf, _bresenham_points(x0, y0, x1, y1), rgba, w, h, layer.mode)
                elif op.kind in (TOOL_RECT_FILL_TOKEN, TOOL_RECT_OUTLINE_TOKEN):
                    x0, y0, x1, y1 = op.args
                    lx, rx = min(x0, x1), max(x0, x1)
                    ty, by = min(y0, y1), max(y0, y1)
                    if op.kind == TOOL_RECT_FILL_TOKEN:
                        buf[:, max(0, ty) : min(h, by + 1), max(0, lx) : min(w, rx + 1)] = rgba[
                            :, None, None
                        ]
                    else:
                        pts = (
                            _bresenham_points(lx, ty, rx, ty)
                            + _bresenham_points(rx, ty, rx, by)
                            + _bresenham_points(rx, by, lx, by)
                            + _bresenham_points(lx, by, lx, ty)
                        )
                        _plot_points(buf, pts, rgba, w, h, layer.mode)
                elif op.kind in (TOOL_TRI_FILL_TOKEN, TOOL_TRI_OUTLINE_TOKEN):
                    x0, y0, x1, y1, x2, y2 = op.args
                    if op.kind == TOOL_TRI_OUTLINE_TOKEN:
                        pts = (
                            _bresenham_points(x0, y0, x1, y1)
                            + _bresenham_points(x1, y1, x2, y2)
                            + _bresenham_points(x2, y2, x0, y0)
                        )
                        _plot_points(buf, pts, rgba, w, h, layer.mode)
                    else:
                        min_x = max(0, min(x0, x1, x2))
                        max_x = min(w - 1, max(x0, x1, x2))
                        min_y = max(0, min(y0, y1, y2))
                        max_y = min(h - 1, max(y0, y1, y2))
                        if min_x <= max_x and min_y <= max_y:
                            yy = torch.arange(min_y, max_y + 1, device=dev)[:, None]
                            xx = torch.arange(min_x, max_x + 1, device=dev)[None, :]
                            e0 = (xx - x1) * (y0 - y1) - (x0 - x1) * (yy - y1)
                            e1 = (xx - x2) * (y1 - y2) - (x1 - x2) * (yy - y2)
                            e2 = (xx - x0) * (y2 - y0) - (x2 - x0) * (yy - y0)
                            inside = ((e0 >= 0) & (e1 >= 0) & (e2 >= 0)) | (
                                (e0 <= 0) & (e1 <= 0) & (e2 <= 0)
                            )
                            region = buf[:, min_y : max_y + 1, min_x : max_x + 1]
                            buf[:, min_y : max_y + 1, min_x : max_x + 1] = torch.where(
                                inside[None, :, :], rgba[:, None, None], region
                            )
                elif op.kind in (TOOL_ELLIPSE_FILL_TOKEN, TOOL_ELLIPSE_OUTLINE_TOKEN):
                    x0, y0, x1, y1 = op.args
                    lx, rx = min(x0, x1), max(x0, x1)
                    ty, by = min(y0, y1), max(y0, y1)
                    cx = 0.5 * (lx + rx)
                    cy = 0.5 * (ty + by)
                    rx_f = max(0.5, 0.5 * (rx - lx) + 0.5)
                    ry_f = max(0.5, 0.5 * (by - ty) + 0.5)
                    min_x, max_x = max(0, lx), min(w - 1, rx)
                    min_y, max_y = max(0, ty), min(h - 1, by)
                    if min_x <= max_x and min_y <= max_y:
                        yy = torch.arange(min_y, max_y + 1, device=dev, dtype=torch.float32)[
                            :, None
                        ]
                        xx = torch.arange(min_x, max_x + 1, device=dev, dtype=torch.float32)[
                            None, :
                        ]
                        d = ((xx - cx) / rx_f) ** 2 + ((yy - cy) / ry_f) ** 2
                        if op.kind == TOOL_ELLIPSE_FILL_TOKEN:
                            mask = d <= 1.0
                        else:
                            inner_rx = max(0.01, rx_f - 1.0)
                            inner_ry = max(0.01, ry_f - 1.0)
                            d_in = ((xx - cx) / inner_rx) ** 2 + ((yy - cy) / inner_ry) ** 2
                            mask = (d <= 1.0) & (d_in >= 1.0)
                        region = buf[:, min_y : max_y + 1, min_x : max_x + 1]
                        buf[:, min_y : max_y + 1, min_x : max_x + 1] = torch.where(
                            mask[None, :, :], rgba[:, None, None], region
                        )
                elif op.kind == TOOL_TEXT_TOKEN:
                    cursor_x, cursor_y = op.args
                    pts = []
                    for ch in op.text:
                        adv_x, _, glyph_pts = get_glyph_pixels(op.font, ch)
                        for gx, gy in glyph_pts:
                            pts.append((cursor_x + gx, cursor_y + gy))
                        cursor_x += adv_x
                    _plot_points(buf, pts, rgba, w, h, layer.mode)

        if layer.mode == MODE_MIRROR_X_TOKEN and w > 1:
            half_w = w // 2
            buf[:, :, w - half_w :] = torch.flip(buf[:, :, :half_w], dims=[-1])

        rendered_layers.append(buf)

    layers_rgba = torch.stack(rendered_layers, dim=0)  # (L, 4, H, W)
    composite_rgba = composite_layers_rgba(layers_rgba)  # (4, H, W)
    return RasterizedImage(
        width=w,
        height=h,
        num_layers=len(rendered_layers),
        palette=program.palette,
        layers_rgba=layers_rgba,
        composite_rgba=composite_rgba,
        valid=True,
    )


def rasterize_batch(
    sequences: list[list[int]],
    max_layers: int = 4,
    vocab: PixchronVocab = DEFAULT_VOCAB,
    device: torch.device | str = "cpu",
) -> RasterizedBatch:
    """Parse and rasterize a batch of token sequences into a unified GPU tensor.

    Returns tensors of shape ``(B, MaxLayers, 4, MaxH, MaxW)`` and ``(B, 4, MaxH, MaxW)``.
    Fast vectorized GPU path is used automatically when every sequence in the batch consists
    of single-fill root layers (Stage 0).
    """
    dev = torch.device(device)
    programs = [parse_token_sequence(seq, vocab=vocab) for seq in sequences]
    bsz = len(programs)

    max_h = max((p.height for p in programs if p.valid), default=1)
    max_w = max((p.width for p in programs if p.valid), default=1)

    widths = torch.tensor([p.width for p in programs], dtype=torch.long, device=dev)
    heights = torch.tensor([p.height for p in programs], dtype=torch.long, device=dev)
    num_layers_t = torch.tensor([p.num_layers for p in programs], dtype=torch.long, device=dev)
    num_colors_t = torch.tensor(
        [p.num_declared_colors for p in programs], dtype=torch.long, device=dev
    )
    valid_t = torch.tensor([p.valid for p in programs], dtype=torch.bool, device=dev)

    # Check if we can take the ultra-fast fully-vectorized flat-layer GPU path (Stage 0!)
    is_flat_batch = True
    for p in programs:
        if not p.valid:
            continue
        if p.num_layers > max_layers:
            is_flat_batch = False
            break
        for layer in p.layers:
            if (
                len(layer.ops) != 1
                or not isinstance(layer.ops[0], QuadOp)
                or len(layer.ops[0].fills) != 1
                or layer.ops[0].fills[0][0] != "SOLID"
                or layer.ops[0].fills[0][1] != 0
                or layer.ops[0].fills[0][2] != 0
                or layer.ops[0].fills[0][3] < max(p.width, p.height)
            ):
                is_flat_batch = False
                break
        if not is_flat_batch:
            break

    layers_out = torch.zeros((bsz, max_layers, 4, max_h, max_w), dtype=torch.uint8, device=dev)

    if is_flat_batch:
        # Single vectorized tensor scatter on GPU: zero per-pixel Python loops!
        flat_rgba = torch.zeros((bsz, max_layers, 4), dtype=torch.uint8)
        for b, p in enumerate(programs):
            if not p.valid:
                continue
            for l_idx, layer in enumerate(p.layers):
                cidx = layer.ops[0].fills[0][4]  # type: ignore[union-attr]
                r, g, b_ch, a = p.palette[cidx]
                flat_rgba[b, l_idx, 0] = r
                flat_rgba[b, l_idx, 1] = g
                flat_rgba[b, l_idx, 2] = b_ch
                flat_rgba[b, l_idx, 3] = a
        flat_rgba_dev = flat_rgba.to(dev, non_blocking=True)
        ys = torch.arange(max_h, device=dev)[None, None, None, :, None]
        xs = torch.arange(max_w, device=dev)[None, None, None, None, :]
        in_bounds = (ys < heights[:, None, None, None, None]) & (
            xs < widths[:, None, None, None, None]
        )
        layers_out = torch.where(in_bounds, flat_rgba_dev[:, :, :, None, None], layers_out)
        comp_out = composite_layers_rgba(layers_out)
        return RasterizedBatch(
            layers_rgba=layers_out,
            composite_rgba=comp_out,
            widths=widths,
            heights=heights,
            num_layers=num_layers_t,
            num_declared_colors=num_colors_t,
            valid=valid_t,
            programs=programs,
        )

    # General multi-op path (BFS quadtrees, dithering, procedural tools):
    # Render per-program layers on fast CPU memory to avoid thousands of tiny CUDA slice launches,
    # then transfer the single packed batch tensor to `dev` and composite in one GPU kernel!
    layers_cpu = torch.zeros((bsz, max_layers, 4, max_h, max_w), dtype=torch.uint8)
    for b, p in enumerate(programs):
        if not p.valid or p.num_layers == 0:
            continue
        img_cpu = rasterize_program(p, device="cpu")
        k = min(img_cpu.num_layers, max_layers)
        if k > 0:
            layers_cpu[b, :k, :, : p.height, : p.width] = img_cpu.layers_rgba[:k]

    layers_out = layers_cpu.to(dev, non_blocking=True)
    comp_out = composite_layers_rgba(layers_out)

    return RasterizedBatch(
        layers_rgba=layers_out,
        composite_rgba=comp_out,
        widths=widths,
        heights=heights,
        num_layers=num_layers_t,
        num_declared_colors=num_colors_t,
        valid=valid_t,
        programs=programs,
    )
