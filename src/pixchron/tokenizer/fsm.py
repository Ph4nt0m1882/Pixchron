"""Deterministic Finite-State Machine (FSM) for Pixchron v3 grammar logit masking."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto

import torch

from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    DEFAULT_VOCAB,
    DITHER_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    END_TEXT_TOKEN,
    FONT_3X5_TOKEN,
    FONT_5X7_TOKEN,
    GLYPH_ASCII_END,
    GLYPH_ASCII_START,
    KEEP_TOKEN,
    LAYER_TOKEN,
    MAX_CANVAS_SIZE,
    MAX_PALETTE_SLOTS,
    MODE_MIRROR_X_TOKEN,
    MODE_NORMAL_TOKEN,
    MODE_WRAP_XY_TOKEN,
    NUM_HEX_NIBBLES,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    QUAD_ROI_TOKEN,
    QUAD_SIZES,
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


@dataclass(frozen=True)
class StageGrammarConfig:
    """Curriculum gating flags controlling which grammar capabilities are unmasked."""

    name: str
    allow_split: bool = False
    allow_dither: bool = False
    allow_keep: bool = False
    allow_quad_roi: bool = False
    allow_tools: bool = False
    allow_mirror_x: bool = False
    allow_wrap_xy: bool = False
    max_layers: int = 4
    max_palette_colors: int = 4  # Declared colors C1..Cn (C0 is always implicit)
    max_ops_per_layer: int = 1
    max_quad_splits: int = 0
    max_text_len: int = 32
    min_canvas_size: int = 1
    max_canvas_size: int = MAX_CANVAS_SIZE

    @classmethod
    def stage0(
        cls,
        max_canvas_size: int = 64,
        max_layers: int = 4,
        max_palette_colors: int = 4,
    ) -> StageGrammarConfig:
        """Stage 0: Canvas, hex-nibble palette, flat root fill, and single-layer discipline."""
        return cls(
            name="stage0",
            allow_split=False,
            allow_dither=False,
            allow_keep=False,
            allow_quad_roi=False,
            allow_tools=False,
            allow_mirror_x=False,
            allow_wrap_xy=False,
            max_layers=max_layers,
            max_palette_colors=max_palette_colors,
            max_ops_per_layer=1,
            max_quad_splits=0,
            max_canvas_size=max_canvas_size,
        )

    @classmethod
    def stage1a(
        cls,
        max_canvas_size: int = 64,
        max_ops_per_layer: int = 1,
        max_quad_splits: int = 96,
        allow_quad_roi: bool = False,
    ) -> StageGrammarConfig:
        """Stage 1A: Freehand BFS Quadtree only (pencil first, tools masked out)."""
        return cls(
            name="stage1a",
            allow_split=True,
            allow_dither=True,
            allow_keep=False,
            allow_quad_roi=allow_quad_roi,
            allow_tools=False,
            allow_mirror_x=False,
            allow_wrap_xy=False,
            max_layers=4,
            max_palette_colors=8,
            max_ops_per_layer=max_ops_per_layer,
            max_quad_splits=max_quad_splits,
            max_canvas_size=max_canvas_size,
        )

    @classmethod
    def stage1b(cls, max_canvas_size: int = 64) -> StageGrammarConfig:
        """Stage 1B: Freehand + procedural tools + non-destructive KEEP refinement."""
        return cls(
            name="stage1b",
            allow_split=True,
            allow_dither=True,
            allow_keep=True,
            allow_quad_roi=True,
            allow_tools=True,
            allow_mirror_x=False,
            allow_wrap_xy=False,
            max_layers=4,
            max_palette_colors=32,
            max_ops_per_layer=16,
            max_quad_splits=256,
            max_canvas_size=max_canvas_size,
        )

    @classmethod
    def full(cls, max_canvas_size: int = MAX_CANVAS_SIZE) -> StageGrammarConfig:
        """Stages 2–4: Full multi-layer grammar with MIRROR_X, WRAP_XY, and full palette."""
        return cls(
            name="full",
            allow_split=True,
            allow_dither=True,
            allow_keep=True,
            allow_quad_roi=True,
            allow_tools=True,
            allow_mirror_x=True,
            allow_wrap_xy=True,
            max_layers=8,
            max_palette_colors=MAX_PALETTE_SLOTS - 1,
            max_ops_per_layer=64,
            max_quad_splits=1024,
            max_canvas_size=max_canvas_size,
        )


class FSMState(Enum):
    EXPECT_CANVAS = auto()
    EXPECT_W = auto()
    EXPECT_H = auto()
    EXPECT_PALETTE = auto()
    IN_PALETTE_NEXT = auto()  # [END_PALETTE] or R_hi ([H:0..F])
    PALETTE_NIBBLE = auto()  # Remaining 7 hex nibbles (R_lo .. A_lo)
    EXPECT_LAYER_OR_END = auto()
    EXPECT_MODE = auto()
    IN_LAYER_OP = auto()
    QUAD_ROI_X = auto()
    QUAD_ROI_Y = auto()
    QUAD_ROI_SIZE = auto()
    IN_QUAD_NODE = auto()
    DITHER_CA = auto()
    DITHER_CB = auto()
    EXPECT_END_QUAD = auto()
    TOOL_ARG_X = auto()
    TOOL_ARG_Y = auto()
    TOOL_ARG_COLOR = auto()
    TOOL_TEXT_FONT = auto()
    TOOL_TEXT_GLYPH = auto()
    DONE = auto()


@dataclass
class PixchronFSM:
    """Stateful grammar automaton producing exact allowed-token masks at each step."""

    config: StageGrammarConfig
    vocab: PixchronVocab = DEFAULT_VOCAB

    state: FSMState = FSMState.EXPECT_CANVAS
    canvas_w: int = 0
    canvas_h: int = 0
    num_palette_colors: int = 0  # Count of declared colors C1..Cn (C0 is implicit)
    palette_nibbles_remaining: int = 0
    num_layers: int = 0
    layer_mode: str = MODE_NORMAL_TOKEN
    ops_in_layer: int = 0
    splits_in_quad: int = 0
    bfs_queue: deque[tuple[int, int, int]] = field(default_factory=deque)
    dither_ca: int = -1
    tool_arg_queue: deque[FSMState] = field(default_factory=deque)
    text_glyphs_emitted: int = 0

    @property
    def is_done(self) -> bool:
        return self.state == FSMState.DONE

    def _active_width(self) -> int:
        if self.layer_mode == MODE_MIRROR_X_TOKEN:
            return (self.canvas_w + 1) // 2
        return self.canvas_w

    def fill_mask(self, mask: torch.Tensor) -> None:
        """Populate a 1D bool tensor of length `vocab.size` in-place (True = allowed)."""
        mask.zero_()
        v = self.vocab
        s = self.state

        if s == FSMState.DONE:
            mask[v.tid(END_IMAGE_TOKEN)] = True
            return

        if s == FSMState.EXPECT_CANVAS:
            mask[v.tid(CANVAS_TOKEN)] = True
        elif s in (FSMState.EXPECT_W, FSMState.EXPECT_H):
            lo = max(1, self.config.min_canvas_size)
            hi = min(MAX_CANVAS_SIZE, self.config.max_canvas_size)
            mask[v.val_offset + lo : v.val_offset + hi + 1] = True
        elif s == FSMState.EXPECT_PALETTE:
            mask[v.tid(PALETTE_TOKEN)] = True
        elif s == FSMState.IN_PALETTE_NEXT:
            mask[v.tid(END_PALETTE_TOKEN)] = True
            if self.num_palette_colors < min(self.config.max_palette_colors, MAX_PALETTE_SLOTS - 1):
                # Start a new color entry by emitting R_hi in [H:0..F]
                mask[v.hex_offset : v.hex_offset + NUM_HEX_NIBBLES] = True
        elif s == FSMState.PALETTE_NIBBLE:
            mask[v.hex_offset : v.hex_offset + NUM_HEX_NIBBLES] = True
        elif s == FSMState.EXPECT_LAYER_OR_END:
            if self.num_layers == 0:
                mask[v.tid(LAYER_TOKEN)] = True
            else:
                mask[v.tid(END_IMAGE_TOKEN)] = True
                if self.num_layers < self.config.max_layers:
                    mask[v.tid(LAYER_TOKEN)] = True
        elif s == FSMState.EXPECT_MODE:
            mask[v.tid(MODE_NORMAL_TOKEN)] = True
            if self.config.allow_mirror_x:
                mask[v.tid(MODE_MIRROR_X_TOKEN)] = True
            if self.config.allow_wrap_xy:
                mask[v.tid(MODE_WRAP_XY_TOKEN)] = True
        elif s == FSMState.IN_LAYER_OP:
            if self.ops_in_layer > 0:
                mask[v.tid(END_LAYER_TOKEN)] = True
            if self.ops_in_layer < self.config.max_ops_per_layer:
                mask[v.tid(QUAD_FULL_TOKEN)] = True
                if self.config.allow_quad_roi:
                    mask[v.tid(QUAD_ROI_TOKEN)] = True
                if self.config.allow_tools:
                    for tok in (
                        TOOL_LINE_TOKEN,
                        TOOL_RECT_FILL_TOKEN,
                        TOOL_RECT_OUTLINE_TOKEN,
                        TOOL_TRI_FILL_TOKEN,
                        TOOL_TRI_OUTLINE_TOKEN,
                        TOOL_ELLIPSE_FILL_TOKEN,
                        TOOL_ELLIPSE_OUTLINE_TOKEN,
                        TOOL_TEXT_TOKEN,
                    ):
                        mask[v.tid(tok)] = True
        elif s == FSMState.QUAD_ROI_X:
            mask[v.val_offset : v.val_offset + self._active_width()] = True
        elif s == FSMState.QUAD_ROI_Y:
            mask[v.val_offset : v.val_offset + self.canvas_h] = True
        elif s == FSMState.QUAD_ROI_SIZE:
            max_dim = next_pow2(max(self.canvas_w, self.canvas_h))
            for idx, sz in enumerate(QUAD_SIZES):
                if sz <= max(2, max_dim):
                    mask[v.size_offset + idx] = True
        elif s == FSMState.IN_QUAD_NODE:
            _, _, qsize = self.bfs_queue[0]
            mask[v.solid_offset : v.solid_offset + self.num_palette_colors + 1] = True
            if (
                self.config.allow_split
                and qsize > 1
                and self.splits_in_quad < self.config.max_quad_splits
            ):
                mask[v.tid(SPLIT_TOKEN)] = True
            if self.config.allow_keep:
                mask[v.tid(KEEP_TOKEN)] = True
            if self.config.allow_dither and self.num_palette_colors >= 1:
                mask[v.tid(DITHER_TOKEN)] = True
        elif s == FSMState.DITHER_CA:
            mask[v.color_offset : v.color_offset + self.num_palette_colors + 1] = True
        elif s == FSMState.DITHER_CB:
            mask[v.color_offset : v.color_offset + self.num_palette_colors + 1] = True
            if 0 <= self.dither_ca <= self.num_palette_colors:
                mask[v.color_offset + self.dither_ca] = False
        elif s == FSMState.EXPECT_END_QUAD:
            mask[v.tid(END_QUAD_TOKEN)] = True
        elif s == FSMState.TOOL_ARG_X:
            mask[v.val_offset : v.val_offset + self.canvas_w] = True
        elif s == FSMState.TOOL_ARG_Y:
            mask[v.val_offset : v.val_offset + self.canvas_h] = True
        elif s == FSMState.TOOL_ARG_COLOR:
            mask[v.color_offset : v.color_offset + self.num_palette_colors + 1] = True
        elif s == FSMState.TOOL_TEXT_FONT:
            mask[v.tid(FONT_3X5_TOKEN)] = True
            mask[v.tid(FONT_5X7_TOKEN)] = True
        elif s == FSMState.TOOL_TEXT_GLYPH:
            if self.text_glyphs_emitted > 0:
                mask[v.tid(END_TEXT_TOKEN)] = True
            if self.text_glyphs_emitted < self.config.max_text_len:
                n_glyphs = GLYPH_ASCII_END - GLYPH_ASCII_START + 1
                mask[v.glyph_offset : v.glyph_offset + n_glyphs] = True

    def allowed_mask(self, device: torch.device | str = "cpu") -> torch.Tensor:
        mask = torch.zeros(self.vocab.size, dtype=torch.bool, device=device)
        self.fill_mask(mask)
        return mask

    def active_quad_features(self) -> tuple[float, float, float, float, float, float, float, float]:
        """Return 8D normalized 2D spatial coords of the active BFS quadrant (zeros if inactive)."""
        if self.state != FSMState.IN_QUAD_NODE or not self.bfs_queue:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        qx, qy, qsz = self.bfs_queue[0]
        w = float(max(1, self.canvas_w))
        h = float(max(1, self.canvas_h))
        return (
            1.0,
            (qx + 0.5 * qsz) / w,
            (qy + 0.5 * qsz) / h,
            qx / w,
            qy / h,
            qsz / w,
            qsz / h,
            math.log2(max(1, qsz)) / 8.0,
        )

    def _advance_quad_or_finish(self) -> None:
        if self.bfs_queue:
            self.state = FSMState.IN_QUAD_NODE
        else:
            self.state = FSMState.EXPECT_END_QUAD

    def _advance_tool_queue(self) -> None:
        if self.tool_arg_queue:
            self.state = self.tool_arg_queue.popleft()
        else:
            self.ops_in_layer += 1
            self.state = FSMState.IN_LAYER_OP

    def step(self, token_id: int) -> None:
        """Advance FSM state by one emitted token ID."""
        v = self.vocab
        s = self.state

        if s == FSMState.DONE:
            return

        if s == FSMState.EXPECT_CANVAS:
            if token_id != v.tid(CANVAS_TOKEN):
                raise ValueError(f"Expected [CANVAS], got {v.id_to_token[token_id]}")
            self.state = FSMState.EXPECT_W
        elif s == FSMState.EXPECT_W:
            self.canvas_w = v.decode_val(token_id)
            if self.canvas_w < 1:
                raise ValueError("Canvas width must be >= 1")
            self.state = FSMState.EXPECT_H
        elif s == FSMState.EXPECT_H:
            self.canvas_h = v.decode_val(token_id)
            if self.canvas_h < 1:
                raise ValueError("Canvas height must be >= 1")
            self.state = FSMState.EXPECT_PALETTE
        elif s == FSMState.EXPECT_PALETTE:
            if token_id != v.tid(PALETTE_TOKEN):
                raise ValueError(f"Expected [PALETTE], got {v.id_to_token[token_id]}")
            self.state = FSMState.IN_PALETTE_NEXT
        elif s == FSMState.IN_PALETTE_NEXT:
            if token_id == v.tid(END_PALETTE_TOKEN):
                self.state = FSMState.EXPECT_LAYER_OR_END
            elif v.is_hex(token_id):
                self.palette_nibbles_remaining = 7
                self.state = FSMState.PALETTE_NIBBLE
            else:
                raise ValueError(f"Invalid palette token: {v.id_to_token[token_id]}")
        elif s == FSMState.PALETTE_NIBBLE:
            _ = v.decode_hex(token_id)
            self.palette_nibbles_remaining -= 1
            if self.palette_nibbles_remaining <= 0:
                self.num_palette_colors += 1
                self.state = FSMState.IN_PALETTE_NEXT
        elif s == FSMState.EXPECT_LAYER_OR_END:
            if token_id == v.tid(LAYER_TOKEN):
                self.num_layers += 1
                self.ops_in_layer = 0
                self.state = FSMState.EXPECT_MODE
            elif token_id == v.tid(END_IMAGE_TOKEN):
                self.state = FSMState.DONE
            else:
                raise ValueError(f"Expected [LAYER] or [END_IMAGE], got {v.id_to_token[token_id]}")
        elif s == FSMState.EXPECT_MODE:
            tok = v.id_to_token[token_id]
            if tok not in (MODE_NORMAL_TOKEN, MODE_MIRROR_X_TOKEN, MODE_WRAP_XY_TOKEN):
                raise ValueError(f"Invalid layer mode: {tok}")
            self.layer_mode = tok
            self.state = FSMState.IN_LAYER_OP
        elif s == FSMState.IN_LAYER_OP:
            if token_id == v.tid(END_LAYER_TOKEN):
                self.state = FSMState.EXPECT_LAYER_OR_END
            elif token_id == v.tid(QUAD_FULL_TOKEN):
                root_size = next_pow2(max(self.canvas_w, self.canvas_h))
                self.bfs_queue.clear()
                self.bfs_queue.append((0, 0, root_size))
                self.splits_in_quad = 0
                self.state = FSMState.IN_QUAD_NODE
            elif token_id == v.tid(QUAD_ROI_TOKEN):
                self.bfs_queue.clear()
                self.splits_in_quad = 0
                self.state = FSMState.QUAD_ROI_X
            elif token_id in (
                v.tid(TOOL_LINE_TOKEN),
                v.tid(TOOL_RECT_FILL_TOKEN),
                v.tid(TOOL_RECT_OUTLINE_TOKEN),
                v.tid(TOOL_ELLIPSE_FILL_TOKEN),
                v.tid(TOOL_ELLIPSE_OUTLINE_TOKEN),
            ):
                self.tool_arg_queue = deque(
                    [
                        FSMState.TOOL_ARG_X,
                        FSMState.TOOL_ARG_Y,
                        FSMState.TOOL_ARG_X,
                        FSMState.TOOL_ARG_Y,
                        FSMState.TOOL_ARG_COLOR,
                    ]
                )
                self._advance_tool_queue()
            elif token_id in (v.tid(TOOL_TRI_FILL_TOKEN), v.tid(TOOL_TRI_OUTLINE_TOKEN)):
                self.tool_arg_queue = deque(
                    [
                        FSMState.TOOL_ARG_X,
                        FSMState.TOOL_ARG_Y,
                        FSMState.TOOL_ARG_X,
                        FSMState.TOOL_ARG_Y,
                        FSMState.TOOL_ARG_X,
                        FSMState.TOOL_ARG_Y,
                        FSMState.TOOL_ARG_COLOR,
                    ]
                )
                self._advance_tool_queue()
            elif token_id == v.tid(TOOL_TEXT_TOKEN):
                self.text_glyphs_emitted = 0
                self.tool_arg_queue = deque(
                    [
                        FSMState.TOOL_TEXT_FONT,
                        FSMState.TOOL_ARG_X,
                        FSMState.TOOL_ARG_Y,
                        FSMState.TOOL_ARG_COLOR,
                        FSMState.TOOL_TEXT_GLYPH,
                    ]
                )
                self._advance_tool_queue()
            else:
                raise ValueError(f"Unexpected layer op: {v.id_to_token[token_id]}")
        elif s == FSMState.QUAD_ROI_X:
            self._roi_x = v.decode_val(token_id)
            self.state = FSMState.QUAD_ROI_Y
        elif s == FSMState.QUAD_ROI_Y:
            self._roi_y = v.decode_val(token_id)
            self.state = FSMState.QUAD_ROI_SIZE
        elif s == FSMState.QUAD_ROI_SIZE:
            sz = v.decode_size(token_id)
            self.bfs_queue.append((self._roi_x, self._roi_y, sz))
            self.state = FSMState.IN_QUAD_NODE
        elif s == FSMState.IN_QUAD_NODE:
            qx, qy, qsize = self.bfs_queue.popleft()
            if token_id == v.tid(SPLIT_TOKEN):
                if qsize <= 1:
                    raise ValueError("Cannot [SPLIT] a 1x1 quadrant")
                self.splits_in_quad += 1
                half = qsize // 2
                active_w = self._active_width()
                for cx, cy in (
                    (qx, qy),
                    (qx + half, qy),
                    (qx, qy + half),
                    (qx + half, cy_off := qy + half),
                ):
                    if cx < active_w and cy < self.canvas_h:
                        self.bfs_queue.append((cx, cy, half))
                _ = cy_off
                self._advance_quad_or_finish()
            elif v.is_solid(token_id) or token_id == v.tid(KEEP_TOKEN):
                self._advance_quad_or_finish()
            elif token_id == v.tid(DITHER_TOKEN):
                self.dither_ca = -1
                self.state = FSMState.DITHER_CA
            else:
                raise ValueError(f"Invalid quad node token: {v.id_to_token[token_id]}")
        elif s == FSMState.DITHER_CA:
            self.dither_ca = v.decode_color(token_id)
            self.state = FSMState.DITHER_CB
        elif s == FSMState.DITHER_CB:
            cb = v.decode_color(token_id)
            if cb == self.dither_ca:
                raise ValueError("Dither colors Ca and Cb must differ")
            self._advance_quad_or_finish()
        elif s == FSMState.EXPECT_END_QUAD:
            if token_id != v.tid(END_QUAD_TOKEN):
                raise ValueError(f"Expected [END_QUAD], got {v.id_to_token[token_id]}")
            self.ops_in_layer += 1
            self.state = FSMState.IN_LAYER_OP
        elif s in (FSMState.TOOL_ARG_X, FSMState.TOOL_ARG_Y):
            _ = v.decode_val(token_id)
            self._advance_tool_queue()
        elif s == FSMState.TOOL_ARG_COLOR:
            _ = v.decode_color(token_id)
            self._advance_tool_queue()
        elif s == FSMState.TOOL_TEXT_FONT:
            if token_id not in (v.tid(FONT_3X5_TOKEN), v.tid(FONT_5X7_TOKEN)):
                raise ValueError(f"Invalid font token: {v.id_to_token[token_id]}")
            self._advance_tool_queue()
        elif s == FSMState.TOOL_TEXT_GLYPH:
            if token_id == v.tid(END_TEXT_TOKEN):
                self.ops_in_layer += 1
                self.state = FSMState.IN_LAYER_OP
            elif v.is_glyph(token_id):
                self.text_glyphs_emitted += 1
            else:
                raise ValueError(f"Invalid text glyph token: {v.id_to_token[token_id]}")


def build_batch_fsm_mask(
    fsms: list[PixchronFSM],
    device: torch.device | str = "cpu",
    pin_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a (Batch, Vocab) boolean mask tensor for a batch of active FSMs."""
    target_dev = torch.device(device)
    vocab_size = fsms[0].vocab.size
    bsz = len(fsms)
    if (
        target_dev.type == "cuda"
        and pin_buffer is not None
        and pin_buffer.shape == (bsz, vocab_size)
    ):
        mask_cpu = pin_buffer
        for idx, fsm in enumerate(fsms):
            fsm.fill_mask(mask_cpu[idx])
        return mask_cpu.to(device=target_dev, non_blocking=True)

    mask_cpu = torch.zeros((bsz, vocab_size), dtype=torch.bool)
    for idx, fsm in enumerate(fsms):
        fsm.fill_mask(mask_cpu[idx])
    return mask_cpu.to(device=target_dev)


def build_batch_quad_features(
    fsms: list[PixchronFSM],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build a `(Batch, 8)` float32 tensor of active BFS quadrant 2D spatial features."""
    feats = torch.tensor([fsm.active_quad_features() for fsm in fsms], dtype=torch.float32)
    return feats.to(device=torch.device(device), non_blocking=True)
