"""Pixchron discrete token grammar definitions and vocabulary layout (v3: [H:0..F] + [ALIAS:*])."""

from __future__ import annotations

from dataclasses import dataclass

MAX_CANVAS_SIZE = 256
MAX_PALETTE_SLOTS = 128  # C0 (transparent) + C1..C127
NUM_HEX_NIBBLES = 16  # [H:0]..[H:F] dedicated to RGBA color channels
MAX_PROMPT_ALIASES = 32  # [ALIAS:0]..[ALIAS:31] dynamic prompt-bound palette aliases
QUAD_SIZES: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)
GLYPH_ASCII_START = 32
GLYPH_ASCII_END = 126  # inclusive (95 printable ASCII chars)

# Core structural & control tokens
PAD_TOKEN = "[PAD]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
PROMPT_TOKEN = "[PROMPT]"
END_PROMPT_TOKEN = "[END_PROMPT]"
HEX_TOKEN = "[HEX]"

CANVAS_TOKEN = "[CANVAS]"
PALETTE_TOKEN = "[PALETTE]"
END_PALETTE_TOKEN = "[END_PALETTE]"
LAYER_TOKEN = "[LAYER]"
END_LAYER_TOKEN = "[END_LAYER]"
END_IMAGE_TOKEN = "[END_IMAGE]"

MODE_NORMAL_TOKEN = "[MODE:NORMAL]"
MODE_MIRROR_X_TOKEN = "[MODE:MIRROR_X]"
MODE_WRAP_XY_TOKEN = "[MODE:WRAP_XY]"

QUAD_FULL_TOKEN = "[QUAD_FULL]"
QUAD_ROI_TOKEN = "[QUAD_ROI]"
SPLIT_TOKEN = "[SPLIT]"
KEEP_TOKEN = "[KEEP]"
DITHER_TOKEN = "[DITHER]"
END_QUAD_TOKEN = "[END_QUAD]"

TOOL_LINE_TOKEN = "[TOOL:LINE]"
TOOL_RECT_FILL_TOKEN = "[TOOL:RECT_FILL]"
TOOL_RECT_OUTLINE_TOKEN = "[TOOL:RECT_OUTLINE]"
TOOL_TRI_FILL_TOKEN = "[TOOL:TRI_FILL]"
TOOL_TRI_OUTLINE_TOKEN = "[TOOL:TRI_OUTLINE]"
TOOL_ELLIPSE_FILL_TOKEN = "[TOOL:ELLIPSE_FILL]"
TOOL_ELLIPSE_OUTLINE_TOKEN = "[TOOL:ELLIPSE_OUTLINE]"
TOOL_TEXT_TOKEN = "[TOOL:TEXT]"
END_TEXT_TOKEN = "[END_TEXT]"

FONT_3X5_TOKEN = "[FONT:3x5]"
FONT_5X7_TOKEN = "[FONT:5x7]"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    PROMPT_TOKEN,
    END_PROMPT_TOKEN,
    HEX_TOKEN,
    CANVAS_TOKEN,
    PALETTE_TOKEN,
    END_PALETTE_TOKEN,
    LAYER_TOKEN,
    END_LAYER_TOKEN,
    END_IMAGE_TOKEN,
    MODE_NORMAL_TOKEN,
    MODE_MIRROR_X_TOKEN,
    MODE_WRAP_XY_TOKEN,
    QUAD_FULL_TOKEN,
    QUAD_ROI_TOKEN,
    SPLIT_TOKEN,
    KEEP_TOKEN,
    DITHER_TOKEN,
    END_QUAD_TOKEN,
    TOOL_LINE_TOKEN,
    TOOL_RECT_FILL_TOKEN,
    TOOL_RECT_OUTLINE_TOKEN,
    TOOL_TRI_FILL_TOKEN,
    TOOL_TRI_OUTLINE_TOKEN,
    TOOL_ELLIPSE_FILL_TOKEN,
    TOOL_ELLIPSE_OUTLINE_TOKEN,
    TOOL_TEXT_TOKEN,
    END_TEXT_TOKEN,
    FONT_3X5_TOKEN,
    FONT_5X7_TOKEN,
)

MODE_TOKENS: tuple[str, ...] = (
    MODE_NORMAL_TOKEN,
    MODE_MIRROR_X_TOKEN,
    MODE_WRAP_XY_TOKEN,
)

TOOL_TOKENS: tuple[str, ...] = (
    TOOL_LINE_TOKEN,
    TOOL_RECT_FILL_TOKEN,
    TOOL_RECT_OUTLINE_TOKEN,
    TOOL_TRI_FILL_TOKEN,
    TOOL_TRI_OUTLINE_TOKEN,
    TOOL_ELLIPSE_FILL_TOKEN,
    TOOL_ELLIPSE_OUTLINE_TOKEN,
    TOOL_TEXT_TOKEN,
)

FONT_TOKENS: tuple[str, ...] = (
    FONT_3X5_TOKEN,
    FONT_5X7_TOKEN,
)


def val_token(v: int) -> str:
    if not (0 <= v <= MAX_CANVAS_SIZE):
        raise ValueError(f"Numeric value token out of range [0, {MAX_CANVAS_SIZE}]: {v}")
    return f"[V:{v}]"


def hex_nibble_token(n: int) -> str:
    if not (0 <= n < NUM_HEX_NIBBLES):
        raise ValueError(f"Hex nibble out of range [0, 15]: {n}")
    return f"[H:{n:X}]"


def alias_token(idx: int) -> str:
    if not (0 <= idx < MAX_PROMPT_ALIASES):
        raise ValueError(f"Alias slot out of range [0, {MAX_PROMPT_ALIASES - 1}]: {idx}")
    return f"[ALIAS:{idx}]"


def size_token(s: int) -> str:
    if s not in QUAD_SIZES:
        raise ValueError(f"Quad size must be in {QUAD_SIZES}, got {s}")
    return f"[SIZE:{s}]"


def color_token(idx: int) -> str:
    if not (0 <= idx < MAX_PALETTE_SLOTS):
        raise ValueError(f"Color slot out of range [0, {MAX_PALETTE_SLOTS - 1}]: {idx}")
    return f"[C:{idx}]"


def solid_token(idx: int) -> str:
    if not (0 <= idx < MAX_PALETTE_SLOTS):
        raise ValueError(f"Solid color slot out of range [0, {MAX_PALETTE_SLOTS - 1}]: {idx}")
    return f"[SOLID:C{idx}]"


def glyph_token(ascii_code: int) -> str:
    if not (GLYPH_ASCII_START <= ascii_code <= GLYPH_ASCII_END):
        raise ValueError(f"Glyph code out of printable ASCII range: {ascii_code}")
    return f"[GLYPH:{ascii_code}]"


def byte_token(b: int) -> str:
    if not (0 <= b <= 255):
        raise ValueError(f"Byte value out of range [0, 255]: {b}")
    return f"[B:{b:02X}]"


def next_pow2(n: int) -> int:
    """Return smallest power of two >= n (with next_pow2(1) == 1)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True)
class PixchronVocab:
    """Immutable bidirectional mapping for the Pixchron v3 vocabulary."""

    id_to_token: tuple[str, ...]
    token_to_id: dict[str, int]

    # Contiguous index ranges for fast vectorized FSM masking
    val_offset: int
    hex_offset: int
    alias_offset: int
    size_offset: int
    color_offset: int
    solid_offset: int
    glyph_offset: int
    byte_offset: int

    @classmethod
    def build(cls) -> PixchronVocab:
        tokens: list[str] = list(SPECIAL_TOKENS)

        val_offset = len(tokens)
        tokens.extend(val_token(v) for v in range(MAX_CANVAS_SIZE + 1))

        hex_offset = len(tokens)
        tokens.extend(hex_nibble_token(n) for n in range(NUM_HEX_NIBBLES))

        alias_offset = len(tokens)
        tokens.extend(alias_token(i) for i in range(MAX_PROMPT_ALIASES))

        size_offset = len(tokens)
        tokens.extend(size_token(s) for s in QUAD_SIZES)

        color_offset = len(tokens)
        tokens.extend(color_token(i) for i in range(MAX_PALETTE_SLOTS))

        solid_offset = len(tokens)
        tokens.extend(solid_token(i) for i in range(MAX_PALETTE_SLOTS))

        glyph_offset = len(tokens)
        tokens.extend(glyph_token(c) for c in range(GLYPH_ASCII_START, GLYPH_ASCII_END + 1))

        byte_offset = len(tokens)
        tokens.extend(byte_token(b) for b in range(256))

        token_to_id = {tok: idx for idx, tok in enumerate(tokens)}
        return cls(
            id_to_token=tuple(tokens),
            token_to_id=token_to_id,
            val_offset=val_offset,
            hex_offset=hex_offset,
            alias_offset=alias_offset,
            size_offset=size_offset,
            color_offset=color_offset,
            solid_offset=solid_offset,
            glyph_offset=glyph_offset,
            byte_offset=byte_offset,
        )

    @property
    def size(self) -> int:
        return len(self.id_to_token)

    def __len__(self) -> int:
        return self.size

    def tid(self, token: str) -> int:
        return self.token_to_id[token]

    # Spatial coordinates & dimensions [V:0..256]
    def val_id(self, v: int) -> int:
        if not (0 <= v <= MAX_CANVAS_SIZE):
            raise ValueError(f"Value out of range: {v}")
        return self.val_offset + v

    def decode_val(self, token_id: int) -> int:
        v = token_id - self.val_offset
        if not (0 <= v <= MAX_CANVAS_SIZE):
            raise ValueError(f"Token id {token_id} is not a [V:*] token")
        return v

    def is_val(self, token_id: int) -> bool:
        return self.val_offset <= token_id <= self.val_offset + MAX_CANVAS_SIZE

    # Color channel hex nibbles [H:0..F]
    def hex_id(self, n: int) -> int:
        if not (0 <= n < NUM_HEX_NIBBLES):
            raise ValueError(f"Hex nibble out of range: {n}")
        return self.hex_offset + n

    def decode_hex(self, token_id: int) -> int:
        n = token_id - self.hex_offset
        if not (0 <= n < NUM_HEX_NIBBLES):
            raise ValueError(f"Token id {token_id} is not an [H:*] token")
        return n

    def is_hex(self, token_id: int) -> bool:
        return self.hex_offset <= token_id < self.hex_offset + NUM_HEX_NIBBLES

    def rgba_to_hex_ids(self, rgba: tuple[int, int, int, int]) -> list[int]:
        """Encode an (R, G, B, A) uint8 tuple into 8 [H:*] nibble token IDs."""
        r, g, b, a = (0, 0, 0, 0) if rgba[3] == 0 else rgba
        return [
            self.hex_id((r >> 4) & 0xF),
            self.hex_id(r & 0xF),
            self.hex_id((g >> 4) & 0xF),
            self.hex_id(g & 0xF),
            self.hex_id((b >> 4) & 0xF),
            self.hex_id(b & 0xF),
            self.hex_id((a >> 4) & 0xF),
            self.hex_id(a & 0xF),
        ]

    # Dynamic prompt alias slots [ALIAS:0..31]
    def alias_id(self, idx: int) -> int:
        if not (0 <= idx < MAX_PROMPT_ALIASES):
            raise ValueError(f"Alias index out of range: {idx}")
        return self.alias_offset + idx

    def decode_alias(self, token_id: int) -> int:
        idx = token_id - self.alias_offset
        if not (0 <= idx < MAX_PROMPT_ALIASES):
            raise ValueError(f"Token id {token_id} is not an [ALIAS:*] token")
        return idx

    def is_alias(self, token_id: int) -> bool:
        return self.alias_offset <= token_id < self.alias_offset + MAX_PROMPT_ALIASES

    def size_id(self, s: int) -> int:
        return self.size_offset + QUAD_SIZES.index(s)

    def decode_size(self, token_id: int) -> int:
        idx = token_id - self.size_offset
        if not (0 <= idx < len(QUAD_SIZES)):
            raise ValueError(f"Token id {token_id} is not a [SIZE:*] token")
        return QUAD_SIZES[idx]

    def is_size(self, token_id: int) -> bool:
        return self.size_offset <= token_id < self.size_offset + len(QUAD_SIZES)

    def color_id(self, c: int) -> int:
        if not (0 <= c < MAX_PALETTE_SLOTS):
            raise ValueError(f"Color slot out of range: {c}")
        return self.color_offset + c

    def decode_color(self, token_id: int) -> int:
        c = token_id - self.color_offset
        if not (0 <= c < MAX_PALETTE_SLOTS):
            raise ValueError(f"Token id {token_id} is not a [C:*] token")
        return c

    def is_color(self, token_id: int) -> bool:
        return self.color_offset <= token_id < self.color_offset + MAX_PALETTE_SLOTS

    def solid_id(self, c: int) -> int:
        if not (0 <= c < MAX_PALETTE_SLOTS):
            raise ValueError(f"Solid color slot out of range: {c}")
        return self.solid_offset + c

    def decode_solid(self, token_id: int) -> int:
        c = token_id - self.solid_offset
        if not (0 <= c < MAX_PALETTE_SLOTS):
            raise ValueError(f"Token id {token_id} is not a [SOLID:C*] token")
        return c

    def is_solid(self, token_id: int) -> bool:
        return self.solid_offset <= token_id < self.solid_offset + MAX_PALETTE_SLOTS

    def glyph_id(self, ascii_code: int) -> int:
        if not (GLYPH_ASCII_START <= ascii_code <= GLYPH_ASCII_END):
            raise ValueError(f"Glyph code out of range: {ascii_code}")
        return self.glyph_offset + (ascii_code - GLYPH_ASCII_START)

    def decode_glyph(self, token_id: int) -> str:
        idx = token_id - self.glyph_offset
        if not (0 <= idx <= GLYPH_ASCII_END - GLYPH_ASCII_START):
            raise ValueError(f"Token id {token_id} is not a [GLYPH:*] token")
        return chr(GLYPH_ASCII_START + idx)

    def is_glyph(self, token_id: int) -> bool:
        return self.glyph_offset <= token_id <= self.glyph_offset + (
            GLYPH_ASCII_END - GLYPH_ASCII_START
        )

    def byte_id(self, b: int) -> int:
        if not (0 <= b <= 255):
            raise ValueError(f"Byte out of range: {b}")
        return self.byte_offset + b

    def decode_byte(self, token_id: int) -> int:
        b = token_id - self.byte_offset
        if not (0 <= b <= 255):
            raise ValueError(f"Token id {token_id} is not a [B:*] token")
        return b

    def is_byte(self, token_id: int) -> bool:
        return self.byte_offset <= token_id < self.byte_offset + 256


DEFAULT_VOCAB = PixchronVocab.build()
