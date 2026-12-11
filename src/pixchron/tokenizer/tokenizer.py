"""Prompt & visual-sequence tokenizer with hex-nibble splitting and dynamic alias binding."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pixchron.tokenizer.grammar import (
    BOS_TOKEN,
    DEFAULT_VOCAB,
    END_PROMPT_TOKEN,
    HEX_TOKEN,
    MAX_CANVAS_SIZE,
    MAX_PROMPT_ALIASES,
    PAD_TOKEN,
    PROMPT_TOKEN,
    PixchronVocab,
)

# Parse dynamic palette alias declarations like: Palette: [ancient_vase = #4A7C59, gold = #FFD700FF]
_ALIAS_ENTRY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*#([0-9a-fA-F]{8}|[0-9a-fA-F]{6})\b"
)

_BASE_SPAN_PATTERN = (
    r"(?P<hex>#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6})\b)"
    r"|(?P<dim>(?<!\w)(?P<w>\d{1,3})(?P<sep>[xX*])(?P<h>\d{1,3})(?!\w))"
    r"|(?P<num>(?<![A-Za-z0-9_#])\d{1,3}(?![A-Za-z0-9_]))"
)
_PROMPT_SPAN_RE = re.compile(_BASE_SPAN_PATTERN)


def parse_hex_rgba(hex_str: str) -> tuple[int, int, int, int]:
    """Parse '#RRGGBB' or '#RRGGBBAA' into an (R, G, B, A) uint8 tuple.

    Canonicalizes fully transparent colors (alpha == 0) to (0, 0, 0, 0).
    """
    raw = hex_str.lstrip("#")
    if len(raw) == 6:
        r, g, b, a = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16), 255
    elif len(raw) == 8:
        r = int(raw[0:2], 16)
        g = int(raw[2:4], 16)
        b = int(raw[4:6], 16)
        a = int(raw[6:8], 16)
    else:
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    if a == 0:
        return (0, 0, 0, 0)
    return (r, g, b, a)


def extract_prompt_palette_aliases(prompt: str) -> dict[str, tuple[int, int, int, int]]:
    """Extract dynamic palette aliases declared in a prompt string (in declaration order)."""
    aliases: dict[str, tuple[int, int, int, int]] = {}
    for match in _ALIAS_ENTRY_RE.finditer(prompt):
        name, hex_body = match.group(1), match.group(2)
        aliases[name] = parse_hex_rgba(hex_body)
    return aliases


def extract_prompt_alias_slots(prompt: str) -> dict[str, int]:
    """Map each declared alias identifier in `prompt` to its 0-based [ALIAS:k] slot index."""
    slot_map: dict[str, int] = {}
    for match in _ALIAS_ENTRY_RE.finditer(prompt):
        name = match.group(1)
        if name not in slot_map and len(slot_map) < MAX_PROMPT_ALIASES:
            slot_map[name] = len(slot_map)
    return slot_map


@dataclass
class PixchronTokenizer:
    """Unified prompt + Pixchron visual bytecode tokenizer (v3).

    In prompt text:
    - Dynamic palette aliases declared via ``name = #HEX`` are bound on the fly to
      ``[ALIAS:0]..[ALIAS:31]`` at every standalone occurrence in the prompt, enabling
      1-token attention lookup for any arbitrary artist-invented identifier without a word corpus.
    - Hex colors ``#RRGGBB`` / ``#RRGGBBAA`` are split into 8 dedicated hexadecimal nibble tokens
      ``[HEX] [H:R_hi] [H:R_lo] [H:G_hi] [H:G_lo] [H:B_hi] [H:B_lo] [H:A_hi] [H:A_lo]``,
      completely decoupled from spatial coordinate tokens ``[V:*]``.
    - Dimensions (``32x48``, ``13*5``) and standalone integers in ``0..256`` use ``[V:n]``.
    - Remaining UTF-8 prose is encoded losslessly as ``[B:XX]`` byte tokens.
    """

    vocab: PixchronVocab = DEFAULT_VOCAB

    @property
    def vocab_size(self) -> int:
        return self.vocab.size

    @property
    def pad_id(self) -> int:
        return self.vocab.tid(PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        return self.vocab.tid(BOS_TOKEN)

    def _encode_bytes(self, text: str) -> list[int]:
        return [self.vocab.byte_id(b) for b in text.encode("utf-8")]

    def encode_prompt(self, prompt: str, add_bos: bool = True) -> list[int]:
        """Encode a natural-language prompt into token IDs framed by [PROMPT]...[END_PROMPT]."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.append(self.vocab.tid(PROMPT_TOKEN))

        alias_slots = extract_prompt_alias_slots(prompt)
        if alias_slots:
            # Match longest alias names first at identifier boundaries
            sorted_names = sorted(alias_slots.keys(), key=len, reverse=True)
            alias_alt = "|".join(re.escape(name) for name in sorted_names)
            span_re = re.compile(
                rf"(?P<alias>(?<![A-Za-z0-9_-])(?:{alias_alt})(?![A-Za-z0-9_-]))|"
                + _BASE_SPAN_PATTERN
            )
        else:
            span_re = _PROMPT_SPAN_RE

        pos = 0
        for match in span_re.finditer(prompt):
            start, end = match.span()
            if start > pos:
                ids.extend(self._encode_bytes(prompt[pos:start]))

            groups = match.groupdict()
            if groups.get("alias") is not None:
                alias_name = groups["alias"]
                ids.append(self.vocab.alias_id(alias_slots[alias_name]))
            elif groups["hex"] is not None:
                rgba = parse_hex_rgba(groups["hex"])
                ids.append(self.vocab.tid(HEX_TOKEN))
                ids.extend(self.vocab.rgba_to_hex_ids(rgba))
            elif groups["dim"] is not None:
                w = int(groups["w"])
                h = int(groups["h"])
                sep = groups["sep"]
                if w <= MAX_CANVAS_SIZE and h <= MAX_CANVAS_SIZE:
                    ids.append(self.vocab.val_id(w))
                    ids.extend(self._encode_bytes(sep))
                    ids.append(self.vocab.val_id(h))
                else:
                    ids.extend(self._encode_bytes(groups["dim"]))
            elif groups["num"] is not None:
                val = int(groups["num"])
                if val <= MAX_CANVAS_SIZE:
                    ids.append(self.vocab.val_id(val))
                else:
                    ids.extend(self._encode_bytes(groups["num"]))

            pos = end

        if pos < len(prompt):
            ids.extend(self._encode_bytes(prompt[pos:]))

        ids.append(self.vocab.tid(END_PROMPT_TOKEN))
        return ids

    def encode_tokens(self, tokens: list[str]) -> list[int]:
        """Convert symbolic Pixchron token strings into token IDs."""
        return [self.vocab.tid(tok) for tok in tokens]

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        """Convert token IDs into symbolic token strings."""
        return [self.vocab.id_to_token[tid] for tid in token_ids]

    def decode_pretty(self, token_ids: list[int]) -> str:
        """Render a token ID sequence into a human-readable string."""
        parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            if self.vocab.is_byte(tid):
                byte_buf.append(self.vocab.decode_byte(tid))
            else:
                flush_bytes()
                parts.append(self.vocab.id_to_token[tid])
        flush_bytes()
        return " ".join(parts)
