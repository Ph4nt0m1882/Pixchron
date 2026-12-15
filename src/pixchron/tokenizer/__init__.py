"""Tokenizer, grammar definitions, and FSM logit masking for Pixchron."""

from pixchron.tokenizer.fsm import (
    FSMState,
    PixchronFSM,
    StageGrammarConfig,
    build_batch_fsm_mask,
    build_batch_quad_features,
)
from pixchron.tokenizer.grammar import (
    DEFAULT_VOCAB,
    MAX_CANVAS_SIZE,
    MAX_PALETTE_SLOTS,
    MAX_PROMPT_ALIASES,
    NUM_HEX_NIBBLES,
    QUAD_SIZES,
    PixchronVocab,
    next_pow2,
)
from pixchron.tokenizer.tokenizer import (
    PixchronTokenizer,
    extract_prompt_alias_slots,
    extract_prompt_palette_aliases,
    parse_hex_rgba,
)

__all__ = [
    "DEFAULT_VOCAB",
    "FSMState",
    "MAX_CANVAS_SIZE",
    "MAX_PALETTE_SLOTS",
    "MAX_PROMPT_ALIASES",
    "NUM_HEX_NIBBLES",
    "PixchronFSM",
    "PixchronTokenizer",
    "PixchronVocab",
    "QUAD_SIZES",
    "StageGrammarConfig",
    "build_batch_fsm_mask",
    "build_batch_quad_features",
    "extract_prompt_alias_slots",
    "extract_prompt_palette_aliases",
    "next_pow2",
    "parse_hex_rgba",
]
