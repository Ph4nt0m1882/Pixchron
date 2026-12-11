"""Unit tests for Pixchron v3 token grammar ([H:0..F], [ALIAS:*]), prompt tokenizer, and FSM."""

from __future__ import annotations

from pixchron.tokenizer import (
    DEFAULT_VOCAB,
    FSMState,
    PixchronFSM,
    PixchronTokenizer,
    StageGrammarConfig,
    extract_prompt_alias_slots,
    extract_prompt_palette_aliases,
    parse_hex_rgba,
)
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    DITHER_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    HEX_TOKEN,
    KEEP_TOKEN,
    LAYER_TOKEN,
    MODE_MIRROR_X_TOKEN,
    MODE_NORMAL_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    QUAD_ROI_TOKEN,
    SPLIT_TOKEN,
    TOOL_LINE_TOKEN,
    TOOL_RECT_FILL_TOKEN,
    TOOL_TEXT_TOKEN,
)


def test_hex_parsing_and_alpha_canonicalization() -> None:
    assert parse_hex_rgba("#4A7C59") == (0x4A, 0x7C, 0x59, 255)
    assert parse_hex_rgba("#10203080") == (0x10, 0x20, 0x30, 0x80)
    assert parse_hex_rgba("#FF00AA00") == (0, 0, 0, 0)


def test_prompt_hex_nibbles_dims_and_dynamic_alias_binding() -> None:
    tok = PixchronTokenizer()
    v = tok.vocab
    prompt = (
        "Palette: [ancient_vase = #4A7C59, mithril-greaves = #10203080]. "
        "Generate a 32x48 mithril-greaves background"
    )
    ids = tok.encode_prompt(prompt)

    # Hex colors emit [HEX] followed by 8 [H:0..F] nibble tokens (decoupled from [V:*]!)
    hex_pos = ids.index(v.tid(HEX_TOKEN))
    assert ids[hex_pos + 1 : hex_pos + 9] == [
        v.hex_id(0x4),
        v.hex_id(0xA),
        v.hex_id(0x7),
        v.hex_id(0xC),
        v.hex_id(0x5),
        v.hex_id(0x9),
        v.hex_id(0xF),
        v.hex_id(0xF),
    ]

    # Dimensions 32x48 use [V:*] spatial tokens
    assert v.val_id(32) in ids
    assert v.val_id(48) in ids

    # Dynamic alias binding maps "ancient_vase" -> [ALIAS:0], "mithril-greaves" -> [ALIAS:1]
    slots = extract_prompt_alias_slots(prompt)
    assert slots == {"ancient_vase": 0, "mithril-greaves": 1}
    assert ids.count(v.alias_id(0)) == 1
    assert ids.count(v.alias_id(1)) == 2  # Once in Palette declaration, once in target instruction

    aliases = extract_prompt_palette_aliases(prompt)
    assert aliases == {
        "ancient_vase": (0x4A, 0x7C, 0x59, 255),
        "mithril-greaves": (0x10, 0x20, 0x30, 0x80),
    }


def test_stage0_fsm_8_nibble_palette_and_layer_discipline() -> None:
    v = DEFAULT_VOCAB
    fsm = PixchronFSM(StageGrammarConfig.stage0(max_canvas_size=64, max_layers=4))

    seq = [
        v.tid(CANVAS_TOKEN),
        v.val_id(13),
        v.val_id(5),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids((178, 58, 52, 255)),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
    ]
    for tid in seq:
        assert fsm.allowed_mask()[tid].item() is True
        fsm.step(tid)

    op_mask = fsm.allowed_mask()
    assert op_mask[v.tid(QUAD_FULL_TOKEN)].item() is True
    assert op_mask[v.tid(QUAD_ROI_TOKEN)].item() is False
    assert op_mask[v.tid(TOOL_LINE_TOKEN)].item() is False
    assert op_mask[v.tid(TOOL_RECT_FILL_TOKEN)].item() is False
    assert op_mask[v.tid(TOOL_TEXT_TOKEN)].item() is False

    fsm.step(v.tid(QUAD_FULL_TOKEN))
    node_mask = fsm.allowed_mask()
    assert node_mask[v.solid_id(0)].item() is True
    assert node_mask[v.solid_id(1)].item() is True
    assert node_mask[v.solid_id(2)].item() is False
    assert node_mask[v.tid(SPLIT_TOKEN)].item() is False
    assert node_mask[v.tid(DITHER_TOKEN)].item() is False
    assert node_mask[v.tid(KEEP_TOKEN)].item() is False

    fsm.step(v.solid_id(1))
    assert fsm.state == FSMState.EXPECT_END_QUAD
    fsm.step(v.tid(END_QUAD_TOKEN))
    fsm.step(v.tid(END_LAYER_TOKEN))

    after_l1 = fsm.allowed_mask()
    assert after_l1[v.tid(END_IMAGE_TOKEN)].item() is True
    assert after_l1[v.tid(LAYER_TOKEN)].item() is True


def test_stage1a_fsm_non_pow2_quadtree_skips_oob_quadrants() -> None:
    v = DEFAULT_VOCAB
    fsm = PixchronFSM(StageGrammarConfig.stage1a(max_canvas_size=64))
    prefix = [
        v.tid(CANVAS_TOKEN),
        v.val_id(5),
        v.val_id(3),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids((255, 0, 0, 255)),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
        v.tid(QUAD_FULL_TOKEN),
    ]
    for tid in prefix:
        assert fsm.allowed_mask()[tid].item() is True
        fsm.step(tid)

    fsm.step(v.tid(SPLIT_TOKEN))
    assert list(fsm.bfs_queue) == [(0, 0, 4), (4, 0, 4)]

    fsm.step(v.solid_id(1))
    fsm.step(v.solid_id(0))
    assert fsm.state == FSMState.EXPECT_END_QUAD


def test_full_fsm_mirror_x_and_dither_constraints() -> None:
    v = DEFAULT_VOCAB
    fsm = PixchronFSM(StageGrammarConfig.full(max_canvas_size=64))
    prefix = [
        v.tid(CANVAS_TOKEN),
        v.val_id(8),
        v.val_id(4),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids((255, 0, 0, 255)),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_MIRROR_X_TOKEN),
        v.tid(QUAD_FULL_TOKEN),
    ]
    for tid in prefix:
        assert fsm.allowed_mask()[tid].item() is True
        fsm.step(tid)

    fsm.step(v.tid(SPLIT_TOKEN))
    assert list(fsm.bfs_queue) == [(0, 0, 4)]

    fsm.step(v.tid(DITHER_TOKEN))
    fsm.step(v.color_id(1))
    cb_mask = fsm.allowed_mask()
    assert cb_mask[v.color_id(0)].item() is True
    assert cb_mask[v.color_id(1)].item() is False
    fsm.step(v.color_id(0))
    assert fsm.state == FSMState.EXPECT_END_QUAD
