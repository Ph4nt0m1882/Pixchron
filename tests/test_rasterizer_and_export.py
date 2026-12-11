"""Unit tests for v3 token decoding, GPU rasterization, compositing, and PNG/JSON export."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from pixchron.rasterizer import (
    build_contact_sheet,
    export_sample,
    parse_token_sequence,
    rasterize_batch,
    rasterize_program,
)
from pixchron.tokenizer import DEFAULT_VOCAB
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    DITHER_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    END_TEXT_TOKEN,
    FONT_3X5_TOKEN,
    LAYER_TOKEN,
    MODE_MIRROR_X_TOKEN,
    MODE_NORMAL_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
    SPLIT_TOKEN,
    TOOL_LINE_TOKEN,
    TOOL_TEXT_TOKEN,
)


def _make_flat_seq(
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


def test_flat_canvas_and_batch_rasterization_parity() -> None:
    s1 = _make_flat_seq(13, 5, (74, 124, 89, 255))
    s2 = _make_flat_seq(4, 6, None)

    batch = rasterize_batch([s1, s2], max_layers=4)
    assert batch.valid.tolist() == [True, True]
    assert batch.widths.tolist() == [13, 4]
    assert batch.heights.tolist() == [5, 6]
    assert batch.num_layers.tolist() == [1, 1]
    assert batch.layers_rgba.shape == (2, 4, 4, 6, 13)

    p1 = batch.composite_rgba[0, :, :5, :13]
    expected1 = torch.tensor([74, 124, 89, 255], dtype=torch.uint8)[:, None, None].expand(4, 5, 13)
    assert torch.equal(p1, expected1)

    p2 = batch.composite_rgba[1, :, :6, :4]
    assert torch.equal(p2, torch.zeros((4, 6, 4), dtype=torch.uint8))

    single1 = rasterize_program(parse_token_sequence(s1))
    assert torch.equal(single1.composite_rgba, p1)


def test_quadtree_dither_and_mirror_x_rasterization() -> None:
    v = DEFAULT_VOCAB
    seq = [
        v.tid(CANVAS_TOKEN),
        v.val_id(4),
        v.val_id(2),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids((255, 0, 0, 255)),
        *v.rgba_to_hex_ids((0, 0, 255, 255)),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_MIRROR_X_TOKEN),
        v.tid(QUAD_FULL_TOKEN),
        v.tid(SPLIT_TOKEN),
        v.tid(DITHER_TOKEN),
        v.color_id(1),
        v.color_id(2),
        v.tid(END_QUAD_TOKEN),
        v.tid(END_LAYER_TOKEN),
        v.tid(END_IMAGE_TOKEN),
    ]
    img = rasterize_program(parse_token_sequence(seq))
    assert img.valid is True
    assert img.composite_rgba[:, 0, 0].tolist() == [255, 0, 0, 255]
    assert img.composite_rgba[:, 0, 1].tolist() == [0, 0, 255, 255]
    assert img.composite_rgba[:, 0, 2].tolist() == [0, 0, 255, 255]
    assert img.composite_rgba[:, 0, 3].tolist() == [255, 0, 0, 255]


def test_procedural_line_and_text_tools() -> None:
    v = DEFAULT_VOCAB
    seq = [
        v.tid(CANVAS_TOKEN),
        v.val_id(12),
        v.val_id(8),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids((255, 255, 255, 255)),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
        v.tid(TOOL_LINE_TOKEN),
        v.val_id(0),
        v.val_id(0),
        v.val_id(3),
        v.val_id(3),
        v.color_id(1),
        v.tid(TOOL_TEXT_TOKEN),
        v.tid(FONT_3X5_TOKEN),
        v.val_id(5),
        v.val_id(1),
        v.color_id(1),
        v.glyph_id(ord("I")),
        v.tid(END_TEXT_TOKEN),
        v.tid(END_LAYER_TOKEN),
        v.tid(END_IMAGE_TOKEN),
    ]
    img = rasterize_program(parse_token_sequence(seq))
    assert img.valid is True
    for k in range(4):
        assert img.composite_rgba[:, k, k].tolist() == [255, 255, 255, 255]
    assert img.composite_rgba[:, 1, 5].tolist() == [255, 255, 255, 255]
    assert img.composite_rgba[:, 1, 6].tolist() == [255, 255, 255, 255]
    assert img.composite_rgba[:, 1, 7].tolist() == [255, 255, 255, 255]


def test_png_contact_sheet_and_json_export(tmp_path: Path) -> None:
    seq = _make_flat_seq(8, 6, (200, 100, 50, 255), layers=2)
    img = rasterize_program(parse_token_sequence(seq))
    paths = export_sample(
        img,
        output_dir=tmp_path,
        stem="sample_0",
        prompt="Generate an 8x6 #C86432 background",
        tokens=[DEFAULT_VOCAB.id_to_token[t] for t in seq],
        metrics={"reward": 1.25},
        save_contact_sheet=True,
        contact_scale=8,
    )
    assert paths["png"].exists()
    assert paths["contact_sheet"].exists()
    assert paths["json"].exists()

    png = Image.open(paths["png"])
    assert png.size == (8, 6)
    assert png.getpixel((0, 0)) == (200, 100, 50, 255)

    sheet = build_contact_sheet(img, scale=8, padding=8)
    assert sheet.size == (3 * 64 + 4 * 8, 48 + 2 * 8)

    meta = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert meta["width"] == 8
    assert meta["height"] == 6
    assert meta["num_layers"] == 2
    assert meta["palette"][0]["rgba"] == [0, 0, 0, 0]
    assert meta["palette"][1]["hex"] == "#C86432FF"
