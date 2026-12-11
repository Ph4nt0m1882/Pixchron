"""PNG, Nearest-Neighbor contact sheet, and JSON metadata export utilities.

These exports are strictly for human inspection and VLM critic scoring (never fed back as
training targets to the generator). Future stages will add indexed-PNG and native `.aseprite`
exporters behind the same interface.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from pixchron.rasterizer.renderer import RasterizedImage


def tensor_to_pil_rgba(rgba: torch.Tensor) -> Image.Image:
    """Convert a (4, H, W) uint8 tensor into a PIL RGBA Image."""
    if rgba.ndim != 3 or rgba.shape[0] != 4:
        raise ValueError(f"Expected (4, H, W) tensor, got {tuple(rgba.shape)}")
    hwc = rgba.detach().to("cpu", dtype=torch.uint8).permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(hwc, mode="RGBA")


def upscale_nearest(img: Image.Image, scale: int = 8) -> Image.Image:
    """Strict integer Nearest-Neighbor upscaling (e.g., 8x or 16x for VLM patch alignment)."""
    if scale < 1:
        raise ValueError(f"Scale must be >= 1, got {scale}")
    if scale == 1:
        return img.copy()
    return img.resize((img.width * scale, img.height * scale), resample=Image.Resampling.NEAREST)


def _neutral_checkerboard(
    width: int,
    height: int,
    cell: int = 4,
    light: tuple[int, int, int, int] = (204, 204, 204, 255),
    dark: tuple[int, int, int, int] = (153, 153, 153, 255),
) -> Image.Image:
    yy = torch.arange(height)[:, None] // max(1, cell)
    xx = torch.arange(width)[None, :] // max(1, cell)
    is_light = ((yy + xx) & 1) == 0
    bg = torch.empty((height, width, 4), dtype=torch.uint8)
    bg[is_light] = torch.tensor(light, dtype=torch.uint8)
    bg[~is_light] = torch.tensor(dark, dtype=torch.uint8)
    return Image.fromarray(bg.numpy(), mode="RGBA")


def build_contact_sheet(
    image: RasterizedImage,
    scale: int = 8,
    padding: int = 8,
    neutral_bg: tuple[int, int, int, int] = (128, 128, 128, 255),
    checkerboard_bg: bool = True,
) -> Image.Image:
    """Build a horizontal contact sheet: [Layer 1] | [Layer 2] | ... | [Final Render].

    Uses strict Nearest-Neighbor integer upscaling (`scale=8` or `16`) so each pixel aligns
    cleanly with Vision Transformer patches.
    """
    panels: list[Image.Image] = []
    for idx in range(image.num_layers):
        panels.append(upscale_nearest(tensor_to_pil_rgba(image.layers_rgba[idx]), scale=scale))
    panels.append(upscale_nearest(tensor_to_pil_rgba(image.composite_rgba), scale=scale))

    tile_w = image.width * scale
    tile_h = image.height * scale
    total_w = len(panels) * tile_w + (len(panels) + 1) * padding
    total_h = tile_h + 2 * padding

    sheet = Image.new("RGBA", (total_w, total_h), (40, 40, 40, 255))
    bg_tile = (
        _neutral_checkerboard(tile_w, tile_h, cell=max(2, scale // 2))
        if checkerboard_bg
        else Image.new("RGBA", (tile_w, tile_h), neutral_bg)
    )

    for idx, panel in enumerate(panels):
        x = padding + idx * (tile_w + padding)
        y = padding
        tile = Image.alpha_composite(bg_tile, panel)
        sheet.paste(tile, (x, y))
    return sheet


def _rgba_to_hex(rgba: tuple[int, int, int, int]) -> str:
    r, g, b, a = rgba
    return f"#{r:02X}{g:02X}{b:02X}{a:02X}"


def export_sample(
    image: RasterizedImage,
    output_dir: str | Path,
    stem: str,
    *,
    prompt: str = "",
    tokens: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    save_contact_sheet: bool = True,
    contact_scale: int = 8,
) -> dict[str, Path]:
    """Export native RGBA PNG, optional upscaled contact sheet PNG, and JSON metadata."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    png_path = out_dir / f"{stem}.png"
    tensor_to_pil_rgba(image.composite_rgba).save(png_path, format="PNG")
    paths: dict[str, Path] = {"png": png_path}

    if save_contact_sheet:
        contact_path = out_dir / f"{stem}_contact.png"
        build_contact_sheet(image, scale=contact_scale).save(contact_path, format="PNG")
        paths["contact_sheet"] = contact_path

    metadata = {
        "format_version": "pixchron-export-v1",
        "prompt": prompt,
        "valid": image.valid,
        "error": image.error,
        "width": image.width,
        "height": image.height,
        "num_layers": image.num_layers,
        "palette": [
            {"slot": f"C{i}", "rgba": list(rgba), "hex": _rgba_to_hex(rgba)}
            for i, rgba in enumerate(image.palette)
        ],
        "tokens": tokens or [],
        "metrics": metrics or {},
    }
    json_path = out_dir / f"{stem}.json"
    json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["json"] = json_path
    return paths
