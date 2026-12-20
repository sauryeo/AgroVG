"""Side-by-side mask visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

from PIL import Image, ImageDraw, ImageFile, ImageFont


ImageFile.LOAD_TRUNCATED_IMAGES = True


def wrap_text(text: str, font: Any, max_width: int) -> List[str]:
    if max_width <= 0:
        return [text]

    def text_width(s: str) -> int:
        try:
            bbox = font.getbbox(s)
            return int(bbox[2] - bbox[0])
        except Exception:
            return len(s) * 8

    lines: List[str] = []
    current = ""
    for token in text.split():
        candidate = token if not current else f"{current} {token}"
        if text_width(candidate) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = token
    if current:
        lines.append(current)
    return lines or [text]


def resize_for_visualization(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, resample=Image.Resampling.LANCZOS)


def overlay_mask_on_image(
    image: Image.Image,
    mask: Image.Image,
    color: Tuple[int, int, int] = (255, 0, 0),
    alpha: int = 120,
) -> Image.Image:
    base = image.convert("RGBA")
    mask_l = mask.convert("L")
    if mask_l.size != base.size:
        mask_l = mask_l.resize(base.size, resample=Image.Resampling.NEAREST)
    color_layer = Image.new("RGBA", base.size, (*color, alpha))
    transparent = Image.new("RGBA", base.size, (0, 0, 0, 0))
    colored_mask = Image.composite(color_layer, transparent, mask_l)
    return Image.alpha_composite(base, colored_mask).convert("RGB")


def mask_to_rgb(mask: Image.Image) -> Image.Image:
    mask_l = mask.convert("L")
    return Image.merge("RGB", (mask_l, mask_l, mask_l))


def save_side_by_side_visualization(
    image_path: Path,
    pred_mask: Image.Image,
    out_path: Path,
    max_side: int,
    mode: str,
    title: str,
) -> None:
    image = Image.open(image_path).convert("RGB")
    panels = [image]
    if mode in ("mask", "both"):
        panels.append(mask_to_rgb(pred_mask))
    if mode in ("overlay", "both"):
        panels.append(overlay_mask_on_image(image, pred_mask))

    resized = [resize_for_visualization(panel, max_side) for panel in panels]
    canvas = Image.new(
        "RGB",
        (sum(panel.width for panel in resized), max(panel.height for panel in resized)),
        (255, 255, 255),
    )
    x_offset = 0
    for panel in resized:
        canvas.paste(panel, (x_offset, 0))
        x_offset += panel.width

    font = ImageFont.load_default()
    title_lines = wrap_text(title, font, max(1, canvas.width - 24))
    line_height = 14
    header_h = max(28, 10 + line_height * len(title_lines))
    titled = Image.new("RGB", (canvas.width, canvas.height + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(titled)
    y = 6
    for line in title_lines:
        draw.text((12, y), line, fill=(0, 0, 0), font=font)
        y += line_height
    titled.paste(canvas, (0, header_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    titled.save(out_path, quality=95)
