"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    px1 = int(round(max(0.0, min(1000.0, x1)) / 1000.0 * img_w))
    py1 = int(round(max(0.0, min(1000.0, y1)) / 1000.0 * img_h))
    px2 = int(round(max(0.0, min(1000.0, x2)) / 1000.0 * img_w))
    py2 = int(round(max(0.0, min(1000.0, y2)) / 1000.0 * img_h))
    return [min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    line_w = max(3, int(round(min(w, h) * 0.005)))
    font_size = max(14, int(round(min(w, h) * 0.025)))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    def _text_size(text: str) -> tuple[int, int]:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        rx1 = max(0, min(w - 1, x1))
        ry1 = max(0, min(h - 1, y1))
        rx2 = max(0, min(w - 1, x2))
        ry2 = max(0, min(h - 1, y2))
        draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=line_w)
        tw, th = _text_size(label)
        pad = max(2, line_w // 2)
        ty = ry1 - th - 2 * pad if ry1 - th - 2 * pad >= 0 else ry1
        tx = min(rx1, max(0, w - tw - 2 * pad))
        draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
        draw.text((tx + pad, ty + pad), label, fill=(255, 255, 255), font=font)

    if caption:
        tw, th = _text_size(caption)
        pad = 6
        draw.rectangle([0, 0, min(w, tw + 2 * pad), min(h, th + 2 * pad)], fill=(0, 0, 0))
        draw.text((pad, pad), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
