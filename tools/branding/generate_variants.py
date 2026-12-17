#!/usr/bin/env python3
"""Generate Zwaan Labs icon variants and 1280x640 GitHub social preview from the canonical swan mascot PNG.

Strictly refuses to fake a vector SVG from a raster input (no base64 PNG-in-SVG).
Requires Pillow (`pip install pillow`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

ICON_SIZES = (32, 64, 128, 256, 512)

# Palette sampled directly from the canonical Zwaan swan mascot
NAVY_BG = (10, 22, 51, 255)        # #0A1633
NAVY_BORDER = (34, 58, 107, 255)   # #223A6B
PANEL_LIGHT = (248, 250, 255, 255) # #F8FAFF
PERIWINKLE = (168, 189, 240, 255)  # #A8BDF0
ORANGE_BEAK = (247, 147, 46, 255)  # #F7932E
WHITE = (255, 255, 255, 255)
TEXT_SOFT = (218, 229, 248, 255)
TEXT_MUTED = (147, 180, 245, 255)

FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
FONT_REG_CANDIDATES = (
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
FONT_MONO_CANDIDATES = (
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFontMono-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _load_font(candidates: tuple[str, ...], size: int):
    from PIL import ImageFont

    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def generate(source: Path, out_dir: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise SystemExit("Pillow is required: pip install pillow") from exc

    if not source.exists():
        raise SystemExit(f"Source mascot not found: {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(source).convert("RGBA")

    # Trim excess transparent margin slightly while keeping clean breathing room (~6%).
    bbox = img.getbbox()
    if bbox:
        cropped = img.crop(bbox)
    else:
        cropped = img
    cw, ch = cropped.size
    side = int(max(cw, ch) * 1.12)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(cropped, ((side - cw) // 2, (side - ch) // 2), cropped)

    for sz in ICON_SIZES:
        resized = square.resize((sz, sz), Image.Resampling.LANCZOS)
        resized.save(out_dir / f"icon-{sz}.png", format="PNG", optimize=True)

    # 1280x640 GitHub social preview card
    card = Image.new("RGBA", (1280, 640), NAVY_BG)
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle([(28, 28), (1252, 612)], radius=28, fill=NAVY_BG, outline=NAVY_BORDER, width=2)

    # Clean bright emblem frame on left so navy outline + white swan body read with full fidelity
    draw.rounded_rectangle([(84, 124), (476, 516)], radius=48, fill=PANEL_LIGHT, outline=PERIWINKLE, width=3)
    mascot = square.resize((336, 336), Image.Resampling.LANCZOS)
    card.paste(mascot, (112, 152), mascot)

    font_org = _load_font(FONT_MONO_CANDIDATES, 22)
    font_title = _load_font(FONT_BOLD_CANDIDATES, 66)
    font_sub = _load_font(FONT_REG_CANDIDATES, 28)
    font_meta = _load_font(FONT_MONO_CANDIDATES, 21)

    x_text = 536
    draw.text((x_text, 152), "ZWAAN LABS", fill=TEXT_MUTED, font=font_org)
    draw.text((x_text, 196), "Zwaan Inference", fill=WHITE, font=font_title)
    draw.rounded_rectangle([(x_text, 290), (x_text + 88, 296)], radius=3, fill=ORANGE_BEAK)
    draw.text((x_text, 326), "Hardware-adaptive LLM inference engine", fill=TEXT_SOFT, font=font_sub)
    draw.text((x_text, 368), "Native GGUF execution & heterogeneous memory", fill=TEXT_SOFT, font=font_sub)
    draw.text((x_text, 444), "Rust  ·  C++  ·  CUDA  ·  GGUF", fill=PERIWINKLE, font=font_meta)
    draw.text((x_text, 482), "github.com/zwaan-labs/zwaan-inference", fill=TEXT_MUTED, font=font_meta)

    card.convert("RGB").save(out_dir / "social-preview.png", format="PNG", optimize=True)
    print(f"Generated icons {ICON_SIZES} and social-preview.png in {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="Canonical master PNG mascot (>= 512x512 RGBA)")
    ap.add_argument("--out-dir", type=Path, default=Path("assets/branding"))
    args = ap.parse_args()
    generate(args.source, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
