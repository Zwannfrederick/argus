#!/usr/bin/env python3
"""Generate standard Zwaan Labs icon sizes and 1280x640 GitHub social preview from a canonical PNG mascot.

Strictly refuses to fake a vector SVG from a raster input (no base64 PNG-in-SVG).
Requires Pillow (`pip install pillow`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

ICON_SIZES = (32, 64, 128, 256, 512)
NAVY = (15, 41, 66, 255)
BG_DARK = (13, 17, 23, 255)
ACCENT_BLUE = (96, 165, 250, 255)
WHITE = (248, 250, 252, 255)
MUTED = (148, 163, 184, 255)


def generate(source: Path, out_dir: Path) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise SystemExit("Pillow is required: pip install pillow") from exc

    if not source.exists():
        raise SystemExit(f"Source mascot not found: {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(source).convert("RGBA")

    # Standard square icons preserving aspect ratio with transparent padding.
    w, h = img.size
    side = max(w, h)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(img, ((side - w) // 2, (side - h) // 2), img)

    for sz in ICON_SIZES:
        resized = square.resize((sz, sz), Image.Resampling.LANCZOS)
        resized.save(out_dir / f"icon-{sz}.png", format="PNG", optimize=True)

    # 1280x640 GitHub social preview card (dark-slate card with clean margins).
    card = Image.new("RGBA", (1280, 640), BG_DARK)
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle([(32, 32), (1248, 608)], radius=24, fill=NAVY, outline=ACCENT_BLUE, width=3)

    mascot = square.resize((340, 340), Image.Resampling.LANCZOS)
    card.paste(mascot, (110, 150), mascot)

    font_title = ImageFont.load_default()
    draw.text((510, 220), "ZWAAN INFERENCE", fill=WHITE, font=font_title)
    draw.text((510, 275), "Hardware-adaptive LLM inference engine", fill=ACCENT_BLUE, font=font_title)
    draw.text((510, 320), "Rust  |  C++  |  CUDA  |  Native GGUF", fill=MUTED, font=font_title)
    draw.text((510, 380), "github.com/zwaan-labs/zwaan-inference", fill=MUTED, font=font_title)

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
