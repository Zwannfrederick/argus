# Zwaan Labs Branding Assets

## Brand Identity

- **Mascot**: Friendly white swan with deep navy outlines (`#0A1633`), white primary body (`#FFFFFF`), soft periwinkle blue accents (`#A8BDF0`), warm cheek blush, and bright orange beak (`#F7932E`).
- **Design rules**:
  - Preserve the original swan mascot illustration cleanly without replacing it with monogram placeholders.
  - Never wrap a raster PNG inside an `<svg>` `<image>` tag and present it as a vector asset.
  - Ensure clear readability on both GitHub Light (`#FFFFFF`) and GitHub Dark (`#0D1117`) themes.

## Asset Inventory

| File | Dimensions / Format | Status | Notes |
| --- | --- | --- | --- |
| `zwaan.png` | 1254x1254 RGBA PNG | **Present (VERIFIED)** | Canonical user-provided swan mascot with transparent background |
| `icon-32.png` | 32x32 RGBA PNG | **Present (VERIFIED)** | Generated via `tools/branding/generate_variants.py` |
| `icon-64.png` | 64x64 RGBA PNG | **Present (VERIFIED)** | Generated via `tools/branding/generate_variants.py` |
| `icon-128.png` | 128x128 RGBA PNG | **Present (VERIFIED)** | Generated via `tools/branding/generate_variants.py` |
| `icon-256.png` | 256x256 RGBA PNG | **Present (VERIFIED)** | Generated via `tools/branding/generate_variants.py` |
| `icon-512.png` | 512x512 RGBA PNG | **Present (VERIFIED)** | Generated via `tools/branding/generate_variants.py` |
| `social-preview.png` | 1280x640 RGB PNG | **Present (VERIFIED)** | GitHub social preview card using canonical swan mascot |
| `zwaan.svg` | True vector SVG | **Pending canonical vector source** | Intentionally omitted rather than embedding raster PNG in SVG |
| `zwaan-light.svg` | True vector SVG (light bg) | **Pending canonical vector source** | Pending true vector illustration export |
| `zwaan-dark.svg` | True vector SVG (dark bg) | **Pending canonical vector source** | Pending true vector illustration export |

## Regenerating Raster Variants

```bash
python3 tools/branding/generate_variants.py \
  --source assets/branding/zwaan.png \
  --out-dir assets/branding
```
