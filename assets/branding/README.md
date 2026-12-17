# Zwaan Labs Branding Assets

> **Status (`VERIFIED`):** The canonical user-selected white swan mascot source asset is **not present in this repository** yet.
> Per Zwaan Labs branding standards, no fabricated swan illustration was invented, and no raster image was embedded inside an SVG.
> [`zwaan-placeholder.svg`](zwaan-placeholder.svg) is a clearly labeled temporary geometric placeholder (`Z` monogram + brand palette) used until the canonical mascot source is committed.

## Brand Identity Specification

- **Mascot:** Friendly white swan
- **Palette:**
  - Deep navy outlines: `#0F2942`
  - Primary body: `#FFFFFF` / `#F8FAFC`
  - Soft blue accents: `#60A5FA`
  - Orange beak: `#F97316`
- **Style:** Minimal, recognizable, approachable, legible at both `32×32` favicon size and `1280×640` GitHub social preview size on light and dark GitHub themes.

## Target Asset Inventory

| File | Format / Dimensions | Status | Notes |
|---|---|---|---|
| `assets/branding/zwaan-placeholder.svg` | True vector SVG (`128×128`) | **Present (Placeholder)** | Temporary geometric placeholder until canonical mascot arrives |
| `assets/branding/zwaan.svg` | True vector SVG | **Missing (Awaiting canonical source)** | Must be genuine vector paths—never a base64-embedded raster PNG |
| `assets/branding/zwaan-light.svg` | True vector SVG (light GitHub theme) | **Missing (Awaiting canonical source)** | Verified contrast against `#FFFFFF` |
| `assets/branding/zwaan-dark.svg` | True vector SVG (dark GitHub theme) | **Missing (Awaiting canonical source)** | Verified contrast against `#0D1117` |
| `assets/branding/zwaan.png` | Raster PNG (`512×512` or master) | **Missing (Awaiting canonical source)** | High-res transparent PNG |
| `assets/branding/icon-32.png` | Raster PNG (`32×32`) | **Missing (Generated from master)** | Generated via `tools/branding/generate_variants.py` |
| `assets/branding/icon-64.png` | Raster PNG (`64×64`) | **Missing (Generated from master)** | Generated via `tools/branding/generate_variants.py` |
| `assets/branding/icon-128.png` | Raster PNG (`128×128`) | **Missing (Generated from master)** | Generated via `tools/branding/generate_variants.py` |
| `assets/branding/icon-256.png` | Raster PNG (`256×256`) | **Missing (Generated from master)** | Generated via `tools/branding/generate_variants.py` |
| `assets/branding/icon-512.png` | Raster PNG (`512×512`) | **Missing (Generated from master)** | Generated via `tools/branding/generate_variants.py` |
| `assets/branding/social-preview.png` | Raster PNG (`1280×640`) | **Missing (Generated from master)** | GitHub repository social preview card (Settings → Social preview) |

## Generating Raster Variants from the Canonical Mascot

Once the canonical high-resolution PNG (`assets/branding/zwaan.png`, ideally `>= 1024×1024` transparent RGBA) is added:

```bash
python3 tools/branding/generate_variants.py --source assets/branding/zwaan.png --out-dir assets/branding
```

If you also supply a true vector SVG master (`assets/branding/zwaan.svg`), add light/dark variants (`zwaan-light.svg`, `zwaan-dark.svg`) and update the image paths in `README.md`, `README_TR.md`, and `zwaan-labs/.github/profile/README.md`.
