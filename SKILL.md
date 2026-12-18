---
name: handwriting-to-pdf
description: Convert typed or scanned PDFs and text into photorealistic handwritten notebook PDFs matching a reference handwriting photo (custom handwritten.js-compatible glyph datasets, two-pen black/blue ballpoint ink, real paper grain, spiral binding, multiply blending, inline plots, and 3:4 mobile camera optics). Use when users ask to convert a PDF or notes into handwriting, mimic a handwriting photo, build a custom handwritten.js dataset, or generate natural phone-captured handwritten assignment PDFs.
---

# Handwriting to PDF

Turn any source PDF or text into a natural, phone-captured handwritten PDF matched to a reference handwriting photo using fast, reusable Python scripts compatible with `alias-rahil/handwritten.js`.

## Requirements

Python packages: `opencv-python`, `numpy`, `pillow`, `scipy`, `pymupdf`. (Optional for Node integration: `alias-rahil/handwritten.js` repo.)

## Workflow Checklist

```
Task Progress:
- [ ] 1. Clarify style preferences (cleanup vs verbatim, two-pen ink, aspect ratio)
- [ ] 2. Inspect source PDF and reference photo metrics
- [ ] 3. Build reusable paper grain + spiral binding assets
- [ ] 4. Rectify photo, map real glyphs, build + audit black/blue datasets
- [ ] 5. Transcribe source content into structured text and validate
- [ ] 6. Render fast preview pages and inspect visually
- [ ] 7. Render full PDF and verify geometry, completeness, and quality
```

### Step 1: Clarify Preferences
Ask briefly if unspecified:
- Use custom glyphs extracted from the reference photo vs built-in `handwritten.js` style?
- Clean obvious spelling/numbering errors in source PDF vs strictly verbatim?
- Aspect ratio: `3:4` mobile portrait (default), `photo` (`0.72` ratio), or `a4`?
- Keep left spiral binding (auto-detected) or `--no-spiral` plain sheet?

### Step 2: Inspect Source PDF & Reference Photo
Run `scripts/inspect_source.py`:
```bash
python scripts/inspect_source.py --photo ref.jpg --pdf input.pdf --out work/
```
Outputs `photo_metrics.json` (tilt angles, paper tone, noise std, black/blue ink ratios, stroke width, spiral detection), `pdf_metrics.json`, `pdf_pages/page_*.png`, `pdf_overview.jpg`, and `pdf_embedded_text.txt` (when text-selectable).

- If `needs_visual_transcription` is `true`, read `pdf_pages/page_*.png` directly in batches to transcribe accurately.

### Step 3: Build Reusable Paper Assets
Run `scripts/build_paper.py`:
```bash
python scripts/build_paper.py --photo ref.jpg --out work/
```
Pass `--no-spiral` for plain unruled sheets. Saves `work/paper_assets.npz` (ink-free fiber grain tiles + normalized spiral ratio strip).

### Step 4: Extract Custom Glyphs & Audit
1. Rectify photo and emit labeled component strips:
   ```bash
   python scripts/extract_glyphs.py --photo ref.jpg --metrics work/photo_metrics.json --out work/ --rectify
   ```
2. Visually inspect `work/strips_*.png`. For touching/merged letters (e.g., `z`/`i`, `ct`, `ew`, `for`), zoom in with 10px rulers:
   ```bash
   python scripts/extract_glyphs.py --out work/ --zoom 0:3,5:18,13:23
   ```
3. Write `work/glyph_spec.json` using [sample_glyph_spec.json](sample_glyph_spec.json) (format: `[line, comp]` or `[line, comp, dx0, dx1, dy_adj?]`, plus `extras.bullet` and `extras.arrow` for real bullets/arrows, and `descender_chars` for cursive `z`). Missing ASCII symbols auto-synthesize using calibrated stroke width and ink shading.
4. Build datasets + contact sheet (optionally add `--sync-hwjs path/to/handwritten.js` to update a Node repo too):
   ```bash
   python scripts/extract_glyphs.py --out work/ --spec work/glyph_spec.json --metrics work/photo_metrics.json
   ```
5. Inspect `work/audit_sheet.png` and fix any warnings printed in `work/datasets/dataset_meta.json` before rendering.

### Step 5: Transcribe & Validate Structured Text
Write `work/text.txt` using these directives:
- Ink switches: `[[BLACK]]`, `[[BLUE]]` (persists across wrapped lines until switched)
- Headings: `[[CENTER]]text`, `[[CENTER_UL]]text`, `[[UL]]text`
- Tables: `[[COL:0]]Header 1[[COL:45]]Header 2` (prefix with `[[UL]]` for underlined headers)
- Stacked fractions: `[[FRAC:lhs|numerator|denominator|rhs]]` (always 3 pipes)
- Hand-drawn plot: `[[PLOT:work/plot.json]]` (see [sample_plot.json](sample_plot.json))
- Image (multiply-blended): `[[IMAGE:path/to/img.png|width|height]]`
- Manual break: `[[PAGEBREAK]]`
- Leading `- ` auto-uses the extracted real bullet sprite; `->` auto-uses the real arrow sprite.

Validate before rendering:
```bash
python scripts/validate_text.py work/text.txt
```
Fix all errors and review non-ASCII/numbering warnings before continuing.

### Step 6: Fast Preview Check
Render 3–4 representative pages (title, table, formula/plot, last page) first:
```bash
python scripts/render_pdf.py --text work/text.txt --datasets work/datasets --paper work/paper_assets.npz --preview 1,10,20 --out work/preview
```
Inspect `work/preview/preview_p*.jpg` visually for ink color match, kerning (`Fe`, `PR`), descenders (`z`, `g`, `y`), right margin, and orphan headings. Adjust `--scale`, `--line-pitch`, or `glyph_spec.json` before full export.

### Step 7: Render Full PDF & Verify
```bash
python scripts/render_pdf.py --text work/text.txt --datasets work/datasets --paper work/paper_assets.npz --out output_handwritten.pdf --aspect 3:4
python scripts/verify_pdf.py --pdf output_handwritten.pdf --out work/verify --compare ref.jpg
```
Inspect `work/verify/verify_contact_sheet.jpg` and `work/verify/side_by_side.jpg`. Verify exact question/answer order against the source PDF before finishing.

## Additional Resources

- Calibration math, glyph pitfalls, and `handwritten.js` schema: [REFERENCE.md](REFERENCE.md)
- Glyph mapping template: [sample_glyph_spec.json](sample_glyph_spec.json)
- Inline hand-drawn plot config template: [sample_plot.json](sample_plot.json)
