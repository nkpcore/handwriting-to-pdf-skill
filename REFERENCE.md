# Handwriting-to-PDF Calibration & Troubleshooting Reference

Key lessons learned when converting typed or scanned PDFs into authentic, mobile-captured handwriting photos (compatible with `alias-rahil/handwritten.js` datasets).

## 1. Why Naive Renders Look "AI Generated"

| Symptom | Root Cause | Fix Built Into Scripts |
|---|---|---|
| Electric/digital blue ink | Over-saturated cobalt (`B-R = +100`) instead of ballpoint indigo | `inspect_source.py` measures exact ink/paper multiply ratios; real ballpoint blue typically has `B-R ≈ +18..+35` on 210 paper |
| Text looks pasted on top of photo | Alpha-over compositing (`opacity < 1`) over flat background | `render_pdf.py` uses physical multiply blending (`paper * (1 - alpha * (1 - tint) * tooth)`) |
| Razor-sharp letters vs blurry paper | Digital PNG sprites placed over JPEG background | Unified `GaussianBlur(sigma=0.48..0.64)` applied after merging paper and ink, plus `2160×2880 -> 1200×1600` downsample |
| Flat sterile white rectangle | Digital `#FFFFFF` background | `build_paper.py` extracts ink-free `80×80` paper fiber tiles and periodic spiral binding ratios; `render_pdf.py` adds gutter curl, soft directional lighting, paired reverse-page bleed-through (`p1↔p2`), camera tilt (`±0.55°`), and CMOS grain |
| Oversized PDF pages on mobile | Exporting `2480×3508 pt` posters | Default `--aspect 3:4` outputs `432×576 pt` (`1200×1600 px/page`), matching native smartphone camera portraits (~180–240 KB/page) |
| Typed-looking layout | Dead-center headers, rigid left edge, straight baselines, ASCII `-` / `->` | Organic left-biased headings, wandering left margin, low-frequency baseline drift, per-word/char tilt/shear/pressure jitter, and extracted real `•` / `→` sprites |

## 2. Multiply Ink-Ratio Calibration Math

Given measured core ink-to-paper ratio `r = ink_bgr / paper_bgr` (22nd percentile of diff > 36) and peak glyph alpha `a ≈ 0.90`:

```
1 - a * (1 - t) = r   =>   t = 1 - (1 - r) / a
tint_bgr = clamp(t * 255, 0, 255)
```

Typical smartphone ballpoint photo values (on ~205–212 paper):
- **Black pen (graphite-charcoal):** `core_ratio_bgr ≈ [0.46, 0.45, 0.44]` -> `tint_bgr ≈ [86, 84, 82]`
- **Blue pen (muted slate-indigo):** `core_ratio_bgr ≈ [0.54, 0.35, 0.35]` -> `tint_bgr ≈ [124, 72, 62]`

## 3. Glyph Extraction Pitfalls

- **Piecewise perspective tilt:** Top, middle, and bottom of a phone photo often slope differently (e.g., `+3.3°` top, `0°` mid, `-1.1°` bottom). A single global rotation leaves top/bottom lines tilted; always use `extract_glyphs.py --rectify` (piecewise row-wise slope interpolation).
- **Neighbor bleeding in `z`, `w`, `k`, `t`:** Cursive/fast letters often kiss an adjacent `i` stem/dot or `e` loop. Use `--zoom line:comp` to inspect 10px rulers before setting `[line, comp, dx0, dx1]`.
- **Cursive descender `z`:** If the writer writes a looped cursive `z` dipping below the baseline, add `"z"` to `"descender_chars"` in `glyph_spec.json` so it anchors from `y=44` instead of snapping flat to `Y_BASE=76`.
- **Pinched capitals (`Fe`, `PR`, `Ap`):** `render_pdf.py` uses wider kerning trim guard (`4.2 px` for uppercase vs `7.2 px` for lowercase) and higher minimum pressure (`>= 0.95`) on `.`, `,`, `:`.
- **Synthetic stroke mismatch:** Missing characters (`0, 4-9, B, J, K, V, X, Z`, rare symbols) look fake if rendered as thin sharp Beziers. `extract_glyphs.py` automatically scales `stroke_r ≈ stroke_width_px * 0.45`, adds hand tremor, blurs softly, and adds paper-like ink shading.
- **Audit every dataset:** Check `audit_sheet.png` and any `warnings` in `dataset_meta.json` (especially `Wide glyph` warnings indicating merged neighbors).

## 4. `handwritten.js` Compatibility Notes

If the user also wants the upstream Node.js package (`alias-rahil/handwritten.js`) updated:
- Pass `--sync-hwjs path/to/handwritten.js` to `extract_glyphs.py` to copy `dataset.json` (and `dataset_blue.json`, `extra_glyphs*.json`) into `src/`.
- Schema: keys `"0"`..`"95"` corresponding to printable ASCII `" "`..`"~"` plus `"margin"`, each mapping to an array of 6 PNG/JPEG Node buffer objects `{"type": "Buffer", "data": [...]}`.
- In `pdfkit` Node scripts, cache images via `doc.openImage(buf)` once per glyph variant; passing raw buffers repeatedly embeds thousands of duplicate XObjects and bloats PDFs 15–20×.
- Install deps on Windows without husky failing via `npm install --omit=dev --ignore-scripts`.

## 5. Transcription Verification Checklist

Before running final PDF render:
1. Run `scripts/validate_text.py` (catches malformed `FRAC`/`COL`/`PLOT`/`IMAGE` directives, non-ASCII characters like `°`, missing files, and skipped question numbers).
2. Re-check source PDF page-by-page against `assignment_text.txt` for skipped items, duplicated text across page breaks, merged headings, tables, numbers, and crossed-out scribbles.
3. Ask the user upfront whether to **clean obvious source typos/numbering errors** or keep text **strictly verbatim**.
4. Confirm every `[[BLACK]]` / `[[BLUE]]` switch matches the reference photo's two-pen convention (typically black for headings, questions, labels, table headers; blue for body answers, examples after labels, data rows, formulas, and plotted marks).
