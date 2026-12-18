# handwriting-to-pdf

An AI agent skill (`SKILL.md` + fast CLI tools) that converts typed or scanned PDFs and text into **photorealistic, mobile-captured handwritten notebook PDFs** matching a reference handwriting photo.

Compatible with **Antigravity**, **Codex**, **Cursor**, **Claude Code**, and **`alias-rahil/handwritten.js`** glyph datasets.

## Features

- **Custom Glyph Extraction (`extract_glyphs.py`):** Piecewise perspective-rectifies a reference handwriting photo, segments lines/components with pixel-ruler zooms, extracts isolated real letters/digits plus real bullets (`•`) and arrows (`→`), builds 6 organic variants per glyph, synthesizes missing ASCII characters with matched stroke thickness, and emits an audit contact sheet.
- **Two-Pen Ballpoint Ink:** Measures exact black and blue ink-to-paper multiply ratios from the reference photo (natural graphite-black headings + muted slate-indigo ballpoint body/formulas/data).
- **Photorealistic Page Physics (`build_paper.py`, `render_pdf.py`):** Extracts real ink-free paper fiber tiles and optional left spiral-binding margin, applies physical multiply blending modulated by paper tooth, paired reverse-page bleed-through, gutter curl, unified lens softening, subtle per-page camera tilt, and CMOS sensor grain.
- **Mobile-Ready Output:** Default `3:4` smartphone portrait aspect ratio (`432×576 pt`, `1200×1600 px/page`, ~200 KB/page). Also supports `photo` (`0.72`) and `a4`.
- **Rich Formatting:** Aligned table columns (`[[COL:N]]`), stacked fractions (`[[FRAC:lhs|num|den|rhs]]`), hand-drawn underlines (`[[UL]]`), inline JSON scatter/line plots (`[[PLOT:...]]`), multiply-blended images (`[[IMAGE:...]]`), and orphan-heading guards.
- **Fast Validation & QA (`validate_text.py`, `verify_pdf.py`):** Pre-render directive/non-ASCII/question-sequence checks, UTF-8 BOM handling, preview rendering (`--preview`), 6-column contact sheet export, and side-by-side reference comparison.

## Requirements

- Python 3.10+
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Install as an Agent Skill

Copy this folder into your agent's global skills directory:

| Agent | Destination |
|---|---|
| Antigravity | `~/.gemini/config/skills/handwriting-to-pdf/` |
| Codex / `.agents` | `~/.agents/skills/handwriting-to-pdf/` |
| Cursor | `~/.cursor/skills/handwriting-to-pdf/` |
| Claude Code | `~/.claude/skills/handwriting-to-pdf/` |

Example (macOS/Linux):

```bash
mkdir -p ~/.agents/skills/handwriting-to-pdf
cp -r SKILL.md REFERENCE.md sample_glyph_spec.json sample_plot.json scripts ~/.agents/skills/handwriting-to-pdf/
```

Example (Windows PowerShell):

```powershell
$dst = "$env:USERPROFILE\.gemini\config\skills\handwriting-to-pdf"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item SKILL.md, REFERENCE.md, sample_glyph_spec.json, sample_plot.json, scripts $dst -Recurse -Force
```

## Quick Start

```bash
# 1. Inspect source PDF and reference handwriting photo
python scripts/inspect_source.py --photo ref.jpg --pdf input.pdf --out work/

# 2. Extract paper fiber tiles and optional spiral binding edge
python scripts/build_paper.py --photo ref.jpg --out work/

# 3. Rectify photo and emit labeled component strips (+ optional pixel-ruler zoom)
python scripts/extract_glyphs.py --photo ref.jpg --metrics work/photo_metrics.json --out work/ --rectify
python scripts/extract_glyphs.py --out work/ --zoom 0:3,5:18

# 4. Build custom black/blue datasets (add --sync-hwjs <repo> to sync into handwritten.js)
python scripts/extract_glyphs.py --out work/ --spec work/glyph_spec.json --metrics work/photo_metrics.json

# 5. Validate structured transcription text
python scripts/validate_text.py work/text.txt

# 6. Render fast preview pages, then full 3:4 mobile PDF
python scripts/render_pdf.py --text work/text.txt --datasets work/datasets --paper work/paper_assets.npz --preview 1,10,20 --out work/preview
python scripts/render_pdf.py --text work/text.txt --datasets work/datasets --paper work/paper_assets.npz --out output_handwritten.pdf --aspect 3:4

# 7. Verify PDF geometry and generate visual contact sheet
python scripts/verify_pdf.py --pdf output_handwritten.pdf --out work/verify --compare ref.jpg
```

## Credits

Dataset schema compatible with [`alias-rahil/handwritten.js`](https://github.com/alias-rahil/handwritten.js).

## License

[MIT](LICENSE)
