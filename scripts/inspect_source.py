#!/usr/bin/env python3
"""Inspect a reference handwriting photo and/or source PDF quickly.

Usage:
  python scripts/inspect_source.py --photo path/to/ref.jpg --out work_dir/
  python scripts/inspect_source.py --pdf path/to/input.pdf --out work_dir/ --dpi 120
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.signal import find_peaks


def measure_photo(photo_path: str, out_dir: str) -> dict:
    img = cv2.imread(photo_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {photo_path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg_gray = cv2.medianBlur(gray, 71).astype(np.float32)
    bg_bgr = cv2.medianBlur(img, 71).astype(np.float32)
    diff = np.clip(bg_gray - gray.astype(np.float32), 0, 255).astype(np.uint8)

    # Trim outer 5% margins to avoid desk/spiral edges when estimating tilt & paper stats
    x0, x1 = int(w * 0.06), int(w * 0.94)
    y0, y1 = int(h * 0.05), int(h * 0.95)
    inner_diff = diff[y0:y1, x0:x1]
    inner_img = img[y0:y1, x0:x1].astype(np.float32)
    inner_bg = bg_bgr[y0:y1, x0:x1]

    # Measure top, middle, and bottom local line slope (dy/dx)
    slopes = []
    thirds = [(0.04, 0.22), (0.40, 0.60), (0.78, 0.95)]
    for f0, f1 in thirds:
        by0, by1 = int(h * f0), int(h * f1)
        band = (diff[by0:by1, x0:x1] > 24).astype(np.uint8)
        bh, bw = band.shape
        best_a, best_var = 0.0, -1.0
        for ang in np.linspace(-4.0, 4.0, 161):
            M = cv2.getRotationMatrix2D((bw * 0.5, bh * 0.5), ang, 1.0)
            rot = cv2.warpAffine(band, M, (bw, bh), flags=cv2.INTER_NEAREST)
            v = float(np.var(rot.sum(axis=1).astype(np.float64)))
            if v > best_var:
                best_var = v
                best_a = float(ang)
        # Note: rotating CCW by +best_a flattens a line sloping down-right (dy/dx = +tan(best_a))
        slopes.append({
            "y_px": int((by0 + by1) * 0.5),
            "angle_deg": round(best_a, 2),
            "dy_dx": round(float(np.tan(np.deg2rad(best_a))), 5),
        })

    # Separate ink pixels into neutral (black) vs bluish (blue: B-R > 8)
    ink_m = inner_diff > 36
    ink_bgr = inner_img[ink_m]
    ink_bg = inner_bg[ink_m]
    ratios = ink_bgr / np.maximum(ink_bg, 1.0)
    b_minus_r = ink_bgr[:, 0] - ink_bgr[:, 2]

    def summarize_ink(mask: np.ndarray, fallback_bgr: list) -> dict:
        if mask.sum() < 150:
            return {"count": int(mask.sum()), "core_ratio_bgr": fallback_bgr, "found": False}
        core_r = np.percentile(ratios[mask], 22, axis=0)
        med_r = np.median(ratios[mask], axis=0)
        return {
            "count": int(mask.sum()),
            "found": True,
            "core_ratio_bgr": [round(float(v), 3) for v in core_r],
            "median_ratio_bgr": [round(float(v), 3) for v in med_r],
            "core_rgb_on_210": [round(float(v * 210), 1) for v in core_r[::-1]],
        }

    black_stats = summarize_ink(b_minus_r <= 8.0, [0.46, 0.45, 0.44])
    blue_stats = summarize_ink(b_minus_r > 8.0, [0.54, 0.40, 0.36])

    # Paper tone & camera noise std (robust MAD estimator ignoring edges/ink halos)
    clean_m = inner_diff < 8
    paper_med = np.median(inner_img[clean_m], axis=0) if clean_m.sum() > 500 else [205.0, 207.0, 205.0]
    hp = inner_img - cv2.GaussianBlur(inner_img, (21, 21), 0)
    noise_std = float(np.median(np.abs(hp[clean_m])) * 1.4826) if clean_m.sum() > 500 else 1.4

    # Stroke width via distance transform on ink mask
    bin_ink = (inner_diff > 26).astype(np.uint8)
    dt = cv2.distanceTransform(bin_ink, cv2.DIST_L2, 5)
    dt_vals = dt[dt > 0]
    stroke_w = float(np.percentile(dt_vals, 85) * 2.0) if len(dt_vals) else 6.0

    # Quick line count estimate via horizontal projection after simple deskew at mid slope
    mid_ang = slopes[1]["angle_deg"]
    M_mid = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), mid_ang, 1.0)
    rot_d = cv2.warpAffine(diff, M_mid, (w, h), flags=cv2.INTER_NEAREST)
    proj = (rot_d[y0:y1, x0:x1] > 22).sum(axis=1)
    smooth = np.convolve(proj, np.ones(7) / 7, mode="same")
    peaks, _ = find_peaks(smooth, height=max(60, w * 0.03), distance=max(45, h // 55), prominence=40)

    # Check if left edge likely has spiral holes (dark periodic blobs in x=0..6%)
    left_strip = gray[y0:y1, : max(24, int(w * 0.045))]
    left_bg = np.median(img[y0:y1, int(w * 0.05) : int(w * 0.08)])
    hole_sig = np.maximum(0.0, left_bg - left_strip.mean(axis=1))
    hp_left, _ = find_peaks(hole_sig, distance=max(35, h // 65), prominence=8)
    has_spiral = len(hp_left) >= 6

    report = {
        "photo": os.path.abspath(photo_path),
        "width": w,
        "height": h,
        "aspect_w_over_h": round(w / h, 4),
        "paper_median_bgr": [round(float(v), 1) for v in paper_med],
        "camera_noise_std": round(noise_std, 2),
        "approx_stroke_width_px": round(stroke_w, 2),
        "approx_line_count": int(len(peaks)),
        "has_left_spiral": has_spiral,
        "spiral_hole_peaks": int(len(hp_left)),
        "slopes": slopes,
        "black_ink": black_stats,
        "blue_ink": blue_stats,
    }

    os.makedirs(out_dir, exist_ok=True)
    rep_path = os.path.join(out_dir, "photo_metrics.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {rep_path}")
    return report


def inspect_pdf(pdf_path: str, out_dir: str, dpi: int, contact_sheet: bool) -> dict:
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_dir = os.path.join(out_dir, "pdf_pages")
    os.makedirs(pages_dir, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    total = len(doc)
    rect = doc[0].rect if total else None
    extracted_chars = 0
    txt_chunks = []

    for i, page in enumerate(doc):
        t = page.get_text("text").strip()
        extracted_chars += len(t)
        if t:
            txt_chunks.append(f"--- PAGE {i + 1} ---\n{t}")
        pix = page.get_pixmap(dpi=dpi)
        pix.save(os.path.join(pages_dir, f"page_{i + 1:02d}.png"))

    text_path = None
    if extracted_chars > 50:
        text_path = os.path.join(out_dir, "pdf_embedded_text.txt")
        with open(text_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(txt_chunks))

    if contact_sheet and total > 0:
        # Build quick 6-column overview grid so agent sees page structure at a glance
        cols = min(6, total)
        rows = (total + cols - 1) // cols
        tw, th = 260, 340
        grid = np.full((rows * th, cols * tw, 3), 245, dtype=np.uint8)
        for i in range(total):
            im = cv2.imread(os.path.join(pages_dir, f"page_{i + 1:02d}.png"))
            sc = min((tw - 10) / im.shape[1], (th - 28) / im.shape[0])
            sm = cv2.resize(im, (int(im.shape[1] * sc), int(im.shape[0] * sc)), interpolation=cv2.INTER_AREA)
            r, c = divmod(i, cols)
            y0, x0 = r * th, c * tw
            grid[y0 + 22 : y0 + 22 + sm.shape[0], x0 + 5 : x0 + 5 + sm.shape[1]] = sm
            cv2.putText(grid, f"p.{i + 1}", (x0 + 8, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
        cv2.imwrite(os.path.join(out_dir, "pdf_overview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    report = {
        "pdf": os.path.abspath(pdf_path),
        "page_count": total,
        "page_rect": [round(rect.width, 1), round(rect.height, 1)] if rect else None,
        "embedded_text_chars": extracted_chars,
        "needs_visual_transcription": extracted_chars <= 50,
        "pages_dir": pages_dir,
        "embedded_text_path": text_path,
    }
    doc.close()
    rep_path = os.path.join(out_dir, "pdf_metrics.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {rep_path}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect handwriting reference photo and/or source PDF.")
    ap.add_argument("--photo", help="Path to reference handwriting image")
    ap.add_argument("--pdf", help="Path to source PDF to convert")
    ap.add_argument("--out", required=True, help="Output work directory")
    ap.add_argument("--dpi", type=int, default=120, help="DPI for rendering PDF pages (default: 120)")
    ap.add_argument("--no-overview", action="store_true", help="Skip generating pdf_overview.jpg")
    args = ap.parse_args()

    if not args.photo and not args.pdf:
        ap.error("Provide at least --photo or --pdf")

    os.makedirs(args.out, exist_ok=True)
    if args.photo:
        measure_photo(args.photo, args.out)
    if args.pdf:
        inspect_pdf(args.pdf, args.out, args.dpi, contact_sheet=not args.no_overview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
