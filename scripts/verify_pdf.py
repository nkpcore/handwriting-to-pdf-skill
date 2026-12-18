#!/usr/bin/env python3
"""Verify rendered handwritten PDF geometry and generate a single-glance contact sheet.

Usage:
  python scripts/verify_pdf.py --pdf output.pdf --out verify_dir/ [--compare ref_photo.jpg]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf


def verify(pdf_path: str, out_dir: str, compare_photo: str = None, pages: str = None) -> dict:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    os.makedirs(out_dir, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    total = len(doc)
    rect = doc[0].rect if total else None
    size_kb = os.path.getsize(pdf_path) // 1024

    if pages:
        idxs = [int(v) - 1 for v in pages.split(",") if v.strip()]
        idxs = [i for i in idxs if 0 <= i < total]
    else:
        idxs = list(range(total))

    thumbs = []
    for i in idxs:
        pix = doc[i].get_pixmap(dpi=130)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
        if i in (0, idxs[0], idxs[-1]) or len(idxs) <= 8:
            cv2.imwrite(os.path.join(out_dir, f"page_{i + 1:02d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
        thumbs.append((i + 1, bgr))

    # Build compact contact sheet (6 cols)
    cols = min(6, max(1, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    tw, th = 270, 380
    grid = np.full((rows * th, cols * tw, 3), 240, dtype=np.uint8)
    for k, (pno, im) in enumerate(thumbs):
        sc = min((tw - 10) / im.shape[1], (th - 28) / im.shape[0])
        sm = cv2.resize(im, (int(im.shape[1] * sc), int(im.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        r, c = divmod(k, cols)
        y0, x0 = r * th, c * tw
        grid[y0 + 22 : y0 + 22 + sm.shape[0], x0 + 5 : x0 + 5 + sm.shape[1]] = sm
        cv2.putText(grid, f"p.{pno}", (x0 + 8, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    sheet_path = os.path.join(out_dir, "verify_contact_sheet.jpg")
    cv2.imwrite(sheet_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    compare_path = None
    if compare_photo and os.path.exists(compare_photo) and thumbs:
        ref = cv2.imread(compare_photo)
        p1 = thumbs[0][1]
        th_c = 1100
        ref_r = cv2.resize(ref, (int(ref.shape[1] * th_c / ref.shape[0]), th_c), interpolation=cv2.INTER_AREA)
        p1_r = cv2.resize(p1, (int(p1.shape[1] * th_c / p1.shape[0]), th_c), interpolation=cv2.INTER_AREA)
        gap = np.full((th_c, 16, 3), 255, dtype=np.uint8)
        comp = np.hstack([ref_r, gap, p1_r])
        cv2.putText(comp, "REFERENCE", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2)
        cv2.putText(comp, "GENERATED P.1", (ref_r.shape[1] + 34, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 0), 2)
        compare_path = os.path.join(out_dir, "side_by_side.jpg")
        cv2.imwrite(compare_path, comp, [cv2.IMWRITE_JPEG_QUALITY, 86])

    info = {
        "pdf": os.path.abspath(pdf_path),
        "page_count": total,
        "page_rect": [round(rect.width, 1), round(rect.height, 1)] if rect else None,
        "aspect_w_over_h": round(rect.width / rect.height, 4) if rect else None,
        "size_kb": size_kb,
        "avg_kb_per_page": round(size_kb / max(1, total), 1),
        "contact_sheet": sheet_path,
        "side_by_side": compare_path,
    }
    doc.close()
    print(json.dumps(info, indent=2))
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify generated handwritten PDF and build contact sheet.")
    ap.add_argument("--pdf", required=True, help="Generated PDF path")
    ap.add_argument("--out", required=True, help="Output directory for thumbnails/sheets")
    ap.add_argument("--compare", help="Optional reference photo path for side-by-side comparison")
    ap.add_argument("--pages", help="Optional comma-separated 1-based page numbers (default: all)")
    args = ap.parse_args()

    verify(args.pdf, args.out, args.compare, args.pages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
