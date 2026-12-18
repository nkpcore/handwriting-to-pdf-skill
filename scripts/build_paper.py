#!/usr/bin/env python3
"""Extract real paper fiber tiles and optional spiral binding ratio from a photo.

Usage:
  python scripts/build_paper.py --photo path/to/ref.jpg --out work_dir/
  python scripts/build_paper.py --photo path/to/ref.jpg --out work_dir/ --no-spiral
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.signal import find_peaks


def build_paper_assets(photo_path: str, out_dir: str, tile_size: int = 80, force_no_spiral: bool = False) -> str:
    img = cv2.imread(photo_path)
    if img is None:
        raise FileNotFoundError(f"Could not read photo: {photo_path}")
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg_med = cv2.medianBlur(gray, 75)
    diff = bg_med.astype(np.int16) - gray.astype(np.int16)
    ink_mask = cv2.dilate((diff > 11).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))

    # Sample shadow-free interior region (upper-middle 8%..56% height, 8%..88% width)
    y0, y1 = int(h * 0.08), int(h * 0.56)
    x0, x1 = int(w * 0.08), int(w * 0.88)
    sub = img[y0:y1, x0:x1].astype(np.float32)
    sub_m = ink_mask[y0:y1, x0:x1]
    sub_hp = sub - cv2.GaussianBlur(sub, (35, 35), 0)

    tiles = []
    for yy in range(0, sub.shape[0] - tile_size, tile_size):
        for xx in range(0, sub.shape[1] - tile_size, tile_size):
            if sub_m[yy : yy + tile_size, xx : xx + tile_size].sum() == 0:
                tiles.append(sub_hp[yy : yy + tile_size, xx : xx + tile_size])

    # Fallback: relax to smaller clean patches (48x48) or low-ink patches (<1% ink)
    if len(tiles) < 6:
        for yy in range(0, sub.shape[0] - tile_size, tile_size // 2):
            for xx in range(0, sub.shape[1] - tile_size, tile_size // 2):
                frac = (sub_m[yy : yy + tile_size, xx : xx + tile_size] > 0).mean()
                if frac < 0.02:
                    tiles.append(sub_hp[yy : yy + tile_size, xx : xx + tile_size])
                    if len(tiles) >= 24:
                        break
            if len(tiles) >= 24:
                break

    if not tiles:
        # Ultimate fallback: synthetic gentle Gaussian grain matching measured noise
        rng = np.random.default_rng(42)
        tiles = [rng.normal(0.0, 1.4, (tile_size, tile_size, 3)).astype(np.float32) for _ in range(12)]

    # Measure median paper base luminance from clean pixels
    clean_mask = (ink_mask[y0:y1, x0:x1] == 0)
    paper_bgr = np.median(sub[clean_mask], axis=0).astype(np.float32) if clean_mask.sum() > 200 else np.array([204.0, 206.0, 204.0], dtype=np.float32)

    # Extract optional left spiral-binding ratio strip
    has_spiral = False
    spiral_ratio = np.ones((120, 92, 3), dtype=np.float32)
    if not force_no_spiral:
        strip_w = max(48, min(96, int(w * 0.040)))
        ref_x0 = strip_w
        ref_x1 = min(w, strip_w + max(24, int(w * 0.018)))
        s_raw = img[y0:y1, :strip_w].astype(np.float32)
        # Use 85th percentile across ref column so dark margin text ("1.", "Q-1") doesn't skew paper reference!
        row_p85 = np.percentile(img[y0:y1, ref_x0:ref_x1].astype(np.float32), 85, axis=1, keepdims=True)
        row_ref = cv2.GaussianBlur(row_p85, (1, 51), 0)
        ratio = np.clip(s_raw / np.maximum(row_ref, 1.0), 0.18, 1.12)
        hole_sig = 1.0 - ratio[:, max(4, strip_w // 12) : max(28, int(strip_w * 0.55))].mean(axis=(1, 2))
        hole_smooth = np.convolve(hole_sig, np.ones(7) / 7, mode="same")
        hpeaks, _ = find_peaks(hole_smooth, distance=max(36, h // 75), prominence=0.045)
        if len(hpeaks) >= 4:
            has_spiral = True
            p0 = (hpeaks[0] + hpeaks[1]) // 2
            p1 = (hpeaks[-2] + hpeaks[-1]) // 2
            unit = ratio[p0:p1]
            # Normalize width to 92 px preserving natural vertical pitch
            scale_y = 1.05 * (2880.0 / max(h, 1.0))
            spiral_ratio = cv2.resize(unit, (92, max(120, int(round(unit.shape[0] * scale_y)))), interpolation=cv2.INTER_CUBIC)
        elif hole_smooth.max() > 0.10:
            has_spiral = True
            spiral_ratio = cv2.resize(ratio, (92, 1600), interpolation=cv2.INTER_CUBIC)

    os.makedirs(out_dir, exist_ok=True)
    out_npz = os.path.join(out_dir, "paper_assets.npz")
    tiles_arr = np.stack(tiles, axis=0).astype(np.float16)  # compact & fast to load
    np.savez_compressed(
        out_npz,
        tiles=tiles_arr,
        paper_bgr=paper_bgr.astype(np.float32),
        spiral_ratio=spiral_ratio.astype(np.float32),
        has_spiral=np.array([1 if has_spiral else 0], dtype=np.uint8),
        tile_size=np.array([tile_size], dtype=np.int32),
    )

    info = {
        "assets_path": out_npz,
        "grain_tiles": int(len(tiles)),
        "tile_size": tile_size,
        "paper_bgr": [round(float(v), 1) for v in paper_bgr],
        "has_spiral": has_spiral,
        "spiral_unit_shape": list(spiral_ratio.shape),
    }
    print(json.dumps(info, indent=2))
    return out_npz


def main() -> int:
    ap = argparse.ArgumentParser(description="Build reusable paper grain + spiral binding assets from photo.")
    ap.add_argument("--photo", required=True, help="Reference handwriting photo")
    ap.add_argument("--out", required=True, help="Output work directory")
    ap.add_argument("--tile-size", type=int, default=80, help="Grain tile size in px (default: 80)")
    ap.add_argument("--no-spiral", action="store_true", help="Treat reference photo as plain paper without spiral edge")
    args = ap.parse_args()

    build_paper_assets(args.photo, args.out, tile_size=args.tile_size, force_no_spiral=args.no_spiral)
    return 0


if __name__ == "__main__":
    sys.exit(main())
