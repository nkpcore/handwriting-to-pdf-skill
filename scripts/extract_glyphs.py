#!/usr/bin/env python3
"""Rectify a reference handwriting photo, segment lines/components, and build custom glyph datasets.

Modes:
  1) Rectify & emit labeled strip sheets for picking glyph coordinates:
     python scripts/extract_glyphs.py --photo ref.jpg --out work_dir/ --rectify
  2) Zoom in with 10px pixel rulers on specific components (line:comp,...):
     python scripts/extract_glyphs.py --out work_dir/ --zoom 0:3,5:18,13:23
  3) Build dataset.json, dataset_blue.json, extra_glyphs(.json/_blue.json) + audit sheet:
     python scripts/extract_glyphs.py --out work_dir/ --spec glyph_spec.json [--metrics photo_metrics.json]
"""
import argparse
import io
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.signal import find_peaks

SYMBOLS = list(" !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~") + ["margin"]
GLYPH_H = 120
Y_BASE = 76
BASE_SNAP_CHARS = set("abcdehiklmnorstuvwxABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.")


def measure_local_slopes(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, 71)
    diff = np.clip(bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    x0, x1 = int(w * 0.06), int(w * 0.94)
    ys_pts, sl_pts = [], []
    for f0, f1 in [(0.04, 0.22), (0.40, 0.60), (0.78, 0.95)]:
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
        ys_pts.append((by0 + by1) * 0.5)
        sl_pts.append(float(np.tan(np.deg2rad(best_a))))
    return np.array(ys_pts, dtype=np.float32), np.array(sl_pts, dtype=np.float32)


def rectify_and_segment(photo_path: str, out_dir: str, metrics_path: str = None, margin_left: int = None, margin_right: int = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(photo_path)
    if img is None:
        raise FileNotFoundError(f"Could not read photo: {photo_path}")
    h, w = img.shape[:2]

    if metrics_path and os.path.exists(metrics_path):
        m = json.load(open(metrics_path, encoding="utf-8"))
        ys_pts = np.array([s["y_px"] for s in m["slopes"]], dtype=np.float32)
        sl_pts = np.array([s["dy_dx"] for s in m["slopes"]], dtype=np.float32)
    else:
        ys_pts, sl_pts = measure_local_slopes(img)

    ys_1d = np.arange(h, dtype=np.float32)
    slopes = np.interp(ys_1d, ys_pts, sl_pts).astype(np.float32)[:, None]
    xs_grid = np.arange(w, dtype=np.float32)[None, :]
    map_x = np.broadcast_to(xs_grid, (h, w)).astype(np.float32)
    map_y = (ys_1d[:, None] + (xs_grid - w * 0.5) * slopes).astype(np.float32)

    rect = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    rgray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    rbg = cv2.medianBlur(rgray, 71)
    rdiff = np.clip(rbg.astype(np.int16) - rgray.astype(np.int16), 0, 255).astype(np.uint8)

    ml = margin_left if margin_left is not None else int(w * 0.033)
    mr = margin_right if margin_right is not None else int(w * 0.992)
    mt, mb = int(h * 0.042), int(h * 0.945)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[mt:mb, ml:mr] = 255
    ink_bin = ((rdiff > 20) & (mask > 0)).astype(np.uint8)

    proj = ink_bin.sum(axis=1)
    smooth = np.convolve(proj, np.ones(7) / 7, mode="same")
    peaks, _ = find_peaks(smooth, height=max(60, int(w * 0.032)), distance=max(48, h // 52), prominence=45)

    lines_json = []
    labels_npz = {}
    strips = []

    for li, py in enumerate(peaks):
        y_top = max(mt, int((peaks[li - 1] + py) // 2) - 8) if li > 0 else max(mt, int(py) - 65)
        y_bot = min(mb, int((py + peaks[li + 1]) // 2) + 8) if li < len(peaks) - 1 else min(mb, int(py) + 70)
        y_top = max(y_top, int(py) - 75)
        y_bot = min(y_bot, int(py) + 75)
        band = ink_bin[y_top:y_bot, ml:mr]
        num_lbl, lbls, stats, cents = cv2.connectedComponentsWithStats(band, connectivity=8)

        raw = []
        for k in range(1, num_lbl):
            x, y, cw, ch, area = stats[k]
            gx, gy = int(x + ml), int(y + y_top)
            cx, cy = float(cents[k][0] + ml), float(cents[k][1] + y_top)
            if area < 10:
                continue
            if y <= 2 and (gy + ch) < py - 12:
                continue
            if (y + ch) >= (y_bot - y_top - 2) and gy > py + 18:
                continue
            raw.append({"k": k, "x": gx, "y": gy, "w": int(cw), "h": int(ch), "area": int(area), "cx": cx, "cy": cy})
        raw.sort(key=lambda c: c["x"])

        # Merge vertically aligned dots (i, j, colon) without swallowing side-by-side commas/periods
        merged = []
        used = [False] * len(raw)
        for i, c in enumerate(raw):
            if used[i]:
                continue
            grp = [c]
            used[i] = True
            for j, d in enumerate(raw):
                if used[j]:
                    continue
                x_ov = min(c["x"] + c["w"], d["x"] + d["w"]) - max(c["x"], d["x"])
                is_dot = (d["w"] < 24 and d["h"] < 24) or (c["w"] < 24 and c["h"] < 24)
                if is_dot and abs(d["cx"] - c["cx"]) < 14:
                    if (d["w"] < 22 and d["h"] < 22 and c["w"] < 22 and c["h"] < 22 and abs(d["cy"] - c["cy"]) > 8) or (abs(d["cy"] - c["cy"]) > 10 and x_ov >= -4):
                        grp.append(d)
                        used[j] = True
            mx0 = min(g["x"] for g in grp)
            my0 = min(g["y"] for g in grp)
            mx1 = max(g["x"] + g["w"] for g in grp)
            my1 = max(g["y"] + g["h"] for g in grp)
            merged.append({
                "x": mx0, "y": my0, "w": mx1 - mx0, "h": my1 - my0,
                "cx": (mx0 + mx1) * 0.5, "cy": (my0 + my1) * 0.5,
                "ks": [g["k"] for g in grp],
            })
        merged.sort(key=lambda c: c["x"])
        lines_json.append({"line": li, "peak_y": int(py), "y_top": int(y_top), "y_bot": int(y_bot), "ml": ml, "mr": mr, "comps": merged})
        labels_npz[f"L{li}"] = lbls.astype(np.int32)

        crop = rect[y_top:y_bot, ml:mr].copy()
        for ci, c in enumerate(merged):
            cx0, cy0 = c["x"] - ml, c["y"] - y_top
            col = (0, 175, 0) if c["w"] < 55 else (0, 120, 255)
            cv2.rectangle(crop, (cx0, cy0), (cx0 + c["w"], cy0 + c["h"]), col, 1)
            cv2.putText(crop, str(ci), (cx0, max(12, cy0 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 0, 0), 1)
        cv2.putText(crop, f"L{li}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        strips.append(crop)

    cv2.imwrite(os.path.join(out_dir, "rectified_clean.png"), rect)
    np.save(os.path.join(out_dir, "rect_diff.npy"), rdiff)
    np.savez_compressed(os.path.join(out_dir, "line_labels.npz"), **labels_npz)
    with open(os.path.join(out_dir, "line_comps.json"), "w", encoding="utf-8") as f:
        json.dump(lines_json, f, indent=2)

    # Save strips in batches of 9 so every image is legible
    batch = 9
    for bi in range(0, len(strips), batch):
        part = strips[bi : bi + batch]
        mw = max(s.shape[1] for s in part)
        th = sum(s.shape[0] + 6 for s in part)
        canvas = np.full((th, mw, 3), 255, dtype=np.uint8)
        yy = 0
        for s in part:
            canvas[yy : yy + s.shape[0], : s.shape[1]] = s
            yy += s.shape[0] + 6
        cv2.imwrite(os.path.join(out_dir, f"strips_{bi // batch}.png"), canvas)

    print(f"Rectified {len(peaks)} lines -> {out_dir} (strips_0..{(max(len(strips)-1,0))//batch}.png)")


def zoom_components(out_dir: str, spec_str: str) -> None:
    rect = cv2.imread(os.path.join(out_dir, "rectified_clean.png"))
    lines = json.load(open(os.path.join(out_dir, "line_comps.json"), encoding="utf-8"))
    pairs = []
    for tok in spec_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        li, ci = [int(v) for v in tok.split(":")]
        pairs.append((li, ci))

    patches = []
    pad = 8
    scale = 4
    for li, ci in pairs:
        c = lines[li]["comps"][ci]
        x0, y0 = max(0, c["x"] - pad), max(0, c["y"] - pad)
        x1, y1 = min(rect.shape[1], c["x"] + c["w"] + pad), min(rect.shape[0], c["y"] + c["h"] + pad)
        p = rect[y0:y1, x0:x1]
        z = cv2.resize(p, (p.shape[1] * scale, p.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        hw = max(z.shape[1], 140)
        hdr = np.full((34, hw, 3), 245, dtype=np.uint8)
        cv2.putText(hdr, f"L{li}:c{ci} {c['w']}x{c['h']}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        for dx in range(0, c["w"] + 1, 10):
            zx = (pad + dx) * scale
            if zx < z.shape[1]:
                cv2.line(z, (zx, 0), (zx, z.shape[0]), (220, 200, 200), 1)
                cv2.putText(hdr, str(dx), (max(0, zx - 6), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 0, 0), 1)
        canvas = np.full((z.shape[0], hw, 3), 255, dtype=np.uint8)
        canvas[:, : z.shape[1]] = z
        patches.append(np.vstack([hdr, canvas]))

    cols = min(4, len(patches))
    rows = (len(patches) + cols - 1) // cols
    cw = max(p.shape[1] for p in patches) + 10
    ch = max(p.shape[0] for p in patches) + 10
    grid = np.full((rows * ch, cols * cw, 3), 255, dtype=np.uint8)
    for i, p in enumerate(patches):
        r, c = divmod(i, cols)
        grid[r * ch : r * ch + p.shape[0], c * cw : c * cw + p.shape[1]] = p
    out_p = os.path.join(out_dir, "zoom_check.png")
    cv2.imwrite(out_p, grid)
    print(f"Saved: {out_p}")


def eval_cubic(p0, p1, p2, p3, n=36):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3


def draw_pen_strokes(strokes, width_px, ink_bgr, seed=0, stroke_r=2.85):
    rng = np.random.default_rng(seed)
    ss = 4
    mask_ss = np.zeros((GLYPH_H * ss, width_px * ss), dtype=np.float32)
    for stroke in strokes:
        pts = []
        for seg in stroke:
            arr = np.array(seg, dtype=np.float32)
            arr = arr + rng.normal(0, 0.9, size=arr.shape).astype(np.float32)
            if len(arr) == 2:
                ts = np.linspace(0, 1, 24)[:, None]
                pts.append((1 - ts) * arr[0] + ts * arr[1])
            elif len(arr) == 3:
                ts = np.linspace(0, 1, 30)[:, None]
                pts.append(((1 - ts) ** 2) * arr[0] + 2 * (1 - ts) * ts * arr[1] + (ts ** 2) * arr[2])
            elif len(arr) == 4:
                pts.append(eval_cubic(arr[0], arr[1], arr[2], arr[3], n=40))
        if not pts:
            continue
        poly = np.vstack(pts)
        wx = np.convolve(rng.normal(0, 0.45, len(poly)), np.ones(5) / 5, mode="same")
        wy = np.convolve(rng.normal(0, 0.45, len(poly)), np.ones(5) / 5, mode="same")
        poly[:, 0] = (poly[:, 0] + wx + 4.0) * ss
        poly[:, 1] = (poly[:, 1] + wy + 26.0) * ss
        ph = rng.uniform(0, 6.28)
        for i in range(len(poly) - 1):
            pA = tuple(np.round(poly[i]).astype(int))
            pB = tuple(np.round(poly[i + 1]).astype(int))
            r_loc = stroke_r * ss * (1.0 + 0.14 * np.sin(i * 0.22 + ph))
            cv2.line(mask_ss, pA, pB, 1.0, thickness=max(1, int(round(2 * r_loc))), lineType=cv2.LINE_AA)
    mask_ss = cv2.GaussianBlur(mask_ss, (9, 9), 2.1)
    alpha = np.clip(cv2.resize(mask_ss, (width_px, GLYPH_H), interpolation=cv2.INTER_AREA) * 0.92, 0.0, 0.92)
    noise = rng.normal(1.0, 0.06, size=(GLYPH_H, width_px)).astype(np.float32)
    shade = np.clip((1.04 - alpha * 0.12) * noise, 0.82, 1.08)
    rgb = np.clip(ink_bgr[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    a_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return np.dstack([rgb, a_u8])


# Clean rounded upright pen-stroke fallbacks for any missing ASCII symbol
SYNTH_TEMPLATES = {
    "A": (46, [[[(5, 50), (20, 3)], [(20, 3), (35, 50)]], [[(10, 33), (30, 32)]]]),
    "B": (46, [[[(6, 2), (5, 50)]], [[(4, 3), (26, -1), (36, 13), (6, 24)]], [[(6, 24), (37, 22), (38, 49), (5, 50)]]]),
    "C": (44, [[[(33, 10), (14, 0), (2, 18), (5, 39)], [(5, 39), (9, 52), (27, 52), (34, 42)]]]),
    "D": (46, [[[(6, 3), (5, 50)]], [[(5, 4), (37, 2), (39, 49), (5, 50)]]]),
    "E": (42, [[[(6, 3), (5, 50)]], [[(6, 4), (30, 3)]], [[(6, 26), (26, 25)]], [[(5, 49), (32, 49)]]]),
    "F": (42, [[[(6, 3), (5, 50)]], [[(6, 4), (30, 3)]], [[(6, 26), (25, 25)]]]),
    "G": (46, [[[(32, 10), (12, 0), (2, 22), (6, 42)], [(6, 42), (14, 52), (32, 50), (33, 30)], [(33, 30), (21, 30)]]]),
    "H": (44, [[[(6, 3), (5, 50)]], [[(32, 3), (32, 50)]], [[(6, 26), (32, 25)]]]),
    "I": (36, [[[(14, 3), (14, 50)]], [[(4, 3), (24, 3)]], [[(4, 50), (24, 50)]]]),
    "J": (38, [[[(4, 3), (30, 2)]], [[(21, 3), (22, 34)], [(22, 34), (22, 52), (4, 52), (3, 39)]]]),
    "K": (46, [[[(6, 2), (5, 50)]], [[(34, 3), (7, 26)], [(12, 22), (37, 50)]]]),
    "L": (40, [[[(6, 3), (6, 50)], [(6, 50), (30, 49)]]]),
    "M": (52, [[[(5, 50), (6, 4)], [(6, 4), (22, 34)], [(22, 34), (38, 4)], [(38, 4), (39, 50)]]]),
    "N": (46, [[[(6, 50), (6, 3)], [(6, 3), (33, 50)], [(33, 50), (33, 3)]]]),
    "O": (44, [[[(19, 3), (3, 6), (3, 47), (19, 50)], [(19, 50), (35, 47), (35, 6), (19, 3)]]]),
    "P": (44, [[[(6, 3), (5, 50)]], [[(6, 4), (35, 2), (34, 28), (6, 27)]]]),
    "Q": (48, [[[(19, 3), (3, 6), (3, 47), (19, 50)], [(19, 50), (35, 47), (35, 6), (19, 3)]], [[(22, 36), (38, 53)]]]),
    "R": (46, [[[(6, 3), (5, 50)]], [[(6, 4), (34, 2), (33, 27), (6, 26)]], [[(14, 26), (35, 50)]]]),
    "S": (42, [[[(30, 10), (16, -1), (2, 12), (16, 24)], [(16, 24), (34, 34), (28, 52), (5, 44)]]]),
    "T": (42, [[[(4, 4), (34, 3)]], [[(18, 4), (18, 50)]]]),
    "U": (44, [[[(5, 3), (4, 36), (19, 51), (32, 36)], [(32, 36), (33, 3)]]]),
    "V": (46, [[[(4, 4), (18, 49)], [(18, 49), (34, 3)]]]),
    "W": (52, [[[(4, 4), (12, 49)], [(12, 49), (22, 22)], [(22, 22), (32, 49)], [(32, 49), (40, 4)]]]),
    "X": (44, [[[(4, 4), (34, 50)]], [[(33, 3), (5, 50)]]]),
    "Y": (44, [[[(4, 4), (19, 26)]], [[(33, 4), (19, 26)], [(19, 26), (18, 50)]]]),
    "Z": (44, [[[(4, 5), (34, 3)], [(34, 3), (4, 49)], [(4, 49), (35, 49)]]]),
    "0": (40, [[[(17, 4), (3, 6), (2, 48), (17, 50)], [(17, 50), (31, 48), (30, 6), (17, 4)]]]),
    "1": (32, [[[(7, 13), (15, 3)], [(15, 3), (15, 50)], [(6, 50), (24, 50)]]]),
    "2": (42, [[[(5, 14), (12, 1), (33, 3), (26, 22)], [(26, 22), (4, 50)], [(4, 50), (33, 49)]]]),
    "3": (42, [[[(5, 9), (22, -2), (34, 15), (14, 24)], [(14, 24), (36, 32), (29, 53), (6, 46)]]]),
    "4": (44, [[[(23, 4), (3, 33)], [(3, 33), (35, 32)]], [[(24, 4), (24, 50)]]]),
    "5": (44, [[[(30, 4), (8, 4)], [(8, 4), (7, 22)], [(7, 22), (28, 17), (36, 48), (6, 49)]]]),
    "6": (42, [[[(27, 4), (12, 5), (3, 28), (4, 40)], [(4, 40), (8, 51), (28, 50), (30, 35)], [(30, 35), (27, 25), (10, 27), (4, 36)]]]),
    "7": (42, [[[(4, 5), (32, 4)], [(32, 4), (13, 50)]]]),
    "8": (42, [[[(18, 24), (2, 18), (6, 4), (18, 4)], [(18, 4), (30, 5), (32, 18), (18, 24)], [(18, 24), (2, 30), (2, 50), (18, 50)], [(18, 50), (34, 50), (34, 30), (18, 24)]]]),
    "9": (42, [[[(28, 16), (20, 3), (4, 6), (5, 22)], [(5, 22), (8, 31), (26, 28), (28, 16)], [(28, 16), (27, 36), (24, 51)]]]),
    "!": (22, [[[(7, 3), (7, 37)]], [[(7, 47), (7.5, 49.5)]]]),
    '"': (28, [[[(6, 3), (5, 14)]], [[(15, 3), (14, 14)]]]),
    "#": (46, [[[(14, 6), (10, 46)]], [[(28, 6), (24, 46)]], [[(3, 18), (36, 17)]], [[(2, 33), (35, 32)]]]),
    "$": (42, [[[(29, 9), (12, 5), (4, 21), (18, 25)], [(18, 25), (34, 29), (28, 48), (4, 43)]], [[(17, 1), (16, 52)]]]),
    "%": (48, [[[(9, 6), (2, 8), (3, 20), (9, 20)], [(9, 20), (16, 19), (15, 6), (9, 6)]], [[(33, 5), (7, 48)]], [[(31, 32), (24, 34), (25, 47), (31, 47)], [(31, 47), (38, 46), (37, 32), (31, 32)]]]),
    "&": (44, [[[(32, 48), (6, 18), (15, 0), (24, 11)], [(24, 11), (18, 28), (3, 39), (18, 50)], [(18, 50), (35, 36)]]]),
    "'": (20, [[[(6, 2), (5, 15)]]]),
    "(": (28, [[[(18, 2), (6, 20), (6, 38), (18, 54)]]]),
    ")": (28, [[[(6, 2), (18, 20), (18, 38), (6, 54)]]]),
    "*": (34, [[[(14, 4), (14, 22)]], [[(5, 10), (23, 16)]], [[(23, 10), (5, 16)]]]),
    "+": (40, [[[(16, 13), (16, 41)]], [[(3, 27), (30, 27)]]]),
    ",": (20, [[[(7, 44), (4, 57)]]]),
    "-": (36, [[[(4, 28), (26, 28)]]]),
    ".": (18, [[[(6, 47), (6.5, 49.5)]]]),
    "/": (36, [[[(25, 3), (4, 52)]]]),
    ":": (20, [[[(6, 23), (6.5, 25)]], [[(6, 45), (6.5, 47.5)]]]),
    ";": (22, [[[(7, 22), (7.5, 24)]], [[(8, 43), (4, 55)]]]),
    "<": (38, [[[(27, 15), (4, 28)], [(4, 28), (27, 41)]]]),
    "=": (40, [[[(4, 22), (30, 21)]], [[(4, 34), (30, 33)]]]),
    ">": (38, [[[(4, 15), (27, 28)], [(27, 28), (4, 41)]]]),
    "?": (38, [[[(4, 12), (8, 2), (27, 3), (24, 17)], [(24, 17), (15, 25), (14, 30), (14, 38)]], [[(14, 47), (14.5, 49.5)]]]),
    "@": (52, [[[(30, 24), (22, 16), (14, 22), (16, 33)], [(16, 33), (24, 37), (31, 31), (30, 24)], [(30, 24), (31, 35), (41, 36), (42, 21)], [(42, 21), (40, 5), (6, 6), (4, 29)], [(4, 29), (5, 49), (33, 49), (39, 44)]]]),
    "[": (28, [[[(18, 2), (7, 2)], [(7, 2), (7, 52)], [(7, 52), (18, 52)]]]),
    "\\": (36, [[[(4, 3), (25, 52)]]]),
    "]": (28, [[[(6, 2), (17, 2)], [(17, 2), (17, 52)], [(17, 52), (6, 52)]]]),
    "^": (34, [[[(4, 18), (13, 3)], [(13, 3), (22, 18)]]]),
    "_": (44, [[[(2, 52), (35, 52)]]]),
    "`": (22, [[[(4, 3), (11, 13)]]]),
    "{": (34, [[[(22, 1), (10, 2), (14, 23), (5, 26)], [(5, 26), (14, 29), (10, 51), (22, 52)]]]),
    "|": (20, [[[(6, 0), (6, 54)]]]),
    "}": (34, [[[(5, 1), (17, 2), (13, 23), (22, 26)], [(22, 26), (13, 29), (17, 51), (5, 52)]]]),
    "~": (40, [[[(3, 28), (11, 21), (21, 33), (30, 26)]]]),
    "a": (38, [[[(24, 26), (6, 22), (4, 48), (22, 49)], [(22, 49), (26, 24)], [(26, 24), (27, 49)]]]),
    "b": (38, [[[(7, 3), (6, 49)]], [[(6, 30), (30, 22), (30, 49), (6, 49)]]]),
    "c": (34, [[[(25, 28), (8, 22), (3, 47), (26, 48)]]]),
    "d": (38, [[[(25, 28), (4, 26), (4, 49), (25, 49)]], [[(26, 3), (26, 49)]]]),
    "e": (36, [[[(5, 36), (26, 35)], [(26, 35), (22, 20), (4, 28), (8, 49)], [(8, 49), (26, 47)]]]),
    "f": (30, [[[(23, 6), (12, 2), (12, 50)]], [[(4, 24), (22, 23)]]]),
    "g": (38, [[[(25, 27), (5, 24), (5, 48), (25, 48)]], [[(25, 26), (25, 68), (8, 72)]]]),
    "h": (38, [[[(6, 3), (6, 49)]], [[(6, 32), (24, 22), (26, 49)]]]),
    "i": (22, [[[(7, 25), (7, 49)]], [[(7, 12), (7.5, 14)]]]),
    "j": (26, [[[(13, 25), (12, 68), (4, 70)]], [[(13, 12), (13.5, 14)]]]),
    "k": (36, [[[(7, 3), (7, 49)]], [[(25, 25), (7, 37)], [(11, 35), (26, 49)]]]),
    "l": (22, [[[(7, 3), (7, 49)]]]),
    "m": (48, [[[(6, 25), (6, 49)]], [[(6, 31), (19, 22), (20, 49)]], [[(20, 31), (34, 22), (35, 49)]]]),
    "n": (36, [[[(6, 25), (6, 49)]], [[(6, 31), (24, 22), (25, 49)]]]),
    "o": (36, [[[(15, 24), (3, 28), (3, 47), (15, 49)], [(15, 49), (27, 47), (27, 28), (15, 24)]]]),
    "p": (38, [[[(6, 25), (6, 70)]], [[(6, 30), (28, 22), (28, 49), (6, 48)]]]),
    "q": (38, [[[(25, 27), (5, 25), (5, 49), (25, 48)]], [[(25, 25), (25, 70)]]]),
    "r": (30, [[[(6, 25), (6, 49)]], [[(6, 31), (15, 23), (22, 26)]]]),
    "s": (34, [[[(23, 27), (8, 22), (4, 34), (16, 37)], [(16, 37), (26, 41), (20, 51), (5, 47)]]]),
    "t": (30, [[[(13, 8), (12, 48), (22, 48)]], [[(5, 24), (22, 23)]]]),
    "u": (36, [[[(6, 25), (5, 48), (24, 48), (25, 25)], [(25, 25), (26, 49)]]]),
    "v": (34, [[[(4, 25), (14, 49)], [(14, 49), (25, 25)]]]),
    "w": (46, [[[(4, 25), (10, 49)], [(10, 49), (19, 32)], [(19, 32), (28, 49)], [(28, 49), (35, 25)]]]),
    "x": (34, [[[(5, 25), (25, 49)]], [[(24, 25), (5, 49)]]]),
    "y": (36, [[[(5, 25), (15, 49)]], [[(25, 25), (10, 70)]]]),
    "z": (36, [[[(4, 26), (26, 25)], [(26, 25), (4, 49)], [(4, 49), (26, 49)]]]),
}


def make_organic_variant(rgba: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = rgba.shape[:2]
    ang = rng.uniform(-3.0, 3.0)
    sx, sy = rng.uniform(0.93, 1.07), rng.uniform(0.94, 1.06)
    sh = rng.uniform(-0.06, 0.06)
    dx, dy = rng.uniform(-1.0, 1.0), rng.uniform(-1.2, 1.2)
    M = cv2.getRotationMatrix2D((w * 0.5, float(Y_BASE)), ang, 1.0)
    M[0, 0] *= sx
    M[0, 1] += sh
    M[1, 1] *= sy
    M[0, 2] += dx + (1 - sx) * (w * 0.5) - sh * float(Y_BASE)
    M[1, 2] += dy + (1 - sy) * float(Y_BASE)
    return cv2.warpAffine(rgba, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def to_png_dict(bgra: np.ndarray) -> dict:
    pil_im = Image.fromarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA), mode="RGBA")
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return {"type": "Buffer", "data": list(buf.getvalue())}


def build_datasets(out_dir: str, spec_path: str, metrics_path: str = None, sync_hwjs: str = None) -> None:
    rect = cv2.imread(os.path.join(out_dir, "rectified_clean.png"))
    rdiff = np.load(os.path.join(out_dir, "rect_diff.npy"))
    lines = json.load(open(os.path.join(out_dir, "line_comps.json"), encoding="utf-8"))
    labels_npz = np.load(os.path.join(out_dir, "line_labels.npz"))
    spec = json.load(open(spec_path, encoding="utf-8"))
    h_img, w_img = rect.shape[:2]

    # Calibrate ink tint from photo_metrics.json or sensible ballpoint defaults
    black_bgr = np.array([86.0, 84.0, 82.0], dtype=np.float32)
    blue_bgr = np.array([124.0, 72.0, 62.0], dtype=np.float32)
    stroke_r = 2.85
    if metrics_path and os.path.exists(metrics_path):
        m = json.load(open(metrics_path, encoding="utf-8"))
        if m.get("black_ink", {}).get("found"):
            r = np.array(m["black_ink"]["core_ratio_bgr"], dtype=np.float32)
            t = np.clip(1.0 - (1.0 - r) / 0.90, 0.20, 0.55)
            black_bgr = np.clip(t * 255.0, 45.0, 125.0)
        if m.get("blue_ink", {}).get("found"):
            r = np.array(m["blue_ink"]["core_ratio_bgr"], dtype=np.float32)
            t = np.clip(1.0 - (1.0 - r) / 0.90, 0.16, 0.60)
            blue_bgr = np.clip(t * 255.0, 40.0, 150.0)
        sw = float(m.get("approx_stroke_width_px", 6.2))
        stroke_r = float(np.clip(sw * 0.45, 2.0, 3.6))

    descender_chars = set(spec.get("descender_chars", ["z"]))

    def local_baseline(li, cx):
        L = lines[li]
        pts = [c["y"] + c["h"] for c in L["comps"] if abs(c["cx"] - cx) < 350 and 20 <= c["h"] <= 46 and c["w"] >= 12]
        if len(pts) < 3:
            pts = [c["y"] + c["h"] for c in L["comps"] if 20 <= c["h"] <= 46 and c["w"] >= 12]
        return float(np.median(pts)) if pts else float(L["peak_y"] + 16)

    def extract_one(ch, entry):
        li, ci = entry[0], entry[1]
        dx0 = entry[2] if len(entry) > 2 else None
        dx1 = entry[3] if len(entry) > 3 else None
        dy_adj = entry[4] if len(entry) > 4 else 0
        L = lines[li]
        c = L["comps"][ci]
        lbls = labels_npz[f"L{li}"]
        ml, y_top = L["ml"], L["y_top"]
        base_y = local_baseline(li, c["cx"])

        mask_band = np.isin(lbls, c["ks"]).astype(np.uint8)
        mask_dil = cv2.dilate(mask_band, np.ones((5, 5), np.uint8), iterations=1)

        bx0 = max(0, c["x"] - ml + (dx0 if dx0 is not None else 0))
        bx1 = min(mask_band.shape[1], c["x"] - ml + (dx1 if dx1 is not None else c["w"]))
        by0 = max(0, c["y"] - y_top - 3)
        by1 = min(mask_band.shape[0], c["y"] + c["h"] - y_top + 3)

        sub_mask = cv2.GaussianBlur(mask_dil[by0:by1, bx0:bx1].astype(np.float32), (3, 3), 0.7)
        gx0, gx1 = bx0 + ml, bx1 + ml
        gy0, gy1 = by0 + y_top, by1 + y_top

        diff_patch = rdiff[gy0:gy1, gx0:gx1].astype(np.float32)
        alpha = (np.clip((diff_patch - 14.0) / 56.0, 0.0, 1.0) ** 0.90) * sub_mask

        if dx0 is not None or dx1 is not None:
            b = (alpha > 0.14).astype(np.uint8)
            nl, lb, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
            if nl > 1:
                max_a = max(st[k, cv2.CC_STAT_AREA] for k in range(1, nl))
                kp = np.zeros_like(b)
                for k in range(1, nl):
                    area = st[k, cv2.CC_STAT_AREA]
                    kx, _, kw, _ = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
                    touches = (dx0 is not None and kx <= 2) or (dx1 is not None and kx + kw >= (bx1 - bx0) - 2)
                    if touches and area < max(45, max_a * 0.25):
                        continue
                    if area >= 10 or max_a < 30:
                        kp[lb == k] = 1
                alpha *= kp

        ys, xs = np.where(alpha > 0.07)
        if len(ys) == 0:
            return None
        ty0, ty1 = ys.min(), ys.max() + 1
        tx0, tx1 = xs.min(), xs.max() + 1
        alpha = alpha[ty0:ty1, tx0:tx1]
        diff_sub = diff_patch[ty0:ty1, tx0:tx1]

        p95 = float(np.percentile(alpha[alpha > 0.12], 95)) if np.any(alpha > 0.12) else 1.0
        if 0.2 < p95 < 0.88:
            alpha = np.clip(alpha * (0.90 / p95), 0.0, 0.96)

        shade = np.clip(1.06 - (diff_sub - 20.0) / 260.0, 0.82, 1.08)
        rgb = np.clip(black_bgr[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
        rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])

        if ch == "W" and rgba.shape[0] < 44:
            sc = 45.0 / rgba.shape[0]
            rgba = cv2.resize(rgba, (int(round(rgba.shape[1] * sc)), 45), interpolation=cv2.INTER_CUBIC)
        elif ch in ("O", "G", "M", "S") and rgba.shape[0] < 40:
            sc = 42.0 / rgba.shape[0]
            rgba = cv2.resize(rgba, (int(round(rgba.shape[1] * sc)), 42), interpolation=cv2.INTER_CUBIC)

        gh, gw = rgba.shape[:2]
        if ch in descender_chars:
            dst_y = 44 + dy_adj
        elif ch in BASE_SNAP_CHARS:
            tail = 3 if ch in ("t", "C", "O", "S", "U", "G") else (8 if ch == "P" else 0)
            dst_y = Y_BASE - gh + tail + dy_adj
        elif ch == ",":
            dst_y = Y_BASE - gh // 2 + dy_adj
        elif ch == "'":
            dst_y = 26 + dy_adj
        elif ch == "*":
            dst_y = 24 + dy_adj
        elif ch == "-":
            dst_y = Y_BASE - 17 - gh // 2 + dy_adj
        elif ch == ":":
            dst_y = Y_BASE - 4 - gh + dy_adj
        elif ch == "bullet":
            dst_y = Y_BASE - 16 - gh // 2 + dy_adj
        elif ch == "arrow":
            dst_y = Y_BASE - 18 - gh // 2 + dy_adj
        else:
            dst_y = int(round(Y_BASE + ((gy0 + ty0) - base_y))) + dy_adj

        dst_y = max(2, dst_y)
        if dst_y + gh > GLYPH_H - 2:
            if gh > GLYPH_H - 4:
                sc = (GLYPH_H - 6) / gh
                rgba = cv2.resize(rgba, (max(1, int(round(gw * sc))), GLYPH_H - 6), interpolation=cv2.INTER_AREA)
                gh, gw = rgba.shape[:2]
                dst_y = 2
            else:
                dst_y = GLYPH_H - 2 - gh

        pad_x = 3
        canvas = np.zeros((GLYPH_H, gw + 2 * pad_x, 4), dtype=np.uint8)
        canvas[dst_y : dst_y + gh, pad_x : pad_x + gw] = rgba
        return canvas

    def make_Q_from_O(o_bgra, seed):
        h, w = o_bgra.shape[:2]
        tail = draw_pen_strokes([[[(w * 0.45, 36), (w * 0.78, 53)]]], w + 10, black_bgr, seed=seed, stroke_r=max(2.0, stroke_r - 0.25))
        out = np.zeros((h, w + 10, 4), dtype=np.uint8)
        out[:, :w] = o_bgra
        a1 = out[:, :, 3:4].astype(np.float32) / 255.0
        a2 = tail[:, :, 3:4].astype(np.float32) / 255.0
        ao = a2 + a1 * (1.0 - a2)
        co = np.where(ao > 0, (tail[:, :, :3] * a2 + out[:, :, :3] * a1 * (1.0 - a2)) / np.maximum(ao, 1e-5), 0)
        res = np.dstack([np.clip(co, 0, 255).astype(np.uint8), np.clip(ao * 255, 0, 255).astype(np.uint8)])
        return make_organic_variant(res, seed)

    def recolor_dict(src_dict, target_bgr, skip_key=None):
        src_lum = float(black_bgr.mean())
        target_rgb = target_bgr[::-1]
        out = {}
        for k, items in src_dict.items():
            lst = []
            for it in items:
                im = Image.open(io.BytesIO(bytes(it["data"]))).convert("RGBA")
                arr = np.array(im, dtype=np.float32)
                if k != skip_key:
                    lum = arr[:, :, :3].mean(axis=2, keepdims=True) / max(src_lum, 1.0)
                    arr[:, :, :3] = np.clip(target_rgb[None, None, :] * lum, 0, 255)
                buf = io.BytesIO()
                Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(buf, format="PNG")
                lst.append({"type": "Buffer", "data": list(buf.getvalue())})
            out[k] = lst
        return out

    real_map = spec.get("glyphs", {})
    warnings = []
    dataset = {}
    previews = []

    for idx, sym in enumerate(SYMBOLS):
        variants = []
        src_kind = "S"
        if sym == " ":
            variants = [np.zeros((GLYPH_H, 28, 4), dtype=np.uint8)] * 6
            src_kind = " "
        elif sym == "margin":
            tile = np.zeros((GLYPH_H, 32, 4), dtype=np.uint8)
            tile[Y_BASE : Y_BASE + 2, :, :] = [210, 220, 235, 160]
            variants = [tile] * 6
            src_kind = "M"
        elif sym in real_map and real_map[sym]:
            reals = [g for g in (extract_one(sym, sp) for sp in real_map[sym]) if g is not None]
            if not reals:
                warnings.append(f"Glyph '{sym}' extracted 0 valid sprites; falling back to synthetic")
            else:
                src_kind = "R"
                variants = reals[:6]
                k = 0
                while len(variants) < 6:
                    variants.append(make_organic_variant(reals[k % len(reals)], 1000 + idx * 17 + k))
                    k += 1
        if not variants and sym == "Q" and "O" in real_map and real_map["O"]:
            o_reals = [g for g in (extract_one("O", sp) for sp in real_map["O"]) if g is not None]
            if o_reals:
                src_kind = "H"
                variants = [make_Q_from_O(o_reals[v % len(o_reals)], 2000 + v) for v in range(6)]
        if not variants:
            w_px, strokes = SYNTH_TEMPLATES[sym]
            variants = [draw_pen_strokes(strokes, w_px, black_bgr, seed=3000 + idx * 31 + v, stroke_r=stroke_r) for v in range(6)]

        # Quick anomaly check
        if sym not in (" ", "margin", "m", "M", "W", "w", "@"):
            widths = [v.shape[1] for v in variants]
            if max(widths) > 78:
                warnings.append(f"Wide glyph '{sym}': widths={widths} (possible merged neighbor!)")

        dataset[str(idx)] = [to_png_dict(v) for v in variants]
        if sym != "margin":
            previews.append((sym, src_kind, variants[0]))

    # Extras: real bullets & arrows (with clean synthetic fallback!)
    ex_spec = spec.get("extras", {})
    extras = {}
    for name, fallback_strokes, fw in [
        ("bullet", [[[(10, 32), (10.5, 32.5)]]], 24),
        ("arrow", [[[(4, 28), (34, 27)]], [[(24, 17), (35, 27)], [(35, 27), (24, 38)]]], 46),
    ]:
        reals = [g for g in (extract_one(name, sp) for sp in ex_spec.get(name, [])) if g is not None]
        if reals:
            imgs = reals[:6]
            k = 0
            while len(imgs) < 6:
                imgs.append(make_organic_variant(reals[k % len(reals)], 4000 + k))
                k += 1
        else:
            sr = 5.5 if name == "bullet" else stroke_r
            imgs = [draw_pen_strokes(fallback_strokes, fw, black_bgr, seed=4500 + v, stroke_r=sr) for v in range(6)]
        extras[name] = [to_png_dict(v) for v in imgs]

    # Save black + blue datasets into out_dir/datasets/
    ds_out = os.path.join(out_dir, "datasets")
    os.makedirs(ds_out, exist_ok=True)
    with open(os.path.join(ds_out, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(dataset, f)
    with open(os.path.join(ds_out, "dataset_blue.json"), "w", encoding="utf-8") as f:
        json.dump(recolor_dict(dataset, blue_bgr, skip_key="95"), f)
    with open(os.path.join(ds_out, "extra_glyphs.json"), "w", encoding="utf-8") as f:
        json.dump(extras, f)
    with open(os.path.join(ds_out, "extra_glyphs_blue.json"), "w", encoding="utf-8") as f:
        json.dump(recolor_dict(extras, blue_bgr), f)

    if sync_hwjs and os.path.isdir(os.path.join(sync_hwjs, "src")):
        for fname in ("dataset.json", "dataset_blue.json", "extra_glyphs.json", "extra_glyphs_blue.json"):
            with open(os.path.join(sync_hwjs, "src", fname), "w", encoding="utf-8") as dst:
                dst.write(open(os.path.join(ds_out, fname), encoding="utf-8").read())

    # Save calibration meta so render_pdf.py uses exact matching ink RGB
    meta = {
        "black_bgr": [round(float(v), 2) for v in black_bgr],
        "blue_bgr": [round(float(v), 2) for v in blue_bgr],
        "stroke_r": round(stroke_r, 2),
        "real_count": sum(1 for _, k, _ in previews if k == "R"),
        "warnings": warnings,
    }
    with open(os.path.join(ds_out, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Generate 10x10 audit contact sheet (multiply-blended on 212 gray paper!)
    cols = 10
    rows = (len(previews) + cols - 1) // cols
    cw, ch_box = 96, 138
    sheet = np.full((rows * ch_box, cols * cw, 3), 212, dtype=np.uint8)
    for i, (s, kind, g) in enumerate(previews):
        r, c = divmod(i, cols)
        x0, y0 = c * cw, r * ch_box
        cv2.line(sheet, (x0 + 4, y0 + 18 + Y_BASE), (x0 + cw - 4, y0 + 18 + Y_BASE), (185, 200, 220), 1)
        tag = "SPC" if s == " " else s
        col_t = (30, 30, 150) if kind == "R" else (25, 110, 25)
        cv2.putText(sheet, f"{tag}({kind})", (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col_t, 1)
        gw = min(g.shape[1], cw - 10)
        gh = min(g.shape[0], GLYPH_H)
        a = g[:gh, :gw, 3:4].astype(np.float32) / 255.0
        rgb = g[:gh, :gw, :3].astype(np.float32) / 255.0
        roi = sheet[y0 + 18 : y0 + 18 + gh, x0 + 8 : x0 + 8 + gw].astype(np.float32)
        sheet[y0 + 18 : y0 + 18 + gh, x0 + 8 : x0 + 8 + gw] = np.clip(roi * (1.0 - a * (1.0 - rgb)), 0, 255).astype(np.uint8)
        cv2.rectangle(sheet, (x0, y0), (x0 + cw - 1, y0 + ch_box - 1), (195, 195, 195), 1)

    audit_path = os.path.join(out_dir, "audit_sheet.png")
    cv2.imwrite(audit_path, sheet)
    print(json.dumps(meta, indent=2))
    print(f"Saved datasets -> {ds_out}")
    print(f"Saved audit sheet -> {audit_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract handwriting glyphs into custom handwritten.js datasets.")
    ap.add_argument("--photo", help="Reference handwriting photo (required with --rectify)")
    ap.add_argument("--out", required=True, help="Work directory")
    ap.add_argument("--metrics", help="Optional photo_metrics.json path")
    ap.add_argument("--rectify", action="store_true", help="Rectify photo and emit strip sheets + line_comps.json")
    ap.add_argument("--margin-left", type=int, default=None, help="Left crop px for component detection")
    ap.add_argument("--margin-right", type=int, default=None, help="Right crop px for component detection")
    ap.add_argument("--zoom", help="Comma-separated line:comp pairs to zoom with 10px ruler, e.g. 0:3,5:18")
    ap.add_argument("--spec", help="JSON glyph spec file mapping characters to [line, comp, dx0?, dx1?, dy?]")
    ap.add_argument("--sync-hwjs", help="Optional path to cloned handwritten.js repo to also copy datasets into src/")
    args = ap.parse_args()

    if args.rectify:
        if not args.photo:
            ap.error("--photo is required with --rectify")
        rectify_and_segment(args.photo, args.out, args.metrics, args.margin_left, args.margin_right)
    if args.zoom:
        zoom_components(args.out, args.zoom)
    if args.spec:
        build_datasets(args.out, args.spec, args.metrics, args.sync_hwjs)
    if not (args.rectify or args.zoom or args.spec):
        ap.error("Specify at least one of --rectify, --zoom, or --spec")
    return 0


if __name__ == "__main__":
    sys.exit(main())
