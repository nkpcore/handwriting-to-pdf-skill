#!/usr/bin/env python3
"""Render structured text to a photorealistic handwritten PDF using extracted datasets.

Usage:
  python scripts/render_pdf.py --text work/text.txt --datasets work/datasets --paper work/paper_assets.npz --out output.pdf
  python scripts/render_pdf.py --text work/text.txt --datasets work/datasets --paper work/paper_assets.npz --preview 1,11,24 --out work/preview
"""
import argparse
import io
import json
import math
import os
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

SYMBOLS = list(" !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~")
GLYPH_H = 120
Y_BASE = 76

ASPECT_PRESETS = {
    "3:4": (2160, 2880, 1200, 1600, 432.0, 576.0),     # Mobile phone portrait (default)
    "photo": (2160, 3000, 1200, 1666, 432.0, 600.0),   # 0.72 aspect like typical WhatsApp doc shot
    "a4": (2160, 3055, 1240, 1754, 595.0, 842.0),      # Print A4
}


def load_sprites(json_path: str, is_symbols: bool = True, tint_bgr=None, src_mean: float = 100.0) -> dict:
    raw = json.load(open(json_path, encoding="utf-8"))
    out = {}
    items_iter = [(ch, raw[str(idx)]) for idx, ch in enumerate(SYMBOLS)] if is_symbols else list(raw.items())
    for key, arr_list in items_iter:
        sprites = []
        for item in arr_list:
            im = Image.open(io.BytesIO(bytes(item["data"]))).convert("RGBA")
            a = np.array(im, dtype=np.float32)
            bgr = np.dstack([a[:, :, 2], a[:, :, 1], a[:, :, 0]])
            if tint_bgr is not None:
                lum = bgr.mean(axis=2, keepdims=True) / max(src_mean, 1.0)
                bgr = np.clip(tint_bgr[None, None, :] * lum, 0.0, 255.0)
            sprites.append(np.dstack([bgr, a[:, :, 3]]) / 255.0)
        out[key] = sprites
    return out


def make_paper_background(page_idx, page_w, page_h, tiles, base_bgr, spiral_ratio, has_spiral, nx, ny, xx_grid, rng, back_trans=None):
    # Mild per-page auto-exposure & white-balance shift
    base_luma = float(np.clip(base_bgr.mean() + rng.uniform(-5.0, 7.0), 192.0, 214.0))
    wb = np.array([rng.uniform(-2.5, 3.0), rng.uniform(-1.5, 1.5), rng.uniform(-2.5, 2.0)], dtype=np.float32)

    lx, ly = rng.uniform(-0.35, 0.45), rng.uniform(-0.35, 0.25)
    dist2 = (nx - lx) ** 2 * rng.uniform(0.55, 0.85) + (ny - ly) ** 2 * rng.uniform(0.60, 1.05)
    tilt = rng.uniform(-9.0, 9.0) * nx + rng.uniform(-12.0, 8.0) * ny
    curl = rng.uniform(2.5, 5.5) * np.sin(nx * rng.uniform(1.6, 2.8) + rng.uniform(0, 6.28)) * np.cos(ny * 1.4 + rng.uniform(0, 6.28))

    gutter = np.exp(-np.maximum(xx_grid, 0.0) / rng.uniform(46.0, 68.0)) * rng.uniform(18.0, 26.0) if has_spiral else 0.0
    right_curl = np.exp(-np.maximum(page_w - xx_grid, 0.0) / rng.uniform(35.0, 60.0)) * rng.uniform(4.0, 9.0)
    amb = 0.0
    if rng.random() < 0.7:
        sx, sy = rng.uniform(-0.4, 0.4), rng.uniform(0.65, 1.15)
        amb = rng.uniform(8.0, 16.0) * np.exp(-(((nx - sx) / 0.85) ** 2 + ((ny - sy) / 0.65) ** 2))

    illum = base_luma - dist2 * rng.uniform(14.0, 23.0) + tilt + curl - gutter - right_curl - amb
    paper = illum[:, :, None] + wb[None, None, :] + np.array([0.0, 1.5, 0.0], dtype=np.float32)[None, None, :]

    # Fast vectorized paper fiber grain tiling with random flips
    nt = tiles.shape[0]
    ts = tiles.shape[1]
    ny_t = (page_h + ts - 1) // ts
    nx_t = (page_w + ts - 1) // ts
    # Assemble 4 randomized rows and tile/roll for natural variation at 5x Python loop speed
    macro_h, macro_w = min(ny_t, 6), min(nx_t, 6)
    macro = np.empty((macro_h * ts, macro_w * ts, 3), dtype=np.float32)
    for r in range(macro_h):
        for c in range(macro_w):
            t = tiles[int(rng.integers(0, nt))]
            if rng.random() < 0.5:
                t = t[:, ::-1, :]
            if rng.random() < 0.5:
                t = t[::-1, :, :]
            macro[r * ts : (r + 1) * ts, c * ts : (c + 1) * ts] = t
    ry = int(np.ceil(page_h / macro.shape[0]))
    rx = int(np.ceil(page_w / macro.shape[1]))
    grain = np.tile(macro, (ry, rx, 1))[:page_h, :page_w]
    paper += grain * rng.uniform(1.15, 1.45)

    # Fast 4x-downsampled reverse-page ghosting from paired sheet (p1<->p2, p3<->p4...)
    if back_trans is not None:
        sm_h, sm_w = page_h // 4, page_w // 4
        back_sm = cv2.resize(1.0 - back_trans.mean(axis=2), (sm_w, sm_h), interpolation=cv2.INTER_AREA)
        ghost_sm = cv2.flip(cv2.GaussianBlur(back_sm, (7, 7), 1.6), 1)
        ghost = cv2.resize(ghost_sm, (page_w, page_h), interpolation=cv2.INTER_LINEAR)
        paper *= (1.0 - ghost[:, :, None] * rng.uniform(0.020, 0.036))

    # Spiral binding edge with natural hole visibility
    if has_spiral and spiral_ratio is not None:
        reps = int(np.ceil((page_h + 240) / spiral_ratio.shape[0]))
        sp_big = np.tile(spiral_ratio, (reps, 1, 1))
        v_off = int(rng.integers(0, max(1, min(180, sp_big.shape[0] - page_h))))
        sp_raw = sp_big[v_off : v_off + page_h]
        sp_w = sp_raw.shape[1]
        pad_l = 22
        tot_w = pad_l + sp_w
        sp = np.ones((page_h, tot_w, 3), dtype=np.float32)
        sp[:, :pad_l] = sp_raw[:, :1]
        sp[:, pad_l:tot_w] = sp_raw
        ramp = np.ones((1, tot_w, 1), dtype=np.float32)
        ramp[0, tot_w - 36 : tot_w, 0] = np.linspace(1.0, 0.0, 36)
        paper[:, :tot_w] *= (sp * ramp + 1.0 * (1.0 - ramp))

    tooth = np.clip(1.0 + grain.mean(axis=2) / 45.0, 0.88, 1.08).astype(np.float32)
    return paper, tooth


def stamp_glyph(ink_canvas, bgra, x, y, sc, ang_deg, shear, sx_mul, sy_mul, pressure, page_w, page_h):
    h, w = bgra.shape[:2]
    out_w = max(4, int(round(w * sc * sx_mul * 1.18)) + 8)
    out_h = max(8, int(round(h * sc * sy_mul * 1.08)) + 8)
    rad = math.radians(ang_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    cx_s, cy_s = w * 0.5, float(Y_BASE)
    cx_d, cy_d = out_w * 0.5, float(Y_BASE) * sc * sy_mul + 4.0
    a00, a01 = sc * sx_mul * ca, sc * sy_mul * (-sa + shear)
    a10, a11 = sc * sx_mul * sa, sc * sy_mul * ca
    M = np.array([[a00, a01, cx_d - (a00 * cx_s + a01 * cy_s)], [a10, a11, cy_d - (a10 * cx_s + a11 * cy_s)]], dtype=np.float32)
    warped = cv2.warpAffine(bgra, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha = np.clip(warped[:, :, 3:4] * pressure, 0.0, 0.96)
    dx = int(round(x - (cx_d - w * 0.5 * sc)))
    dy = int(round(y - 4.0))
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(page_w, dx + out_w), min(page_h, dy + out_h)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - dx, y0 - dy
    a_sub = alpha[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    r_sub = warped[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0), :3]
    ink_canvas[y0:y1, x0:x1] *= (1.0 - a_sub * (1.0 - r_sub))


def draw_hand_line(ink_canvas, x0, y0, x1, y1, col_bgr, width, rng, pressure, page_w, page_h):
    pad = 16
    bx0, by0 = max(0, int(min(x0, x1) - pad)), max(0, int(min(y0, y1) - pad))
    bx1, by1 = min(page_w, int(max(x0, x1) + pad)), min(page_h, int(max(y0, y1) + pad))
    if bx1 <= bx0 or by1 <= by0:
        return
    m = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
    n = max(12, int(abs(x1 - x0) + abs(y1 - y0)) // 14)
    ts = np.linspace(0, 1, n)
    bow = rng.uniform(-3.0, 3.0) * np.sin(ts * math.pi)
    xs = (1 - ts) * x0 + ts * x1 + rng.normal(0, 0.55, n) - bx0
    ys = (1 - ts) * y0 + ts * y1 + bow + rng.normal(0, 0.75, n) - by0
    ph = rng.uniform(0, 6.28)
    for i in range(n - 1):
        taper = 0.72 + 0.28 * math.sin(ts[i] * math.pi)
        th = max(2, int(round(width * taper * (1.0 + 0.14 * math.sin(i * 0.4 + ph)))))
        cv2.line(m, (int(round(xs[i])), int(round(ys[i]))), (int(round(xs[i + 1])), int(round(ys[i + 1]))), float(pressure * (0.85 + 0.15 * taper)), thickness=th, lineType=cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (3, 3), 0.75)
    a = np.clip(m[:, :, None], 0.0, 0.94)
    ink_canvas[by0:by1, bx0:bx1] *= (1.0 - a * (1.0 - col_bgr[None, None, :]))


def draw_plot_from_json(ink_canvas, plot_cfg, center_x, top_y, ds_black, ink_black, ink_blue, rng, page_w, page_h):
    dw = float(plot_cfg.get("width", 960))
    dh = float(plot_cfg.get("height", 660))
    xmin, xmax = plot_cfg.get("xlim", [0, 11])
    ymin, ymax = plot_cfg.get("ylim", [0, 10])
    ox = center_x - dw * 0.5 + 125
    oy = top_y + dh - 85
    plot_w, plot_h = dw - 195, dh - 155
    ux = plot_w / max(xmax - xmin, 1e-6)
    uy = plot_h / max(ymax - ymin, 1e-6)

    def map_pt(xv, yv):
        return ox + (xv - xmin) * ux, oy - (yv - ymin) * uy

    # Axes + arrowheads (black pen)
    x_end, _ = map_pt(xmax, ymin)
    _, y_end = map_pt(xmin, ymax)
    draw_hand_line(ink_canvas, ox, oy, ox, y_end, ink_black, 3.8, rng, 0.90, page_w, page_h)
    draw_hand_line(ink_canvas, ox, y_end, ox - 14, y_end + 25, ink_black, 3.3, rng, 0.88, page_w, page_h)
    draw_hand_line(ink_canvas, ox, y_end, ox + 14, y_end + 25, ink_black, 3.3, rng, 0.88, page_w, page_h)
    draw_hand_line(ink_canvas, ox, oy, x_end, oy, ink_black, 3.8, rng, 0.90, page_w, page_h)
    draw_hand_line(ink_canvas, x_end, oy, x_end - 25, oy - 13, ink_black, 3.3, rng, 0.88, page_w, page_h)
    draw_hand_line(ink_canvas, x_end, oy, x_end - 25, oy + 13, ink_black, 3.3, rng, 0.88, page_w, page_h)

    for xv in plot_cfg.get("xticks", []):
        tx, _ = map_pt(xv, ymin)
        draw_hand_line(ink_canvas, tx, oy - 7, tx, oy + 8, ink_black, 2.8, rng, 0.86, page_w, page_h)
        lbl = str(xv)
        lx = tx - len(lbl) * 14
        for ch in lbl:
            g = ds_black[ch if ch in ds_black else " "][int(rng.integers(0, 6))]
            stamp_glyph(ink_canvas, g, lx, oy + 2, 0.72, rng.uniform(-2, 2), rng.uniform(-0.04, 0.04), 1.0, 1.0, rng.uniform(0.86, 1.02), page_w, page_h)
            lx += (g.shape[1] - 7) * 0.72

    for yv in plot_cfg.get("yticks", []):
        _, ty = map_pt(xmin, yv)
        draw_hand_line(ink_canvas, ox - 8, ty, ox + 7, ty, ink_black, 2.8, rng, 0.86, page_w, page_h)
        lbl = str(yv)
        lx = ox - 28 - len(lbl) * 28
        for ch in lbl:
            g = ds_black[ch if ch in ds_black else " "][int(rng.integers(0, 6))]
            stamp_glyph(ink_canvas, g, lx, ty - 48, 0.72, rng.uniform(-2, 2), rng.uniform(-0.04, 0.04), 1.0, 1.0, rng.uniform(0.86, 1.02), page_w, page_h)
            lx += (g.shape[1] - 7) * 0.72

    # Optional trend/polyline (blue pen)
    if "trend" in plot_cfg and len(plot_cfg["trend"]) >= 2:
        pts_t = plot_cfg["trend"]
        for i in range(len(pts_t) - 1):
            p0 = map_pt(pts_t[i][0], pts_t[i][1])
            p1 = map_pt(pts_t[i + 1][0], pts_t[i + 1][1])
            draw_hand_line(ink_canvas, p0[0], p0[1], p1[0], p1[1], ink_blue, 3.2, rng, 0.88, page_w, page_h)

    # Scatter points (blue pen)
    pts = plot_cfg.get("points", [])
    if pts:
        dm = np.zeros((page_h, page_w), dtype=np.float32)
        for xv, yv in pts:
            cx_p, cy_p = map_pt(xv, yv)
            cv2.ellipse(dm, (int(round(cx_p + rng.normal(0, 1.4))), int(round(cy_p + rng.normal(0, 1.4)))),
                        (int(rng.integers(7, 10)), int(rng.integers(7, 10))), rng.uniform(0, 180), 0, 360,
                        rng.uniform(0.86, 0.96), -1, lineType=cv2.LINE_AA)
        dm = cv2.GaussianBlur(dm, (3, 3), 0.7)
        ys, xs = np.where(dm > 0.01)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            ink_canvas[y0:y1, x0:x1] *= (1.0 - dm[y0:y1, x0:x1, None] * (1.0 - ink_blue[None, None, :]))


def composite_image_multiply(ink_canvas, img_path, center_x, top_y, draw_w, draw_h, page_w, page_h):
    im = Image.open(img_path).convert("RGBA")
    arr = np.array(im.resize((int(draw_w), int(draw_h)), Image.LANCZOS), dtype=np.float32) / 255.0
    bgr = np.dstack([arr[:, :, 2], arr[:, :, 1], arr[:, :, 0]])
    alpha = arr[:, :, 3:4] * 0.90
    dx = int(round(center_x - draw_w * 0.5))
    dy = int(round(top_y))
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(page_w, dx + int(draw_w)), min(page_h, dy + int(draw_h))
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - dx, y0 - dy
    a_sub = alpha[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    r_sub = bgr[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    ink_canvas[y0:y1, x0:x1] *= (1.0 - a_sub * (1.0 - r_sub))


def run_render(args) -> None:
    t0 = time.time()
    page_w, page_h, exp_w, exp_h, pdf_w, pdf_h = ASPECT_PRESETS[args.aspect]
    left_m = 152 if not args.no_spiral else 118
    right_m, top_m, bot_m = 88, 120, 115
    usable_w = page_w - left_m - right_m
    scale = args.scale
    line_pitch = args.line_pitch
    y_base_sc = Y_BASE * scale

    # Load dataset meta + sprites
    meta_path = os.path.join(args.datasets, "dataset_meta.json")
    if os.path.exists(meta_path):
        dm = json.load(open(meta_path, encoding="utf-8"))
        black_bgr_u8 = np.array(dm["black_bgr"], dtype=np.float32)
        blue_bgr_u8 = np.array(dm["blue_bgr"], dtype=np.float32)
    else:
        black_bgr_u8 = np.array([86.0, 84.0, 82.0], dtype=np.float32)
        blue_bgr_u8 = np.array([124.0, 72.0, 62.0], dtype=np.float32)

    ink_black = black_bgr_u8 / 255.0
    ink_blue = blue_bgr_u8 / 255.0

    ds_black = load_sprites(os.path.join(args.datasets, "dataset.json"), is_symbols=True, tint_bgr=None)
    blue_p = os.path.join(args.datasets, "dataset_blue.json")
    ds_blue = load_sprites(blue_p, is_symbols=True) if os.path.exists(blue_p) else load_sprites(os.path.join(args.datasets, "dataset.json"), is_symbols=True, tint_bgr=blue_bgr_u8, src_mean=float(black_bgr_u8.mean()))

    ex_b_p = os.path.join(args.datasets, "extra_glyphs.json")
    ex_u_p = os.path.join(args.datasets, "extra_glyphs_blue.json")
    ex_black = load_sprites(ex_b_p, is_symbols=False) if os.path.exists(ex_b_p) else {}
    ex_blue = load_sprites(ex_u_p, is_symbols=False) if os.path.exists(ex_u_p) else ex_black

    # Load paper assets
    pa = np.load(args.paper)
    tiles = pa["tiles"].astype(np.float32)
    base_bgr = pa["paper_bgr"].astype(np.float32)
    spiral_ratio = pa["spiral_ratio"].astype(np.float32)
    has_spiral = bool(int(pa["has_spiral"][0])) and not args.no_spiral

    raw_text = open(args.text, encoding="utf-8-sig").read()
    raw_text = (raw_text.replace("\r\n", "\n").replace("\r", "\n")
                .replace("\u2018", "'").replace("\u2019", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-")
                .replace("->", "\u2192").replace("\u00b0", ""))
    raw_lines = raw_text.split("\n")

    rng = np.random.default_rng(args.seed)
    pages_trans = []
    cur_ink = np.ones((page_h, page_w, 3), dtype=np.float32)
    cur_y = top_m + rng.uniform(-6.0, 14.0)
    margin_walk = 0.0
    last_var = {}

    def pick_sprite(ch, color):
        if ch == "\u2192" and "arrow" in ex_black:
            arr, k = (ex_black["arrow"] if color == "black" else ex_blue["arrow"]), ("arr", color)
        elif ch == "\u2022" and "bullet" in ex_black:
            arr, k = (ex_black["bullet"] if color == "black" else ex_blue["bullet"]), ("bul", color)
        else:
            ds = ds_black if color == "black" else ds_blue
            key = ch if ch in ds else " "
            arr, k = ds[key], (key, color)
        idx = int(rng.integers(0, len(arr)))
        if last_var.get(k) == idx and len(arr) > 1:
            idx = (idx + 1 + int(rng.integers(0, len(arr) - 1))) % len(arr)
        last_var[k] = idx
        return arr[idx]

    def strip_tags(s):
        return re.sub(r"\[\[(?:BLACK|BLUE)\]\]", "", s)

    def char_adv(ch, spr_w, next_ch):
        if ch == " ":
            return rng.uniform(25.0, 35.0) * scale
        if ch == "\u2192":
            return (spr_w - 2.0) * scale
        if ch == "\u2022":
            return (spr_w + 4.0) * scale
        trim = 7.2
        if ch.isupper():
            trim = 4.2
        elif ch in (".", ",", "'", ":"):
            trim = 4.8
        elif ch in ("i", "l"):
            trim = 5.8
        elif ch == "-" and next_ch == "-":
            trim = 6.5
        return max(7.0 * scale, (spr_w - trim) * scale + rng.normal(0.0, 1.2))

    def est_width(word):
        w = 0.0
        for ch in strip_tags(word):
            if ch == " ":
                w += 30.0 * scale
            elif ch == "\u2192" and "arrow" in ex_black:
                w += (ex_black["arrow"][0].shape[1] - 2.0) * scale
            elif ch == "\u2022" and "bullet" in ex_black:
                w += (ex_black["bullet"][0].shape[1] + 4.0) * scale
            else:
                g = ds_black[ch if ch in ds_black else " "][0]
                t_est = 4.2 if ch.isupper() else (4.8 if ch in (".", ",", "'", ":") else 7.2)
                w += max(7.0 * scale, (g.shape[1] - t_est) * scale)
        return w

    def draw_rich_line(text, start_x, line_y, scale_mul=1.0, default_color="blue", line_pres=1.0, is_ul=False):
        x, col = start_x, default_color
        sc = scale * scale_mul
        slope = rng.uniform(-0.0085, 0.0095)
        w_amp, w_freq, w_ph = rng.uniform(2.5, 5.8), rng.uniform(0.0022, 0.0048), rng.uniform(0.0, 6.28)
        wy, wsc, wt = 0.0, 1.0, 0.0
        ul_segs, seg_s = [], None

        for p in re.split(r"(\[\[(?:BLACK|BLUE)\]\])", text):
            if p == "[[BLACK]]":
                if is_ul and seg_s is not None:
                    ul_segs.append((seg_s, x, col))
                    seg_s = x
                col = "black"
                continue
            if p == "[[BLUE]]":
                if is_ul and seg_s is not None:
                    ul_segs.append((seg_s, x, col))
                    seg_s = x
                col = "blue"
                continue
            if is_ul and seg_s is None and p.strip():
                seg_s = x
            for i, ch in enumerate(p):
                if ch == " ":
                    wy, wsc, wt = rng.normal(0.0, 2.0), rng.uniform(0.965, 1.035), rng.uniform(-2.0, 2.0)
                    x += rng.uniform(26.0, 36.0) * sc
                    continue
                nxt = p[i + 1] if i + 1 < len(p) else None
                spr = pick_sprite(ch, col)
                dx = x - start_x
                drift = dx * slope + math.sin(dx * w_freq + w_ph) * w_amp
                pres = line_pres * (rng.uniform(0.95, 1.06) if ch in (".", ",", ":") else rng.uniform(0.84, 1.06))
                stamp_glyph(cur_ink, spr, x, line_y + drift + wy + rng.normal(0.0, 1.8), sc, wt + rng.normal(0.0, 2.1),
                            rng.normal(0.0, 0.038), wsc * rng.uniform(0.94, 1.06), wsc * rng.uniform(0.94, 1.06), pres, page_w, page_h)
                x += char_adv(ch, spr.shape[1], nxt) * scale_mul

        if is_ul and seg_s is not None and x > seg_s + 8:
            ul_segs.append((seg_s, x, col))
        for ux0, ux1, ucol in ul_segs:
            d0 = (ux0 - start_x) * slope + math.sin((ux0 - start_x) * w_freq + w_ph) * w_amp
            d1 = (ux1 - start_x) * slope + math.sin((ux1 - start_x) * w_freq + w_ph) * w_amp
            draw_hand_line(cur_ink, ux0 + 2, line_y + y_base_sc * scale_mul + 7 + d0, ux1 + rng.uniform(-6, 12),
                           line_y + y_base_sc * scale_mul + 8 + d1, ink_black if ucol == "black" else ink_blue,
                           rng.uniform(2.5, 3.3), rng, line_pres * 0.90, page_w, page_h)
        return x, col

    def finish_page():
        nonlocal cur_ink, cur_y, margin_walk
        pages_trans.append(cur_ink)
        cur_ink = np.ones((page_h, page_w, 3), dtype=np.float32)
        cur_y = top_m + rng.uniform(-8.0, 16.0)
        margin_walk = rng.uniform(-10.0, 10.0)

    def ensure_space(needed_h):
        if cur_y + needed_h > page_h - bot_m:
            finish_page()
            return True
        return False

    for li, line in enumerate(raw_lines):
        margin_walk = float(np.clip(margin_walk + rng.normal(0.0, 5.5), -20.0, 26.0))
        line_pres = rng.uniform(0.90, 1.05)
        if line.strip() == "[[PAGEBREAK]]":
            finish_page()
            continue
        if line.strip() == "":
            cur_y += line_pitch * rng.uniform(0.45, 0.65)
            continue

        if line.startswith("[[CENTER]]") or line.startswith("[[CENTER_UL]]"):
            is_ul = line.startswith("[[CENTER_UL]]")
            txt = re.sub(r"^\[\[CENTER(?:_UL)?\]\]", "", line).strip()
            plain = strip_tags(txt)
            ensure_space(line_pitch * 5.2 if re.match(r"^UNIT[- ]", plain, re.I) else line_pitch * 1.2)
            sx = left_m + rng.uniform(18.0, 75.0) if "UNIT-" in plain.upper() else left_m + (usable_w - est_width(txt)) * rng.uniform(0.28, 0.44)
            draw_rich_line(txt, max(left_m, sx), cur_y, 1.02, "black", line_pres, is_ul)
            cur_y += line_pitch * rng.uniform(1.06, 1.20)
            continue

        is_ul = line.startswith("[[UL]]")
        eff = line[6:] if is_ul else line

        if "[[COL:" in eff:
            parts = re.split(r"\[\[COL:(\d+)\]\]", eff)
            ensure_space(line_pitch * 4.8 if is_ul else line_pitch)
            row_col, r_slope = "blue", rng.uniform(-0.005, 0.005)
            for p in range(1, len(parts), 2):
                pct = float(parts[p]) / 100.0
                cell = (parts[p + 1] or "").rstrip()
                _, row_col = draw_rich_line(cell, left_m + pct * usable_w + rng.normal(0, 7.0), cur_y + pct * usable_w * r_slope + rng.normal(0, 2.0), 0.96, row_col, line_pres, is_ul)
            cur_y += line_pitch * rng.uniform(0.95, 1.05)
            continue

        if eff.startswith("[[FRAC:"):
            m = re.match(r"^\[\[FRAC:([^|]*)\|([^|]*)\|([^|]*)\|([^\]]*)\]\]$", eff)
            if m:
                lhs, num, den, rhs = m.groups()
                ensure_space(line_pitch * 1.9)
                mid_y = cur_y + line_pitch * 0.34
                x = left_m + 65 + margin_walk + rng.uniform(-8, 16)
                if lhs.strip():
                    x, _ = draw_rich_line(lhs.strip() + " ", x, mid_y, 1.0, "blue", line_pres)
                f_sc = 0.88
                nw, dw = est_width(num.strip()) * f_sc, est_width(den.strip()) * f_sc
                bw = max(nw, dw) + 34
                by = mid_y + GLYPH_H * scale * 0.56
                draw_rich_line(num.strip(), x + (bw - nw) * 0.5, mid_y - 36, f_sc, "blue", line_pres)
                draw_hand_line(cur_ink, x, by, x + bw, by + rng.uniform(-2.5, 2.5), ink_blue, 3.1, rng, line_pres * 0.90, page_w, page_h)
                draw_rich_line(den.strip(), x + (bw - dw) * 0.5, mid_y + 48, f_sc, "blue", line_pres)
                x += bw + 18
                if rhs.strip():
                    draw_rich_line(rhs.strip(), x, mid_y, 1.0, "blue", line_pres)
                cur_y += line_pitch * 1.80
                continue

        if eff.startswith("[[PLOT:"):
            cfg_p = eff[7:-2].strip()
            if os.path.exists(cfg_p):
                pcfg = json.load(open(cfg_p, encoding="utf-8"))
                dh = float(pcfg.get("height", 660))
                ensure_space(dh + 36)
                draw_plot_from_json(cur_ink, pcfg, page_w * 0.5 + rng.uniform(-35, 35), cur_y + 12, ds_black, ink_black, ink_blue, rng, page_w, page_h)
                cur_y += dh + 36
                continue

        if eff.startswith("[[IMAGE:"):
            m = re.match(r"^\[\[IMAGE:([^|]+)\|(\d+)\|(\d+)\]\]$", eff)
            if m and os.path.exists(m.group(1)):
                iw, ih = int(m.group(2)), int(m.group(3))
                sc_f = min(1.0, (usable_w * 0.72) / iw)
                dw, dh = iw * sc_f, ih * sc_f
                ensure_space(dh + 36)
                composite_image_multiply(cur_ink, m.group(1), page_w * 0.5 + rng.uniform(-28, 28), cur_y + 12, dw, dh, page_w, page_h)
                cur_y += dh + 36
                continue

        lead = len(eff) - len(eff.lstrip(" "))
        trimmed = eff.strip()
        if re.match(r"^(?:\[\[(?:BLACK|BLUE)\]\])?-\s+", trimmed):
            trimmed = re.sub(r"^(\[\[(?:BLACK|BLUE)\]\])?-\s+", lambda m: (m.group(1) or "") + "\u2022 ", trimmed)
        plain = strip_tags(trimmed)

        # Orphan-heading guard (also catches standalone black subheadings like "Scatter Diagram"!)
        prev_blank = (li == 0 or raw_lines[li - 1].strip() == "")
        short_subhead = (prev_blank and trimmed.startswith("[[BLACK]]") and len(plain.split()) <= 6 and not plain.endswith("."))
        is_q = bool(re.match(r"^(Q-\d+|Ques-\d+|Question-\d+)\b", plain, re.I))
        is_h = is_q or is_ul or short_subhead or bool(re.match(r"^([A-C]\.\s|UNIT-|Meaning|Characteristics|Limitations|Importance|Construction|Interpretation|Types|Advantages|Strengths|Formula|Role of|Measures of|Medical example|Factors affecting|Principles of|Definition of|Scales of|\d+[).]\s)", plain, re.I))
        if is_q:
            if not ensure_space(line_pitch * 4.5):
                cur_y += line_pitch * rng.uniform(0.28, 0.48)
        elif is_h:
            ensure_space(line_pitch * 3.8)

        indent_px = lead * 24.0 * scale
        min_x = 116.0 if has_spiral else 82.0
        line_x = max(min_x, left_m + indent_px + margin_walk + rng.uniform(-10.0, 12.0))
        max_w = (page_w - right_m + rng.uniform(-55.0, 4.0)) - line_x

        toks = [t for t in trimmed.split(" ") if t != ""]
        merged_t, pend = [], ""
        for t in toks:
            if t in ("[[BLACK]]", "[[BLUE]]"):
                pend += t
            else:
                merged_t.append(pend + t)
                pend = ""

        cur_t, cur_w, sp_est, wrap_col = [], 0.0, 30.0 * scale, "blue"

        def flush():
            nonlocal cur_t, cur_w, line_x, max_w, wrap_col, cur_y
            if not cur_t:
                return
            ensure_space(line_pitch)
            _, wrap_col = draw_rich_line(" ".join(cur_t), line_x, cur_y, 1.0, wrap_col, line_pres, is_ul)
            cur_y += line_pitch * rng.uniform(0.95, 1.07)
            list_m = re.match(r"^(\d+\)|Q-\d+|Ques-\d+|Question-\d+|\d+\.|\u2192|\u2022|-)\s+", plain)
            hang = 44.0 if (list_m and lead == 0) else indent_px
            line_x = max(min_x, left_m + hang + margin_walk + rng.uniform(-12.0, 12.0))
            max_w = (page_w - right_m + rng.uniform(-55.0, 4.0)) - line_x
            cur_t, cur_w = [], 0.0

        for tok in merged_t:
            ww = est_width(tok)
            if cur_t and cur_w + sp_est + ww > max_w:
                flush()
            if cur_t:
                cur_w += sp_est
            cur_t.append(tok)
            cur_w += ww
        flush()

    if np.any(cur_ink < 0.999):
        pages_trans.append(cur_ink)

    yy, xx = np.mgrid[0:page_h, 0:page_w].astype(np.float32)
    nx = (xx - page_w * 0.5) / (page_w * 0.5)
    ny = (yy - page_h * 0.5) / (page_h * 0.5)

    preview_list = None
    if args.preview:
        preview_list = [int(v) - 1 for v in args.preview.split(",") if v.strip()]
        preview_list = [i for i in preview_list if 0 <= i < len(pages_trans)]
        os.makedirs(args.out, exist_ok=True)
        targets = preview_list
    else:
        targets = range(len(pages_trans))
        out_doc = pymupdf.open()

    for pi in targets:
        p_rng = np.random.default_rng(args.seed + 7000 + pi * 97)
        pair_idx = pi ^ 1
        back_t = pages_trans[pair_idx] if pair_idx < len(pages_trans) else None
        paper, tooth = make_paper_background(pi, page_w, page_h, tiles, base_bgr, spiral_ratio, has_spiral, nx, ny, xx, p_rng, back_trans=back_t)

        ink_abs = np.clip((1.0 - pages_trans[pi]) * tooth[:, :, None], 0.0, 0.92)
        merged = np.clip(paper * (1.0 - ink_abs), 0.0, 255.0)
        merged = cv2.GaussianBlur(merged, (3, 3), p_rng.uniform(0.48, 0.64))

        ang = p_rng.uniform(-0.55, 0.55)
        M = cv2.getRotationMatrix2D((page_w * 0.5, page_h * 0.5), ang, p_rng.uniform(1.003, 1.008))
        merged = cv2.warpAffine(merged, M, (page_w, page_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        mob = cv2.resize(merged, (exp_w, exp_h), interpolation=cv2.INTER_AREA)
        ln = p_rng.normal(0.0, p_rng.uniform(1.1, 1.55), (exp_h, exp_w, 1)).astype(np.float32)
        cn = p_rng.normal(0.0, 0.5, (exp_h, exp_w, 3)).astype(np.float32)
        u8 = np.clip(mob + ln + cn, 0.0, 255.0).astype(np.uint8)

        if preview_list is not None:
            cv2.imwrite(os.path.join(args.out, f"preview_p{pi + 1:02d}.jpg"), u8, [cv2.IMWRITE_JPEG_QUALITY, 84])
        else:
            _, enc = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, int(p_rng.integers(80, 86))])
            pg = out_doc.new_page(width=pdf_w, height=pdf_h)
            pg.insert_image(pg.rect, stream=enc.tobytes())

    dt = time.time() - t0
    if preview_list is not None:
        print(f"Rendered {len(targets)} preview page(s) of {len(pages_trans)} total -> {args.out} in {dt:.1f}s")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        out_doc.save(args.out, deflate=True)
        sz = os.path.getsize(args.out) // 1024
        out_doc.close()
        print(f"Saved PDF: {args.out} ({len(pages_trans)} pages, {sz} KB, {args.aspect}, {dt:.1f}s)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render photorealistic handwritten PDF.")
    ap.add_argument("--text", required=True, help="Structured .txt transcription file")
    ap.add_argument("--datasets", required=True, help="Directory containing dataset.json, dataset_blue.json, extra_glyphs*.json")
    ap.add_argument("--paper", required=True, help="Path to paper_assets.npz from build_paper.py")
    ap.add_argument("--out", required=True, help="Output PDF path (or directory with --preview)")
    ap.add_argument("--aspect", choices=list(ASPECT_PRESETS.keys()), default="3:4", help="Page aspect preset (default: 3:4 mobile portrait)")
    ap.add_argument("--scale", type=float, default=0.94, help="Handwriting scale factor (default: 0.94)")
    ap.add_argument("--line-pitch", type=int, default=96, help="Vertical line spacing in px (default: 96)")
    ap.add_argument("--no-spiral", action="store_true", help="Disable spiral binding margin")
    ap.add_argument("--preview", help="Comma-separated 1-based page numbers to render fast JPG previews (e.g. 1,11,24)")
    ap.add_argument("--seed", type=int, default=20261218, help="Random seed for reproducible variation")
    args = ap.parse_args()

    run_render(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
