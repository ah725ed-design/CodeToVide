from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 621

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.90
GLOW_INTENSITY = 1.00
GLOW_TINT = 0.38
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.22
DARKEST_LETTER = 0.025

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.21
BLOOM_CEILING = 1.78
BLOOM_RADII = (2.0, 5.5, 14.0)
BLOOM_GAINS = (0.50, 0.40, 0.28)
BLOOM_TINT = (0.98, 0.88, 0.92)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
SKY_M = 1
CASTLE_M = 2
WARRIOR_M = 3
CAPE_M = 4
PRINCESS_M = 5
GLINT_M = 6

WORDS = {
    SKY_M: "starryvow",
    CASTLE_M: "oldcastle",
    WARRIOR_M: "ironknight",
    CAPE_M: "crimsonvow",
    PRINCESS_M: "royalgrace",
    GLINT_M: "*+^o",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.02, 0.03, 0.10], np.float32)
SKY_MID = np.array([0.06, 0.05, 0.18], np.float32)
SKY_HORIZON = np.array([0.22, 0.09, 0.22], np.float32)
MOON_CORE = np.array([0.96, 0.90, 0.76], np.float32)
MOON_HALO = np.array([0.52, 0.46, 0.76], np.float32)
CASTLE_COL = np.array([0.06, 0.06, 0.13], np.float32)
RIDGE_COL = np.array([0.05, 0.04, 0.10], np.float32)
ARMOR_DARK = np.array([0.12, 0.14, 0.22], np.float32)
ARMOR_STEEL = np.array([0.74, 0.84, 0.98], np.float32)
CAPE_DEEP = np.array([0.46, 0.06, 0.14], np.float32)
CAPE_BRIGHT = np.array([0.96, 0.24, 0.36], np.float32)
GOWN_DARK = np.array([0.26, 0.16, 0.28], np.float32)
GOWN_SILK = np.array([0.96, 0.86, 0.78], np.float32)
GOLD_CROWN = np.array([1.00, 0.82, 0.34], np.float32)
EMBER_ROSE = np.array([1.00, 0.42, 0.50], np.float32)
EMBER_GOLD = np.array([1.00, 0.74, 0.34], np.float32)


def smoothstep(a, b, x):
    span = b - a
    safe = np.where(np.abs(span) < 1e-6, np.where(span < 0, -1e-6, 1e-6), span)
    t = np.clip((x - a) / safe, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def box_blur(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    if radius <= 0:
        return arr
    size = arr.shape[axis]
    width = 2 * radius + 1
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode="edge")
    zero = [(0, 0)] * arr.ndim
    zero[axis] = (1, 0)
    total = np.cumsum(np.pad(padded, zero, mode="constant"), axis=axis, dtype=np.float32)
    high = np.take(total, np.arange(width, width + size, dtype=np.intp), axis=axis)
    low = np.take(total, np.arange(size, dtype=np.intp), axis=axis)
    return ((high - low) / width).astype(np.float32)


def soft_blur(arr: np.ndarray, radius: int) -> np.ndarray:
    out = arr
    for _ in range(2):
        out = box_blur(box_blur(out, radius, 0), radius, 1)
    return out


def capsule_mask(xx, yy, x1, y1, x2, y2, r1, r2=None):
    if r2 is None:
        r2 = r1
    vx, vy = x2 - x1, y2 - y1
    len2 = max(1e-4, vx * vx + vy * vy)
    t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / len2, 0.0, 1.0)
    d = np.sqrt((xx - (x1 + t * vx)) ** 2 + (yy - (y1 + t * vy)) ** 2)
    return smoothstep(r1 + (r2 - r1) * t + 1.5, r1 + (r2 - r1) * t - 0.8, d)


def ellipse_mask(xx, yy, cx, cy, rx, ry):
    d = np.sqrt(((xx - cx) / max(1e-4, rx)) ** 2 + ((yy - cy) / max(1e-4, ry)) ** 2)
    return smoothstep(1.06, 0.86, d)


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.moon_x = width * 0.50
        self.moon_y = height * 0.36
        self.ground_y = height * 0.84
        self.cx = width * 0.50

        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)
        self._build_backdrop()
        self._build_knight_and_princess()

        # Twinkling stars
        n_stars = 58
        self.star_x = self.rng.uniform(10, width - 10, n_stars).astype(np.float32)
        self.star_y = self.rng.uniform(10, height * 0.66, n_stars).astype(np.float32)
        self.star_ph = self.rng.uniform(0, TAU, n_stars).astype(np.float32)

        # Swirling crimson rose petals & golden embers
        n_petals = 34
        self.pet_x0 = self.rng.uniform(0, width, n_petals).astype(np.float32)
        self.pet_y0 = self.rng.uniform(0, 1, n_petals).astype(np.float32)
        self.pet_spd = self.rng.uniform(0.055, 0.135, n_petals).astype(np.float32)
        self.pet_sz = self.rng.uniform(2.2, 4.6, n_petals).astype(np.float32) * self.s
        self.pet_ph = self.rng.uniform(0, TAU, n_petals).astype(np.float32)
        self.pet_is_gold = self.rng.random(n_petals) < 0.44

        # Subtle drifting castle window torch positions
        self.castle_wins = [
            (width * 0.16, height * 0.59),
            (width * 0.21, height * 0.54),
            (width * 0.22, height * 0.63),
            (width * 0.79, height * 0.56),
            (width * 0.83, height * 0.61),
        ]

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        t_sky = np.clip(yy / (h * 0.86), 0.0, 1.0)
        bg = mix(SKY_TOP, SKY_MID, smoothstep(0.0, 0.55, t_sky))
        bg = mix(bg, SKY_HORIZON, smoothstep(0.45, 1.0, t_sky))

        # Giant luminous backlit moon behind the warrior and princess
        md = np.sqrt((xx - self.moon_x) ** 2 + (yy - self.moon_y) ** 2)
        halo_wide = np.exp(-(md / (140 * s)) ** 2) * 0.26
        halo_core = np.exp(-(md / (98 * s)) ** 2) * 0.30
        bg += halo_wide[..., None] * MOON_HALO + halo_core[..., None] * MOON_CORE

        moon_m = smoothstep(82 * s, 77 * s, md)
        edge_soft = 0.86 + 0.14 * np.clip(1.0 - (md / (82 * s)) ** 2, 0.0, 1.0)
        mare1 = np.exp(-(((xx - (self.moon_x - 24 * s)) / (26 * s)) ** 2 + ((yy - (self.moon_y - 16 * s)) / (20 * s)) ** 2)) * 0.11
        mare2 = np.exp(-(((xx - (self.moon_x + 22 * s)) / (22 * s)) ** 2 + ((yy - (self.moon_y + 12 * s)) / (18 * s)) ** 2)) * 0.09
        mare3 = np.exp(-(((xx - (self.moon_x - 8 * s)) / (18 * s)) ** 2 + ((yy - (self.moon_y + 28 * s)) / (14 * s)) ** 2)) * 0.08
        moon_col = MOON_CORE * (edge_soft - mare1 - mare2 - mare3)[..., None] * 0.98
        bg = bg * (1.0 - moon_m[..., None]) + moon_col * moon_m[..., None]

        # Distant medieval castle silhouettes flanking left & right ridges
        castle_m = np.zeros((h, w), np.float32)
        # Left keep towers
        for x0, x1, top_y in (
            (w * 0.08, w * 0.15, h * 0.56),
            (w * 0.14, w * 0.26, h * 0.48),
            (w * 0.24, w * 0.30, h * 0.58),
            (w * 0.74, w * 0.81, h * 0.55),
            (w * 0.80, w * 0.89, h * 0.49),
            (w * 0.87, w * 0.94, h * 0.58),
        ):
            box = smoothstep(x0 - 1, x0 + 1, xx) * smoothstep(x1 + 1, x1 - 1, xx) * smoothstep(top_y - 1, top_y + 1, yy)
            # Pointed spire on tallest towers
            tcx = 0.5 * (x0 + x1)
            thw = 0.55 * (x1 - x0)
            spire_h = 34 * s if (x1 - x0) > w * 0.08 else 22 * s
            dy_s = np.clip((yy - (top_y - spire_h)) / spire_h, 0.0, 1.0)
            spire = smoothstep(thw * dy_s + 1.2, thw * dy_s - 0.8, np.abs(xx - tcx)) * smoothstep(top_y - spire_h - 1, top_y - spire_h + 1, yy) * smoothstep(top_y + 2, top_y - 1, yy)
            castle_m = np.maximum(castle_m, np.maximum(box, spire))

        # Distant misty hills + foreground cliff ridge
        hill_y = h * 0.71 + 18 * s * np.sin(xx * 0.015 / s + 1.2) + 8 * s * np.cos(xx * 0.036 / s)
        hill_m = smoothstep(hill_y - 2, hill_y + 2, yy)
        bg = bg * (1.0 - castle_m[..., None]) + CASTLE_COL * castle_m[..., None]
        bg = bg * (1.0 - hill_m[..., None]) + (CASTLE_COL * 0.88) * hill_m[..., None]

        # Subtle misty glow across the valley floor separating castle from ridge
        mist = np.exp(-((yy - h * 0.76) / (44 * s)) ** 2) * 0.24
        bg += mist[..., None] * MOON_HALO

        # Foreground dramatic curved cliff ledge where both stand
        ridge_y = self.ground_y + 16 * s * ((xx - self.cx) / (w * 0.52)) ** 2 - 4 * s * np.sin(xx * 0.045 / s)
        ridge_m = smoothstep(ridge_y - 2, ridge_y + 2, yy)
        crest = np.exp(-((yy - ridge_y) / (6.5 * s)) ** 2) * 0.42 * np.exp(-((xx - self.cx) / (155 * s)) ** 2)
        bg = bg * (1.0 - ridge_m[..., None]) + RIDGE_COL * ridge_m[..., None]
        bg += crest[..., None] * MOON_CORE

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), SKY_M, np.uint8)
        self.base_mat[(castle_m > 0.35) | (hill_m > 0.35) | (ridge_m > 0.35)] = CASTLE_M
        self.base_mat[moon_m > 0.40] = GLINT_M

    def _build_knight_and_princess(self) -> None:
        s = self.s
        xx, yy = self.xx, self.yy
        bot = self.ground_y + 6 * s
        kx = self.cx - 34 * s
        px = self.cx + 30 * s

        # --- WARRIOR / KNIGHT (left) ---
        km = np.zeros((self.height, self.width), np.float32)
        # Sturdy armored legs in heroic stance
        km = np.maximum(km, capsule_mask(xx, yy, kx - 11 * s, bot - 82 * s, kx - 20 * s, bot, 9.5 * s, 6.8 * s))
        km = np.maximum(km, capsule_mask(xx, yy, kx + 10 * s, bot - 82 * s, kx + 15 * s, bot, 9.5 * s, 6.8 * s))
        # Armored waist, breastplate & heroic broad shoulder pauldrons
        km = np.maximum(km, capsule_mask(xx, yy, kx, bot - 76 * s, kx - 2 * s, bot - 138 * s, 17.5 * s, 23.0 * s))
        km = np.maximum(km, ellipse_mask(xx, yy, kx - 24 * s, bot - 136 * s, 15.0 * s, 11.5 * s))
        km = np.maximum(km, ellipse_mask(xx, yy, kx + 21 * s, bot - 134 * s, 13.5 * s, 10.5 * s))
        # Right arm reaching outward holding the tall planted greatsword
        km = np.maximum(km, capsule_mask(xx, yy, kx - 25 * s, bot - 130 * s, kx - 48 * s, bot - 96 * s, 6.8 * s, 5.2 * s))
        # Left arm protectively behind/near princess
        km = np.maximum(km, capsule_mask(xx, yy, kx + 20 * s, bot - 128 * s, kx + 38 * s, bot - 96 * s, 6.0 * s, 4.6 * s))
        # Sculpted medieval knight helm & crest
        km = np.maximum(km, capsule_mask(xx, yy, kx - 2 * s, bot - 144 * s, kx + 1 * s, bot - 156 * s, 9.5 * s, 8.8 * s))
        km = np.maximum(km, ellipse_mask(xx, yy, kx + 1 * s, bot - 168 * s, 14.5 * s, 17.5 * s))
        # Helmet visor crest ridge pointing slightly toward princess
        km = np.maximum(km, capsule_mask(xx, yy, kx + 2 * s, bot - 183 * s, kx + 14 * s, bot - 168 * s, 5.5 * s, 2.5 * s))
        # Visor slit line (slightly darker groove for unmistakable knight look)
        visor = smoothstep(2.2 * s, 0.5 * s, np.abs(yy - (bot - 166 * s))) * smoothstep(11 * s, 3 * s, np.abs(xx - (kx + 9 * s)))

        # Tall heroic greatsword planted right into the cliff ridge beside him
        sx_bot = kx - 52 * s
        sy_bot = bot + 4 * s
        sx_top = kx - 44 * s
        sy_top = bot - 138 * s
        blade = capsule_mask(xx, yy, sx_bot, sy_bot, sx_top, sy_top, 1.8 * s, 3.8 * s)
        # Crossguard & pommel
        guard = capsule_mask(xx, yy, kx - 64 * s, bot - 102 * s, kx - 28 * s, bot - 104 * s, 3.5 * s, 3.2 * s)
        pommel = ellipse_mask(xx, yy, kx - 43 * s, bot - 140 * s, 4.6 * s, 4.6 * s)
        sword_m = np.maximum(np.maximum(blade, guard), pommel)

        # Backlit rim on knight's armor + steel gleam
        k_edge = smoothstep(0.16, 0.85, km) * smoothstep(0.99, 0.28, km)
        k_top = smoothstep(bot - 30 * s, bot - 185 * s, yy)
        k_rim = np.clip(k_edge * (0.65 + 1.35 * k_top) - visor * 0.65, 0.0, 1.0)
        self.knight_rgb = mix(ARMOR_DARK, ARMOR_STEEL, k_rim).astype(np.float32)
        self.knight_rgb = mix(self.knight_rgb, GOLD_CROWN, np.clip(k_edge * 0.55 * smoothstep(bot - 125 * s, bot - 180 * s, yy), 0.0, 1.0))
        self.knight_mask = km.astype(np.float32)
        self.sword_mask = sword_m.astype(np.float32)
        self.sword_top = (sx_top, sy_top)
        self.sword_bot = (sx_bot, sy_bot)

        # Helmet plume anchored directly into top-back crest of knight's helm
        self.plume_x = kx - 1 * s
        self.plume_y = bot - 177 * s

        # --- PRINCESS (right, close beside warrior) ---
        pm = np.zeros((self.height, self.width), np.float32)
        # Flowing royal A-line silk gown sweeping gracefully down to cliff
        pm = np.maximum(pm, capsule_mask(xx, yy, px - 2 * s, bot - 106 * s, px + 14 * s, bot - 8 * s, 12.5 * s, 38.0 * s))
        pm = np.maximum(pm, capsule_mask(xx, yy, px - 2 * s, bot - 108 * s, px - 14 * s, bot - 10 * s, 11.5 * s, 26.0 * s))
        # Graceful bodice & slightly inclined shoulders leaning close toward knight
        pm = np.maximum(pm, capsule_mask(xx, yy, px - 2 * s, bot - 102 * s, px - 6 * s, bot - 134 * s, 11.5 * s, 12.0 * s))
        # Arm reaching warmly toward warrior's arm/chest
        pm = np.maximum(pm, capsule_mask(xx, yy, px - 11 * s, bot - 126 * s, kx + 20 * s, bot - 108 * s, 4.4 * s, 3.6 * s))
        # Slender neck & head tilted tenderly toward the knight
        pm = np.maximum(pm, capsule_mask(xx, yy, px - 6 * s, bot - 136 * s, px - 9 * s, bot - 149 * s, 4.8 * s, 4.5 * s))
        pm = np.maximum(pm, ellipse_mask(xx, yy, px - 10 * s, bot - 157 * s, 11.5 * s, 13.0 * s))
        # Flowing long hair cascading down back
        pm = np.maximum(pm, capsule_mask(xx, yy, px - 4 * s, bot - 160 * s, px + 14 * s, bot - 122 * s, 9.5 * s, 12.0 * s))

        # Delicate 3-pointed gleaming golden crown atop princess's head
        cx_c, cy_c = px - 10 * s, bot - 170 * s
        cr_base = capsule_mask(xx, yy, cx_c - 8 * s, cy_c, cx_c + 7 * s, cy_c + 2 * s, 2.2 * s, 2.2 * s)
        cr_p1 = capsule_mask(xx, yy, cx_c - 7 * s, cy_c, cx_c - 9 * s, cy_c - 9 * s, 1.8 * s, 0.9 * s)
        cr_p2 = capsule_mask(xx, yy, cx_c, cy_c, cx_c - 1 * s, cy_c - 12 * s, 2.0 * s, 0.9 * s)
        cr_p3 = capsule_mask(xx, yy, cx_c + 6 * s, cy_c + 1 * s, cx_c + 8 * s, cy_c - 8 * s, 1.8 * s, 0.9 * s)
        crown_m = np.maximum(np.maximum(cr_base, cr_p1), np.maximum(cr_p2, cr_p3))

        p_edge = smoothstep(0.16, 0.85, pm) * smoothstep(0.99, 0.28, pm)
        p_moon = smoothstep(px + 28 * s, px - 18 * s, xx) * smoothstep(bot - 10 * s, bot - 165 * s, yy)
        p_rim = np.clip(p_edge * (0.75 + 1.25 * p_moon), 0.0, 1.0)
        # Subtle silk fold highlight along gown
        folds = 0.5 + 0.5 * np.sin((xx - px) * 0.26 / s + (yy - bot) * 0.06 / s)
        silk_tint = np.clip(p_rim + folds * 0.16 * smoothstep(bot - 115 * s, bot - 5 * s, yy), 0.0, 1.0)

        self.princess_rgb = mix(GOWN_DARK, GOWN_SILK, silk_tint).astype(np.float32)
        self.princess_mask = pm.astype(np.float32)
        self.crown_mask = crown_m.astype(np.float32)

        # Save cape/veil anchors for live billowing animation
        self.cape_x = kx - 14 * s
        self.cape_y = bot - 134 * s
        self.veil_x = px + 6 * s
        self.veil_y = bot - 156 * s
        self.bot = bot

    def render(self, t_sec: float):
        s = self.s
        h, w = self.height, self.width
        xx, yy = self.xx, self.yy

        bf = ease(0.0, 1.35, t_sec)
        canvas = self.backdrop.copy()
        mat_buf = self.base_mat.copy()

        # Twinkling stars in sky
        for sx, sy, ph in zip(self.star_x, self.star_y, self.star_ph):
            tw = 0.30 + 0.70 * (0.5 + 0.5 * math.sin(t_sec * 2.1 + float(ph)))
            ix, iy = int(sx), int(sy)
            if 0 <= ix < w and 0 <= iy < h and mat_buf[iy, ix] == SKY_M:
                canvas[iy, ix] += tw * MOON_CORE * 1.1
                if tw > 0.55:
                    mat_buf[iy, ix] = GLINT_M

        # Drifting soft clouds gliding across the moon
        for cy_f, rx, ry, spd, off in ((0.27, 92, 16, 12.0, 0.2), (0.43, 108, 19, 8.5, 0.68)):
            cl_x = ((off * w + t_sec * spd * s) % (w + 220 * s)) - 110 * s
            cl_y = h * cy_f
            cm = np.exp(-(((xx - cl_x) / (rx * s)) ** 2 + ((yy - cl_y) / (ry * s)) ** 2)) * 0.20
            canvas += cm[..., None] * MOON_HALO

        # Warm flickering distant castle spire windows
        for i, (wx, wy) in enumerate(self.castle_wins):
            fl = 0.72 + 0.28 * math.sin(t_sec * 3.1 + i * 1.8)
            wg = np.exp(-(((xx - wx) / (6.5 * s)) ** 2 + ((yy - wy) / (9.0 * s)) ** 2)) * 0.65 * fl
            canvas += wg[..., None] * EMBER_GOLD
            mat_buf[wg > 0.40] = GLINT_M

        cf = ease(0.32, 1.75, t_sec)
        if cf > 0.02:
            # --- 1) Billowing crimson knight cape behind him ---
            dy_c = (yy - self.cape_y) / max(1.0, 128 * s)
            dc_pos = np.clip(dy_c, 0.0, 1.0)
            billow = (
                -18 * s * dc_pos
                - 68 * s * (dc_pos ** 1.35)
                + (14 * s * np.sin(dc_pos * 5.2 - t_sec * 3.1) + 6 * s * np.cos(dc_pos * 8.4 - t_sec * 4.2)) * dc_pos
            )
            cape_cx = self.cape_x + billow
            cape_hw = (16 + 44 * dc_pos) * s
            cape_m = (
                smoothstep(cape_hw + 3, cape_hw - 2, np.abs(xx - cape_cx))
                * smoothstep(-0.02, 0.05, dy_c)
                * smoothstep(1.05, 0.86, dy_c)
            )
            fold = 0.5 + 0.5 * np.sin(dc_pos * 9.0 + (xx - cape_cx) * 0.09 / s - t_sec * 3.1)
            cape_edge = smoothstep(0.18, 0.85, cape_m) * smoothstep(0.99, 0.30, cape_m)
            cape_col = mix(CAPE_DEEP, CAPE_BRIGHT, np.clip(0.30 + 0.52 * fold + cape_edge * 0.9, 0.0, 1.0))
            ca = cape_m * np.float32(cf)
            canvas = canvas * (1.0 - ca[..., None]) + cape_col * ca[..., None]
            mat_buf[ca > 0.30] = CAPE_M

            # Billowing helmet crimson plume attached directly to helm crest
            dx_p = np.clip((self.plume_x - xx) / (36 * s), 0.0, 1.0)
            pl_center_y = self.plume_y - 4 * s * (1.0 - dx_p) + 12 * s * (dx_p ** 1.35) + 4.5 * s * np.sin(t_sec * 3.6 - dx_p * 4.5) * dx_p
            pl_hw = (5.0 + 4.0 * np.sin(dx_p * math.pi)) * s
            pl_m = (
                smoothstep(pl_hw + 1.5, pl_hw - 1.2, np.abs(yy - pl_center_y))
                * smoothstep(self.plume_x + 3 * s, self.plume_x - 1 * s, xx)
                * smoothstep(self.plume_x - 38 * s, self.plume_x - 24 * s, xx)
            )
            pa = pl_m * np.float32(cf)
            canvas = canvas * (1.0 - pa[..., None]) + CAPE_BRIGHT * pa[..., None]
            mat_buf[pa > 0.30] = CAPE_M

            # --- 2) Flowing princess translucent silk veil drifting right ---
            dy_v = (yy - self.veil_y) / max(1.0, 138 * s)
            dv_pos = np.clip(dy_v, 0.0, 1.0)
            veil_dx = (
                22 * s * dv_pos
                + 48 * s * (dv_pos ** 1.3)
                + (12 * s * np.sin(dv_pos * 4.8 - t_sec * 2.6 + 0.8)) * dv_pos
            )
            veil_hw = (8 + 26 * dv_pos) * s
            veil_m = (
                smoothstep(veil_hw + 2, veil_hw - 2, np.abs(xx - (self.veil_x + veil_dx)))
                * smoothstep(-0.02, 0.06, dy_v)
                * smoothstep(1.04, 0.78, dy_v)
            ) * (0.48 * (1.0 - 0.35 * dv_pos))
            va = veil_m * np.float32(cf)
            canvas += va[..., None] * GOWN_SILK
            mat_buf[va > 0.28] = PRINCESS_M

            # --- 3) Warrior silhouette + gleaming greatsword ---
            ka = self.knight_mask * np.float32(cf)
            canvas = canvas * (1.0 - ka[..., None]) + self.knight_rgb * ka[..., None]
            mat_buf[ka > 0.30] = WARRIOR_M

            # Traveling moonlight sheen along sword blade
            sa = self.sword_mask * np.float32(cf)
            glint_u = (t_sec * 0.48) % 1.0
            gx = self.sword_top[0] + (self.sword_bot[0] - self.sword_top[0]) * glint_u
            gy = self.sword_top[1] + (self.sword_bot[1] - self.sword_top[1]) * glint_u
            glint = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / ((18 * s) ** 2))) * 1.45
            sword_col = ARMOR_STEEL * 0.92 + glint[..., None] * MOON_CORE
            canvas = canvas * (1.0 - sa[..., None]) + sword_col * sa[..., None]
            mat_buf[sa > 0.35] = GLINT_M

            # --- 4) Princess silhouette + gleaming golden crown ---
            pra = self.princess_mask * np.float32(cf)
            canvas = canvas * (1.0 - pra[..., None]) + self.princess_rgb * pra[..., None]
            mat_buf[pra > 0.30] = PRINCESS_M

            cra = self.crown_mask * np.float32(cf)
            pulse = 1.15 + 0.35 * math.sin(t_sec * 2.8)
            canvas = canvas * (1.0 - cra[..., None]) + (GOLD_CROWN * pulse) * cra[..., None]
            mat_buf[cra > 0.30] = GLINT_M

        # --- 5) Swirling crimson rose petals & golden embers across scene ---
        pf = ease(0.15, 1.5, t_sec)
        for i in range(len(self.pet_x0)):
            life = (float(self.pet_y0[i]) + t_sec * float(self.pet_spd[i])) % 1.0
            px = (float(self.pet_x0[i]) + t_sec * 22.0 * s + math.sin(t_sec * 1.9 + float(self.pet_ph[i])) * 20.0 * s) % w
            py = life * (h + 24 * s) - 12 * s
            sz = float(self.pet_sz[i])
            fade = math.sin(life * math.pi) ** 0.5 * pf
            col = EMBER_GOLD if self.pet_is_gold[i] else EMBER_ROSE
            x0, x1 = max(0, int(px - sz * 2.0)), min(w, int(px + sz * 2.0 + 1))
            y0, y1 = max(0, int(py - sz * 2.0)), min(h, int(py + sz * 2.0 + 1))
            if x0 < x1 and y0 < y1:
                dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - px) / max(1.0, sz)
                dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - py) / max(1.0, sz * 0.72)
                spot = np.exp(-(dx * dx + dy * dy)) * fade * 1.15
                canvas[y0:y1, x0:x1] += spot[..., None] * col
                mat_buf[y0:y1, x0:x1][spot > 0.48] = GLINT_M

        canvas *= np.float32(bf)
        mat_buf = np.where(bf > 0.25, mat_buf, 0).astype(np.uint8)
        return canvas, mat_buf


class Painter:
    def __init__(self, width: int, height: int):
        self.scene = Scene(width, height)
        self.chars = sorted({c for w in WORDS.values() for c in w} | set(EDGE_CHARS) | {" "})
        self.blank = self.chars.index(" ")
        self.cell = self._find_cell()
        self.cols = width // CELL_SAMPLES[0]
        self.rows = height // CELL_SAMPLES[1]
        self.grid_size = (self.cols * self.cell[0], self.rows * self.cell[1])
        self.canvas = pygame.Surface(self.grid_size)
        self._build_atlas()
        self._build_letters()
        self._build_bloom()

    def _find_cell(self):
        pygame.font.init()
        path = pygame.font.match_font(FONT_NAMES, bold=BOLD)
        self.font = pygame.font.Font(path, CHAR_SIZE)
        return max(1, max(self.font.size(c)[0] for c in self.chars)), max(1, round(self.font.get_linesize() * LINE_HEIGHT))

    def _build_atlas(self) -> None:
        cw, ch = self.cell
        self.atlas = np.zeros((len(self.chars), cw, ch), np.uint32)
        shapes = np.zeros((len(self.chars), CELL_SAMPLES[0] * CELL_SAMPLES[1]), np.float32)
        for i, c in enumerate(self.chars):
            cell = pygame.Surface((cw, ch))
            cell.fill((0, 0, 0))
            if c != " ":
                g = self.font.render(c, True, (255, 255, 255))
                cell.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            self.atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].astype(np.uint32) * 0x010101
            sm = pygame.transform.smoothscale(cell, CELL_SAMPLES)
            shapes[i] = pygame.surfarray.array3d(sm)[:, :, 0].T.ravel() / 255.0
        self.edge_codes = np.array([self.chars.index(c) for c in dict.fromkeys(EDGE_CHARS)], np.intp)
        shapes = shapes[self.edge_codes]
        shapes -= shapes.mean(axis=1, keepdims=True)
        self.edge_shapes = (shapes / np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-6)).T

    def _build_letters(self) -> None:
        row, col = np.mgrid[0:self.rows, 0:self.cols]
        self.letters = np.full((GLINT_M + 1, self.rows, self.cols), self.blank, np.intp)
        for k, word in WORDS.items():
            codes = np.array([self.chars.index(c) for c in word], np.intp)
            self.letters[k] = codes[(col + 5 * row) % len(word)]

    def _build_bloom(self) -> None:
        self.shrink = max(1, round(BLOOM_SCALE * self.scene.width / 420.0))
        self.small = tuple(max(2, math.ceil(s / self.shrink)) for s in (self.scene.height, self.scene.width))
        self.lerp = []
        for full, sm in zip((self.scene.height, self.scene.width), self.small):
            pl = np.clip((np.arange(full) + 0.5) / self.shrink - 0.5, 0, sm - 1)
            lo = np.minimum(pl.astype(np.intp), sm - 2)
            self.lerp.append((lo, (pl - lo).astype(np.float32)))

    def _bloom(self, image: np.ndarray) -> np.ndarray:
        rows, cols = self.small
        padded = np.zeros((rows * self.shrink, cols * self.shrink, 3), np.float32)
        h, w = min(image.shape[0], padded.shape[0]), min(image.shape[1], padded.shape[1])
        padded[:h, :w] = np.minimum(image[:h, :w], BLOOM_CEILING)
        sm = padded.reshape(rows, self.shrink, cols, self.shrink, 3).mean(axis=(1, 3))
        pk = sm.max(axis=2, keepdims=True)
        bright = sm * np.clip((pk - BLOOM_THRESHOLD) / (1.0 - BLOOM_THRESHOLD), 0.0, 1.0)
        glow = sum(g * soft_blur(bright, max(1, round(r * self.scene.width / 420.0 / self.shrink * BLOOM_SCALE))) for r, g in zip(BLOOM_RADII, BLOOM_GAINS))
        glow = np.maximum(glow * np.array(BLOOM_TINT, np.float32) * GLOW_INTENSITY - 0.002, 0.0)
        (lo, part), (lf, sh) = self.lerp
        glow = glow[lo] * (1.0 - part)[:, None, None] + glow[lo + 1] * part[:, None, None]
        return glow[:, lf] * (1.0 - sh)[None, :, None] + glow[:, lf + 1] * sh[None, :, None]

    def _characters(self, image: np.ndarray, kind: np.ndarray):
        ac, dn = CELL_SAMPLES
        blocks = image.reshape(self.rows, dn, self.cols, ac, 3).transpose(0, 2, 1, 3, 4).reshape(self.rows, self.cols, dn * ac, 3)
        ck = kind.reshape(self.rows, dn, self.cols, ac).max(axis=(1, 3))
        color = blocks.mean(axis=2)
        char = np.take_along_axis(self.letters, ck[None].astype(np.intp), axis=0)[0]
        char[color.max(axis=2) < DARKEST_LETTER] = self.blank
        lv = np.maximum(color @ LUMA, 1e-4)
        ar = box_blur(box_blur(lv, 1, 0), 1, 1)
        color = color * np.clip(1.0 + SHARPNESS * (1.0 - ar / lv), 0.65, 1.5)[..., None]
        front = self._expose(color)
        back = front * CELL_FILL
        lt = blocks @ LUMA
        lo, hi = lt.min(axis=2), lt.max(axis=2)
        edge = np.flatnonzero(((hi - lo) > np.maximum(EDGE_CONTRAST, EDGE_SHARE * hi)).ravel())
        if len(edge) > 0:
            blk = blocks.reshape(-1, *blocks.shape[2:])[edge]
            el = lt.reshape(-1, lt.shape[2])[edge]
            l0, h0 = lo.ravel()[edge, None], hi.ravel()[edge, None]
            sh = (el - l0) / np.maximum(h0 - l0, 1e-5)
            mt = (sh - sh.mean(axis=1, keepdims=True)) @ self.edge_shapes
            sp = ck.ravel()[edge] == GLINT_M
            char.reshape(-1)[edge] = np.where(sp, char.ravel()[edge], self.edge_codes[np.argmax(mt, axis=1)])
            br = (blk * (sh ** 2)[..., None]).sum(axis=1) / np.maximum((sh ** 2).sum(axis=1, keepdims=True), 1e-5)
            dk = (blk * ((1.0 - sh) ** 2)[..., None]).sum(axis=1) / np.maximum(((1.0 - sh) ** 2).sum(axis=1, keepdims=True), 1e-5)
            front.reshape(-1, 3)[edge] = self._expose(br * EDGE_LIGHT)
            back.reshape(-1, 3)[edge] = self._expose(dk + (blk.mean(axis=1) - dk) * EDGE_FILL) * CELL_FILL
        return char, front, back

    @staticmethod
    def _expose(color: np.ndarray) -> np.ndarray:
        c = color * BRIGHTNESS
        pk = np.maximum(c.max(axis=-1, keepdims=True), 1e-6)
        sh = np.where(pk > 0.75, 1.0 - 0.25 * np.exp(-(np.maximum(pk, 0.75) - 0.75) / 0.25), pk)
        sf = np.where(c > 0.75, 1.0 - 0.25 * np.exp(-(np.maximum(c, 0.75) - 0.75) / 0.25), c)
        return 0.5 * (c * (sh / pk) + sf)

    def _layer(self, color: np.ndarray) -> pygame.Surface:
        px = (np.clip(color, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.scale(pygame.surfarray.make_surface(px), self.grid_size).convert(self.canvas)

    def draw(self, t_sec: float = 8.0) -> pygame.Surface:
        image, kind = self.scene.render(float(t_sec))
        glow = self._bloom(image)
        char, front, back = self._characters(image + GLOW_TINT * glow, kind)
        ink = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        mask = pygame.Surface(self.grid_size, 0, 32)
        pygame.surfarray.blit_array(mask, ink)
        letters = self._layer(front)
        letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
        ground = self._layer(back)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        lt = pygame.surfarray.make_surface((np.clip(glow, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).transpose(1, 0, 2))
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(pygame.transform.smoothscale(lt, self.grid_size), (0, 0))
        self.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        return self.canvas


_PAINTER: Painter | None = None


def art(t: float) -> np.ndarray:
    global _PAINTER
    if _PAINTER is None:
        _PAINTER = Painter(WIDTH, HEIGHT)
    return pygame.surfarray.array3d(_PAINTER.draw(t)).transpose(1, 0, 2)


def main() -> None:
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        pygame.display.set_mode((1, 1), pygame.HIDDEN)
        img = Painter(WIDTH, HEIGHT).draw(8.0)
        pygame.image.save(img, str(Path(__file__).with_suffix(".png")))
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
