from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 616

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.46
SHARPNESS = 0.88
GLOW_INTENSITY = 0.98
GLOW_TINT = 0.36
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.18
DARKEST_LETTER = 0.026

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.22
BLOOM_CEILING = 1.75
BLOOM_RADII = (2.0, 5.5, 14.0)
BLOOM_GAINS = (0.50, 0.40, 0.26)
BLOOM_TINT = (1.00, 0.86, 0.62)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
SKY_M = 1
CABIN_M = 2
SILH_M = 3
LAMP_M = 4
DROP_M = 5

WORDS = {
    SKY_M: "nightrail",
    CABIN_M: "midnight",
    SILH_M: "faraway",
    LAMP_M: "*+o=",
    DROP_M: "|/:,",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.03, 0.06, 0.16], np.float32)
SKY_HORIZON = np.array([0.14, 0.16, 0.32], np.float32)
CABIN_DARK = np.array([0.08, 0.06, 0.09], np.float32)
CABIN_WOOD = np.array([0.26, 0.15, 0.10], np.float32)
SILH_DARK = np.array([0.07, 0.07, 0.12], np.float32)
WARM_GOLD = np.array([1.00, 0.78, 0.40], np.float32)
WARM_AMBER = np.array([1.00, 0.58, 0.22], np.float32)
CYAN_LIGHT = np.array([0.55, 0.82, 1.00], np.float32)
ROSE_LIGHT = np.array([1.00, 0.55, 0.68], np.float32)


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


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.win_x0 = width * 0.14
        self.win_x1 = width * 0.86
        self.win_y0 = height * 0.13
        self.win_y1 = height * 0.72
        self.win_rad = 38.0 * self.s
        self.horizon_y = height * 0.50

        self._build_masks_and_cabin()
        self._build_traveler()

        # Passing city light streaks outside
        n_lights = 36
        self.lt_y = self.rng.uniform(self.horizon_y - 36 * self.s, self.win_y1 - 8 * self.s, n_lights).astype(np.float32)
        self.lt_x0 = self.rng.uniform(0.0, 1.0, n_lights).astype(np.float32)
        self.lt_spd = self.rng.uniform(0.28, 0.88, n_lights).astype(np.float32)
        self.lt_len = self.rng.uniform(14.0, 56.0, n_lights).astype(np.float32) * self.s
        self.lt_col_idx = self.rng.integers(0, 3, n_lights)
        self.lt_cols = [WARM_GOLD, CYAN_LIGHT, ROSE_LIGHT]

        # Stars outside upper sky
        n_stars = 28
        self.star_x = self.rng.uniform(self.win_x0 + 8, self.win_x1 - 8, n_stars).astype(np.float32)
        self.star_y = self.rng.uniform(self.win_y0 + 10, self.horizon_y - 32 * self.s, n_stars).astype(np.float32)
        self.star_ph = self.rng.uniform(0, TAU, n_stars).astype(np.float32)

        # Rain streaks sliding down glass
        n_rain = 46
        self.rain_x = self.rng.uniform(self.win_x0 + 4, self.win_x1 - 4, n_rain).astype(np.float32)
        self.rain_y0 = self.rng.uniform(0.0, 1.0, n_rain).astype(np.float32)
        self.rain_spd = self.rng.uniform(0.18, 0.48, n_rain).astype(np.float32)
        self.rain_len = self.rng.uniform(10.0, 26.0, n_rain).astype(np.float32) * self.s

    def _rounded_rect_mask(self, xx, yy, x0, y0, x1, y1, r):
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hx = 0.5 * (x1 - x0) - r
        hy = 0.5 * (y1 - y0) - r
        qx = np.maximum(np.abs(xx - cx) - hx, 0.0)
        qy = np.maximum(np.abs(yy - cy) - hy, 0.0)
        d = np.sqrt(qx * qx + qy * qy) - r
        return smoothstep(1.8, -1.2, d)

    def _build_masks_and_cabin(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        self.win_mask = self._rounded_rect_mask(xx, yy, self.win_x0, self.win_y0, self.win_x1, self.win_y1, self.win_rad)
        inner_frame = self._rounded_rect_mask(
            xx, yy, self.win_x0 - 8 * s, self.win_y0 - 8 * s, self.win_x1 + 8 * s, self.win_y1 + 8 * s, self.win_rad + 6 * s
        )
        self.frame_ring = np.clip(inner_frame - self.win_mask, 0.0, 1.0)

        # Sky outside window
        sky_t = np.clip((yy - self.win_y0) / max(1.0, self.horizon_y - self.win_y0), 0.0, 1.0)
        sky = mix(SKY_TOP, SKY_HORIZON, sky_t ** 1.25)
        h_glow = np.exp(-((yy - self.horizon_y) / (46 * s)) ** 2)
        sky += (h_glow * 0.28)[..., None] * WARM_AMBER

        # Lower passing dark ground outside
        g_m = smoothstep(self.horizon_y - 2, self.horizon_y + 4, yy)
        sky = sky * (1.0 - g_m[..., None]) + np.array([0.04, 0.05, 0.11], np.float32) * g_m[..., None]
        self.sky_rgb = sky.astype(np.float32)

        # Interior cabin wall, wooden sill, and warm reading lamp glow
        cabin = mix(CABIN_DARK, CABIN_WOOD * 0.62, smoothstep(self.win_y1 - 20 * s, self.win_y1 + 85 * s, yy))
        sill = smoothstep(self.win_y1 - 2 * s, self.win_y1 + 2 * s, yy) * smoothstep(self.win_y1 + 22 * s, self.win_y1 + 14 * s, yy)
        cabin = cabin * (1.0 - sill[..., None]) + (CABIN_WOOD * 1.15) * sill[..., None]

        # Brass wall sconce lamp on upper right inside cabin
        self.lamp_x = self.win_x1 + 26 * s
        self.lamp_y = self.win_y0 + 82 * s
        lamp_d = np.sqrt((xx - self.lamp_x) ** 2 + (yy - self.lamp_y) ** 2)
        lamp_glow = np.exp(-(lamp_d / (115 * s)) ** 2) * 0.42
        cabin += lamp_glow[..., None] * WARM_GOLD
        cabin += (self.frame_ring * 0.24)[..., None] * WARM_AMBER

        # Sill highlight edge
        sill_edge = smoothstep(3.0 * s, 0.5 * s, np.abs(yy - (self.win_y1 + 3 * s)))
        sill_x = smoothstep(self.win_x0 - 12 * s, self.win_x0 + 25 * s, xx) * smoothstep(self.win_x1 + 12 * s, self.win_x1 - 25 * s, xx)
        cabin += (sill_edge * sill_x * 0.45)[..., None] * WARM_GOLD

        self.cabin_rgb = cabin.astype(np.float32)

    def _build_traveler(self) -> None:
        s = self.s
        w, h = int(170 * s), int(215 * s)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, bot = w * 0.44, h - 2 * s

        # Seated traveler looking out the train window, chin resting gently on hand
        m = np.zeros((h, w), np.float32)
        # Shoulders & coat torso leaning slightly toward sill
        m = np.maximum(m, capsule_mask(xx, yy, cx - 10 * s, bot, cx + 6 * s, bot - 88 * s, 32 * s, 24 * s))
        m = np.maximum(m, capsule_mask(xx, yy, cx - 16 * s, bot - 60 * s, cx + 18 * s, bot - 84 * s, 22 * s, 16 * s))
        # Raised arm resting on sill supporting chin
        m = np.maximum(m, capsule_mask(xx, yy, cx + 12 * s, bot - 76 * s, cx + 48 * s, bot - 58 * s, 9.5 * s, 7.5 * s))
        m = np.maximum(m, capsule_mask(xx, yy, cx + 48 * s, bot - 58 * s, cx + 32 * s, bot - 108 * s, 7.0 * s, 5.5 * s))
        # Neck & head in profile looking right/outward
        m = np.maximum(m, capsule_mask(xx, yy, cx + 8 * s, bot - 92 * s, cx + 16 * s, bot - 118 * s, 9.0 * s, 8.0 * s))
        head_d = np.sqrt(((xx - (cx + 22 * s)) / 1.0) ** 2 + ((yy - (bot - 134 * s)) / 1.14) ** 2)
        m = np.maximum(m, smoothstep(23.5 * s, 20.5 * s, head_d))
        # Flowing scarf tail & hair contour
        m = np.maximum(m, capsule_mask(xx, yy, cx + 6 * s, bot - 140 * s, cx - 8 * s, bot - 108 * s, 12 * s, 9 * s))
        m = np.maximum(m, capsule_mask(xx, yy, cx + 4 * s, bot - 94 * s, cx - 22 * s, bot - 56 * s, 11 * s, 7.5 * s))

        # Warm cabin lamp rim on right/top edge of head and coat
        edge = smoothstep(0.18, 0.85, m) * smoothstep(0.99, 0.30, m)
        facing_lamp = smoothstep(cx - 8 * s, cx + 38 * s, xx) * smoothstep(bot - 20 * s, bot - 148 * s, yy)
        rim = np.clip(edge * (0.45 + 1.15 * facing_lamp), 0.0, 1.0)

        self.trav_rgb = mix(SILH_DARK, WARM_GOLD, rim).astype(np.float32)
        self.trav_alpha = m.astype(np.float32)
        self.trav_w, self.trav_h = w, h

    def render(self, t_sec: float):
        bf = ease(0.0, 1.35, t_sec)
        h, w = self.height, self.width
        s = self.s

        # 1) Outside window scene
        outside = self.sky_rgb.copy()
        out_mat = np.full((h, w), SKY_M, np.uint8)

        # Twinkling stars in window upper sky
        for sx, sy, ph in zip(self.star_x, self.star_y, self.star_ph):
            tw = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t_sec * 1.9 + float(ph)))
            ix, iy = int(sx), int(sy)
            if 0 <= ix < w and 0 <= iy < h:
                outside[iy, ix] += tw * WARM_GOLD * 0.9

        # Distant rolling hills scrolling slowly across horizon
        xx_row = np.arange(w, dtype=np.float32)
        hill_y = self.horizon_y - (18 + 14 * np.sin(xx_row * 0.022 + t_sec * 0.55) + 8 * np.cos(xx_row * 0.048 + t_sec * 0.95)) * s
        yy_grid = np.arange(h, dtype=np.float32)[:, None]
        hill_m = smoothstep(hill_y[None, :] - 1.5, hill_y[None, :] + 1.5, yy_grid) * smoothstep(self.horizon_y + 2, self.horizon_y - 2, yy_grid)
        outside = outside * (1.0 - hill_m[..., None]) + np.array([0.05, 0.06, 0.14], np.float32) * hill_m[..., None]

        # Passing city bokeh light streaks
        for i in range(len(self.lt_y)):
            u = (float(self.lt_x0[i]) - t_sec * float(self.lt_spd[i])) % 1.25 - 0.12
            lx = self.win_x0 + u * (self.win_x1 - self.win_x0)
            ly = int(self.lt_y[i])
            llen = float(self.lt_len[i])
            x0, x1 = max(int(self.win_x0), int(lx - llen)), min(int(self.win_x1), int(lx + llen))
            y0, y1 = max(0, ly - 3), min(h, ly + 4)
            if x0 < x1 and y0 < y1:
                dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - lx) / max(1.0, llen)
                dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - ly) / 2.2
                streak = np.exp(-(dx * dx * 2.2 + dy * dy)) * 0.85
                col = self.lt_cols[int(self.lt_col_idx[i])]
                outside[y0:y1, x0:x1] += streak[..., None] * col
                out_mat[y0:y1, x0:x1][streak > 0.38] = LAMP_M

        # Fast telegraph pole whipping past every ~2.4s
        pole_u = 1.0 - ((t_sec * 0.42) % 1.0)
        pole_x = self.win_x0 - 20 * s + pole_u * (self.win_x1 - self.win_x0 + 40 * s)
        px0, px1 = max(0, int(pole_x - 3 * s)), min(w, int(pole_x + 4 * s))
        if px0 < px1:
            outside[int(self.win_y0):int(self.win_y1), px0:px1] *= 0.22

        # Soft moon drifting slowly in upper-left window
        moon_x = self.win_x0 + (92 + math.sin(t_sec * 0.18) * 10) * s
        moon_y = self.win_y0 + 74 * s
        mx0, mx1 = max(0, int(moon_x - 42 * s)), min(w, int(moon_x + 43 * s))
        my0, my1 = max(0, int(moon_y - 42 * s)), min(h, int(moon_y + 43 * s))
        if mx0 < mx1 and my0 < my1:
            mdx = np.arange(mx0, mx1, dtype=np.float32)[None, :] - moon_x
            mdy = np.arange(my0, my1, dtype=np.float32)[:, None] - moon_y
            md = np.sqrt(mdx * mdx + mdy * mdy)
            outside[my0:my1, mx0:mx1] += (np.exp(-(md / (26 * s)) ** 2) * 0.35)[..., None] * WARM_GOLD
            disc = smoothstep(17.5 * s, 14.5 * s, md)
            outside[my0:my1, mx0:mx1] = outside[my0:my1, mx0:mx1] * (1.0 - disc[..., None]) + np.array([1.0, 0.94, 0.78], np.float32) * disc[..., None]
            out_mat[my0:my1, mx0:mx1][disc > 0.45] = LAMP_M

        # Rain streaks sliding across glass
        for i in range(len(self.rain_x)):
            ry = self.win_y0 + ((float(self.rain_y0[i]) + t_sec * float(self.rain_spd[i])) % 1.0) * (self.win_y1 - self.win_y0)
            rx = float(self.rain_x[i]) + (ry - self.win_y0) * 0.12
            rlen = int(self.rain_len[i])
            for k in range(0, rlen, 2):
                ix, iy = int(rx - k * 0.14), int(ry - k)
                if int(self.win_x0) < ix < int(self.win_x1) and int(self.win_y0) < iy < int(self.win_y1):
                    fade = (1.0 - k / max(1, rlen)) * 0.65
                    outside[iy, ix] += fade * CYAN_LIGHT
                    if fade > 0.35:
                        out_mat[iy, ix] = DROP_M

        # Combine outside window + interior cabin
        wm = self.win_mask
        canvas = self.cabin_rgb * (1.0 - wm[..., None]) + outside * wm[..., None]
        mat_buf = np.where(wm > 0.4, out_mat, CABIN_M).astype(np.uint8)

        # Warm flickering brass sconce lamp bulb
        flicker = 0.90 + 0.10 * math.sin(t_sec * 4.2)
        lx0, lx1 = max(0, int(self.lamp_x - 28 * s)), min(w, int(self.lamp_x + 29 * s))
        ly0, ly1 = max(0, int(self.lamp_y - 28 * s)), min(h, int(self.lamp_y + 29 * s))
        if lx0 < lx1 and ly0 < ly1:
            ldx = np.arange(lx0, lx1, dtype=np.float32)[None, :] - self.lamp_x
            ldy = np.arange(ly0, ly1, dtype=np.float32)[:, None] - self.lamp_y
            ld = np.sqrt(ldx * ldx + ldy * ldy)
            bulb = np.exp(-(ld / (10 * s)) ** 2) * 1.15 * flicker
            canvas[ly0:ly1, lx0:lx1] += bulb[..., None] * WARM_GOLD
            mat_buf[ly0:ly1, lx0:lx1][bulb > 0.5] = LAMP_M

        # Subtle steaming coffee cup on the wooden window sill
        cup_x = self.win_x1 - 54 * s
        cup_y = self.win_y1 + 2 * s
        for k in range(2):
            for st in range(24):
                sy = cup_y - 4 * s - st * 1.8 * s
                sx = cup_x + math.sin(t_sec * 2.2 + k * 2.0 + st * 0.25) * (3.5 + st * 0.18) * s
                ix, iy = int(sx), int(sy)
                if 0 <= ix < w and 0 <= iy < h:
                    sa = (1.0 - st / 24.0) * 0.34
                    canvas[iy, ix] += sa * WARM_GOLD

        # Gentle train sway on traveler silhouette
        sway_y = math.sin(t_sec * 5.8) * 1.4 * s + math.sin(t_sec * 1.7) * 1.2 * s
        cf = ease(0.35, 1.75, t_sec)
        if cf > 0.02:
            x0 = int(self.win_x0 + 6 * s)
            y0 = int(self.height - self.trav_h + sway_y)
            y0_c = max(0, y0)
            y1_c = min(h, y0 + self.trav_h)
            x1_c = min(w, x0 + self.trav_w)
            sy0 = y0_c - y0
            sy1 = sy0 + (y1_c - y0_c)
            dst = canvas[y0_c:y1_c, x0:x1_c]
            a = self.trav_alpha[sy0:sy1, : x1_c - x0] * np.float32(cf)
            rgb = self.trav_rgb[sy0:sy1, : x1_c - x0]
            dst[:] = dst * (1.0 - a[..., None]) + rgb * a[..., None]
            mat_buf[y0_c:y1_c, x0:x1_c][a > 0.32] = SILH_M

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
        self.letters = np.full((DROP_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == LAMP_M) | (ck.ravel()[edge] == DROP_M)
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
