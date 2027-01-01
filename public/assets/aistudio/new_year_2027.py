from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 2027

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.92
GLOW_INTENSITY = 1.06
GLOW_TINT = 0.38
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.24
DARKEST_LETTER = 0.025

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.28
BLOOM_CEILING = 1.65
BLOOM_RADII = (1.6, 4.6, 11.5)
BLOOM_GAINS = (0.42, 0.29, 0.18)
BLOOM_TINT = (1.00, 0.92, 0.82)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
CITY_M = 1
GOLD_M = 2
FIRE_M = 3
WATER_M = 4
SPARK_M = 5

WORDS = {
    CITY_M: "2027",
    GOLD_M: "2027",
    FIRE_M: "*+^o",
    WATER_M: "~=-.",
    SPARK_M: "*+o.",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Midnight celebration palette
SKY_TOP = np.array([0.010, 0.014, 0.052], np.float32)
SKY_MID = np.array([0.036, 0.026, 0.098], np.float32)
SKY_HOR = np.array([0.145, 0.072, 0.095], np.float32)
CITY_DARK = np.array([0.018, 0.015, 0.038], np.float32)
WATER_BASE = np.array([0.016, 0.020, 0.056], np.float32)

GOLD_CORE = np.array([1.00, 0.87, 0.54], np.float32)
GOLD_WARM = np.array([0.98, 0.64, 0.30], np.float32)
PEARL = np.array([1.00, 0.96, 0.88], np.float32)
SILVER_2026 = np.array([0.82, 0.84, 0.96], np.float32)
ROSE_GLOW = np.array([0.98, 0.44, 0.58], np.float32)
CYAN_ICE = np.array([0.48, 0.86, 1.00], np.float32)
MOON_COL = np.array([1.00, 0.94, 0.78], np.float32)
CLOCK_GOLD = np.array([0.96, 0.78, 0.46], np.float32)


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease(a: float, b: float, t: float) -> float:
    u = clamp01((t - a) / max(1e-6, b - a))
    return u * u * (3.0 - 2.0 * u)


def ease_out_cubic(a: float, b: float, t: float) -> float:
    u = clamp01((t - a) / max(1e-6, b - a))
    return 1.0 - (1.0 - u) ** 3


def smoothstep(e0, e1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    tt = np.asarray(t, np.float32)
    if tt.ndim == 2:
        tt = tt[..., None]
    return a * (1.0 - tt) + b * tt


def box_blur(a: np.ndarray, radius: int, axis: int) -> np.ndarray:
    if radius <= 0:
        return a
    width = 2 * radius + 1
    p = [(0, 0)] * a.ndim
    p[axis] = (radius + 1, radius)
    s = np.pad(a, p, mode="constant")
    c = np.cumsum(s, axis=axis, dtype=np.float32)
    hi = [slice(None)] * a.ndim
    lo = [slice(None)] * a.ndim
    hi[axis] = slice(width, None)
    lo[axis] = slice(None, -width)
    return (c[tuple(hi)] - c[tuple(lo)]) / np.float32(width)


def soft_blur(a: np.ndarray, radius: int) -> np.ndarray:
    r = max(1, int(radius))
    out = a.astype(np.float32, copy=False)
    for _ in range(2):
        out = box_blur(out, r, 0)
        out = box_blur(out, r, 1)
    return out


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.cx = width * 0.50
        self.clock_y = height * 0.365
        self.water_y = int(round(height * 0.77))
        self.rng = np.random.default_rng(SEED)
        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)

        self._build_backdrop()
        self._build_clock()
        self._build_skyline()
        self._build_numerals()
        self._build_stars_and_embers()
        self._build_fireworks()

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        t_sky = np.clip(self.yy / max(1.0, float(self.water_y)), 0.0, 1.0)
        bg = np.where(
            (t_sky < 0.56)[..., None],
            mix(SKY_TOP, SKY_MID, np.clip(t_sky / 0.56, 0.0, 1.0)),
            mix(SKY_MID, SKY_HOR, np.clip((t_sky - 0.56) / 0.44, 0.0, 1.0)),
        )

        # Warm celebratory halo behind the midnight clock & numerals
        d_clk = np.sqrt(((self.xx - self.cx) / (175 * s)) ** 2 + ((self.yy - self.clock_y) / (140 * s)) ** 2)
        bg += (np.exp(-(d_clk * d_clk)) * 0.24)[..., None] * GOLD_WARM

        # Soft amber horizon haze behind the city skyline
        hor_band = np.exp(-((self.yy - (self.water_y - 12 * s)) / (46 * s)) ** 2)
        bg += (hor_band * 0.22)[..., None] * mix(ROSE_GLOW, GOLD_CORE, 0.55)

        # Crescent moon in upper left sky
        mx, my = w * 0.165, h * 0.132
        r_m = 20.0 * s
        d1 = np.sqrt((self.xx - mx) ** 2 + (self.yy - my) ** 2)
        d2 = np.sqrt((self.xx - (mx + 7.5 * s)) ** 2 + (self.yy - (my - 3.5 * s)) ** 2)
        moon_mask = smoothstep(r_m + 1.0 * s, r_m - 0.8 * s, d1) * smoothstep(r_m * 0.82, r_m * 0.96, d2)
        moon_halo = np.exp(-(d1 * d1) / ((42 * s) ** 2)) * 0.26
        bg += moon_halo[..., None] * GOLD_CORE
        bg = bg * (1.0 - moon_mask[..., None] * 0.90) + MOON_COL * (moon_mask[..., None] * 0.98)

        # Darken below waterline initially (water reflection is composited dynamically)
        bg[self.water_y:, :] = WATER_BASE * (0.85 + 0.30 * np.clip((self.yy[self.water_y:, :] - self.water_y) / max(1.0, h - self.water_y), 0.0, 1.0))[..., None]
        self.backdrop = bg.astype(np.float32)

    def _build_clock(self) -> None:
        s = self.s
        dx = self.xx - self.cx
        dy = self.yy - self.clock_y
        r = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)

        r_outer = 126.0 * s
        r_inner = 114.0 * s
        ring1 = np.exp(-((r - r_outer) / (1.35 * s)) ** 2) * 0.58
        ring2 = np.exp(-((r - r_inner) / (0.95 * s)) ** 2) * 0.26

        # Delicate 12-hour tick marks around the dial
        ticks = np.zeros_like(r)
        for k in range(12):
            th = -math.pi * 0.5 + k * TAU / 12.0
            ca, sa = math.cos(th), math.sin(th)
            proj = dx * ca + dy * sa
            perp = np.abs(-dx * sa + dy * ca)
            is_card = (k % 3 == 0)
            p0 = (100.0 if is_card else 106.0) * s
            p1 = 114.0 * s
            seg = smoothstep(p0 - 1.2 * s, p0 + 0.6 * s, proj) * smoothstep(p1 + 1.2 * s, p1 - 0.6 * s, proj)
            wid = (1.6 if is_card else 1.0) * s
            ticks = np.maximum(ticks, seg * np.exp(-(perp / wid) ** 2) * (0.88 if is_card else 0.48))

        # Subtle dashed minute dots along inner rim
        dot_ang = np.cos(ang * 60.0)
        min_dots = smoothstep(0.92, 0.99, dot_ang) * np.exp(-((r - 120.0 * s) / (1.0 * s)) ** 2) * 0.25

        self.clock_static = np.clip(ring1 + ring2 + ticks * 0.72 + min_dots, 0.0, 1.0).astype(np.float32)

    def _build_skyline(self) -> None:
        h, w = self.height, self.width
        s = self.s
        wy = self.water_y
        city_mask = np.zeros((h, w), dtype=np.float32)
        win_mask = np.zeros((h, w), dtype=np.float32)
        spire_mask = np.zeros((h, w), dtype=np.float32)

        # Curated skyline silhouette: taller on edges so center stays open for 2027 & water reflection
        specs = [
            (0.00, 0.075, 42),
            (0.06, 0.055, 62),
            (0.11, 0.065, 34),
            (0.16, 0.050, 74),
            (0.20, 0.060, 48),
            (0.25, 0.058, 30),
            (0.30, 0.065, 40),
            (0.36, 0.058, 22),
            (0.41, 0.062, 32),
            (0.46, 0.080, 26),
            (0.53, 0.064, 34),
            (0.59, 0.058, 22),
            (0.64, 0.065, 42),
            (0.70, 0.056, 30),
            (0.75, 0.060, 52),
            (0.80, 0.054, 78),
            (0.85, 0.068, 40),
            (0.91, 0.058, 60),
            (0.96, 0.050, 38),
        ]
        for xf, wf, bh in specs:
            x0 = max(0, int(round(xf * w)))
            x1 = min(w, int(round((xf + wf) * w)))
            y0 = max(0, int(round(wy - bh * s)))
            city_mask[y0:wy, x0:x1] = 1.0

            # Subtle rooftop spire on tall towers
            if bh >= 58:
                sx = (x0 + x1) // 2
                sy0 = max(0, int(round(y0 - (14 + (bh - 58) * 0.4) * s)))
                spire_mask[sy0:y0, max(0, sx - 1):min(w, sx + 1)] = 0.85

            # Tiny warm glowing windows
            step_x = max(5, int(round(6.5 * s)))
            step_y = max(6, int(round(7.5 * s)))
            for yy_w in range(y0 + int(6 * s), wy - int(4 * s), step_y):
                for xx_w in range(x0 + int(3 * s), x1 - int(3 * s), step_x):
                    if float(self.rng.random()) < 0.34:
                        ww = max(1, int(round(2.8 * s)))
                        wh = max(1, int(round(3.4 * s)))
                        lvl = float(self.rng.uniform(0.65, 1.0))
                        win_mask[yy_w:min(wy, yy_w + wh), xx_w:min(x1, xx_w + ww)] = lvl

        # Subtle shoreline warm rim
        shore_rim = np.exp(-((self.yy - float(wy)) / (2.0 * s)) ** 2) * 0.55

        self.city_mask = city_mask
        self.spire_mask = spire_mask
        self.win_mask = win_mask
        self.shore_rim = shore_rim.astype(np.float32)

    def _render_glyph_array(self, font: pygame.font.Font, text: str) -> np.ndarray:
        surf = font.render(text, True, (255, 255, 255))
        return pygame.surfarray.array3d(surf)[:, :, 0].astype(np.float32).T / 255.0

    def _build_numerals(self) -> None:
        h, w = self.height, self.width
        s = self.s
        pygame.font.init()
        num_path = pygame.font.match_font("dejavuserif,georgia,timesnewroman,dejavusansmono,monospace", bold=True)
        num_font = pygame.font.Font(num_path, max(16, int(round(94 * s))))

        glyphs = {ch: self._render_glyph_array(num_font, ch) for ch in ("2", "0", "6", "7")}
        gap = max(2, int(round(5 * s)))
        widths = [glyphs["2"].shape[1], glyphs["0"].shape[1], glyphs["2"].shape[1], max(glyphs["6"].shape[1], glyphs["7"].shape[1])]
        total_w = sum(widths) + gap * 3
        max_h = max(g.shape[0] for g in glyphs.values())

        base_x = int(round(self.cx - total_w * 0.5))
        base_y = int(round(self.clock_y - max_h * 0.50))

        self.prefix_mask = np.zeros((h, w), dtype=np.float32)
        self.d6_mask = np.zeros((h, w), dtype=np.float32)
        self.d7_mask = np.zeros((h, w), dtype=np.float32)
        self.d6_order = np.zeros((h, w), dtype=np.float32)
        self.d7_order = np.zeros((h, w), dtype=np.float32)

        def blit_mask(dst: np.ndarray, src: np.ndarray, x0: int, y0: int) -> None:
            sh, sw = src.shape
            dx0, dy0 = max(0, x0), max(0, y0)
            dx1, dy1 = min(w, x0 + sw), min(h, y0 + sh)
            if dx0 < dx1 and dy0 < dy1:
                dst[dy0:dy1, dx0:dx1] = np.maximum(
                    dst[dy0:dy1, dx0:dx1],
                    src[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0],
                )

        cur_x = base_x
        for ch, slot_w in zip(("2", "0", "2"), widths[:3]):
            g = glyphs[ch]
            blit_mask(self.prefix_mask, g, cur_x + (slot_w - g.shape[1]) // 2, base_y + (max_h - g.shape[0]) // 2)
            cur_x += slot_w + gap

        slot4_x = cur_x
        slot4_w = widths[3]
        g6, g7 = glyphs["6"], glyphs["7"]
        blit_mask(self.d6_mask, g6, slot4_x + (slot4_w - g6.shape[1]) // 2, base_y + (max_h - g6.shape[0]) // 2)
        blit_mask(self.d7_mask, g7, slot4_x + (slot4_w - g7.shape[1]) // 2, base_y + (max_h - g7.shape[0]) // 2)

        # Draw-order field for digit 7: top horizontal stroke left->right, then diagonal stroke down-left
        n7x = np.clip((self.xx - slot4_x) / max(1.0, float(slot4_w)), 0.0, 1.0)
        n7y = np.clip((self.yy - base_y) / max(1.0, float(max_h)), 0.0, 1.0)
        self.d7_order = np.clip(n7y * 0.78 + (1.0 - n7x) * 0.22 * (n7y > 0.22) + n7x * 0.22 * (n7y <= 0.22), 0.0, 1.0)
        self.d6_order = np.clip(1.0 - n7y, 0.0, 1.0)

        # Precompute sampled particles from digit 6 so it dissolves upward into golden wishes!
        ys6, xs6 = np.nonzero(self.d6_mask > 0.45)
        if len(xs6) > 0:
            pick = self.rng.choice(len(xs6), size=min(88, len(xs6)), replace=False)
            self.d6_px = xs6[pick].astype(np.float32)
            self.d6_py = ys6[pick].astype(np.float32)
            self.d6_vx = self.rng.uniform(-34.0, 42.0, len(pick)).astype(np.float32) * s
            self.d6_vy = self.rng.uniform(-118.0, -36.0, len(pick)).astype(np.float32) * s
            self.d6_ph = self.rng.uniform(0.0, TAU, len(pick)).astype(np.float32)
            self.d6_sz = self.rng.uniform(1.1, 2.5, len(pick)).astype(np.float32) * s
        else:
            self.d6_px = np.zeros(0, np.float32)

        self.slot4_center = (slot4_x + slot4_w * 0.5, base_y + max_h * 0.5)
        self.prefix_halo = soft_blur(self.prefix_mask, max(2, round(4.5 * s)))
        self.d6_halo = soft_blur(self.d6_mask, max(2, round(4.5 * s)))
        self.d7_halo = soft_blur(self.d7_mask, max(2, round(5.0 * s)))
        self.num_center_y = base_y + max_h * 0.5

    def _build_stars_and_embers(self) -> None:
        w, s = self.width, self.s
        n_st = 62
        self.st_x = self.rng.uniform(8.0, w - 8.0, n_st).astype(np.float32)
        self.st_y = self.rng.uniform(8.0, self.water_y - 24 * s, n_st).astype(np.float32)
        self.st_ph = self.rng.uniform(0.0, TAU, n_st).astype(np.float32)
        self.st_spd = self.rng.uniform(1.4, 3.6, n_st).astype(np.float32)
        self.st_sz = self.rng.uniform(0.8, 1.85, n_st).astype(np.float32) * s

        n_em = 34
        self.em_x = self.rng.uniform(14.0, w - 14.0, n_em).astype(np.float32)
        self.em_y0 = self.rng.uniform(0.0, 1.0, n_em).astype(np.float32)
        self.em_spd = self.rng.uniform(0.035, 0.095, n_em).astype(np.float32)
        self.em_ph = self.rng.uniform(0.0, TAU, n_em).astype(np.float32)
        self.em_sz = self.rng.uniform(1.1, 2.2, n_em).astype(np.float32) * s

    def _build_fireworks(self) -> None:
        w, h, s = self.width, self.height, self.s
        # Choreographed bursts framing 2027 symmetrically without hiding the numerals
        burst_specs = [
            # (launch_t, burst_t, x_frac, y_frac, primary_col, accent_col, n_rays, radius_scale)
            (3.40, 4.00, 0.20, 0.19, GOLD_CORE, PEARL, 40, 1.10),
            (3.55, 4.15, 0.80, 0.17, ROSE_GLOW, GOLD_CORE, 40, 1.10),
            (4.60, 5.20, 0.50, 0.14, GOLD_CORE, PEARL, 48, 1.24),
            (5.45, 6.05, 0.18, 0.23, CYAN_ICE, PEARL, 36, 1.02),
            (5.75, 6.35, 0.82, 0.21, GOLD_WARM, GOLD_CORE, 38, 1.08),
            (6.95, 7.55, 0.30, 0.16, ROSE_GLOW, PEARL, 42, 1.12),
            (7.55, 8.15, 0.72, 0.17, GOLD_CORE, CYAN_ICE, 42, 1.10),
            (8.95, 9.55, 0.20, 0.21, GOLD_CORE, ROSE_GLOW, 44, 1.16),
            (9.40, 10.00, 0.80, 0.19, CYAN_ICE, GOLD_CORE, 44, 1.14),
            (10.80, 11.40, 0.50, 0.14, GOLD_CORE, PEARL, 48, 1.26),
            (12.00, 12.60, 0.24, 0.18, ROSE_GLOW, GOLD_CORE, 42, 1.10),
            (12.50, 13.10, 0.76, 0.19, GOLD_CORE, PEARL, 42, 1.12),
        ]
        self.fireworks = []
        for l_t, b_t, xf, yf, col_a, col_b, n_rays, rsc in burst_specs:
            bx = xf * w
            by = yf * h
            lx = bx + float(self.rng.uniform(-22.0, 22.0)) * s
            ly = float(self.water_y) - 6.0 * s
            angs = np.linspace(0.0, TAU, n_rays, endpoint=False) + self.rng.uniform(-0.07, 0.07, n_rays)
            # True sweeping willow radius (~70..105px after air drag!)
            spds = self.rng.uniform(0.68, 1.08, n_rays) * (158.0 * s * rsc)
            is_inner = (np.arange(n_rays) % 2 == 1)
            spds[is_inner] *= 0.56
            self.fireworks.append({
                "l_t": l_t,
                "b_t": b_t,
                "lx": lx,
                "ly": ly,
                "bx": bx,
                "by": by,
                "col_a": col_a,
                "col_b": col_b,
                "angs": angs.astype(np.float32),
                "spds": spds.astype(np.float32),
                "inner": is_inner,
                "life": 2.95,
            })

    def _stamp_dot(self, canvas: np.ndarray, mat_buf: np.ndarray, x: float, y: float, sz: float, col: np.ndarray, intensity: float, mat: int = SPARK_M) -> None:
        if intensity <= 0.02:
            return
        h, w = self.height, self.width
        pad = max(2, int(sz * 2.6))
        x0, x1 = max(0, int(x - pad)), min(w, int(x + pad + 1))
        y0, y1 = max(0, int(y - pad)), min(h, int(y + pad + 1))
        if x0 >= x1 or y0 >= y1:
            return
        dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - x) / max(0.75, sz)
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - y) / max(0.75, sz)
        sp = np.exp(-(dx * dx + dy * dy)) * intensity
        canvas[y0:y1, x0:x1] += sp[..., None] * col
        mat_buf[y0:y1, x0:x1][sp > 0.36] = mat

    def render(self, t_sec: float):
        h, w = self.height, self.width
        s = self.s
        wy = self.water_y

        # Choreography timeline:
        # 0.0 -> 0.9: Midnight skyline, crescent moon, clock dial & 2026 fade in
        # 0.9 -> 3.6: Clock hand sweeps the final countdown toward 12:00
        # 3.6:        Midnight strike! Shockwave ring bursts out, "6" dissolves into golden stardust
        # 3.85->5.05: Radiant golden "7" arcs in, turning 2026 -> 2027!
        # 4.1 -> 15+: Staggered fireworks bloom over the city & reflect across the rippling water
        bf = ease(0.0, 0.95, t_sec)
        num_in = ease(0.35, 1.35, t_sec)
        midnight_u = ease(3.45, 4.35, t_sec)
        draw7_u = ease_out_cubic(3.85, 5.05, t_sec)
        shimmer_on = ease(5.2, 6.2, t_sec)
        breath = 0.94 + 0.06 * math.sin(t_sec * 1.8)

        # Unified diagonal golden shimmer wave across 2027 & clock accents
        sw_pos = 1.25 - (((t_sec * 0.30) % 1.70) - 0.15)
        diag = (self.xx / max(1.0, float(w))) * 0.78 + (self.yy / max(1.0, float(h))) * 0.25
        uni_shim = np.exp(-((diag - sw_pos) / 0.13) ** 2) * shimmer_on

        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.zeros((h, w), np.uint8)

        # 1) Twinkling golden-pearl stars
        if bf > 0.05:
            for i in range(len(self.st_x)):
                tw = 0.38 + 0.62 * (0.5 + 0.5 * math.sin(t_sec * float(self.st_spd[i]) + float(self.st_ph[i])))
                col = GOLD_CORE if i % 3 else (PEARL if i % 3 == 1 else ROSE_GLOW)
                self._stamp_dot(canvas, mat_buf, float(self.st_x[i]), float(self.st_y[i]), float(self.st_sz[i]), col, tw * bf * 0.85)

        # 2) Subtle golden vintage clock dial + sweeping hand ticking to midnight
        clk_alpha = (0.34 + 0.18 * (1.0 - midnight_u * 0.35)) * bf * breath
        canvas += (self.clock_static * clk_alpha)[..., None] * mix(CLOCK_GOLD, PEARL, np.clip(uni_shim * 0.55, 0.0, 1.0))
        mat_buf[self.clock_static > 0.38] = GOLD_M

        # Sweeping minute hand: approaches 12 o'clock (-pi/2) cleanly at t=3.6s, then gently breathes upward
        if t_sec < 3.6:
            tick_prog = ease(0.2, 3.6, t_sec)
            hand_ang = -math.pi * 0.5 - (1.0 - tick_prog) * (math.pi * 0.52)
        else:
            hand_ang = -math.pi * 0.5 + 0.025 * math.sin((t_sec - 3.6) * 2.2)
        hand_len = 94.0 * s
        ca, sa = math.cos(hand_ang), math.sin(hand_ang)
        dx_c = self.xx - self.cx
        dy_c = self.yy - self.clock_y
        proj = dx_c * ca + dy_c * sa
        perp = np.abs(-dx_c * sa + dy_c * ca)
        hand_mask = (
            smoothstep(-8.0 * s, 2.0 * s, proj)
            * smoothstep(hand_len + 2.0 * s, hand_len - 2.0 * s, proj)
            * np.exp(-(perp / (1.3 * s)) ** 2)
        ) * bf * (0.76 * (1.0 - 0.88 * midnight_u))
        canvas += hand_mask[..., None] * GOLD_CORE

        # Midnight expanding golden shockwave ring
        if 3.45 < t_sec < 5.10:
            ring_u = (t_sec - 3.45) / 1.65
            ring_r = (32.0 + ring_u * 215.0) * s
            d_c = np.sqrt(dx_c * dx_c + dy_c * dy_c)
            ring_fade = (1.0 - ring_u) ** 1.7
            shock = np.exp(-((d_c - ring_r) / ((3.0 + ring_u * 6.5) * s)) ** 2) * ring_fade * 0.64
            canvas += shock[..., None] * mix(GOLD_CORE, PEARL, 0.45)

        # 3) Fireworks bursts (behind the foreground numerals so 2027 always stays crisp & readable)
        fw_sky_flash = 0.0
        for fw in self.fireworks:
            l_t, b_t, life = fw["l_t"], fw["b_t"], fw["life"]
            if t_sec < l_t or t_sec > b_t + life:
                continue
            if t_sec < b_t:
                u = (t_sec - l_t) / max(1e-5, b_t - l_t)
                ue = 1.0 - (1.0 - u) ** 2.1
                for k in range(8):
                    tk = max(0.0, u - k * 0.042)
                    tke = 1.0 - (1.0 - tk) ** 2.1
                    tx = fw["lx"] + (fw["bx"] - fw["lx"]) * tke
                    ty = fw["ly"] + (fw["by"] - fw["ly"]) * tke
                    self._stamp_dot(canvas, mat_buf, tx, ty, (2.4 - k * 0.19) * s, PEARL if k == 0 else fw["col_a"], (1.0 - k / 8.5) * 1.05)
            else:
                age = t_sec - b_t
                u = age / life
                fade = ((1.0 - u) ** 1.32)
                if age < 0.40:
                    fw_sky_flash = max(fw_sky_flash, (1.0 - age / 0.40) ** 2 * 0.16)
                    self._stamp_dot(canvas, mat_buf, fw["bx"], fw["by"], (9.0 + age * 30.0) * s, PEARL, (1.0 - age / 0.40) * 0.78, GOLD_M)

                # Dragged parabolic willow spark trails (5 trailing sparks per ray!)
                angs = fw["angs"]
                spds = fw["spds"]
                for trail_i, dt in enumerate((0.0, 0.055, 0.115, 0.185, 0.265)):
                    ta = max(0.0, age - dt)
                    td = (1.0 - math.exp(-ta * 1.95)) / 1.95
                    tg = 28.0 * s * (ta * ta)
                    tf = fade * (1.0 - trail_i * 0.20)
                    if tf <= 0.05:
                        continue
                    txs = fw["bx"] + np.cos(angs) * spds * td
                    tys = fw["by"] + np.sin(angs) * spds * td + tg
                    for r_i in range(len(angs)):
                        ry_i = float(tys[r_i])
                        if ry_i >= wy:
                            continue
                        col = fw["col_b"] if (fw["inner"][r_i] or (trail_i == 0 and u > 0.35)) else fw["col_a"]
                        tw = 1.0 if trail_i > 0 else (0.76 + 0.24 * math.sin(t_sec * 18.0 + r_i * 1.9))
                        sz = (2.35 if trail_i == 0 else (1.75 - trail_i * 0.16)) * s
                        self._stamp_dot(canvas, mat_buf, float(txs[r_i]), ry_i, sz, col, tf * tw * 1.15)

        if fw_sky_flash > 0.005:
            canvas[:wy, :] += fw_sky_flash * mix(GOLD_WARM, ROSE_GLOW, 0.4)

        # 4) Numerals: "202" + dissolving "6" -> glowing golden "7"
        if num_in > 0.01:
            base_col = mix(SILVER_2026, GOLD_CORE, midnight_u)
            gold_col = mix(base_col, PEARL, np.clip(uni_shim * 0.65, 0.0, 1.0)) * (0.96 + 0.08 * breath)
            # Soft glowing aura behind "202"
            canvas += (self.prefix_halo * (0.42 + 0.14 * midnight_u) * num_in * breath)[..., None] * mix(ROSE_GLOW, GOLD_WARM, 0.6)
            p_m = self.prefix_mask * num_in
            canvas = canvas * (1.0 - p_m[..., None] * 0.90) + gold_col * (p_m[..., None] * 1.05)
            mat_buf[p_m > 0.25] = GOLD_M

            # Digit "6" stays crisp until midnight turn, then dissolves upward into wishes
            d6_vis = num_in * (1.0 - ease(3.45, 4.30, t_sec))
            if d6_vis > 0.02:
                m6 = self.d6_mask * d6_vis
                canvas += (self.d6_halo * 0.36 * d6_vis)[..., None] * mix(SILVER_2026, ROSE_GLOW, midnight_u)
                c6 = mix(SILVER_2026, GOLD_WARM, midnight_u * 0.85)
                canvas = canvas * (1.0 - m6[..., None] * 0.88) + c6 * (m6[..., None] * 1.02)
                mat_buf[m6 > 0.25] = GOLD_M

            # Rising golden stardust sparks released from dissolving "6"
            if 3.45 < t_sec < 6.0 and len(self.d6_px) > 0:
                dt6 = t_sec - 3.45
                fade6 = (1.0 - dt6 / 2.55) ** 1.3
                for i in range(len(self.d6_px)):
                    px = float(self.d6_px[i]) + float(self.d6_vx[i]) * dt6 + math.sin(dt6 * 4.5 + float(self.d6_ph[i])) * 6.0 * s
                    py = float(self.d6_py[i]) + float(self.d6_vy[i]) * dt6
                    if 0 <= py < wy:
                        self._stamp_dot(canvas, mat_buf, px, py, float(self.d6_sz[i]), GOLD_CORE if i % 2 else PEARL, fade6 * 0.92)

            # Digit "7" ignites with bright golden-white pen frontier!
            if draw7_u > 0.01:
                rev7 = smoothstep(draw7_u * 1.12, draw7_u * 1.12 - 0.16, self.d7_order)
                m7 = self.d7_mask * rev7
                front7 = (
                    np.exp(-((self.d7_order - (draw7_u * 1.06)) / 0.07) ** 2)
                    * (1.0 if draw7_u < 0.97 else 0.0)
                    * smoothstep(0.08, 0.45, self.d7_mask)
                )
                canvas += (self.d7_halo * 0.56 * draw7_u * breath)[..., None] * mix(GOLD_WARM, ROSE_GLOW, 0.35)
                c7 = mix(GOLD_CORE, PEARL, np.clip(uni_shim * 0.70, 0.0, 1.0)) * (0.98 + 0.10 * breath)
                canvas = canvas * (1.0 - m7[..., None] * 0.92) + c7 * (m7[..., None] * 1.10)
                canvas += front7[..., None] * PEARL * 1.15
                mat_buf[m7 > 0.25] = GOLD_M

        # 5) Gentle falling golden confetti / embers after midnight
        if bf > 0.2:
            em_gain = 0.32 + 0.58 * midnight_u
            for i in range(len(self.em_x)):
                life = (float(self.em_y0[i]) + t_sec * float(self.em_spd[i])) % 1.0
                fx = float(self.em_x[i]) + math.sin(t_sec * 1.3 + float(self.em_ph[i])) * 10.0 * s
                fy = life * (wy - 8.0 * s)
                fade = (math.sin(life * math.pi) ** 0.75) * em_gain * bf
                col = GOLD_CORE if i % 3 == 0 else (ROSE_GLOW if i % 3 == 1 else PEARL)
                self._stamp_dot(canvas, mat_buf, fx, fy, float(self.em_sz[i]), col, fade * 0.72)

        # 7) City skyline silhouette & warm golden windows
        if bf > 0.02:
            c_m = self.city_mask * bf
            canvas = canvas * (1.0 - c_m[..., None] * 0.96) + CITY_DARK * (c_m[..., None] * 0.96)
            canvas += (self.spire_mask * bf * 0.35)[..., None] * CITY_DARK
            win_tw = 0.85 + 0.15 * math.sin(t_sec * 1.9)
            wm = self.win_mask * bf * win_tw
            canvas = canvas * (1.0 - wm[..., None] * 0.55) + GOLD_CORE * (wm[..., None] * 0.90)
            mat_buf[c_m > 0.45] = CITY_M
            mat_buf[wm > 0.30] = GOLD_M

        # 8) Dynamic shimmering mirror reflection on the calm water below skyline!
        if wy < h and bf > 0.02:
            wh = h - wy
            y_idx = np.arange(wh, dtype=np.float32)
            # Sample sky above waterline mirrored downward with gentle sinusoidal water ripples
            src_y = np.clip((wy - 1) - y_idx * 2.95, 0, wy - 1).astype(np.intp)
            refl = canvas[src_y, :, :].copy()
            # Apply soft animated horizontal ripple offset
            wave = (np.sin(y_idx * 0.30 - t_sec * 3.4) * (1.5 + 0.035 * y_idx) * s).astype(np.int32)
            for row_i in range(wh):
                sh = int(wave[row_i])
                if sh != 0:
                    refl[row_i] = np.roll(refl[row_i], sh, axis=0)
            atten = (0.86 * np.exp(-y_idx / (wh * 1.15)))[:, None, None]
            shimmer_line = (0.82 + 0.18 * np.sin(y_idx * 0.60 - t_sec * 4.6))[:, None, None]
            water_col = WATER_BASE * bf + refl * atten * shimmer_line
            canvas[wy:, :, :] = water_col
            canvas += (self.shore_rim * bf * (0.75 + 0.25 * midnight_u))[..., None] * GOLD_WARM
            mat_buf[wy:, :][water_col.max(axis=2) > 0.16] = WATER_M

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
        self.letters = np.full((SPARK_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = ck.ravel()[edge] == SPARK_M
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
