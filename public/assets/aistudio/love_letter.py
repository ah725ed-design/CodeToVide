from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 714

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.46
SHARPNESS = 0.90
GLOW_INTENSITY = 1.00
GLOW_TINT = 0.36
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.24
DARKEST_LETTER = 0.025

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.28
BLOOM_CEILING = 1.62
BLOOM_RADII = (1.6, 4.6, 11.5)
BLOOM_GAINS = (0.42, 0.30, 0.20)
BLOOM_TINT = (1.00, 0.88, 0.82)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
WALL_M = 1
PAPER_M = 2
GOLD_M = 3
WAX_M = 4
SPARK_M = 5

WORDS = {
    WALL_M: "warmnight",
    PAPER_M: "dearlove",
    GOLD_M: "forever",
    WAX_M: "heart",
    SPARK_M: "*+^o",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Candlelit mahogany & vintage parchment romance palette
BG_TOP = np.array([0.02, 0.01, 0.04], np.float32)
BG_LOW = np.array([0.11, 0.04, 0.06], np.float32)
DESK_DARK = np.array([0.07, 0.02, 0.03], np.float32)
DESK_WARM = np.array([0.20, 0.08, 0.06], np.float32)

ENV_SHADE = np.array([0.58, 0.44, 0.32], np.float32)
ENV_CREAM = np.array([0.92, 0.81, 0.66], np.float32)
ENV_FLAP = np.array([0.80, 0.66, 0.51], np.float32)
LETTER_PAPER = np.array([0.94, 0.86, 0.72], np.float32)
INK_WARM = np.array([0.38, 0.12, 0.10], np.float32)

WAX_DARK = np.array([0.36, 0.02, 0.07], np.float32)
WAX_MID = np.array([0.84, 0.08, 0.18], np.float32)
WAX_HI = np.array([1.00, 0.34, 0.44], np.float32)

ROSE_DARK = np.array([0.46, 0.04, 0.14], np.float32)
ROSE_BRIGHT = np.array([0.98, 0.22, 0.38], np.float32)
HEART_GLOW = np.array([0.96, 0.12, 0.28], np.float32)
HEART_CORE = np.array([1.00, 0.56, 0.66], np.float32)

GOLD_MID = np.array([0.94, 0.70, 0.28], np.float32)
GOLD_HI = np.array([1.00, 0.94, 0.68], np.float32)
CANDLE_AMBER = np.array([1.00, 0.66, 0.24], np.float32)
CANDLE_CORE = np.array([1.00, 0.97, 0.82], np.float32)


def smoothstep(a, b, x):
    span = b - a
    safe = np.where(np.abs(span) < 1e-6, np.where(span < 0, -1e-6, 1e-6), span)
    t = np.clip((x - a) / safe, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def ease_out_back(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    c1 = 1.65
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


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


def fill_poly(canvas: np.ndarray, mat_buf: np.ndarray, pts, color: np.ndarray, mat_id: int, alpha: float = 1.0) -> None:
    if alpha <= 0.01:
        return
    h, w = canvas.shape[:2]
    arr = np.asarray(pts, dtype=np.float32)
    x0 = max(0, int(math.floor(arr[:, 0].min())) - 1)
    x1 = min(w, int(math.ceil(arr[:, 0].max())) + 2)
    y0 = max(0, int(math.floor(arr[:, 1].min())) - 1)
    y1 = min(h, int(math.ceil(arr[:, 1].max())) + 2)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    inside = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    n = len(arr)
    for i in range(n):
        ax, ay = arr[i]
        bx, by = arr[(i + 1) % n]
        cond = ((ay > yy) != (by > yy)) & (xx < (bx - ax) * (yy - ay) / (by - ay + 1e-6) + ax)
        inside ^= cond
    if not np.any(inside):
        return
    col = np.asarray(color, dtype=np.float32)
    dst = canvas[y0:y1, x0:x1]
    if alpha >= 0.999:
        dst[inside] = col
    else:
        dst[inside] = dst[inside] * (1.0 - alpha) + col * alpha
    mat_buf[y0:y1, x0:x1][inside] = mat_id


def draw_line(canvas: np.ndarray, mat_buf: np.ndarray, p1, p2, radius: float, color: np.ndarray, mat_id: int, alpha: float = 1.0) -> None:
    if alpha <= 0.01:
        return
    h, w = canvas.shape[:2]
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x0 = max(0, int(min(x1, x2) - radius - 2))
    xe = min(w, int(max(x1, x2) + radius + 3))
    y0 = max(0, int(min(y1, y2) - radius - 2))
    ye = min(h, int(max(y1, y2) + radius + 3))
    if x0 >= xe or y0 >= ye:
        return
    xx = np.arange(x0, xe, dtype=np.float32)[None, :]
    yy = np.arange(y0, ye, dtype=np.float32)[:, None]
    vx, vy = x2 - x1, y2 - y1
    len2 = max(1e-4, vx * vx + vy * vy)
    t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / len2, 0.0, 1.0)
    d = np.sqrt((xx - (x1 + t * vx)) ** 2 + (yy - (y1 + t * vy)) ** 2)
    m = smoothstep(radius + 1.0, max(0.0, radius - 0.5), d) * np.float32(alpha)
    dst = canvas[y0:ye, x0:xe]
    dst[:] = dst * (1.0 - m[..., None]) + np.asarray(color, np.float32) * m[..., None]
    mat_buf[y0:ye, x0:xe][m > 0.35] = mat_id


def draw_heart(
    canvas: np.ndarray,
    mat_buf: np.ndarray,
    cx: float,
    cy: float,
    size: float,
    col_outer: np.ndarray,
    col_inner: np.ndarray,
    mat_id: int,
    alpha: float = 1.0,
    glow_gain: float = 0.0,
) -> None:
    """Draws a plump, symmetrical smooth heart using implicit distance field."""
    if alpha <= 0.01 or size <= 1.0:
        return
    h, w = canvas.shape[:2]
    pad = int(size * (2.6 if glow_gain > 0 else 1.55)) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad + 1))
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad + 1))
    if x0 >= x1 or y0 >= y1:
        return
    # Normalized coords: +y UP inside classic crisp sculpted heart (sharp cleft & pointed V tip!)
    lx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / max(1.0, size * 0.92)
    ly = (cy - np.arange(y0, y1, dtype=np.float32)[:, None]) / max(1.0, size * 0.96) + 0.10
    # Slight vertical pinch makes the bottom tip sharper and the upper lobes unmistakably heart-shaped
    ly_s = ly - 0.58 * np.sqrt(np.maximum(np.abs(lx), 1e-4))
    d = np.sqrt(lx * lx + (ly_s * 1.08) ** 2)
    body = smoothstep(0.92, 0.80, d) * np.float32(alpha)
    shade = np.clip(0.42 - 0.36 * lx + 0.44 * ly, 0.0, 1.0)
    hcol = col_outer[None, None, :] * (1.0 - shade[..., None]) + col_inner[None, None, :] * shade[..., None]
    # Crisp dark crimson edge rim keeps shape legible even under bloom
    edge_rim = smoothstep(0.95, 0.84, d) * smoothstep(0.62, 0.88, d)
    hcol = hcol * (1.0 - 0.28 * edge_rim[..., None])
    dst = canvas[y0:y1, x0:x1]
    if glow_gain > 0.01:
        halo = np.exp(-(d * d) / 1.55) * np.float32(glow_gain * alpha * 0.68)
        dst[:] += halo[..., None] * col_outer
    dst[:] = dst * (1.0 - body[..., None]) + hcol * body[..., None]
    mat_buf[y0:y1, x0:x1][body > 0.32] = mat_id


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.cx = width * 0.48
        self.desk_y = height * 0.72
        self.env_cx = width * 0.47
        self.env_top = height * 0.61
        self.env_bot = height * 0.85
        self.env_hw = 104.0 * self.s
        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)

        self._build_backdrop()

        # Floating rose petals & golden sparks emerging from the letter
        n_petals = 20
        self.p_x0 = self.rng.uniform(-76.0, 82.0, n_petals).astype(np.float32) * self.s
        self.p_spd = self.rng.uniform(0.07, 0.16, n_petals).astype(np.float32)
        self.p_ph = self.rng.uniform(0.0, TAU, n_petals).astype(np.float32)
        self.p_y0 = self.rng.uniform(0.0, 1.0, n_petals).astype(np.float32)
        self.p_sz = self.rng.uniform(4.2, 8.2, n_petals).astype(np.float32) * self.s

        n_motes = 38
        self.m_x0 = self.rng.uniform(-86.0, 92.0, n_motes).astype(np.float32) * self.s
        self.m_spd = self.rng.uniform(0.09, 0.22, n_motes).astype(np.float32)
        self.m_ph = self.rng.uniform(0.0, TAU, n_motes).astype(np.float32)
        self.m_y0 = self.rng.uniform(0.0, 1.0, n_motes).astype(np.float32)
        self.m_sz = self.rng.uniform(1.5, 3.2, n_motes).astype(np.float32) * self.s

        # Soft dreamy warm bokeh in background
        self.bokeh = [
            (width * 0.16, height * 0.20, 26 * self.s, 0.13),
            (width * 0.80, height * 0.24, 24 * self.s, 0.14),
            (width * 0.26, height * 0.44, 19 * self.s, 0.10),
            (width * 0.72, height * 0.42, 22 * self.s, 0.12),
            (width * 0.50, height * 0.14, 30 * self.s, 0.11),
        ]

        # Precompute letter script wave lines (relative to letter width)
        self.script_rows = [
            (-0.62, 0.58),
            (-0.62, 0.46),
            (-0.62, 0.62),
            (-0.62, 0.34),
            (-0.62, 0.52),
            (-0.62, 0.24),
        ]

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        t_bg = np.clip(yy / max(1.0, self.desk_y), 0.0, 1.0)
        bg = mix(BG_TOP, BG_LOW, t_bg ** 1.1)
        # Warm radial spotlight pool above the envelope
        spot = np.exp(-(((xx - self.env_cx) / (165 * s)) ** 2 + ((yy - h * 0.42) / (210 * s)) ** 2)) * 0.24
        bg += spot[..., None] * WAX_MID

        # Wooden writing desk plane
        dm = smoothstep(self.desk_y - 2.0, self.desk_y + 3.0, yy)
        gt = np.clip((yy - self.desk_y) / max(1.0, h - self.desk_y), 0.0, 1.0)
        grain = 0.90 + 0.10 * np.sin(yy * 0.42 + np.sin(xx * 0.03) * 1.4)
        desk = mix(DESK_WARM, DESK_DARK, gt ** 0.85) * grain[..., None]
        bg = bg * (1.0 - dm[..., None]) + desk * dm[..., None]

        # Soft edge sheen along desk back rim
        rim = np.exp(-((yy - self.desk_y) / (2.0 * s)) ** 2) * 0.28
        bg += rim[..., None] * GOLD_MID

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), WALL_M, np.uint8)

    def _draw_candle(self, canvas: np.ndarray, mat_buf: np.ndarray, t_sec: float, bf: float) -> None:
        s = self.s
        cx = self.width * 0.84
        base_y = self.desk_y + 34 * s
        cw = 13.0 * s
        ch = 72.0 * s

        flicker = 0.86 + 0.14 * math.sin(t_sec * 9.5) + 0.06 * math.sin(t_sec * 17.2)
        sway = math.sin(t_sec * 5.2) * 2.4 * s

        # Brass saucer plate
        fill_poly(
            canvas,
            mat_buf,
            [(cx - 24 * s, base_y + 4 * s), (cx + 24 * s, base_y + 4 * s), (cx + 18 * s, base_y + 10 * s), (cx - 18 * s, base_y + 10 * s)],
            GOLD_MID * 0.72 * bf,
            GOLD_M,
        )
        draw_line(canvas, mat_buf, (cx - 23 * s, base_y + 4 * s), (cx + 23 * s, base_y + 4 * s), 1.6 * s, GOLD_HI * 0.85 * bf, GOLD_M)

        # Cream melted wax pillar
        fill_poly(
            canvas,
            mat_buf,
            [(cx - cw, base_y + 3 * s), (cx + cw, base_y + 3 * s), (cx + cw * 0.94, base_y - ch), (cx - cw * 0.94, base_y - ch)],
            ENV_CREAM * (0.82 * bf),
            PAPER_M,
        )
        # Warm rim light down left edge of candle facing flame glow
        draw_line(canvas, mat_buf, (cx - cw * 0.92, base_y), (cx - cw * 0.88, base_y - ch), 1.8 * s, GOLD_HI * 0.65 * bf, GOLD_M)
        # Subtle wax drip on side
        draw_line(canvas, mat_buf, (cx + cw * 0.35, base_y - ch + 2 * s), (cx + cw * 0.38, base_y - ch + 24 * s), 2.2 * s, LETTER_PAPER * 0.88 * bf, PAPER_M)

        # Flame halo spilling warmly onto envelope & desk
        fx, fy = cx + sway * 0.4, base_y - ch - 18 * s
        gd = np.sqrt(((self.xx - fx) / (125 * s)) ** 2 + ((self.yy - fy) / (135 * s)) ** 2)
        canvas[:] += (np.exp(-(gd * gd)) * 0.34 * flicker * bf)[..., None] * CANDLE_AMBER

        # Wick
        draw_line(canvas, mat_buf, (cx, base_y - ch), (cx + sway * 0.25, base_y - ch - 7 * s), 1.1 * s, INK_WARM * bf, WALL_M)

        # Teardrop animated candle flame
        h, w = canvas.shape[:2]
        pad = int(22 * s)
        x0, x1 = max(0, int(fx - pad)), min(w, int(fx + pad + 1))
        y0, y1 = max(0, int(fy - pad)), min(h, int(fy + pad + 1))
        if x0 < x1 and y0 < y1:
            lx = (np.arange(x0, x1, dtype=np.float32)[None, :] - fx) / (8.0 * s)
            ly = (fy - np.arange(y0, y1, dtype=np.float32)[:, None]) / (18.0 * s)
            # Pinch top into teardrop tip
            taper = np.clip(1.0 - 0.55 * np.clip(ly, 0.0, 1.4), 0.12, 1.4)
            d = np.sqrt((lx / taper) ** 2 + (ly * 0.85) ** 2)
            fl = smoothstep(0.95, 0.15, d) * np.float32(bf * flicker)
            core = smoothstep(0.55, 0.05, d) * np.float32(bf)
            col = CANDLE_AMBER * fl[..., None] + CANDLE_CORE * core[..., None] * 0.72
            canvas[y0:y1, x0:x1] += col
            mat_buf[y0:y1, x0:x1][fl > 0.35] = SPARK_M

    def _draw_envelope_and_letter(
        self,
        canvas: np.ndarray,
        mat_buf: np.ndarray,
        t_sec: float,
        bf: float,
        flap_open: float,
        letter_u: float,
        seal_glow: float,
    ) -> float:
        s = self.s
        cx = self.env_cx
        y_top = self.env_top
        y_bot = self.env_bot
        hw = self.env_hw

        # Contact shadow under envelope
        sh = np.exp(-(((self.xx - cx) / (hw * 1.15)) ** 2 + ((self.yy - (y_bot + 5 * s)) / (14 * s)) ** 2)) * 0.55 * bf
        canvas *= (1.0 - sh[..., None])

        # Back dark inside lining of envelope
        tl = (cx - hw, y_top)
        tr = (cx + hw, y_top)
        bl = (cx - hw, y_bot)
        br = (cx + hw, y_bot)
        mid_y = (y_top + y_bot) * 0.5 + 8 * s
        center_pt = (cx, mid_y)

        # Open flap pointing UP when flap_open > 0.5 (draw behind rising letter!)
        flap_tip_closed_y = mid_y + 18 * s
        flap_h = flap_tip_closed_y - y_top
        ang = flap_open * math.pi  # 0 -> pi (swings smoothly straight upward!)
        flap_tip_y = y_top + flap_h * math.cos(ang)
        flap_tip = (cx, flap_tip_y)

        if ang > math.pi * 0.5:
            # Open triangular flap standing tall behind letter
            fill_poly(canvas, mat_buf, [tl, tr, flap_tip], ENV_CREAM * 0.90 * bf, PAPER_M)
            # Decorative crimson-gold inner lining border
            draw_line(canvas, mat_buf, tl, flap_tip, 1.8 * s, GOLD_MID * 0.85 * bf, GOLD_M)
            draw_line(canvas, mat_buf, tr, flap_tip, 1.8 * s, GOLD_MID * 0.85 * bf, GOLD_M)
            # Subtle warm blush inside open pocket
            fill_poly(canvas, mat_buf, [tl, tr, br, bl], np.array([0.32, 0.14, 0.14], np.float32) * bf, PAPER_M)

        # Rising cream LOVE LETTER sliding gracefully out from inside envelope pocket!
        letter_top_y = y_top + 16 * s
        if letter_u > 0.02:
            lhw = hw * 0.83
            lh = 152.0 * s
            slide_dist = 136.0 * s * letter_u
            ly_top = (y_top + 8 * s) - slide_dist
            ly_bot = ly_top + lh
            # Clip bottom cleanly at envelope top edge so it emerges FROM INSIDE
            draw_bot = min(ly_bot, y_bot - 12 * s)
            if draw_bot > ly_top + 2:
                # Subtle floating sway once letter stands proud
                l_sway = math.sin(t_sec * 1.4) * 2.2 * s * ease(3.6, 5.2, t_sec)
                p_tl = (cx - lhw + l_sway, ly_top)
                p_tr = (cx + lhw + l_sway, ly_top)
                p_br = (cx + lhw + l_sway * 0.2, draw_bot)
                p_bl = (cx - lhw + l_sway * 0.2, draw_bot)
                fill_poly(canvas, mat_buf, [p_tl, p_tr, p_br, p_bl], LETTER_PAPER * bf, PAPER_M)
                # Double vintage gold border around stationery card
                ins = 7.0 * s
                if draw_bot - ly_top > 28 * s:
                    draw_line(canvas, mat_buf, (p_tl[0] + ins, p_tl[1] + ins), (p_tr[0] - ins, p_tr[1] + ins), 1.3 * s, GOLD_MID * 0.82 * bf, GOLD_M)
                    draw_line(canvas, mat_buf, (p_tl[0] + ins, p_tl[1] + ins), (p_bl[0] + ins, draw_bot - 2 * s), 1.2 * s, GOLD_MID * 0.65 * bf, GOLD_M)
                    draw_line(canvas, mat_buf, (p_tr[0] - ins, p_tr[1] + ins), (p_br[0] - ins, draw_bot - 2 * s), 1.2 * s, GOLD_MID * 0.65 * bf, GOLD_M)

                # Small glowing red heart emblem stamped at top of letter
                emblem_y = ly_top + 30.0 * s
                if emblem_y < y_top + 2.0 * s:
                    pulse = 1.0 + 0.08 * math.sin(t_sec * 3.8)
                    draw_heart(canvas, mat_buf, cx + l_sway * 0.85, emblem_y, 13.5 * s * pulse, WAX_MID, HEART_CORE, WAX_M, bf, glow_gain=0.45)

                # Delicate golden-ink handwritten script lines revealing from top to bottom
                for i, (rx0, rx1) in enumerate(self.script_rows):
                    row_y = ly_top + (56.0 + i * 14.5) * s
                    if row_y > y_top - 4.0 * s:
                        continue
                    reveal = ease(2.8 + i * 0.16, 3.6 + i * 0.16, t_sec)
                    if reveal <= 0.05:
                        continue
                    xa = cx + rx0 * lhw + l_sway * 0.6
                    xb = xa + (rx1 - rx0) * lhw * reveal
                    segs = 8
                    prev = None
                    for k in range(segs + 1):
                        tt = k / segs
                        px = xa + (xb - xa) * tt
                        py = row_y + math.sin(tt * 14.0 + i * 1.9) * 1.8 * s
                        if prev is not None:
                            draw_line(canvas, mat_buf, prev, (px, py), 1.55 * s, INK_WARM * bf, GOLD_M, 0.90)
                        prev = (px, py)
                letter_top_y = ly_top

        # Front envelope body folds (left, right, bottom overlapping triangles)
        fill_poly(canvas, mat_buf, [tl, bl, center_pt], ENV_FLAP * 0.96 * bf, PAPER_M)
        fill_poly(canvas, mat_buf, [tr, br, center_pt], ENV_FLAP * 0.88 * bf, PAPER_M)
        fill_poly(canvas, mat_buf, [bl, br, center_pt], ENV_CREAM * 0.98 * bf, PAPER_M)

        # Crisp shaded fold creases & gold trim lines
        draw_line(canvas, mat_buf, bl, center_pt, 1.4 * s, ENV_SHADE * 0.72 * bf, PAPER_M)
        draw_line(canvas, mat_buf, br, center_pt, 1.4 * s, ENV_SHADE * 0.72 * bf, PAPER_M)
        draw_line(canvas, mat_buf, bl, br, 1.8 * s, GOLD_MID * 0.82 * bf, GOLD_M)
        draw_line(canvas, mat_buf, tl, bl, 1.5 * s, ENV_SHADE * 0.9 * bf, PAPER_M)
        draw_line(canvas, mat_buf, tr, br, 1.5 * s, ENV_SHADE * 0.9 * bf, PAPER_M)

        # Closed/opening flap folded DOWN in front of envelope
        if ang <= math.pi * 0.5:
            fill_poly(canvas, mat_buf, [tl, tr, flap_tip], ENV_CREAM * (0.94 + 0.08 * math.cos(ang)) * bf, PAPER_M)
            draw_line(canvas, mat_buf, tl, flap_tip, 1.8 * s, GOLD_HI * 0.92 * bf, GOLD_M)
            draw_line(canvas, mat_buf, tr, flap_tip, 1.8 * s, GOLD_HI * 0.92 * bf, GOLD_M)
            draw_line(canvas, mat_buf, tl, tr, 1.4 * s, GOLD_MID * 0.78 * bf, GOLD_M)

            # Crimson heart-shaped WAX SEAL sitting on the tip of the closed flap!
            seal_alpha = bf * (1.0 - ease(1.75, 2.25, t_sec))
            if seal_alpha > 0.04:
                seal_pulse = 1.0 + 0.10 * seal_glow * math.sin(t_sec * 8.0)
                sx, sy = cx, flap_tip_y - 2.0 * s
                # Outer round melted wax rim
                h, w = canvas.shape[:2]
                sr = int(20 * s * seal_pulse)
                x0, x1 = max(0, int(sx - sr)), min(w, int(sx + sr + 1))
                y0, y1 = max(0, int(sy - sr)), min(h, int(sy + sr + 1))
                if x0 < x1 and y0 < y1:
                    lx = (np.arange(x0, x1, dtype=np.float32)[None, :] - sx) / max(1.0, 15.5 * s * seal_pulse)
                    ly = (np.arange(y0, y1, dtype=np.float32)[:, None] - sy) / max(1.0, 15.5 * s * seal_pulse)
                    d = np.sqrt(lx * lx + ly * ly)
                    rim_w = smoothstep(1.04, 0.76, d) * np.float32(seal_alpha)
                    col_w = mix(WAX_DARK, WAX_MID, np.clip(0.65 - 0.35 * ly - 0.2 * lx, 0.0, 1.0))
                    dst = canvas[y0:y1, x0:x1]
                    dst[:] = dst * (1.0 - rim_w[..., None]) + col_w * rim_w[..., None]
                    mat_buf[y0:y1, x0:x1][rim_w > 0.35] = WAX_M
                # Embossed glossy heart on center of wax seal + glowing seam hint before opening
                draw_heart(canvas, mat_buf, sx, sy, 8.8 * s * seal_pulse, WAX_MID, WAX_HI, WAX_M, seal_alpha, glow_gain=0.35 + 0.9 * seal_glow)

        return letter_top_y

    def render(self, t_sec: float):
        h, w = self.height, self.width
        s = self.s

        # Choreography timeline:
        # 0.0 -> 1.0: Desk, flickering candle & sealed parchment envelope fade in
        # 1.0 -> 1.9: Crimson heart wax seal glows brightly with anticipation
        # 1.6 -> 3.0: Envelope triangular flap swings smoothly open upward
        # 2.4 -> 4.6: Cream love letter slides out showing heart emblem & golden script
        # 3.3 -> 15+: Luminous beating crimson heart & floating rose petals/sparks soar up!
        bf = ease(0.0, 1.0, t_sec)
        seal_glow = ease(0.9, 1.7, t_sec) * (1.0 - ease(1.75, 2.25, t_sec))
        flap_open = max(0.0, min(1.0, ease(1.6, 3.0, t_sec)))
        letter_u = max(0.0, min(1.04, ease_out_back(2.4, 4.6, t_sec)))
        hearts_u = ease(3.1, 4.6, t_sec)

        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Background warm dreamy bokeh lights
        for i, (bx, by, br, gain) in enumerate(self.bokeh):
            pulse = 0.72 + 0.28 * math.sin(t_sec * 1.15 + i * 1.3)
            bd = np.sqrt((self.xx - bx) ** 2 + (self.yy - by) ** 2)
            canvas += (smoothstep(br, br * 0.14, bd) * gain * pulse * bf)[..., None] * CANDLE_AMBER

        # Soft upward blush aura rising out of opened envelope
        if flap_open > 0.25:
            aura_k = ease(0.25, 0.95, flap_open)
            ad = np.sqrt(((self.xx - self.env_cx) / (118 * s)) ** 2 + ((self.yy - (self.env_top - 110 * s)) / (180 * s)) ** 2)
            canvas += (np.exp(-(ad * ad)) * 0.24 * aura_k * bf)[..., None] * HEART_GLOW

        # Candle on right edge of desk
        if bf > 0.02:
            self._draw_candle(canvas, mat_buf, t_sec, bf)

        # Sealed parchment envelope + rising love letter
        letter_top_y = self._draw_envelope_and_letter(canvas, mat_buf, t_sec, bf, flap_open, letter_u, seal_glow)

        # Hero floating luminous heart hovering above the opened letter with gentle heartbeat pulse!
        if hearts_u > 0.03:
            # Double-beat lub-dub heartbeat rhythm
            beat_phase = (t_sec * 1.15) % 1.0
            lub = math.exp(-((beat_phase - 0.18) / 0.07) ** 2)
            dub = math.exp(-((beat_phase - 0.34) / 0.09) ** 2) * 0.65
            beat = 1.0 + 0.12 * (lub + dub)
            hy = (letter_top_y - 84 * s) + math.sin(t_sec * 1.8) * 6.0 * s
            hx = self.env_cx + math.sin(t_sec * 0.9) * 4.5 * s
            h_sz = (24.0 + 18.0 * hearts_u) * s * beat
            draw_heart(canvas, mat_buf, hx, hy, h_sz, HEART_GLOW, HEART_CORE, WAX_M, hearts_u, glow_gain=0.40)

            # Tiny flanking floating hearts orbiting upward
            for side, ph in ((-1.0, 0.0), (1.0, 2.2)):
                life = ((t_sec * 0.22 + ph * 0.3) % 1.0)
                mx = hx + side * (42 + 24 * math.sin(life * math.pi)) * s
                my = letter_top_y - (18 + 150 * life) * s
                fa = math.sin(life * math.pi) ** 0.7 * hearts_u * 0.90
                draw_heart(canvas, mat_buf, mx, my, (8.0 + 4.5 * (1.0 - life)) * s, WAX_MID, HEART_CORE, WAX_M, fa, glow_gain=0.35)

        # Drifting crimson rose petals floating softly across the candlelit scene
        if bf > 0.1:
            p_alpha = ease(1.9, 3.3, t_sec)
            if p_alpha > 0.03:
                for i in range(len(self.p_x0)):
                    life = (float(self.p_y0[i]) + t_sec * float(self.p_spd[i])) % 1.0
                    px = self.env_cx + float(self.p_x0[i]) * (0.55 + 0.65 * life) + math.sin(t_sec * 1.8 + float(self.p_ph[i])) * 16.0 * s
                    py = (self.env_top + 12 * s) - life * (330 * s)
                    fade = math.sin(life * math.pi) ** 0.7 * p_alpha
                    sz = float(self.p_sz[i])
                    ang = t_sec * 1.6 + float(self.p_ph[i])
                    dx = math.cos(ang) * sz
                    dy = math.sin(ang) * sz * 0.65
                    px_n = -math.sin(ang) * sz * 0.55
                    py_n = math.cos(ang) * sz * 0.38
                    col = mix(ROSE_DARK, ROSE_BRIGHT, np.float32(0.4 + 0.6 * (0.5 + 0.5 * math.sin(ang * 2.0))))
                    fill_poly(
                        canvas,
                        mat_buf,
                        [(px - dx, py - dy), (px + px_n, py + py_n), (px + dx, py + dy), (px - px_n, py - py_n)],
                        col,
                        WAX_M,
                        fade * 0.90,
                    )

        # Rising golden dust motes & embers
        if bf > 0.1:
            m_alpha = 0.45 + 0.55 * flap_open
            for i in range(len(self.m_x0)):
                life = (float(self.m_y0[i]) + t_sec * float(self.m_spd[i])) % 1.0
                mx = self.env_cx + float(self.m_x0[i]) * (0.5 + 0.75 * life) + math.sin(t_sec * 2.1 + float(self.m_ph[i])) * 10.0 * s
                my = (self.desk_y + 10 * s) - life * (360 * s)
                fade = math.sin(life * math.pi) ** 0.7 * m_alpha * bf
                sz = float(self.m_sz[i])
                x0, x1 = max(0, int(mx - sz * 1.8)), min(w, int(mx + sz * 1.8 + 1))
                y0, y1 = max(0, int(my - sz * 1.8)), min(h, int(my + sz * 1.8 + 1))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - mx) / max(1.0, sz)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - my) / max(1.0, sz)
                    sp = np.exp(-(dx * dx + dy * dy)) * fade * 0.90
                    canvas[y0:y1, x0:x1] += sp[..., None] * (GOLD_HI if i % 3 else HEART_CORE)
                    mat_buf[y0:y1, x0:x1][sp > 0.42] = SPARK_M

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
