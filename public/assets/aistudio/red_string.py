from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 829

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.92
GLOW_INTENSITY = 1.04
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
BLOOM_TINT = (0.98, 0.86, 0.92)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
HILL_M = 1
BODY_M = 2
MOON_M = 3
THREAD_M = 4
SPARK_M = 5

WORDS = {
    HILL_M: "nightsky",
    BODY_M: "soulmate",
    MOON_M: "moonlight",
    THREAD_M: "destiny",
    SPARK_M: "*+^o",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Twilight indigo sky + luminous scarlet thread of fate palette
SKY_TOP = np.array([0.01, 0.02, 0.06], np.float32)
SKY_MID = np.array([0.05, 0.04, 0.14], np.float32)
SKY_HORIZ = np.array([0.16, 0.06, 0.18], np.float32)

HILL_FAR = np.array([0.04, 0.03, 0.10], np.float32)
HILL_NEAR = np.array([0.02, 0.02, 0.06], np.float32)
BODY_DARK = np.array([0.03, 0.02, 0.06], np.float32)
BODY_RIM = np.array([0.92, 0.38, 0.52], np.float32)
SCARF_RED = np.array([0.78, 0.12, 0.24], np.float32)

MOON_CREAM = np.array([0.96, 0.90, 0.82], np.float32)
MOON_HALO = np.array([0.62, 0.56, 0.90], np.float32)

THREAD_CORE = np.array([1.00, 0.54, 0.64], np.float32)
THREAD_RED = np.array([0.98, 0.10, 0.24], np.float32)
SPARK_GOLD = np.array([1.00, 0.86, 0.52], np.float32)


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


def draw_line(canvas: np.ndarray, mat_buf: np.ndarray, p1, p2, radius: float, color: np.ndarray, mat_id: int, alpha: float = 1.0, add: bool = False) -> None:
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
    m = smoothstep(radius + 1.1, max(0.0, radius - 0.5), d) * np.float32(alpha)
    dst = canvas[y0:ye, x0:xe]
    col = np.asarray(color, np.float32)
    if add:
        dst[:] += col * m[..., None]
    else:
        dst[:] = dst * (1.0 - m[..., None]) + col * m[..., None]
    mat_buf[y0:ye, x0:xe][m > 0.35] = mat_id


def draw_circle(canvas: np.ndarray, mat_buf: np.ndarray, cx: float, cy: float, r: float, color: np.ndarray, mat_id: int, alpha: float = 1.0) -> None:
    h, w = canvas.shape[:2]
    x0, x1 = max(0, int(cx - r - 2)), min(w, int(cx + r + 3))
    y0, y1 = max(0, int(cy - r - 2)), min(h, int(cy + r + 3))
    if x0 >= x1 or y0 >= y1:
        return
    xx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
    m = smoothstep(r + 1.0, max(0.0, r - 0.8), np.sqrt(xx * xx + yy * yy)) * np.float32(alpha)
    dst = canvas[y0:y1, x0:x1]
    dst[:] = dst * (1.0 - m[..., None]) + np.asarray(color, np.float32) * m[..., None]
    mat_buf[y0:y1, x0:x1][m > 0.35] = mat_id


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
    if alpha <= 0.01 or size <= 1.0:
        return
    h, w = canvas.shape[:2]
    pad = int(size * (3.0 if glow_gain > 0 else 1.55)) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad + 1))
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad + 1))
    if x0 >= x1 or y0 >= y1:
        return
    lx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / max(1.0, size * 0.92)
    ly = (cy - np.arange(y0, y1, dtype=np.float32)[:, None]) / max(1.0, size * 0.96) + 0.10
    # Crisp classic heart with distinct upper cleft and sharp bottom V tip
    ly_s = ly - 0.58 * np.sqrt(np.maximum(np.abs(lx), 1e-4))
    d = np.sqrt(lx * lx + (ly_s * 1.08) ** 2)
    body = smoothstep(0.92, 0.80, d) * np.float32(alpha)
    shade = np.clip(0.42 - 0.35 * lx + 0.42 * ly, 0.0, 1.0)
    hcol = col_outer[None, None, :] * (1.0 - shade[..., None]) + col_inner[None, None, :] * shade[..., None]
    edge_rim = smoothstep(0.95, 0.84, d) * smoothstep(0.62, 0.88, d)
    hcol = hcol * (1.0 - 0.30 * edge_rim[..., None])
    dst = canvas[y0:y1, x0:x1]
    if glow_gain > 0.01:
        dst[:] += (np.exp(-(d * d) / 1.55) * np.float32(glow_gain * alpha * 0.65))[..., None] * col_outer
    dst[:] = dst * (1.0 - body[..., None]) + hcol * body[..., None]
    mat_buf[y0:y1, x0:x1][body > 0.32] = mat_id


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.cx = width * 0.50
        self.moon_x = width * 0.50
        self.moon_y = height * 0.25
        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)

        self._build_backdrop()

        # Twinkling stars in upper twilight sky
        n_stars = 72
        self.st_x = self.rng.uniform(12.0, width - 12.0, n_stars).astype(np.float32)
        self.st_y = self.rng.uniform(14.0, height * 0.62, n_stars).astype(np.float32)
        self.st_ph = self.rng.uniform(0.0, TAU, n_stars).astype(np.float32)
        self.st_spd = self.rng.uniform(1.4, 3.6, n_stars).astype(np.float32)
        self.st_sz = self.rng.uniform(0.9, 2.2, n_stars).astype(np.float32) * self.s

        # Rising heart sparks & golden fireflies between the two soulmates
        n_ff = 32
        self.ff_x0 = self.rng.uniform(-110.0, 110.0, n_ff).astype(np.float32) * self.s
        self.ff_y0 = self.rng.uniform(0.0, 1.0, n_ff).astype(np.float32)
        self.ff_spd = self.rng.uniform(0.06, 0.16, n_ff).astype(np.float32)
        self.ff_ph = self.rng.uniform(0.0, TAU, n_ff).astype(np.float32)
        self.ff_sz = self.rng.uniform(1.5, 3.3, n_ff).astype(np.float32) * self.s

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        # Twilight sky gradient
        t = np.clip(yy / (h * 0.80), 0.0, 1.0)
        bg = np.where(
            (t < 0.55)[..., None],
            mix(SKY_TOP, SKY_MID, np.clip(t / 0.55, 0.0, 1.0)),
            mix(SKY_MID, SKY_HORIZ, np.clip((t - 0.55) / 0.45, 0.0, 1.0)),
        )

        # Soft dreamy crescent moon halo
        md = np.sqrt((xx - self.moon_x) ** 2 + (yy - self.moon_y) ** 2)
        bg += (np.exp(-(md / (125 * s)) ** 2) * 0.28)[..., None] * MOON_HALO
        bg += (np.exp(-(md / (54 * s)) ** 2) * 0.34)[..., None] * MOON_CREAM

        # Crisp luminous crescent moon
        outer = smoothstep(38.0 * s, 35.5 * s, md)
        cut_d = np.sqrt((xx - (self.moon_x + 14.0 * s)) ** 2 + (yy - (self.moon_y - 9.0 * s)) ** 2)
        inner = smoothstep(31.0 * s, 33.5 * s, cut_d)
        cresc = outer * inner
        bg = bg * (1.0 - cresc[..., None]) + MOON_CREAM * cresc[..., None]

        # Soft misty valley glow rising between the two cliffs
        mist = np.exp(-(((xx - self.cx) / (155 * s)) ** 2 + ((yy - h * 0.72) / (92 * s)) ** 2)) * 0.26
        bg += mist[..., None] * np.array([0.82, 0.26, 0.46], np.float32)

        # Distant mountain range
        nx = xx / max(1.0, w)
        far_ridge = h * 0.67 - (
            26 * np.sin(nx * 5.2 + 0.5) ** 2
            + 18 * np.cos(nx * 9.8 + 1.1) ** 2
            + 12 * np.sin(nx * 3.1)
        ) * s
        far_m = smoothstep(far_ridge - 2.0, far_ridge + 3.0, yy)
        bg = bg * (1.0 - far_m[..., None]) + HILL_FAR * far_m[..., None]

        # Twin foreground cliff hills with a dramatic romantic valley gap in the middle!
        left_hill = h * 0.735 + 120.0 * s * np.clip((nx - 0.25) / 0.26, 0.0, 1.0) ** 1.8 - 10.0 * s * np.sin(nx * 14.0)
        right_hill = h * 0.735 + 120.0 * s * np.clip((0.75 - nx) / 0.26, 0.0, 1.0) ** 1.8 - 10.0 * s * np.cos(nx * 14.0)
        near_ridge = np.minimum(left_hill, right_hill)
        near_m = smoothstep(near_ridge - 2.0, near_ridge + 3.0, yy)
        bg = bg * (1.0 - near_m[..., None]) + HILL_NEAR * near_m[..., None]

        # Soft magenta rim sheen along the cliff edges
        rim_edge = np.exp(-((yy - near_ridge) / (2.5 * s)) ** 2) * smoothstep(0.0, 0.1, np.abs(nx - 0.5)) * 0.28
        bg += rim_edge[..., None] * BODY_RIM

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), HILL_M, np.uint8)
        self.base_mat[cresc > 0.45] = MOON_M

    def _draw_lovers(self, canvas: np.ndarray, mat_buf: np.ndarray, t_sec: float, bf: float, lean_u: float, red_glow: float):
        """Draws silhouetted man (left cliff) & woman (right cliff) reaching across the gap."""
        s = self.s
        sway = math.sin(t_sec * 1.4) * 2.2 * s

        # --- LEFT LOVER (Man in long coat + fluttering crimson scarf) ---
        mx = self.width * (0.205 + 0.025 * lean_u)
        m_foot = self.height * 0.738
        m_hip = m_foot - 52 * s
        m_sh = m_hip - 38 * s
        m_lean = (4.0 + 7.0 * lean_u) * s
        m_head = (mx + m_lean, m_sh - 16 * s)

        # Glowing rim backlight facing center heart
        rim_col = mix(BODY_DARK, BODY_RIM, np.float32(0.42 + 0.52 * red_glow)) * bf
        body_col = BODY_DARK * bf

        # Long dark trench coat silhouette
        coat_pts = [
            (mx - 10 * s, m_sh),
            (mx + 12 * s + m_lean * 0.4, m_sh),
            (mx + 15 * s + m_lean * 0.2, m_foot - 8 * s),
            (mx - 17 * s - sway * 0.4, m_foot - 6 * s),
        ]
        fill_poly(canvas, mat_buf, coat_pts, body_col, BODY_M)
        # Legs stepping subtly forward
        draw_line(canvas, mat_buf, (mx - 5 * s, m_hip), (mx - 7 * s, m_foot), 4.6 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, (mx + 5 * s, m_hip), (mx + 8 * s, m_foot), 4.6 * s, body_col, BODY_M)
        # Head + soft hair outline
        draw_circle(canvas, mat_buf, m_head[0], m_head[1], 10.5 * s, body_col, BODY_M)
        # Rightward rim highlight toward the glowing thread
        draw_line(canvas, mat_buf, (mx + 12 * s + m_lean * 0.4, m_sh + 2 * s), (mx + 14.5 * s + m_lean * 0.2, m_foot - 12 * s), 1.6 * s, rim_col, BODY_M, 0.85)
        draw_line(canvas, mat_buf, (m_head[0] + 6 * s, m_head[1] - 6 * s), (m_head[0] + 9.5 * s, m_head[1] + 4 * s), 1.4 * s, rim_col, BODY_M, 0.80)

        # Fluttering scarf tail blowing gently left in night breeze
        sc_a = (mx - 4 * s + m_lean * 0.3, m_sh + 2 * s)
        sc_b = (sc_a[0] - 20 * s, sc_a[1] + 8 * s + math.sin(t_sec * 3.1) * 4.5 * s)
        sc_c = (sc_a[0] - 38 * s, sc_a[1] + 15 * s + math.sin(t_sec * 3.1 + 1.2) * 7.5 * s)
        draw_line(canvas, mat_buf, sc_a, sc_b, 3.2 * s, SCARF_RED * bf, THREAD_M)
        draw_line(canvas, mat_buf, sc_b, sc_c, 2.4 * s, SCARF_RED * 0.85 * bf, THREAD_M)

        # Outstretched hand holding the red string of fate!
        l_hand = (mx + 42 * s + m_lean * 0.6, m_sh + 12 * s + math.sin(t_sec * 1.5) * 2.0 * s)
        draw_line(canvas, mat_buf, (mx + 8 * s + m_lean * 0.4, m_sh + 5 * s), (mx + 25 * s + m_lean * 0.5, m_sh + 13 * s), 3.6 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, (mx + 25 * s + m_lean * 0.5, m_sh + 13 * s), l_hand, 3.0 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, (mx + 24 * s + m_lean * 0.5, m_sh + 11 * s), l_hand, 1.3 * s, rim_col, BODY_M, 0.82)

        # --- RIGHT LOVER (Woman in flowing dress + long wind-swept hair) ---
        wx = self.width * (0.795 - 0.025 * lean_u)
        w_foot = self.height * 0.738
        w_waist = w_foot - 58 * s
        w_sh = w_waist - 28 * s
        w_lean = -(4.0 + 7.0 * lean_u) * s
        w_head = (wx + w_lean, w_sh - 14.5 * s)

        # Flowing graceful skirt billowing softly in the breeze
        dress_wave = math.sin(t_sec * 2.3) * 6.5 * s
        skirt_pts = [
            (wx - 7 * s + w_lean * 0.3, w_waist),
            (wx + 7 * s + w_lean * 0.3, w_waist),
            (wx + 29 * s + dress_wave, w_foot - 2 * s),
            (wx + 10 * s + dress_wave * 0.4, w_foot + 2 * s),
            (wx - 15 * s, w_foot - 1 * s),
        ]
        fill_poly(canvas, mat_buf, skirt_pts, body_col, BODY_M)
        # Torso & head
        torso_pts = [
            (wx - 8.5 * s + w_lean * 0.5, w_sh),
            (wx + 8.5 * s + w_lean * 0.5, w_sh),
            (wx + 6.5 * s + w_lean * 0.3, w_waist + 2 * s),
            (wx - 6.5 * s + w_lean * 0.3, w_waist + 2 * s),
        ]
        fill_poly(canvas, mat_buf, torso_pts, body_col, BODY_M)
        draw_circle(canvas, mat_buf, w_head[0], w_head[1], 9.8 * s, body_col, BODY_M)

        # Flowing wind-swept hair trailing gracefully right
        h_a = (w_head[0] + 6 * s, w_head[1] - 4 * s)
        h_b = (w_head[0] + 20 * s, w_head[1] + 6 * s + math.sin(t_sec * 2.6) * 4.0 * s)
        h_c = (w_head[0] + 34 * s, w_head[1] + 18 * s + math.sin(t_sec * 2.6 + 1.0) * 6.5 * s)
        draw_line(canvas, mat_buf, h_a, h_b, 4.2 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, h_b, h_c, 2.8 * s, body_col, BODY_M)

        # Leftward warm red rim highlight along woman's silhouette facing the thread
        draw_line(canvas, mat_buf, (wx - 8 * s + w_lean * 0.5, w_sh + 2 * s), (wx - 14 * s, w_foot - 5 * s), 1.6 * s, rim_col, BODY_M, 0.85)
        draw_line(canvas, mat_buf, (w_head[0] - 6 * s, w_head[1] - 6 * s), (w_head[0] - 9 * s, w_head[1] + 4 * s), 1.4 * s, rim_col, BODY_M, 0.80)

        # Outstretched hand holding the other end of the red string!
        r_hand = (wx - 40 * s + w_lean * 0.6, w_sh + 11 * s + math.cos(t_sec * 1.5) * 2.0 * s)
        draw_line(canvas, mat_buf, (wx - 7 * s + w_lean * 0.5, w_sh + 5 * s), (wx - 23 * s + w_lean * 0.5, w_sh + 12 * s), 3.1 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, (wx - 23 * s + w_lean * 0.5, w_sh + 12 * s), r_hand, 2.6 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, (wx - 22 * s + w_lean * 0.5, w_sh + 10 * s), r_hand, 1.3 * s, rim_col, BODY_M, 0.82)

        return l_hand, r_hand

    def _draw_red_thread(
        self,
        canvas: np.ndarray,
        mat_buf: np.ndarray,
        l_hand: tuple[float, float],
        r_hand: tuple[float, float],
        draw_u: float,
        heart_u: float,
        t_sec: float,
    ) -> tuple[float, float]:
        """Draws the luminous crimson silk thread weaving from both hands to meet in a glowing heart."""
        s = self.s
        mid_x = (l_hand[0] + r_hand[0]) * 0.5
        mid_y = (l_hand[1] + r_hand[1]) * 0.5 - 22.0 * s

        # Subtle glowing red ring tied gently around each pinky/hand
        for pt in (l_hand, r_hand):
            draw_circle(canvas, mat_buf, pt[0], pt[1], 3.4 * s, THREAD_RED, THREAD_M, 0.92)
            draw_circle(canvas, mat_buf, pt[0], pt[1], 1.8 * s, THREAD_CORE, SPARK_M, 0.95)

        n_pts = 48
        # Build flowing S-curved silk threads from each hand inward toward the center knot
        def trace_side(start_pt, side_sign: float):
            pts = []
            max_i = max(1, int(n_pts * draw_u))
            for i in range(max_i + 1):
                tt = i / n_pts
                # Smoothly ease vertically with a graceful dipping & swirling wave
                px = start_pt[0] + (mid_x - start_pt[0]) * tt
                # Graceful catenary silk drape with gentle flowing breeze ripple
                dip = math.sin(tt * math.pi) * (20.0 * s * (1.0 - 0.25 * heart_u))
                wave = math.sin(tt * math.pi * 2.0 - t_sec * 2.1 + side_sign * 0.5) * 7.0 * s * math.sin(tt * math.pi)
                py = start_pt[1] + (mid_y - start_pt[1]) * tt + dip + wave
                pts.append((px, py))
            return pts

        left_pts = trace_side(l_hand, -1.0)
        right_pts = trace_side(r_hand, 1.0)

        pulse = 0.86 + 0.14 * math.sin(t_sec * 3.4)
        for pts in (left_pts, right_pts):
            for i in range(len(pts) - 1):
                p1, p2 = pts[i], pts[i + 1]
                draw_line(canvas, mat_buf, p1, p2, 3.6 * s, THREAD_RED * (0.34 * pulse), THREAD_M, 1.0, add=True)
                draw_line(canvas, mat_buf, p1, p2, 1.6 * s, THREAD_RED, THREAD_M, 0.96)
                draw_line(canvas, mat_buf, p1, p2, 0.8 * s, THREAD_CORE, SPARK_M, 0.88)

        # Glowing travelling tip spark along each advancing end while connecting
        if 0.04 < draw_u < 0.98:
            for tip in (left_pts[-1], right_pts[-1]):
                draw_circle(canvas, mat_buf, tip[0], tip[1], 4.4 * s, THREAD_RED, THREAD_M, 0.72)
                draw_circle(canvas, mat_buf, tip[0], tip[1], 2.0 * s, THREAD_CORE, SPARK_M, 1.0)

        # Crisp luminous heart blossoming gently right above the meeting knot!
        if heart_u > 0.02:
            bp = (t_sec * 1.1) % 1.0
            beat = 1.0 + 0.12 * (
                math.exp(-((bp - 0.16) / 0.07) ** 2)
                + 0.65 * math.exp(-((bp - 0.34) / 0.09) ** 2)
            )
            heart_cy = mid_y - 28 * s * heart_u
            draw_heart(
                canvas,
                mat_buf,
                mid_x,
                heart_cy,
                (7.0 + 23.0 * heart_u) * s * beat,
                THREAD_RED,
                THREAD_CORE,
                THREAD_M,
                heart_u,
                glow_gain=0.40,
            )

        return (mid_x, mid_y - 28 * s * heart_u)

    def render(self, t_sec: float):
        h, w = self.height, self.width
        s = self.s

        # Choreography timeline:
        # 0.0 -> 1.2: Starlit twilight sky, crescent moon & twin silhouetted lovers fade in
        # 1.1 -> 3.6: Luminous scarlet threads weave out from both outstretched hands toward center
        # 3.3 -> 4.9: The two ends meet and blossom into a radiant beating crimson heart!
        # 4.2 -> 15+: Lovers lean subtly closer, thread breathes gently, sparks & tiny hearts float up!
        bf = ease(0.0, 1.2, t_sec)
        draw_u = ease(1.1, 3.6, t_sec)
        heart_u = ease(3.3, 4.9, t_sec)
        lean_u = ease(3.8, 5.8, t_sec)

        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Twinkling night stars
        if bf > 0.1:
            for i in range(len(self.st_x)):
                tw = 0.40 + 0.60 * (0.5 + 0.5 * math.sin(t_sec * float(self.st_spd[i]) + float(self.st_ph[i])))
                sx, sy = float(self.st_x[i]), float(self.st_y[i])
                # Skip stars sitting directly over the bright moon disc
                if (sx - self.moon_x) ** 2 + (sy - self.moon_y) ** 2 < (40 * s) ** 2:
                    continue
                sz = float(self.st_sz[i])
                x0, x1 = max(0, int(sx - sz * 2)), min(w, int(sx + sz * 2 + 1))
                y0, y1 = max(0, int(sy - sz * 2)), min(h, int(sy + sz * 2 + 1))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - sx) / max(0.8, sz)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - sy) / max(0.8, sz)
                    sp = np.exp(-(dx * dx + dy * dy)) * tw * bf * 0.90
                    canvas[y0:y1, x0:x1] += sp[..., None] * (MOON_CREAM if i % 3 else SPARK_GOLD)
                    mat_buf[y0:y1, x0:x1][sp > 0.45] = SPARK_M

        # Draw silhouetted soulmates on opposite cliffs
        l_hand, r_hand = self._draw_lovers(canvas, mat_buf, t_sec, bf, lean_u, heart_u)

        # Draw luminous red thread of fate connecting their hands into a beating heart
        knot_xy = self._draw_red_thread(canvas, mat_buf, l_hand, r_hand, draw_u, heart_u, t_sec)

        # Soft romantic warm aura spreading gently between the lovers once connected
        if heart_u > 0.05:
            hd = np.sqrt(((self.xx - knot_xy[0]) / (128 * s)) ** 2 + ((self.yy - knot_xy[1]) / (125 * s)) ** 2)
            canvas += (np.exp(-(hd * hd)) * 0.24 * heart_u)[..., None] * THREAD_RED

        # Rising tiny hearts & golden fireflies drifting up through the night sky
        if bf > 0.15:
            ff_alpha = 0.35 + 0.65 * heart_u
            for i in range(len(self.ff_x0)):
                life = (float(self.ff_y0[i]) + t_sec * float(self.ff_spd[i])) % 1.0
                fx = self.cx + float(self.ff_x0[i]) * (0.4 + 0.8 * life) + math.sin(t_sec * 1.9 + float(self.ff_ph[i])) * 12.0 * s
                fy = (self.height * 0.72) - life * (330 * s)
                fade = math.sin(life * math.pi) ** 0.7 * ff_alpha * bf
                if i % 7 == 0 and heart_u > 0.25:
                    draw_heart(canvas, mat_buf, fx, fy, 5.2 * s, THREAD_RED, THREAD_CORE, THREAD_M, fade * 0.85, glow_gain=0.28)
                else:
                    sz = float(self.ff_sz[i])
                    x0, x1 = max(0, int(fx - sz * 1.9)), min(w, int(fx + sz * 1.9 + 1))
                    y0, y1 = max(0, int(fy - sz * 1.9)), min(h, int(fy + sz * 1.9 + 1))
                    if x0 < x1 and y0 < y1:
                        dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - fx) / max(1.0, sz)
                        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - fy) / max(1.0, sz)
                        sp = np.exp(-(dx * dx + dy * dy)) * fade * 0.92
                        canvas[y0:y1, x0:x1] += sp[..., None] * (THREAD_CORE if i % 2 == 0 else SPARK_GOLD)
                        mat_buf[y0:y1, x0:x1][sp > 0.44] = SPARK_M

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
