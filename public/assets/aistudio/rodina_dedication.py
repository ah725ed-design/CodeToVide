from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 905

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.92
GLOW_INTENSITY = 1.02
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
    THREAD_M: "Rodina",
    SPARK_M: "*+^o",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Twilight indigo sky + luminous scarlet thread of fate palette (matching red_string.py)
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

THREAD_CORE = np.array([1.00, 0.62, 0.72], np.float32)
THREAD_RED = np.array([0.98, 0.12, 0.26], np.float32)
NAME_GOLD = np.array([1.00, 0.90, 0.78], np.float32)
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
    pad = int(size * (2.6 if glow_gain > 0 else 1.55)) + 3
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad + 1))
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad + 1))
    if x0 >= x1 or y0 >= y1:
        return
    lx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / max(1.0, size * 0.92)
    ly = (cy - np.arange(y0, y1, dtype=np.float32)[:, None]) / max(1.0, size * 0.96) + 0.10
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
        self.moon_y = height * 0.165
        self.name_y = height * 0.375
        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)

        self._build_backdrop()
        self._build_cursive_name()

        # Twinkling stars in twilight sky
        n_stars = 70
        self.st_x = self.rng.uniform(12.0, width - 12.0, n_stars).astype(np.float32)
        self.st_y = self.rng.uniform(14.0, height * 0.62, n_stars).astype(np.float32)
        self.st_ph = self.rng.uniform(0.0, TAU, n_stars).astype(np.float32)
        self.st_spd = self.rng.uniform(1.4, 3.6, n_stars).astype(np.float32)
        self.st_sz = self.rng.uniform(0.85, 2.0, n_stars).astype(np.float32) * self.s

        # Gentle golden fireflies drifting mostly toward the sides so 'Rodina' stays razor-sharp
        n_ff = 22
        self.ff_x0 = self.rng.uniform(-148.0, 148.0, n_ff).astype(np.float32) * self.s
        self.ff_y0 = self.rng.uniform(0.0, 1.0, n_ff).astype(np.float32)
        self.ff_spd = self.rng.uniform(0.05, 0.14, n_ff).astype(np.float32)
        self.ff_ph = self.rng.uniform(0.0, TAU, n_ff).astype(np.float32)
        self.ff_sz = self.rng.uniform(1.3, 2.5, n_ff).astype(np.float32) * self.s

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        t = np.clip(yy / (h * 0.80), 0.0, 1.0)
        bg = np.where(
            (t < 0.55)[..., None],
            mix(SKY_TOP, SKY_MID, np.clip(t / 0.55, 0.0, 1.0)),
            mix(SKY_MID, SKY_HORIZ, np.clip((t - 0.55) / 0.45, 0.0, 1.0)),
        )

        # Soft dreamy crescent moon halo
        md = np.sqrt((xx - self.moon_x) ** 2 + (yy - self.moon_y) ** 2)
        bg += (np.exp(-(md / (122 * s)) ** 2) * 0.28)[..., None] * MOON_HALO
        bg += (np.exp(-(md / (52 * s)) ** 2) * 0.34)[..., None] * MOON_CREAM

        # Crisp luminous crescent moon
        outer = smoothstep(35.0 * s, 32.5 * s, md)
        cut_d = np.sqrt((xx - (self.moon_x + 13.0 * s)) ** 2 + (yy - (self.moon_y - 8.5 * s)) ** 2)
        inner = smoothstep(28.5 * s, 31.0 * s, cut_d)
        cresc = outer * inner
        bg = bg * (1.0 - cresc[..., None]) + MOON_CREAM * cresc[..., None]

        # Soft misty rose-magenta horizon glow behind where the couple meets
        mist = np.exp(-(((xx - self.cx) / (168 * s)) ** 2 + ((yy - h * 0.725) / (92 * s)) ** 2)) * 0.28
        bg += mist[..., None] * np.array([0.82, 0.26, 0.46], np.float32)

        # Very subtle low distant horizon silhouettes behind the calm flat plain
        nx = xx / max(1.0, w)
        far_ridge = h * 0.724 - (
            12 * np.sin(nx * 5.0 + 0.6) ** 2
            + 8 * np.cos(nx * 9.2 + 1.0) ** 2
        ) * s
        far_m = smoothstep(far_ridge - 2.0, far_ridge + 3.0, yy)
        bg = bg * (1.0 - far_m[..., None]) + HILL_FAR * far_m[..., None]

        # Completely flat, serene ground horizon line so both lovers walk across level earth
        self.ground_y = h * 0.738
        near_m = smoothstep(self.ground_y - 1.5, self.ground_y + 1.8, yy)
        bg = bg * (1.0 - near_m[..., None]) + HILL_NEAR * near_m[..., None]

        # Soft moonlight rose-magenta sheen along the flat ground horizon
        rim_edge = np.exp(-((yy - self.ground_y) / (2.4 * s)) ** 2) * 0.34
        bg += rim_edge[..., None] * BODY_RIM

        # Gentle reflective glow pool right on the flat ground surface beneath the couple
        ground_ref = (
            np.exp(-(((xx - self.cx) / (115 * s)) ** 2 + ((yy - (self.ground_y + 12 * s)) / (26 * s)) ** 2))
            * near_m
            * 0.16
        )
        bg += ground_ref[..., None] * np.array([0.88, 0.32, 0.52], np.float32)

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), HILL_M, np.uint8)
        self.base_mat[cresc > 0.45] = MOON_M

    @staticmethod
    def _catmull_rom_chain(ctrl_pts, samples_per_seg: int = 12):
        """Returns densely sampled smooth spline points with (x, y, pressure)."""
        pts = np.asarray(ctrl_pts, dtype=np.float32)
        n = len(pts)
        if n < 2:
            return pts
        padded = np.vstack([pts[0:1] * 2.0 - pts[1:2], pts, pts[-1:] * 2.0 - pts[-2:-1]])
        out = []
        for i in range(n - 1):
            p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
            for j in range(samples_per_seg):
                t = j / samples_per_seg
                t2 = t * t
                t3 = t2 * t
                val = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                out.append(val)
        out.append(pts[-1])
        return np.asarray(out, dtype=np.float32)

    @staticmethod
    def _cubic_bezier(p0, p1, p2, p3, samples: int = 34):
        pts = []
        for i in range(samples + 1):
            t = i / samples
            u = 1.0 - t
            x = (u**3) * p0[0] + 3 * (u**2) * t * p1[0] + 3 * u * (t**2) * p2[0] + (t**3) * p3[0]
            y = (u**3) * p0[1] + 3 * (u**2) * t * p1[1] + 3 * u * (t**2) * p2[1] + (t**3) * p3[1]
            pts.append((float(x), float(y)))
        return pts

    def _build_cursive_name(self) -> None:
        """Builds one continuous flowing italic cursive thread spelling 'Rodina'."""
        s = self.s
        x0 = self.cx - 148.0 * s
        y0 = self.name_y - 43.0 * s
        W = 296.0 * s
        H = 92.0 * s

        # Single continuous cursive ribbon: left thread enters bottom-left curl of 'R',
        # weaves R -> o -> d -> i -> n -> a without breaking, and exits tail of 'a'
        # straight to the right lover's hand!
        raw_strokes = [
            # R — enters smoothly from lower-left red thread, tall slanted stem,
            # clean sweeping bowl, waist loop, diagonal leg curving directly into 'o'
            [
                (0.015, 0.79, 0.74),
                (0.056, 0.78, 0.92),
                (0.085, 0.50, 1.08),
                (0.114, 0.17, 0.96),
                (0.176, 0.12, 0.88),
                (0.228, 0.21, 1.12),
                (0.214, 0.37, 1.16),
                (0.116, 0.45, 0.82),
                (0.164, 0.50, 1.02),
                (0.204, 0.68, 1.20),
                (0.236, 0.78, 0.86),
                (0.282, 0.62, 0.68),
                (0.312, 0.44, 0.66),
                (0.368, 0.45, 0.72),
            ],
            # o — rounded italic cursive bowl + flowing top bridge into 'd'
            [
                (0.368, 0.45, 0.72),
                (0.312, 0.44, 0.92),
                (0.278, 0.58, 1.18),
                (0.292, 0.75, 1.14),
                (0.352, 0.77, 0.92),
                (0.392, 0.61, 0.78),
                (0.376, 0.45, 0.70),
                (0.415, 0.50, 0.65),
                (0.468, 0.45, 0.64),
                (0.515, 0.46, 0.72),
            ],
            # d — rounded bowl sweeping seamlessly up into tall cursive ascender loop & downstem
            [
                (0.515, 0.46, 0.74),
                (0.452, 0.45, 0.96),
                (0.418, 0.60, 1.18),
                (0.434, 0.76, 1.12),
                (0.495, 0.76, 0.90),
                (0.542, 0.56, 0.75),
                (0.578, 0.18, 0.72),
                (0.556, 0.08, 0.68),
                (0.530, 0.22, 1.05),
                (0.528, 0.62, 1.24),
                (0.546, 0.77, 0.95),
                (0.596, 0.62, 0.68),
            ],
            # i — delicate rising connector, crisp downstroke, gentle upward sweep into 'n'
            [
                (0.596, 0.62, 0.66),
                (0.628, 0.44, 0.78),
                (0.614, 0.68, 1.18),
                (0.630, 0.77, 0.92),
                (0.678, 0.60, 0.68),
            ],
            # n — two connected flowing cursive arches sweeping smoothly into 'a'
            [
                (0.678, 0.60, 0.66),
                (0.706, 0.44, 0.92),
                (0.692, 0.75, 1.18),
                (0.704, 0.56, 0.76),
                (0.748, 0.44, 0.88),
                (0.776, 0.49, 1.15),
                (0.768, 0.72, 1.18),
                (0.790, 0.77, 0.88),
                (0.832, 0.61, 0.68),
                (0.864, 0.45, 0.66),
                (0.922, 0.46, 0.72),
            ],
            # a — rounded cursive bowl + crisp italic stem ending in graceful exit tail
            [
                (0.922, 0.46, 0.72),
                (0.864, 0.45, 0.96),
                (0.832, 0.60, 1.18),
                (0.848, 0.76, 1.12),
                (0.902, 0.75, 0.88),
                (0.942, 0.56, 0.74),
                (0.946, 0.45, 0.98),
                (0.930, 0.72, 1.18),
                (0.958, 0.78, 0.90),
                (1.005, 0.65, 0.72),
            ],
        ]

        segments = []
        total_len = 0.0
        for ctrl in raw_strokes:
            curve = self._catmull_rom_chain(ctrl, samples_per_seg=10)
            xs = x0 + curve[:, 0] * W
            ys = y0 + curve[:, 1] * H
            ws = np.clip(curve[:, 2], 0.58, 1.32)
            for i in range(len(xs) - 1):
                p1 = (float(xs[i]), float(ys[i]))
                p2 = (float(xs[i + 1]), float(ys[i + 1]))
                dlen = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if dlen < 0.25:
                    continue
                segments.append((total_len, total_len + dlen, p1, p2, float(ws[i])))
                total_len += dlen

        self.name_segments = segments
        self.name_total_len = max(1.0, total_len)
        self.name_x0 = x0
        self.name_x1 = x0 + W
        self.name_top = y0
        self.name_bot = y0 + H * 0.80
        self.name_entry_xy = (float(x0 + 0.015 * W), float(y0 + 0.79 * H))
        self.name_exit_xy = (float(x0 + 1.005 * W), float(y0 + 0.65 * H))
        self.i_dot_xy = (float(x0 + 0.644 * W), float(y0 + 0.305 * H))

    def _compute_lovers_pose(self, t_sec: float, lean_u: float, walk_u: float, hug_u: float):
        """Computes positions and limb targets for walking together across flat ground into a warm hug."""
        s = self.s
        g = self.ground_y
        walk_env = math.sin(walk_u * math.pi)
        bob = abs(math.sin(t_sec * 6.0)) * 2.5 * s * walk_env
        stride = math.sin(t_sec * 6.0) * 8.5 * s * walk_env
        hug_sway = math.sin(t_sec * 1.4) * 1.8 * s * hug_u

        # Smooth travel from starting edges toward center embrace
        mx_start = self.width * (0.205 + 0.025 * lean_u)
        wx_start = self.width * (0.795 - 0.025 * lean_u)
        mx = mx_start + ((self.cx - 10.5 * s) - mx_start) * walk_u + hug_sway
        wx = wx_start + ((self.cx + 10.5 * s) - wx_start) * walk_u + hug_sway

        m_hip = g - 52.0 * s - bob
        m_sh = m_hip - 39.0 * s
        m_lean = (4.0 + 4.5 * lean_u) * s * (1.0 - hug_u) + 2.2 * s * hug_u
        m_head = (mx + m_lean, m_sh - 16.5 * s + 1.0 * s * hug_u)

        w_waist = g - 55.0 * s - bob
        w_sh = w_waist - 27.0 * s
        w_lean = -(4.0 + 4.5 * lean_u) * s * (1.0 - hug_u) - 1.8 * s * hug_u
        w_head = (wx + w_lean, w_sh - 13.0 * s + 1.0 * s * hug_u)

        # Outstretched hands blend smoothly into wrapped embrace positions
        l_hand_reach = (mx + 42.0 * s + m_lean * 0.6, m_sh + 12.0 * s + math.sin(t_sec * 1.5) * 2.0 * s)
        l_hand_hug = (wx + 7.5 * s, w_waist - 8.0 * s)
        l_hand = (
            l_hand_reach[0] + (l_hand_hug[0] - l_hand_reach[0]) * hug_u,
            l_hand_reach[1] + (l_hand_hug[1] - l_hand_reach[1]) * hug_u,
        )

        r_hand_reach = (wx - 40.0 * s + w_lean * 0.6, w_sh + 11.0 * s + math.cos(t_sec * 1.5) * 2.0 * s)
        r_hand_hug = (mx - 6.5 * s, m_sh + 6.0 * s)
        r_hand = (
            r_hand_reach[0] + (r_hand_hug[0] - r_hand_reach[0]) * hug_u,
            r_hand_reach[1] + (r_hand_hug[1] - r_hand_reach[1]) * hug_u,
        )

        return {
            "mx": mx,
            "wx": wx,
            "g": g,
            "m_hip": m_hip,
            "m_sh": m_sh,
            "m_lean": m_lean,
            "m_head": m_head,
            "w_waist": w_waist,
            "w_sh": w_sh,
            "w_lean": w_lean,
            "w_head": w_head,
            "l_hand": l_hand,
            "r_hand": r_hand,
            "stride": stride,
            "hug_u": hug_u,
            "walk_env": walk_env,
        }

    def _draw_lovers(self, canvas: np.ndarray, mat_buf: np.ndarray, pose: dict, t_sec: float, bf: float, red_glow: float):
        """Draws silhouetted man & woman walking together across flat ground and embracing warmly."""
        s = self.s
        mx, wx, g = pose["mx"], pose["wx"], pose["g"]
        m_hip, m_sh, m_lean, m_head = pose["m_hip"], pose["m_sh"], pose["m_lean"], pose["m_head"]
        w_waist, w_sh, w_lean, w_head = pose["w_waist"], pose["w_sh"], pose["w_lean"], pose["w_head"]
        l_hand, r_hand = pose["l_hand"], pose["r_hand"]
        stride = pose["stride"]
        hug_u = pose["hug_u"]
        sway = math.sin(t_sec * 1.4) * 2.0 * s

        rim_col = mix(BODY_DARK, BODY_RIM, np.float32(0.44 + 0.50 * red_glow)) * bf
        body_col = BODY_DARK * bf

        # --- LEFT LOVER (Man in long coat + fluttering crimson scarf) ---
        coat_pts = [
            (mx - 10.5 * s, m_sh),
            (mx + 12.0 * s + m_lean * 0.4, m_sh),
            (mx + 14.5 * s + m_lean * 0.2, g - 9.0 * s),
            (mx - 16.5 * s - sway * 0.35 * (1.0 - 0.5 * hug_u), g - 7.0 * s),
        ]
        fill_poly(canvas, mat_buf, coat_pts, body_col, BODY_M)
        draw_line(canvas, mat_buf, (mx - 4.5 * s, m_hip), (mx - 6.5 * s - stride, g), 4.6 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, (mx + 4.5 * s, m_hip), (mx + 7.0 * s + stride, g), 4.6 * s, body_col, BODY_M)
        draw_circle(canvas, mat_buf, m_head[0], m_head[1], 10.5 * s, body_col, BODY_M)

        # Rim highlight along man's left outer silhouette & head
        draw_line(canvas, mat_buf, (mx - 10.5 * s, m_sh + 2 * s), (mx - 15.5 * s, g - 12 * s), 1.4 * s, rim_col, BODY_M, 0.72 * (0.3 + 0.7 * hug_u))
        draw_line(canvas, mat_buf, (mx + 12.0 * s + m_lean * 0.4, m_sh + 2 * s), (mx + 14.0 * s + m_lean * 0.2, g - 12 * s), 1.5 * s, rim_col, BODY_M, 0.80 * (1.0 - 0.6 * hug_u))
        draw_line(canvas, mat_buf, (m_head[0] - 6.5 * s, m_head[1] - 6.5 * s), (m_head[0] - 9.5 * s, m_head[1] + 4.0 * s), 1.3 * s, rim_col, BODY_M, 0.70)
        draw_line(canvas, mat_buf, (m_head[0] + 6.0 * s, m_head[1] - 6.0 * s), (m_head[0] + 9.0 * s, m_head[1] + 3.5 * s), 1.3 * s, rim_col, BODY_M, 0.78)

        # Flowing crimson scarf streaming gently left behind him
        sc_a = (mx - 4.0 * s + m_lean * 0.3, m_sh + 2.0 * s)
        sc_b = (sc_a[0] - 20.0 * s, sc_a[1] + 8.0 * s + math.sin(t_sec * 3.1) * 4.5 * s)
        sc_c = (sc_a[0] - 38.0 * s, sc_a[1] + 15.0 * s + math.sin(t_sec * 3.1 + 1.2) * 7.5 * s)
        draw_line(canvas, mat_buf, sc_a, sc_b, 3.2 * s, SCARF_RED * bf, THREAD_M)
        draw_line(canvas, mat_buf, sc_b, sc_c, 2.4 * s, SCARF_RED * 0.85 * bf, THREAD_M)

        # --- RIGHT LOVER (Woman in flowing dress + long wind-swept hair) ---
        dress_wave = math.sin(t_sec * 2.3) * 6.0 * s
        skirt_pts = [
            (wx - 7.5 * s + w_lean * 0.3, w_waist),
            (wx + 7.5 * s + w_lean * 0.3, w_waist),
            (wx + 27.0 * s + dress_wave, g - 2.0 * s),
            (wx + 9.0 * s + dress_wave * 0.35, g + 1.5 * s),
            (wx - 14.5 * s, g - 1.0 * s),
        ]
        fill_poly(canvas, mat_buf, skirt_pts, body_col, BODY_M)
        torso_pts = [
            (wx - 8.5 * s + w_lean * 0.5, w_sh),
            (wx + 8.5 * s + w_lean * 0.5, w_sh),
            (wx + 6.5 * s + w_lean * 0.3, w_waist + 2.0 * s),
            (wx - 6.5 * s + w_lean * 0.3, w_waist + 2.0 * s),
        ]
        fill_poly(canvas, mat_buf, torso_pts, body_col, BODY_M)
        draw_circle(canvas, mat_buf, w_head[0], w_head[1], 9.8 * s, body_col, BODY_M)

        # Flowing windswept hair curving gently right
        h_a = (w_head[0] + 6.0 * s, w_head[1] - 4.0 * s)
        h_b = (w_head[0] + 20.0 * s, w_head[1] + 6.0 * s + math.sin(t_sec * 2.6) * 4.0 * s)
        h_c = (w_head[0] + 34.0 * s, w_head[1] + 18.0 * s + math.sin(t_sec * 2.6 + 1.0) * 6.5 * s)
        draw_line(canvas, mat_buf, h_a, h_b, 4.2 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, h_b, h_c, 2.8 * s, body_col, BODY_M)

        # Delicate rim highlights defining woman's silhouette & head clearly during hug
        draw_line(canvas, mat_buf, (wx - 8.0 * s + w_lean * 0.5, w_sh + 2 * s), (wx - 13.5 * s, g - 6 * s), 1.5 * s, rim_col, BODY_M, 0.80 * (1.0 - 0.55 * hug_u))
        draw_line(canvas, mat_buf, (wx + 8.5 * s + w_lean * 0.5, w_sh + 3 * s), (wx + 24.5 * s + dress_wave * 0.8, g - 8 * s), 1.4 * s, rim_col, BODY_M, 0.72)
        draw_line(canvas, mat_buf, (w_head[0] - 6.0 * s, w_head[1] - 5.5 * s), (w_head[0] - 9.0 * s, w_head[1] + 3.5 * s), 1.3 * s, rim_col, BODY_M, 0.78)
        draw_line(canvas, mat_buf, (w_head[0] + 5.5 * s, w_head[1] - 6.0 * s), (w_head[0] + 8.8 * s, w_head[1] + 3.5 * s), 1.3 * s, rim_col, BODY_M, 0.75)

        # Man's arm (reaches forward then wraps gently across her back/waist in the hug)
        m_elb = (
            (mx + 25.0 * s + m_lean * 0.5) * (1.0 - hug_u) + (mx + 14.0 * s) * hug_u,
            (m_sh + 13.0 * s) * (1.0 - hug_u) + (m_sh + 22.0 * s) * hug_u,
        )
        draw_line(canvas, mat_buf, (mx + 8.0 * s + m_lean * 0.4, m_sh + 5.0 * s), m_elb, 3.6 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, m_elb, l_hand, 3.1 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, m_elb, l_hand, 1.35 * s, rim_col, BODY_M, 0.86)

        # Woman's arm (reaches forward then curves lovingly up around his shoulder/neck)
        w_elb = (
            (wx - 23.0 * s + w_lean * 0.5) * (1.0 - hug_u) + (wx - 8.5 * s) * hug_u,
            (w_sh + 12.0 * s) * (1.0 - hug_u) + (w_sh + 2.0 * s) * hug_u,
        )
        draw_line(canvas, mat_buf, (wx - 7.0 * s + w_lean * 0.5, w_sh + 5.0 * s), w_elb, 3.1 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, w_elb, r_hand, 2.7 * s, body_col, BODY_M)
        draw_line(canvas, mat_buf, w_elb, r_hand, 1.3 * s, rim_col, BODY_M, 0.86)

    def _build_wrap_coils(self, pose: dict, walk_u: float, hug_u: float, wrap_u: float, t_sec: float):
        """Builds organic 3D elliptical spiral coils wrapping smoothly around the couple."""
        s = self.s
        couple_cx = (pose["mx"] + pose["wx"]) * 0.5
        top_y = pose["m_sh"] + 16.0 * s
        bot_y = pose["g"] - 22.0 * s
        # Radius tightens warmly around both silhouettes as they embrace
        rx = (42.0 - 11.5 * hug_u) * s
        ry = 8.5 * s
        turns = 2.35
        n_steps = 112
        phase = t_sec * 0.55 * hug_u
        pts = []
        for i in range(n_steps + 1):
            frac = i / n_steps
            if frac > wrap_u:
                break
            theta = math.pi + frac * turns * TAU + phase * 0.30
            px = couple_cx + math.cos(theta) * rx
            py = top_y + (bot_y - top_y) * frac + math.sin(theta) * ry + math.cos(theta) * 5.0 * s
            depth = math.sin(theta)  # < 0 behind lovers, >= 0 in front of lovers
            pts.append((px, py, depth))
        return pts, (couple_cx - rx, top_y + 8.0 * s), (couple_cx + rx, top_y + 18.0 * s)

    def _draw_wrap_layer(self, canvas: np.ndarray, mat_buf: np.ndarray, coil_pts, front: bool, t_sec: float) -> None:
        """Draws either the back half (behind lovers) or front half (in front of lovers) of the wrapping red thread."""
        if len(coil_pts) < 2:
            return
        s = self.s
        pulse = 0.88 + 0.12 * math.sin(t_sec * 3.0)
        for i in range(len(coil_pts) - 1):
            x1, y1, d1 = coil_pts[i]
            x2, y2, d2 = coil_pts[i + 1]
            is_front = (d1 + d2) * 0.5 >= 0.0
            if is_front != front:
                continue
            p1, p2 = (x1, y1), (x2, y2)
            if front:
                draw_line(canvas, mat_buf, p1, p2, 3.2 * s, THREAD_RED * (0.28 * pulse), THREAD_M, 1.0, add=True)
                draw_line(canvas, mat_buf, p1, p2, 1.45 * s, THREAD_RED, THREAD_M, 0.96)
                draw_line(canvas, mat_buf, p1, p2, 0.72 * s, THREAD_CORE, SPARK_M, 0.95)
            else:
                draw_line(canvas, mat_buf, p1, p2, 2.4 * s, THREAD_RED * (0.16 * pulse), THREAD_M, 1.0, add=True)
                draw_line(canvas, mat_buf, p1, p2, 1.2 * s, THREAD_RED * 0.70, THREAD_M, 0.88)

    def _draw_continuous_thread_name(
        self,
        canvas: np.ndarray,
        mat_buf: np.ndarray,
        l_anchor: tuple[float, float],
        r_anchor: tuple[float, float],
        left_u: float,
        name_u: float,
        right_u: float,
        walk_u: float,
        hug_u: float,
        t_sec: float,
    ) -> None:
        """Draws one unbroken red thread rising from the left side, weaving cursive 'Rodina', and descending to the right side."""
        s = self.s
        w, h = self.width, self.height

        # Glowing anchor knots softly glowing while reaching (fade subtly once merged into wrap coils)
        knot_alpha = 0.92 * (1.0 - 0.55 * hug_u)
        for pt in (l_anchor, r_anchor):
            draw_circle(canvas, mat_buf, pt[0], pt[1], 3.3 * s, THREAD_RED, THREAD_M, knot_alpha)
            draw_circle(canvas, mat_buf, pt[0], pt[1], 1.6 * s, THREAD_CORE, SPARK_M, knot_alpha)

        breeze_l = math.sin(t_sec * 1.9) * 4.5 * s
        breeze_r = math.cos(t_sec * 1.7) * 4.5 * s

        # Outwardly billowing control points keep the sky ribbons framing the couple gracefully as they walk to center
        l_p1 = (l_anchor[0] - (8.0 + 42.0 * walk_u) * s, l_anchor[1] - (68.0 - 12.0 * walk_u) * s + breeze_l * 0.4)
        l_p2 = (self.name_x0 - (30.0 - 6.0 * walk_u) * s, self.name_entry_xy[1] + (24.0 + 14.0 * walk_u) * s - breeze_l)
        left_pts = self._cubic_bezier(l_anchor, l_p1, l_p2, self.name_entry_xy, samples=34)

        r_p1 = (self.name_exit_xy[0] + (30.0 - 6.0 * walk_u) * s, self.name_exit_xy[1] + (28.0 + 14.0 * walk_u) * s + breeze_r)
        r_p2 = (r_anchor[0] + (8.0 + 42.0 * walk_u) * s, r_anchor[1] - (72.0 - 12.0 * walk_u) * s - breeze_r * 0.4)
        right_pts = self._cubic_bezier(self.name_exit_xy, r_p1, r_p2, r_anchor, samples=34)

        def build_ribbon_segs(pts, wscale: float = 0.72):
            segs = []
            acc = 0.0
            for i in range(len(pts) - 1):
                p1, p2 = pts[i], pts[i + 1]
                dlen = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if dlen < 0.25:
                    continue
                segs.append((acc, acc + dlen, p1, p2, wscale))
                acc += dlen
            return segs, max(1.0, acc)

        l_segs, l_len = build_ribbon_segs(left_pts, 0.74)
        r_segs, r_len = build_ribbon_segs(right_pts, 0.74)

        pulse = 0.90 + 0.10 * math.sin(t_sec * 3.0)
        sweep_t = ((t_sec * 0.30) % 1.40) - 0.20
        sweep_x = (self.name_x0 - 28.0 * s) + ((self.name_x1 + 28.0 * s) - (self.name_x0 - 28.0 * s)) * sweep_t
        shimmer_on = ease(5.0, 6.0, t_sec)
        breath = 0.94 + 0.08 * math.sin(t_sec * 2.1)

        def draw_segment_chain(segs, max_dist: float, is_name: bool):
            tip = None
            for d0, d1, p1, p2, wscale in segs:
                if d0 >= max_dist:
                    break
                if d1 > max_dist:
                    frac = (max_dist - d0) / max(1e-4, d1 - d0)
                    q = (p1[0] + (p2[0] - p1[0]) * frac, p1[1] + (p2[1] - p1[1]) * frac)
                else:
                    q = p2
                tip = q
                mid_x = (p1[0] + q[0]) * 0.5
                shimmer = math.exp(-((mid_x - sweep_x) / (24.0 * s)) ** 2) * shimmer_on
                if is_name:
                    r_glow = (3.7 * wscale) * s
                    r_red = (1.72 * wscale) * s
                    r_core = (0.88 * wscale) * s
                    core_col = NAME_GOLD * breath + np.array([1.0, 0.97, 0.95], np.float32) * (shimmer * 0.55)
                else:
                    r_glow = 3.5 * s
                    r_red = 1.55 * s
                    r_core = 0.80 * s
                    core_col = THREAD_CORE * pulse + np.array([1.0, 0.94, 0.92], np.float32) * (shimmer * 0.48)
                draw_line(canvas, mat_buf, p1, q, r_glow, THREAD_RED * (0.24 * pulse), THREAD_M, 1.0, add=True)
                draw_line(canvas, mat_buf, p1, q, r_red, THREAD_RED, THREAD_M, 0.96)
                draw_line(canvas, mat_buf, p1, q, r_core, core_col, THREAD_M, 0.95)
            return tip

        active_tip = None
        if left_u > 0.01:
            tip = draw_segment_chain(l_segs, l_len * left_u, is_name=False)
            if left_u < 0.995:
                active_tip = tip
        if name_u > 0.01:
            tip = draw_segment_chain(self.name_segments, self.name_total_len * name_u, is_name=True)
            if name_u < 0.995:
                active_tip = tip
        if right_u > 0.01:
            tip = draw_segment_chain(r_segs, r_len * right_u, is_name=False)
            if right_u < 0.995:
                active_tip = tip

        # Clean glowing pearl-crimson dot above the cursive 'i'
        dot_u = ease(0.68, 0.84, name_u)
        if dot_u > 0.03:
            dot_pulse = 0.90 + 0.14 * math.sin(t_sec * 3.1)
            draw_circle(canvas, mat_buf, self.i_dot_xy[0], self.i_dot_xy[1], 4.8 * s * dot_u, THREAD_RED * 0.45, THREAD_M, dot_u)
            draw_circle(canvas, mat_buf, self.i_dot_xy[0], self.i_dot_xy[1], 2.7 * s * dot_u * dot_pulse, THREAD_RED, THREAD_M, dot_u)
            draw_circle(canvas, mat_buf, self.i_dot_xy[0], self.i_dot_xy[1], 1.45 * s * dot_u * dot_pulse, NAME_GOLD, SPARK_M, dot_u)

        # Sparkling silk-light flare tracking the active growing tip
        if active_tip is not None:
            px, py = active_tip
            gl_r = int(20 * s)
            x0, x1_b = max(0, int(px - gl_r)), min(w, int(px + gl_r + 1))
            y0, y1_b = max(0, int(py - gl_r)), min(h, int(py + gl_r + 1))
            if x0 < x1_b and y0 < y1_b:
                ldx = np.arange(x0, x1_b, dtype=np.float32)[None, :] - px
                ldy = np.arange(y0, y1_b, dtype=np.float32)[:, None] - py
                halo = np.exp(-(ldx * ldx + ldy * ldy) / ((6.5 * s) ** 2)) * 0.65
                ray_h = np.exp(-(np.abs(ldy) / (1.0 * s)) ** 1.5) * np.exp(-np.abs(ldx) / (13 * s)) * 0.95
                ray_v = np.exp(-(np.abs(ldx) / (1.0 * s)) ** 1.5) * np.exp(-np.abs(ldy) / (13 * s)) * 0.95
                sp = halo + ray_h + ray_v
                canvas[y0:y1_b, x0:x1_b] += sp[..., None] * NAME_GOLD
                mat_buf[y0:y1_b, x0:x1_b][sp > 0.38] = SPARK_M

        # Travelling bright golden-white bead gliding continuously along the entire thread once linked
        if right_u >= 0.99:
            full_len = l_len + self.name_total_len + r_len
            travel = ((t_sec * 0.24) % 1.0) * full_len
            bead_xy = None
            if travel < l_len:
                for d0, d1, p1, p2, _ in l_segs:
                    if d0 <= travel <= d1:
                        f = (travel - d0) / max(1e-4, d1 - d0)
                        bead_xy = (p1[0] + (p2[0] - p1[0]) * f, p1[1] + (p2[1] - p1[1]) * f)
                        break
            elif travel < l_len + self.name_total_len:
                nt = travel - l_len
                for d0, d1, p1, p2, _ in self.name_segments:
                    if d0 <= nt <= d1:
                        f = (nt - d0) / max(1e-4, d1 - d0)
                        bead_xy = (p1[0] + (p2[0] - p1[0]) * f, p1[1] + (p2[1] - p1[1]) * f)
                        break
            else:
                rt = travel - l_len - self.name_total_len
                for d0, d1, p1, p2, _ in r_segs:
                    if d0 <= rt <= d1:
                        f = (rt - d0) / max(1e-4, d1 - d0)
                        bead_xy = (p1[0] + (p2[0] - p1[0]) * f, p1[1] + (p2[1] - p1[1]) * f)
                        break
            if bead_xy is not None:
                draw_circle(canvas, mat_buf, bead_xy[0], bead_xy[1], 4.2 * s, THREAD_RED, THREAD_M, 0.72)
                draw_circle(canvas, mat_buf, bead_xy[0], bead_xy[1], 1.9 * s, NAME_GOLD, SPARK_M, 1.0)

    def render(self, t_sec: float):
        h, w = self.height, self.width
        s = self.s

        # Choreography timeline:
        # 0.0 -> 1.0: Starlit twilight sky, crescent moon, flat ground & lovers fade in
        # 0.8 -> 1.8: Red thread rises out of the left lover's outstretched hand
        # 1.7 -> 4.5: Exact same thread weaves cursive handwritten 'Rodina' across the sky
        # 4.4 -> 5.3: Thread exits 'a' and sweeps smoothly down to the right lover's hand
        # 5.4 -> 8.2: Both lovers walk together across the flat ground toward center
        # 6.2 -> 9.4: Red thread gently spirals & wraps around both lovers in 3D silk coils
        # 7.6 -> 9.1: Lovers meet and share a warm embrace bathed in soft rose glow
        bf = ease(0.0, 1.0, t_sec)
        left_u = ease(0.8, 1.8, t_sec)
        name_u = ease(1.7, 4.5, t_sec)
        right_u = ease(4.4, 5.3, t_sec)
        glow_u = ease(3.6, 5.8, t_sec)
        lean_u = ease(4.2, 5.8, t_sec)
        walk_u = ease(5.4, 8.2, t_sec)
        wrap_u = ease(6.2, 9.4, t_sec)
        hug_u = ease(7.6, 9.1, t_sec)

        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Twinkling night stars
        if bf > 0.1:
            for i in range(len(self.st_x)):
                tw = 0.40 + 0.60 * (0.5 + 0.5 * math.sin(t_sec * float(self.st_spd[i]) + float(self.st_ph[i])))
                sx, sy = float(self.st_x[i]), float(self.st_y[i])
                if (sx - self.moon_x) ** 2 + (sy - self.moon_y) ** 2 < (37 * s) ** 2:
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

        pose = self._compute_lovers_pose(t_sec, lean_u, walk_u, hug_u)

        # Soft romantic warm aura behind the floating name
        if glow_u > 0.04:
            hd = np.sqrt(((self.xx - self.cx) / (155 * s)) ** 2 + ((self.yy - self.name_y) / (92 * s)) ** 2)
            canvas += (np.exp(-(hd * hd)) * 0.24 * glow_u)[..., None] * THREAD_RED

        # Warm glowing halo blooming right behind the couple as the thread wraps & they embrace
        if wrap_u > 0.04:
            ccx = (pose["mx"] + pose["wx"]) * 0.5
            ccy = pose["g"] - 56.0 * s
            hd2 = np.sqrt(((self.xx - ccx) / (78 * s)) ** 2 + ((self.yy - ccy) / (72 * s)) ** 2)
            canvas += (np.exp(-(hd2 * hd2)) * (0.28 * wrap_u + 0.14 * hug_u))[..., None] * THREAD_RED

        coil_pts = []
        left_coil_pt = pose["l_hand"]
        right_coil_pt = pose["r_hand"]
        if wrap_u > 0.02:
            coil_pts, left_coil_pt, right_coil_pt = self._build_wrap_coils(pose, walk_u, hug_u, wrap_u, t_sec)
            # Back half of silk coils rendered behind the lovers
            self._draw_wrap_layer(canvas, mat_buf, coil_pts, front=False, t_sec=t_sec)

        # Draw silhouetted lovers walking together across flat ground & embracing
        self._draw_lovers(canvas, mat_buf, pose, t_sec, bf, max(glow_u, hug_u))

        # Front half of silk coils rendered in front of the lovers so the thread visibly binds them
        if wrap_u > 0.02:
            self._draw_wrap_layer(canvas, mat_buf, coil_pts, front=True, t_sec=t_sec)

        # Sky ribbons connect seamlessly from hands -> then glide to left/right wrap coil entry points
        blend = ease(5.5, 7.6, t_sec)
        l_anchor = (
            pose["l_hand"][0] + (left_coil_pt[0] - pose["l_hand"][0]) * blend,
            pose["l_hand"][1] + (left_coil_pt[1] - pose["l_hand"][1]) * blend,
        )
        r_anchor = (
            pose["r_hand"][0] + (right_coil_pt[0] - pose["r_hand"][0]) * blend,
            pose["r_hand"][1] + (right_coil_pt[1] - pose["r_hand"][1]) * blend,
        )
        self._draw_continuous_thread_name(canvas, mat_buf, l_anchor, r_anchor, left_u, name_u, right_u, walk_u, hug_u, t_sec)

        # Rising golden & rose-tinted fireflies drifting gently away from the center of 'Rodina'
        if bf > 0.15:
            ff_alpha = 0.28 + 0.48 * glow_u
            for i in range(len(self.ff_x0)):
                life = (float(self.ff_y0[i]) + t_sec * float(self.ff_spd[i])) % 1.0
                fx = self.cx + float(self.ff_x0[i]) * (0.45 + 0.78 * life) + math.sin(t_sec * 1.9 + float(self.ff_ph[i])) * 12.0 * s
                fy = (self.height * 0.72) - life * (350 * s)
                fade = math.sin(life * math.pi) ** 0.7 * ff_alpha * bf
                if abs(fy - self.name_y) < 42.0 * s and abs(fx - self.cx) < 152.0 * s:
                    fade *= 0.25
                sz = float(self.ff_sz[i])
                x0, x1 = max(0, int(fx - sz * 1.9)), min(w, int(fx + sz * 1.9 + 1))
                y0, y1 = max(0, int(fy - sz * 1.9)), min(h, int(fy + sz * 1.9 + 1))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - fx) / max(1.0, sz)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - fy) / max(1.0, sz)
                    sp = np.exp(-(dx * dx + dy * dy)) * fade * 0.90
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
