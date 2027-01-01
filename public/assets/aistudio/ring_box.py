from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 622

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.90
GLOW_INTENSITY = 1.02
GLOW_TINT = 0.38
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.24
DARKEST_LETTER = 0.025

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.27
BLOOM_CEILING = 1.65
BLOOM_RADII = (1.8, 5.0, 12.5)
BLOOM_GAINS = (0.44, 0.34, 0.22)
BLOOM_TINT = (1.00, 0.93, 0.80)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
STAGE_M = 1
BOX_M = 2
SATIN_M = 3
GOLD_M = 4
GEM_M = 5

WORDS = {
    STAGE_M: "foreverlove",
    BOX_M: "velvetbox",
    SATIN_M: "pureivory",
    GOLD_M: "goldring",
    GEM_M: "*+^o",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Luxury velvet & champagne-gold palette
BG_TOP = np.array([0.02, 0.01, 0.05], np.float32)
BG_LOW = np.array([0.09, 0.03, 0.08], np.float32)
TABLE_BASE = np.array([0.05, 0.02, 0.05], np.float32)

VELVET_DARK = np.array([0.24, 0.02, 0.07], np.float32)
VELVET_MID = np.array([0.54, 0.06, 0.16], np.float32)
VELVET_RIM = np.array([0.86, 0.18, 0.30], np.float32)

SATIN_SHADE = np.array([0.48, 0.40, 0.38], np.float32)
SATIN_CREAM = np.array([0.98, 0.92, 0.84], np.float32)

GOLD_SHADOW = np.array([0.30, 0.16, 0.03], np.float32)
GOLD_MID = np.array([0.92, 0.68, 0.20], np.float32)
GOLD_HI = np.array([1.00, 0.95, 0.70], np.float32)

GEM_DEEP = np.array([0.28, 0.56, 0.82], np.float32)
GEM_BLUE = np.array([0.70, 0.92, 1.00], np.float32)
GEM_FIRE = np.array([1.00, 0.82, 0.96], np.float32)
GEM_WHITE = np.array([1.00, 1.00, 1.00], np.float32)
SPARK_GOLD = np.array([1.00, 0.82, 0.42], np.float32)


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
    c1 = 1.70158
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
    """Rasterizes a convex or simple polygon into float canvas using fast local bounding box."""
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
    col_arr = np.asarray(color, dtype=np.float32)
    dst = canvas[y0:y1, x0:x1]
    if col_arr.ndim == 1:
        if alpha >= 0.999:
            dst[inside] = col_arr
        else:
            dst[inside] = dst[inside] * (1.0 - alpha) + col_arr * alpha
    else:
        dst[inside] = dst[inside] * (1.0 - alpha) + col_arr[inside] * alpha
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
    m = smoothstep(radius + 1.1, max(0.0, radius - 0.6), d) * np.float32(alpha)
    dst = canvas[y0:ye, x0:xe]
    dst[:] = dst * (1.0 - m[..., None]) + np.asarray(color, np.float32) * m[..., None]
    mat_buf[y0:ye, x0:xe][m > 0.35] = mat_id


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.cx = width * 0.50
        self.table_y = height * 0.70
        self.box_y = height * 0.80
        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)

        self._build_backdrop()
        self._build_ring_geometry()

        # Soft golden dust motes rising out of the opened jewelry box
        n_motes = 44
        self.mote_x0 = self.rng.uniform(-78.0, 78.0, n_motes).astype(np.float32) * self.s
        self.mote_y0 = self.rng.uniform(0.0, 1.0, n_motes).astype(np.float32)
        self.mote_spd = self.rng.uniform(0.08, 0.21, n_motes).astype(np.float32)
        self.mote_ph = self.rng.uniform(0.0, TAU, n_motes).astype(np.float32)
        self.mote_sz = self.rng.uniform(1.6, 3.6, n_motes).astype(np.float32) * self.s

        # Soft ambient background bokeh orbs
        self.bokeh = [
            (width * 0.16, height * 0.22, 26 * self.s, 0.14),
            (width * 0.84, height * 0.26, 22 * self.s, 0.13),
            (width * 0.24, height * 0.50, 18 * self.s, 0.10),
            (width * 0.80, height * 0.52, 20 * self.s, 0.11),
            (width * 0.52, height * 0.16, 30 * self.s, 0.10),
        ]

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        t_bg = np.clip(yy / max(1.0, self.table_y), 0.0, 1.0)
        bg = mix(BG_TOP, BG_LOW, t_bg ** 1.15)
        # Soft luxury spotlight pool behind the ring box
        spot = np.exp(-(((xx - self.cx) / (155 * s)) ** 2 + ((yy - h * 0.44) / (185 * s)) ** 2)) * 0.30
        bg += spot[..., None] * VELVET_MID

        # Dark glossy tabletop surface
        tab_m = smoothstep(self.table_y - 2.0, self.table_y + 3.0, yy)
        gt = np.clip((yy - self.table_y) / max(1.0, h - self.table_y), 0.0, 1.0)
        tab_col = TABLE_BASE * (1.25 - 0.55 * gt)[..., None]
        tab_glow = np.exp(-(((xx - self.cx) / (128 * s)) ** 2 + ((yy - self.box_y) / (46 * s)) ** 2)) * 0.38
        tab_col += tab_glow[..., None] * SPARK_GOLD
        bg = bg * (1.0 - tab_m[..., None]) + tab_col * tab_m[..., None]

        # Subtle tabletop horizon line sheen
        edge_line = np.exp(-((yy - self.table_y) / (2.2 * s)) ** 2) * np.exp(-((xx - self.cx) / (190 * s)) ** 2) * 0.32
        bg += edge_line[..., None] * SPARK_GOLD

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), STAGE_M, np.uint8)
        self.base_mat[tab_m > 0.35] = STAGE_M

    def _build_ring_geometry(self) -> None:
        """Precomputes sleek 3D engagement band + cathedral prongs + faceted brilliant diamond."""
        # Band torus in XY plane (hole faces Z when yaw=0 so ring silhouette reads cleanly)
        R = 45.0
        n_u, n_v = 88, 22
        u = np.linspace(0.0, TAU, n_u, endpoint=False, dtype=np.float32)
        v = np.linspace(0.0, TAU, n_v, endpoint=False, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        # Graceful slight taper: thinner at bottom, subtly sculpted near the setting top
        top_factor = np.clip((np.sin(uu) - 0.55) / 0.45, 0.0, 1.0)
        r_x = 5.4 + 1.2 * top_factor   # radial thickness
        r_z = 8.4 - 1.8 * top_factor   # band width (slims gently into prongs)

        x = (R + r_x * np.cos(vv)) * np.cos(uu)
        y = (R + r_x * np.cos(vv)) * np.sin(uu)
        z = r_z * np.sin(vv)
        nx = np.cos(vv) * np.cos(uu)
        ny = np.cos(vv) * np.sin(uu)
        nz = np.sin(vv)

        self.band_pos = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
        self.band_nrm = np.stack([nx, ny, nz], axis=-1).reshape(-1, 3).astype(np.float32)

        # Four slender sculpted gold prongs + tiny gallery collar cradling the diamond
        prong_pts = []
        prong_nrm = []
        for ang in (math.pi * 0.25, math.pi * 0.75, math.pi * 1.25, math.pi * 1.75):
            for t in np.linspace(0.0, 1.0, 11, dtype=np.float32):
                pr = 5.0 + 11.2 * (t ** 0.85)
                px = pr * math.cos(ang)
                pz = pr * math.sin(ang)
                py = R + 2.5 + 24.5 * t
                prong_pts.append([px, py, pz])
                prong_nrm.append([math.cos(ang), 0.28, math.sin(ang)])
        # Small gold gallery seat ring around diamond pavilion waist
        for ang in np.linspace(0.0, TAU, 28, endpoint=False, dtype=np.float32):
            prong_pts.append([9.2 * math.cos(ang), R + 12.0, 9.2 * math.sin(ang)])
            prong_nrm.append([math.cos(ang), 0.0, math.sin(ang)])

        self.prong_pos = np.asarray(prong_pts, dtype=np.float32)
        pn = np.asarray(prong_nrm, dtype=np.float32)
        self.prong_nrm = pn / np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-6)

        # Crisp faceted brilliant-cut solitaire diamond (8-fold crown & pavilion normals for fire)
        gem_pts = []
        gem_nrm = []
        gem_facet = []
        base_y = R + 7.5
        girdle_y = R + 23.0
        table_y = R + 32.0
        girdle_r = 16.2
        table_r = 9.4

        # Pavilion cone facets
        n_fac = 8
        for f_idx, f in enumerate(np.linspace(0.0, TAU, 32, endpoint=False)):
            quant_f = round((f / TAU) * n_fac) * (TAU / n_fac)
            for h_t in np.linspace(0.08, 1.0, 8):
                rad = girdle_r * h_t
                gy = base_y + (girdle_y - base_y) * h_t
                gem_pts.append([rad * math.cos(f), gy, rad * math.sin(f)])
                gem_nrm.append([math.cos(quant_f) * 0.84, -0.54, math.sin(quant_f) * 0.84])
                gem_facet.append((f_idx % 3) * 0.5)
        # Crown sloped facets
        for f_idx, f in enumerate(np.linspace(0.0, TAU, 32, endpoint=False)):
            quant_f = round((f / TAU) * n_fac) * (TAU / n_fac)
            for h_t in np.linspace(0.0, 1.0, 7):
                rad = girdle_r + (table_r - girdle_r) * h_t
                gy = girdle_y + (table_y - girdle_y) * h_t
                gem_pts.append([rad * math.cos(f), gy, rad * math.sin(f)])
                gem_nrm.append([math.cos(quant_f) * 0.62, 0.78, math.sin(quant_f) * 0.62])
                gem_facet.append(((f_idx + 1) % 3) * 0.5)
        # Flat diamond table top
        for rr in np.linspace(0.0, table_r, 6):
            cnt = max(1, int(rr * 2.4))
            for f in np.linspace(0.0, TAU, cnt, endpoint=False):
                gem_pts.append([rr * math.cos(f), table_y, rr * math.sin(f)])
                gem_nrm.append([0.0, 1.0, 0.0])
                gem_facet.append(1.0)

        self.gem_pos = np.asarray(gem_pts, dtype=np.float32)
        gn = np.asarray(gem_nrm, dtype=np.float32)
        self.gem_nrm = gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-6)
        self.gem_facet = np.asarray(gem_facet, dtype=np.float32)

    def _project_box_pt(self, x: float, y: float, z: float, origin_y: float):
        """True 3/4 downward-looking perspective projection (+y up, +z away into screen)."""
        s = self.s
        cam_tilt = 0.42  # ~24 deg looking slightly down onto the jewelry box
        cc, sc = math.cos(cam_tilt), math.sin(cam_tilt)
        persp = 460.0 / max(180.0, 460.0 + z)
        px = self.cx + x * s * persp
        # Subtract (y*cos + z*sin): front (-z) drops LOWER on screen, back (+z) rises HIGHER!
        py = origin_y - (y * cc + z * sc) * s * persp
        return (px, py)

    def _box_front_rim_y(self, origin_y: float) -> float:
        """Screen Y coordinate of the top edge of the box's front wall (for clipping rising ring)."""
        return self._project_box_pt(0.0, 42.0, -52.0, origin_y)[1]

    def _draw_ring_box(
        self,
        canvas: np.ndarray,
        mat_buf: np.ndarray,
        lid_open: float,
        box_glow: float,
        ring_draw_cb=None,
    ) -> None:
        """Draws hinged luxury velvet ring box with true Z-order so ring rises FROM INSIDE."""
        bw, bh, bd = 68.0, 42.0, 52.0  # half-width, base height, half-depth
        origin_y = self.box_y

        def base_pt(x, y, z):
            return self._project_box_pt(x, y, z, origin_y)

        # Soft wide contact shadow right beneath the flat base footprint
        f_bl = base_pt(-bw, 0.0, -bd)
        f_br = base_pt(bw, 0.0, -bd)
        b_b_l = base_pt(-bw, 0.0, bd)
        b_b_r = base_pt(bw, 0.0, bd)
        sh_y = f_bl[1] + 2.0 * self.s
        sh_m = np.exp(-(((self.xx - self.cx) / (86 * self.s)) ** 2 + ((self.yy - sh_y) / (15 * self.s)) ** 2)) * 0.62
        canvas *= (1.0 - sh_m[..., None])

        # Soft warm glossy reflection on tabletop directly beneath the flat bottom front edge
        ref_h = 34.0 * self.s
        rx0 = f_bl[0]
        rx1 = f_br[0]
        y_top_ref = f_bl[1]
        y_bot_ref = min(float(self.height), y_top_ref + ref_h)
        if y_bot_ref > y_top_ref + 1:
            ry0, ry1 = max(0, int(y_top_ref)), min(self.height, int(y_bot_ref))
            lx0, lx1 = max(0, int(rx0 - 2)), min(self.width, int(rx1 + 3))
            if lx0 < lx1 and ry0 < ry1:
                ry_arr = np.arange(ry0, ry1, dtype=np.float32)[:, None]
                rx_arr = np.arange(lx0, lx1, dtype=np.float32)[None, :]
                fade_y = np.clip(1.0 - (ry_arr - y_top_ref) / max(1.0, ref_h), 0.0, 1.0) ** 1.6
                # Horizontal soft mask matching exact base width
                t_x = np.clip((rx_arr - rx0) / max(1.0, rx1 - rx0), 0.0, 1.0)
                fade_x = smoothstep(0.0, 0.12, t_x) * smoothstep(1.0, 0.88, t_x)
                ref_col = VELVET_MID * 0.34 * fade_y[..., None] * fade_x[..., None]
                canvas[ry0:ry1, lx0:lx1] += ref_col

        # Lid hinges along back-top edge of base (y = bh, z = +bd)
        ang = lid_open * 1.82  # swings open smoothly from 0° -> ~104°
        ca, sa = math.cos(ang), math.sin(ang)
        lid_h = 32.0

        def lid_pt(x, ly, lz):
            # ly >= 0 upward from lid bottom rim; lz <= 0 forward from hinge toward front
            ry = ly * ca - lz * sa
            rz = ly * sa + lz * ca
            return self._project_box_pt(x, bh + ry, bd + rz, origin_y)

        # Lid corner points
        l_bl = lid_pt(-bw, lid_h, 0.0)
        l_br = lid_pt(bw, lid_h, 0.0)
        l_fl = lid_pt(-bw, lid_h, -2.0 * bd)
        l_fr = lid_pt(bw, lid_h, -2.0 * bd)
        l_hbl = lid_pt(-bw, 0.0, 0.0)
        l_hbr = lid_pt(bw, 0.0, 0.0)
        l_hfl = lid_pt(-bw, 0.0, -2.0 * bd)
        l_hfr = lid_pt(bw, 0.0, -2.0 * bd)

        # 1) When lid is opening/open, draw the tall hinged lid BEHIND the base cushion & ring
        if ang > 0.06:
            # Outer velvet shell of open lid (behind ivory satin pad)
            fill_poly(canvas, mat_buf, [l_bl, l_br, l_fr, l_fl], VELVET_DARK * 1.05, BOX_M)
            fill_poly(canvas, mat_buf, [l_hbl, l_hfl, l_fl, l_bl], VELVET_DARK * 0.90, BOX_M)
            fill_poly(canvas, mat_buf, [l_hbr, l_hfr, l_fr, l_br], VELVET_DARK * 1.15, BOX_M)

            # Front edge of lid (faces up/away when fully open, visible while opening)
            if ang < 1.15:
                fill_poly(canvas, mat_buf, [l_hfl, l_hfr, l_fr, l_fl], VELVET_MID * 0.98, BOX_M)
                for a, b in ((l_bl, l_br), (l_br, l_fr), (l_fr, l_fl), (l_fl, l_bl)):
                    draw_line(canvas, mat_buf, a, b, 1.5 * self.s, GOLD_MID, GOLD_M, 0.88)

            # Plush crimson inner velvet frame + ivory satin pad inside open lid!
            if ang > 0.24:
                fill_poly(canvas, mat_buf, [l_hbl, l_hbr, l_hfr, l_hfl], VELVET_MID * 1.05, BOX_M)
                p_in = 8.5
                s_bl = lid_pt(-bw + p_in, 0.2, -p_in)
                s_br = lid_pt(bw - p_in, 0.2, -p_in)
                s_fl = lid_pt(-bw + p_in, 0.2, -2.0 * bd + p_in)
                s_fr = lid_pt(bw - p_in, 0.2, -2.0 * bd + p_in)
                satin_col = mix(SATIN_SHADE, SATIN_CREAM, np.float32(np.clip(0.42 + 0.58 * box_glow, 0.0, 1.0)))
                fill_poly(canvas, mat_buf, [s_bl, s_br, s_fr, s_fl], satin_col, SATIN_M)
                # Subtle vertical silk sheen ribbon down center of ivory satin pad
                r_bl = lid_pt(-14.0, 0.3, -p_in)
                r_br = lid_pt(14.0, 0.3, -p_in)
                r_fl = lid_pt(-14.0, 0.3, -2.0 * bd + p_in)
                r_fr = lid_pt(14.0, 0.3, -2.0 * bd + p_in)
                fill_poly(canvas, mat_buf, [r_bl, r_br, r_fr, r_fl], SATIN_CREAM * (0.95 + 0.15 * box_glow), SATIN_M, 0.45)

                # Gold inner bezel frame around open lid mouth
                draw_line(canvas, mat_buf, l_hfl, l_hfr, 2.1 * self.s, GOLD_HI, GOLD_M, 0.95)
                draw_line(canvas, mat_buf, l_hbl, l_hfl, 1.7 * self.s, GOLD_MID, GOLD_M, 0.90)
                draw_line(canvas, mat_buf, l_hbr, l_hfr, 1.7 * self.s, GOLD_MID, GOLD_M, 0.90)
                # Outer top velvet cap highlight line
                draw_line(canvas, mat_buf, l_hfl, l_fl, 1.3 * self.s, VELVET_RIM, BOX_M, 0.72)
                draw_line(canvas, mat_buf, l_hfr, l_fr, 1.3 * self.s, VELVET_RIM, BOX_M, 0.72)

        # 2) BASE top rim & recessed velvet cushion + slot
        b_fl = base_pt(-bw, bh, -bd)
        b_fr = base_pt(bw, bh, -bd)
        b_bl = base_pt(-bw, bh, bd)
        b_br = base_pt(bw, bh, bd)

        fill_poly(canvas, mat_buf, [b_bl, b_br, b_fr, b_fl], VELVET_DARK * 0.88, BOX_M)
        if ang > 0.10:
            pad_in = 8.0
            i_fl = base_pt(-bw + pad_in, bh + 0.6, -bd + pad_in)
            i_fr = base_pt(bw - pad_in, bh + 0.6, -bd + pad_in)
            i_bl = base_pt(-bw + pad_in, bh + 0.6, bd - pad_in)
            i_br = base_pt(bw - pad_in, bh + 0.6, bd - pad_in)
            cush_col = mix(VELVET_DARK * 1.15, VELVET_MID * 1.25, np.float32(box_glow))
            fill_poly(canvas, mat_buf, [i_bl, i_br, i_fr, i_fl], cush_col, BOX_M)
            # Soft warm golden pool reflected on the cushion right around the slot
            slot_l = base_pt(-28.0, bh + 1.0, 0.0)
            slot_r = base_pt(28.0, bh + 1.0, 0.0)
            draw_line(canvas, mat_buf, slot_l, slot_r, 3.8 * self.s, np.array([0.03, 0.00, 0.02], np.float32), BOX_M)
            if box_glow > 0.05:
                draw_line(canvas, mat_buf, slot_l, slot_r, 2.0 * self.s, SPARK_GOLD * 0.85, GOLD_M, box_glow * 0.72)

        # 3) Draw the spinning RING here if emerging from inside the slot so the front wall masks its submerged half!
        if ring_draw_cb is not None:
            ring_draw_cb(self._box_front_rim_y(origin_y))

        # 4) BASE outer front wall (drawn AFTER submerged ring half — true depth occlusion!)
        # Note: back bottom is strictly behind front face so NO side triangles ever stick out below!
        fill_poly(canvas, mat_buf, [f_bl, f_br, b_fr, b_fl], VELVET_MID * 0.96, BOX_M)
        # Subtle luxury darker lower gradient on front velvet wall
        mid_l = base_pt(-bw, bh * 0.38, -bd)
        mid_r = base_pt(bw, bh * 0.38, -bd)
        fill_poly(canvas, mat_buf, [f_bl, f_br, mid_r, mid_l], VELVET_DARK * 1.15, BOX_M, 0.58)
        # Crisp brushed gold rim trims & velvet corner bevel highlights
        draw_line(canvas, mat_buf, b_fl, b_fr, 2.0 * self.s, GOLD_HI * 0.94, GOLD_M, 0.96)
        draw_line(canvas, mat_buf, f_bl, f_br, 1.9 * self.s, GOLD_SHADOW * 1.65, GOLD_M, 0.88)
        draw_line(canvas, mat_buf, b_fl, f_bl, 1.6 * self.s, VELVET_RIM, BOX_M, 0.72)
        draw_line(canvas, mat_buf, b_fr, f_br, 1.6 * self.s, VELVET_RIM * 0.85, BOX_M, 0.65)
        draw_line(canvas, mat_buf, b_bl, b_fl, 1.5 * self.s, GOLD_MID, GOLD_M, 0.75)
        draw_line(canvas, mat_buf, b_br, b_fr, 1.5 * self.s, GOLD_MID, GOLD_M, 0.75)

        # Center brass clasp plate on front seam
        lp = base_pt(0.0, bh - 3.5, -bd - 1.2)
        draw_line(canvas, mat_buf, (lp[0] - 10 * self.s, lp[1]), (lp[0] + 10 * self.s, lp[1]), 3.0 * self.s, GOLD_HI, GOLD_M)
        draw_line(canvas, mat_buf, (lp[0] - 7 * self.s, lp[1] + 2.2 * self.s), (lp[0] + 7 * self.s, lp[1] + 2.2 * self.s), 1.4 * self.s, GOLD_SHADOW * 1.5, GOLD_M)

        # 5) When lid is fully closed, draw the plush closed dome-top lid right over the base seam
        if ang <= 0.06:
            fill_poly(canvas, mat_buf, [l_bl, l_br, l_fr, l_fl], VELVET_MID * 1.12, BOX_M)
            fill_poly(canvas, mat_buf, [l_hfl, l_hfr, l_fr, l_fl], VELVET_MID * 1.02, BOX_M)
            # Subtle velvet highlight pillow sheen across closed lid top
            c_tl = lid_pt(-bw + 12, lid_h + 0.5, -14)
            c_tr = lid_pt(bw - 12, lid_h + 0.5, -14)
            c_fl = lid_pt(-bw + 12, lid_h + 0.5, -2.0 * bd + 14)
            c_fr = lid_pt(bw - 12, lid_h + 0.5, -2.0 * bd + 14)
            fill_poly(canvas, mat_buf, [c_tl, c_tr, c_fr, c_fl], VELVET_RIM * 0.72, BOX_M, 0.38)
            for a, b in ((l_bl, l_br), (l_br, l_fr), (l_fr, l_fl), (l_fl, l_bl)):
                draw_line(canvas, mat_buf, a, b, 1.7 * self.s, GOLD_MID, GOLD_M, 0.90)
            draw_line(canvas, mat_buf, l_hfl, l_hfr, 2.2 * self.s, GOLD_HI, GOLD_M, 0.96)
            clasp = lid_pt(0.0, 2.5, -2.0 * bd - 1.2)
            draw_line(canvas, mat_buf, (clasp[0] - 10 * self.s, clasp[1]), (clasp[0] + 10 * self.s, clasp[1]), 2.8 * self.s, GOLD_HI, GOLD_M)

    def _draw_spinning_ring(
        self,
        canvas: np.ndarray,
        mat_buf: np.ndarray,
        center_x: float,
        center_y: float,
        scale: float,
        yaw: float,
        pitch: float,
        alpha: float,
        t_sec: float,
        clip_below_y: float | None = None,
    ) -> tuple[float, float]:
        """Draws true 3D spinning gold engagement ring + prongs + crisp faceted solitaire diamond."""
        if alpha <= 0.02 or scale <= 0.05:
            return center_x, center_y

        h, w = canvas.shape[:2]
        s = self.s * scale
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        n_b = len(self.band_pos)
        n_p = len(self.prong_pos)
        n_g = len(self.gem_pos)
        pos = np.concatenate([self.band_pos, self.prong_pos, self.gem_pos], axis=0)
        nrm = np.concatenate([self.band_nrm, self.prong_nrm, self.gem_nrm], axis=0)
        kind = np.concatenate([
            np.zeros(n_b, np.uint8),
            np.ones(n_p, np.uint8),
            np.full(n_g, 2, np.uint8),
        ])
        facet_id = np.concatenate([
            np.zeros(n_b + n_p, np.float32),
            self.gem_facet,
        ])

        # Rotate around Y (continuous 360° spin!) then slight graceful X tilt
        x1 = pos[:, 0] * cy + pos[:, 2] * sy
        z1 = -pos[:, 0] * sy + pos[:, 2] * cy
        y1 = pos[:, 1]
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp

        nx1 = nrm[:, 0] * cy + nrm[:, 2] * sy
        nz1 = -nrm[:, 0] * sy + nrm[:, 2] * cy
        ny1 = nrm[:, 1]
        ny2 = ny1 * cp - nz1 * sp
        nz2 = ny1 * sp + nz1 * cp

        # Back-to-front painter's sort
        order = np.argsort(-z2)
        persp = 360.0 / (360.0 + z2[order] * 0.9)
        sx = (center_x + x1[order] * s * persp).astype(np.int32)
        sy_arr = (center_y - y2[order] * s * persp).astype(np.int32)

        nx_s, ny_s, nz_s = nx1[order], ny2[order], nz2[order]
        kd_s = kind[order]
        fc_s = facet_id[order]

        # Crisp directional studio lighting for strong 3D metallic relief on the gold band
        ndotl = np.clip(-0.46 * nx_s + 0.62 * ny_s - 0.63 * nz_s, 0.0, 1.0)
        wrap_l = np.clip(0.32 + 0.68 * ndotl, 0.0, 1.0)
        spec = np.clip(-0.30 * nx_s + 0.56 * ny_s - 0.77 * nz_s, 0.0, 1.0) ** 18
        rim = np.clip(0.62 * nx_s + 0.34 * ny_s + 0.71 * nz_s, 0.0, 1.0) ** 5

        g_col = (
            GOLD_SHADOW[None, :] * (1.0 - wrap_l[:, None])
            + GOLD_MID[None, :] * wrap_l[:, None]
            + (spec * 1.15 + rim * 0.52)[:, None] * GOLD_HI[None, :]
        )

        # Faceted icy blue-white diamond with crisp dark contrast & subtle prismatic sparkle!
        flash = np.clip(np.sin(yaw * 5.0 + fc_s * 5.2 + nx_s * 2.8) ** 2, 0.0, 1.0) ** 4
        fire = np.clip(np.cos(yaw * 7.0 + fc_s * 4.1 - ny_s * 2.4), 0.0, 1.0) ** 6
        d_col = (
            GEM_DEEP[None, :] * (1.0 - ndotl[:, None] * 0.85)
            + GEM_BLUE[None, :] * (ndotl[:, None] * 0.85)
            + (spec * 0.90 + flash * 0.72)[:, None] * GEM_WHITE[None, :]
            + (fire * 0.34)[:, None] * GEM_FIRE[None, :]
        )

        pts_col = np.where((kd_s == 2)[:, None], d_col, g_col) * np.float32(alpha)
        pts_mat = np.where(kd_s == 2, GEM_M, GOLD_M)

        # Slightly tighter stamp radius for refined luxury band silhouette
        splat_r = max(1, int(round(2.1 * s)))
        # Compute projected top of diamond table for pinpoint glint flare
        gem_top_3d_y = 77.0 * cp
        gem_top_3d_z = 77.0 * sp
        top_persp = 360.0 / (360.0 + gem_top_3d_z * 0.9)
        gem_top_xy = (center_x, center_y - gem_top_3d_y * s * top_persp)

        y_limit = h if clip_below_y is None else min(h, int(clip_below_y))
        for dy in range(-splat_r, splat_r + 1):
            for dx in range(-splat_r, splat_r + 1):
                if dx * dx + dy * dy > splat_r * splat_r + 0.3:
                    continue
                px = sx + dx
                py = sy_arr + dy
                ok = (px >= 0) & (px < w) & (py >= 0) & (py < y_limit)
                px_ok, py_ok = px[ok], py[ok]
                # Painter's overwrite gives TRUE 3D occlusion instead of washed-out additive glow
                canvas[py_ok, px_ok] = canvas[py_ok, px_ok] * (1.0 - np.float32(alpha)) + pts_col[ok]
                mat_buf[py_ok, px_ok] = pts_mat[ok]

        # Delicate pinpoint 4-point star glint dancing off the diamond crown facet
        gx, gy = gem_top_xy
        if gy < y_limit - 4:
            twinkle = (0.28 + 0.72 * (0.5 + 0.5 * math.sin(t_sec * 4.5 + yaw * 2.5))) * alpha
            gl_r = int(26 * s)
            x0, x1_b = max(0, int(gx - gl_r)), min(w, int(gx + gl_r + 1))
            y0, y1_b = max(0, int(gy - gl_r)), min(y_limit, int(gy + gl_r + 1))
            if x0 < x1_b and y0 < y1_b:
                ldx = np.arange(x0, x1_b, dtype=np.float32)[None, :] - gx
                ldy = np.arange(y0, y1_b, dtype=np.float32)[:, None] - gy
                halo = np.exp(-(ldx * ldx + ldy * ldy) / ((8.5 * s) ** 2)) * 0.42 * twinkle
                ray_h = np.exp(-(np.abs(ldy) / (1.2 * s)) ** 1.5) * np.exp(-np.abs(ldx) / (16 * s)) * 0.95 * twinkle
                ray_v = np.exp(-(np.abs(ldx) / (1.2 * s)) ** 1.5) * np.exp(-np.abs(ldy) / (16 * s)) * 0.95 * twinkle
                spark = halo + ray_h + ray_v
                canvas[y0:y1_b, x0:x1_b] += spark[..., None] * GEM_WHITE
                mat_buf[y0:y1_b, x0:x1_b][spark > 0.40] = GEM_M

        return gem_top_xy

    def render(self, t_sec: float):
        h, w = self.height, self.width
        s = self.s

        # Choreography timeline:
        # 0.0 -> 1.0: Stage fades in showing closed crimson velvet ring box
        # 1.0 -> 2.7: Hinged lid opens smoothly up & back with warm golden beam spilling out
        # 2.0 -> 4.6: Diamond ring rises cleanly FROM INSIDE the velvet slot (clipped behind front wall)
        # 2.0 -> 15+: Floats above the open box and spins continuously in 3D forever!
        bf = ease(0.0, 1.0, t_sec)
        lid_open = max(0.0, min(1.04, ease_out_back(1.0, 2.7, t_sec)))
        box_glow = ease(1.2, 2.8, t_sec)
        rise_u = ease_out_back(2.0, 4.6, t_sec)
        ring_alpha = ease(1.75, 2.35, t_sec)

        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Ambient background bokeh orbs pulsing gently
        for i, (bx, by, br, gain) in enumerate(self.bokeh):
            pulse = 0.72 + 0.28 * math.sin(t_sec * 1.1 + i * 1.4)
            bd = np.sqrt((self.xx - bx) ** 2 + (self.yy - by) ** 2)
            canvas += (smoothstep(br, br * 0.15, bd) * gain * pulse * bf)[..., None] * SPARK_GOLD

        # Upward golden volumetric light beam spilling out of the opened velvet box
        if box_glow > 0.02:
            beam_origin_y = self.box_y - 34 * s
            beam_top = self.box_y - 340 * s
            dy_b = (beam_origin_y - self.yy) / max(1.0, (beam_origin_y - beam_top))
            bw_b = (36.0 + 102.0 * np.clip(dy_b, 0.0, 1.0)) * s
            beam = (
                np.exp(-((self.xx - self.cx) / np.maximum(bw_b, 8.0)) ** 2)
                * smoothstep(-0.04, 0.10, dy_b)
                * smoothstep(1.02, 0.10, dy_b)
                * box_glow
                * 0.34
            )
            canvas += beam[..., None] * SPARK_GOLD

        # Draw ring callback executed inside _draw_ring_box so submerged ring bottom stays INSIDE the box!
        def draw_ring_layer(front_rim_y: float):
            if ring_alpha <= 0.02:
                return
            bob = math.sin(t_sec * 2.0) * 6.5 * s * ease(4.2, 5.4, t_sec)
            ring_y = (self.box_y - 16.0 * s) - rise_u * (216.0 * s) + bob
            ring_scale = 0.56 + 0.48 * max(0.0, min(1.04, rise_u))
            yaw = max(0.0, t_sec - 2.0) * 1.42
            pitch = 0.28 + 0.08 * math.sin(t_sec * 0.9)
            # Soft glowing halo aura floating behind the hero ring once emerged
            if rise_u > 0.35:
                halo_d = np.sqrt(((self.xx - self.cx) / (92 * s)) ** 2 + ((self.yy - (ring_y - 12 * s)) / (108 * s)) ** 2)
                canvas[:] += (np.exp(-(halo_d * halo_d)) * 0.18 * ring_alpha * min(1.0, (rise_u - 0.35) / 0.45))[..., None] * SPARK_GOLD
            clip_y = front_rim_y if rise_u < 0.85 else None
            self._draw_spinning_ring(canvas, mat_buf, self.cx, ring_y, ring_scale, yaw, pitch, ring_alpha, t_sec, clip_below_y=clip_y)

        # Draw hinged luxury velvet ring box (with depth-sorted rising ring!)
        if bf > 0.02:
            self._draw_ring_box(canvas, mat_buf, lid_open, box_glow, ring_draw_cb=draw_ring_layer)

        # Glittering rising golden dust particles emerging from the open box
        if box_glow > 0.05:
            for i in range(len(self.mote_x0)):
                life = (float(self.mote_y0[i]) + t_sec * float(self.mote_spd[i])) % 1.0
                mx = self.cx + float(self.mote_x0[i]) * (0.4 + 0.85 * life) + math.sin(t_sec * 2.2 + float(self.mote_ph[i])) * 10.0 * s
                my = (self.box_y - 26 * s) - life * (310 * s)
                fade = math.sin(life * math.pi) ** 0.65 * box_glow
                sz = float(self.mote_sz[i])
                x0, x1 = max(0, int(mx - sz * 1.8)), min(w, int(mx + sz * 1.8 + 1))
                y0, y1 = max(0, int(my - sz * 1.8)), min(h, int(my + sz * 1.8 + 1))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - mx) / max(1.0, sz)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - my) / max(1.0, sz)
                    sp = np.exp(-(dx * dx + dy * dy)) * fade * 0.95
                    canvas[y0:y1, x0:x1] += sp[..., None] * (GEM_WHITE if i % 4 == 0 else SPARK_GOLD)
                    mat_buf[y0:y1, x0:x1][sp > 0.45] = GEM_M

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
        self.letters = np.full((GEM_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = ck.ravel()[edge] == GEM_M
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
