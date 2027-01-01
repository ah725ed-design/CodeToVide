from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 611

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
BLOOM_TINT = (1.00, 0.88, 0.66)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
WATER_M = 1
PIER_M = 2
SILH_M = 3
LANTERN_M = 4
STAR_M = 5

WORDS = {
    WATER_M: "stilllake",
    PIER_M: "woodpier",
    SILH_M: "wishwithme",
    LANTERN_M: "*^o+",
    STAR_M: ".+*",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

NIGHT_TOP = np.array([0.04, 0.07, 0.18], np.float32)
NIGHT_HORIZON = np.array([0.16, 0.18, 0.32], np.float32)
WATER_BASE = np.array([0.03, 0.06, 0.14], np.float32)
PIER_DARK = np.array([0.07, 0.06, 0.09], np.float32)
SILH_DARK = np.array([0.08, 0.08, 0.13], np.float32)
RIM_GOLD = np.array([1.00, 0.78, 0.38], np.float32)
LANTERN_CORE = np.array([1.00, 0.92, 0.62], np.float32)
LANTERN_AMBER = np.array([1.00, 0.54, 0.18], np.float32)
LANTERN_ROSE = np.array([0.96, 0.36, 0.24], np.float32)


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
        self.horizon_y = height * 0.64
        self.pier_y = height * 0.78
        self.cx = width * 0.50

        self._build_backdrop()
        self._build_couple()

        n_stars = 42
        self.star_x = self.rng.uniform(12, width - 12, n_stars).astype(np.float32)
        self.star_y = self.rng.uniform(10, self.horizon_y - 25, n_stars).astype(np.float32)
        self.star_ph = self.rng.uniform(0, TAU, n_stars).astype(np.float32)

        n_lan = 22
        self.lan_x = self.rng.uniform(width * 0.08, width * 0.92, n_lan).astype(np.float32)
        self.lan_y0 = self.rng.uniform(0.0, 1.0, n_lan).astype(np.float32)
        self.lan_spd = self.rng.uniform(0.045, 0.095, n_lan).astype(np.float32)
        self.lan_sz = self.rng.uniform(6.5, 14.5, n_lan).astype(np.float32) * self.s
        self.lan_ph = self.rng.uniform(0, TAU, n_lan).astype(np.float32)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t_sky = np.clip(yy / max(1.0, self.horizon_y), 0.0, 1.0)
        bg = mix(NIGHT_TOP, NIGHT_HORIZON, t_sky ** 1.3)

        # Warm glowing atmospheric horizon aura reflected from lanterns
        aura = np.exp(-(((xx - self.cx) / (155 * s)) ** 2 + ((yy - self.horizon_y) / (125 * s)) ** 2))
        bg += (aura * 0.34)[..., None] * LANTERN_AMBER

        # Distant silhouette pine treeline on opposite shore
        ridge = self.horizon_y - (8 + 7 * np.sin(xx * 0.032) + 5 * np.cos(xx * 0.075)) * s
        shore = smoothstep(ridge - 2, ridge + 2, yy) * smoothstep(self.horizon_y + 4, self.horizon_y - 2, yy)
        bg = bg * (1.0 - shore[..., None]) + (SILH_DARK * 0.65) * shore[..., None]

        # Water plane
        w_m = smoothstep(self.horizon_y - 2, self.horizon_y + 4, yy)
        wt = np.clip((yy - self.horizon_y) / max(1.0, h - self.horizon_y), 0.0, 1.0)
        water = mix(NIGHT_HORIZON * 0.72, WATER_BASE, wt ** 0.7)
        bg = bg * (1.0 - w_m[..., None]) + water * w_m[..., None]

        # Wooden pier planks reaching beneath the couple
        p_hw = (58 + 52 * smoothstep(self.pier_y - 10 * s, h, yy)) * s
        pier_m = smoothstep(p_hw + 3, p_hw - 2, np.abs(xx - self.cx)) * smoothstep(self.pier_y - 4, self.pier_y + 3, yy)
        plank = 0.78 + 0.22 * np.sin((yy - self.pier_y) * 0.42 / s)
        pier_col = mix(PIER_DARK, RIM_GOLD * 0.22, np.clip(np.exp(-((xx - self.cx) / (65 * s)) ** 2) * plank * 0.6, 0, 1))
        bg = bg * (1.0 - pier_m[..., None]) + pier_col * pier_m[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.zeros((h, w), np.uint8)
        self.base_mat[w_m > 0.35] = WATER_M
        self.base_mat[pier_m > 0.35] = PIER_M

    def _build_couple(self) -> None:
        s = self.s
        w, h = int(146 * s), int(164 * s)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, bot = w * 0.5, h - 2 * s

        # Left partner raising hands together to release lantern
        ml = np.zeros((h, w), np.float32)
        ml = np.maximum(ml, capsule_mask(xx, yy, cx - 26 * s, bot - 60 * s, cx - 28 * s, bot, 7.5 * s, 5.5 * s))
        ml = np.maximum(ml, capsule_mask(xx, yy, cx - 14 * s, bot - 60 * s, cx - 14 * s, bot, 7.5 * s, 5.5 * s))
        ml = np.maximum(ml, capsule_mask(xx, yy, cx - 20 * s, bot - 56 * s, cx - 16 * s, bot - 102 * s, 12.5 * s, 14.5 * s))
        ml = np.maximum(ml, capsule_mask(xx, yy, cx - 16 * s, bot - 96 * s, cx - 4 * s, bot - 128 * s, 4.8 * s, 3.4 * s))
        ml = np.maximum(ml, smoothstep(11.0 * s, 9.0 * s, np.sqrt((xx - (cx - 16 * s)) ** 2 + ((yy - (bot - 118 * s)) / 1.1) ** 2)))

        # Right partner in flowing dress lifting the lantern together
        wr = np.zeros((h, w), np.float32)
        wr = np.maximum(wr, capsule_mask(xx, yy, cx + 16 * s, bot - 58 * s, cx + 14 * s, bot - 12 * s, 9.0 * s, 21.0 * s))
        wr = np.maximum(wr, capsule_mask(xx, yy, cx + 17 * s, bot - 56 * s, cx + 14 * s, bot - 95 * s, 10.5 * s, 10.5 * s))
        wr = np.maximum(wr, capsule_mask(xx, yy, cx + 13 * s, bot - 92 * s, cx + 4 * s, bot - 126 * s, 4.2 * s, 3.0 * s))
        wr = np.maximum(wr, smoothstep(10.0 * s, 8.2 * s, np.sqrt((xx - (cx + 15 * s)) ** 2 + ((yy - (bot - 110 * s)) / 1.1) ** 2)))

        mask = np.maximum(ml, wr)
        edge = smoothstep(0.18, 0.85, mask) * smoothstep(0.99, 0.32, mask)
        rim = np.clip(edge * 1.45 + smoothstep(bot - 20 * s, bot - 125 * s, yy) * 0.25, 0.0, 1.0)
        self.couple_rgb = mix(SILH_DARK, RIM_GOLD, rim).astype(np.float32)
        self.couple_alpha = mask.astype(np.float32)
        self.couple_w, self.couple_h = w, h

    def _stamp_lantern(self, canvas, mat_buf, lx, ly, sz, alpha, flip_ref=True):
        if alpha <= 0.02:
            return
        x0, x1 = max(0, int(lx - sz * 2.4)), min(self.width, int(lx + sz * 2.4 + 1))
        y0, y1 = max(0, int(ly - sz * 2.6)), min(self.height, int(ly + sz * 2.4 + 1))
        if x0 >= x1 or y0 >= y1:
            return
        dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - lx) / max(1.0, sz)
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - ly) / max(1.0, sz)
        halo = np.exp(-((dx * dx + dy * dy) / 2.2)) * 0.42 * alpha
        canvas[y0:y1, x0:x1] += halo[..., None] * LANTERN_AMBER

        body = (
            smoothstep(0.68, 0.45, np.abs(dx) / (0.85 + 0.22 * np.clip(-dy, -0.5, 0.8)))
            * smoothstep(0.95, 0.65, np.abs(dy))
        )
        grad = np.clip((dy + 0.8) / 1.5, 0.0, 1.0)
        col = mix(LANTERN_ROSE, LANTERN_AMBER, smoothstep(0.0, 0.55, grad))
        col = mix(col, LANTERN_CORE, smoothstep(0.45, 1.0, grad))
        canvas[y0:y1, x0:x1] += (body * alpha * 1.25)[..., None] * col
        mat_buf[y0:y1, x0:x1][body * alpha > 0.35] = LANTERN_M

        if flip_ref and ly < self.horizon_y:
            ry = self.horizon_y + (self.horizon_y - ly) * 0.34
            if self.horizon_y + 2 < ry < self.height - 4:
                rx0, rx1 = max(0, int(lx - sz * 1.8)), min(self.width, int(lx + sz * 1.8 + 1))
                ry0, ry1 = max(int(self.horizon_y), int(ry - 3)), min(self.height, int(ry + 4))
                if rx0 < rx1 and ry0 < ry1:
                    rdx = (np.arange(rx0, rx1, dtype=np.float32)[None, :] - lx) / max(1.0, sz * 1.3)
                    rdy = (np.arange(ry0, ry1, dtype=np.float32)[:, None] - ry) / 2.4
                    ref = np.exp(-(rdx * rdx + rdy * rdy)) * 0.28 * alpha
                    canvas[ry0:ry1, rx0:rx1] += ref[..., None] * LANTERN_AMBER

    def render(self, t_sec: float):
        bf = ease(0.0, 1.4, t_sec)
        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Twinkling stars
        st_fade = ease(0.2, 1.5, t_sec)
        for sx, sy, ph in zip(self.star_x, self.star_y, self.star_ph):
            tw = st_fade * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t_sec * 2.1 + float(ph))))
            ix, iy = int(sx), int(sy)
            if 0 <= ix < self.width and 0 <= iy < self.height:
                canvas[iy, ix] += tw * LANTERN_CORE
                if tw > 0.45:
                    mat_buf[iy, ix] = STAR_M

        # Shimmering horizontal water ripples
        wy0, wy1 = int(self.horizon_y + 4), self.height
        if wy1 > wy0 and bf > 0.15:
            yy_w = np.arange(wy0, wy1, dtype=np.float32)[:, None]
            xx_w = np.arange(self.width, dtype=np.float32)[None, :]
            wave = (0.5 + 0.5 * np.sin(yy_w * 0.34 - t_sec * 2.4 + np.sin(xx_w * 0.05 + t_sec))) ** 4
            glow_x = np.exp(-((xx_w - self.cx) / (125 * self.s)) ** 2)
            canvas[wy0:wy1] += (wave * glow_x * 0.22 * bf)[..., None] * LANTERN_AMBER

        # Drifting sky lanterns ascending smoothly
        lf = ease(0.1, 1.4, t_sec)
        for i in range(len(self.lan_x)):
            life = (float(self.lan_y0[i]) + t_sec * float(self.lan_spd[i])) % 1.0
            ly = (self.horizon_y - 6) * (1.0 - life * 1.12) - 8 * self.s
            lx = float(self.lan_x[i]) + math.sin(t_sec * 0.9 + float(self.lan_ph[i])) * 14.0 * self.s
            fade = math.sin(life * math.pi) ** 0.55 * lf
            self._stamp_lantern(canvas, mat_buf, lx, ly, float(self.lan_sz[i]), fade, flip_ref=(life < 0.72))

        # Hero lantern released by the couple slowly lifting off their hands
        hero_u = (t_sec * 0.065) % 1.0
        hero_y = (self.pier_y - 118 * self.s) - hero_u * (self.height * 0.62)
        hero_x = self.cx + math.sin(t_sec * 1.1) * 8.0 * self.s
        self._stamp_lantern(canvas, mat_buf, hero_x, hero_y, 17.5 * self.s * (1.0 - hero_u * 0.35), ease(0.4, 1.5, t_sec) * (1.0 - 0.55 * hero_u))

        # Couple silhouette on pier
        cf = ease(0.4, 1.8, t_sec)
        if cf > 0.02:
            x0 = int(self.cx - self.couple_w * 0.5)
            y0 = int(self.pier_y - self.couple_h + 10 * self.s)
            dst = canvas[y0:y0 + self.couple_h, x0:x0 + self.couple_w]
            a = self.couple_alpha * np.float32(cf)
            dst[:] = dst * (1.0 - a[..., None]) + self.couple_rgb * a[..., None]
            mat_buf[y0:y0 + self.couple_h, x0:x0 + self.couple_w][a > 0.30] = SILH_M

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
        self.letters = np.full((STAR_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == LANTERN_M) | (ck.ravel()[edge] == STAR_M)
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
