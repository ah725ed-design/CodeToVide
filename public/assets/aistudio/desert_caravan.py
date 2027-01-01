from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 618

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
BLOOM_TINT = (1.00, 0.88, 0.64)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
SKY_M = 1
DUNE_M = 2
CAMEL_M = 3
MOON_M = 4
STAR_M = 5

WORDS = {
    SKY_M: "saharanight",
    DUNE_M: "goldensand",
    CAMEL_M: "caravan",
    MOON_M: "*+oO",
    STAR_M: ".+*",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.04, 0.05, 0.16], np.float32)
SKY_MID = np.array([0.14, 0.10, 0.28], np.float32)
SKY_HORIZON = np.array([0.46, 0.24, 0.16], np.float32)
DUNE_FAR = np.array([0.22, 0.14, 0.16], np.float32)
DUNE_MID = np.array([0.36, 0.20, 0.12], np.float32)
DUNE_NEAR = np.array([0.14, 0.08, 0.07], np.float32)
SILH_DARK = np.array([0.06, 0.05, 0.09], np.float32)
MOON_GOLD = np.array([1.00, 0.90, 0.62], np.float32)
LANTERN_AMBER = np.array([1.00, 0.66, 0.24], np.float32)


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
    return smoothstep(r1 + (r2 - r1) * t + 1.4, r1 + (r2 - r1) * t - 0.8, d)


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.moon_x = width * 0.68
        self.moon_y = height * 0.25
        self._build_backdrop()
        self._build_camel()

        n_stars = 64
        self.star_x = self.rng.uniform(10, width - 10, n_stars).astype(np.float32)
        self.star_y = self.rng.uniform(8, height * 0.56, n_stars).astype(np.float32)
        self.star_ph = self.rng.uniform(0, TAU, n_stars).astype(np.float32)

        n_dust = 38
        self.dust_x = self.rng.uniform(0, width, n_dust).astype(np.float32)
        self.dust_y = self.rng.uniform(height * 0.50, height * 0.94, n_dust).astype(np.float32)
        self.dust_spd = self.rng.uniform(18.0, 48.0, n_dust).astype(np.float32) * self.s
        self.dust_ph = self.rng.uniform(0, TAU, n_dust).astype(np.float32)

    def _dune_ridge_y(self, x: float) -> float:
        s = self.s
        return self.height * 0.67 - (24.0 * math.sin(x * 0.011 / s + 0.6) + 10.0 * math.cos(x * 0.022 / s)) * s

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        t_sky = np.clip(yy / (h * 0.66), 0.0, 1.0)
        bg = mix(SKY_TOP, SKY_MID, smoothstep(0.0, 0.58, t_sky))
        bg = mix(bg, SKY_HORIZON, smoothstep(0.45, 1.0, t_sky))

        # Huge luminous crescent moon
        md = np.sqrt((xx - self.moon_x) ** 2 + (yy - self.moon_y) ** 2)
        moon_halo = np.exp(-(md / (72 * s)) ** 2) * 0.44
        bg += moon_halo[..., None] * MOON_GOLD
        outer = smoothstep(43 * s, 40 * s, md)
        cut_d = np.sqrt((xx - (self.moon_x - 16 * s)) ** 2 + (yy - (self.moon_y - 10 * s)) ** 2)
        cut = smoothstep(37 * s, 34 * s, cut_d)
        crescent = np.clip(outer - cut, 0.0, 1.0)
        bg = bg * (1.0 - crescent[..., None]) + (MOON_GOLD * 1.32) * crescent[..., None]

        # Three layered golden-indigo desert dunes
        r_far = h * 0.59 + (22 * np.sin(xx * 0.013 / s + 1.8) + 8 * np.cos(xx * 0.028 / s)) * s
        r_mid = h * 0.67 - (24 * np.sin(xx * 0.011 / s + 0.6) + 10 * np.cos(xx * 0.022 / s)) * s
        r_near = h * 0.80 + (26 * np.sin(xx * 0.014 / s + 2.9) + 6 * np.cos(xx * 0.031 / s)) * s

        m_far = smoothstep(r_far - 2, r_far + 2, yy)
        m_mid = smoothstep(r_mid - 2, r_mid + 2, yy)
        m_near = smoothstep(r_near - 2, r_near + 2, yy)

        mid_crest = np.exp(-((yy - r_mid) / (10 * s)) ** 2) * 0.55
        near_crest = np.exp(-((yy - r_near) / (9 * s)) ** 2) * 0.42

        bg = bg * (1.0 - m_far[..., None]) + DUNE_FAR * m_far[..., None]
        bg = bg * (1.0 - m_mid[..., None]) + (DUNE_MID + mid_crest[..., None] * LANTERN_AMBER) * m_mid[..., None]
        bg = bg * (1.0 - m_near[..., None]) + (DUNE_NEAR + near_crest[..., None] * LANTERN_AMBER * 0.7) * m_near[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), SKY_M, np.uint8)
        self.base_mat[(m_far > 0.35) | (m_mid > 0.35) | (m_near > 0.35)] = DUNE_M
        self.base_mat[crescent > 0.45] = MOON_M

    def _build_camel(self) -> None:
        s = self.s
        w, h = int(84 * s), int(76 * s)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, bot = w * 0.50, h - 2 * s

        # Classic camel & rider silhouette walking rightward
        m = np.zeros((h, w), np.float32)
        # Body & hump
        m = np.maximum(m, capsule_mask(xx, yy, cx - 16 * s, bot - 34 * s, cx + 14 * s, bot - 34 * s, 10.5 * s, 9.5 * s))
        hump_d = np.sqrt(((xx - (cx - 1 * s)) / (11 * s)) ** 2 + ((yy - (bot - 45 * s)) / (11.5 * s)) ** 2)
        m = np.maximum(m, smoothstep(1.05, 0.80, hump_d))
        # Rider seated behind hump
        m = np.maximum(m, capsule_mask(xx, yy, cx - 8 * s, bot - 47 * s, cx - 6 * s, bot - 60 * s, 5.2 * s, 4.4 * s))
        m = np.maximum(m, smoothstep(4.6 * s, 3.2 * s, np.sqrt((xx - (cx - 5 * s)) ** 2 + (yy - (bot - 66 * s)) ** 2)))
        # Curved neck & head
        m = np.maximum(m, capsule_mask(xx, yy, cx + 13 * s, bot - 32 * s, cx + 23 * s, bot - 46 * s, 5.0 * s, 4.0 * s))
        m = np.maximum(m, capsule_mask(xx, yy, cx + 23 * s, bot - 46 * s, cx + 26 * s, bot - 58 * s, 3.8 * s, 3.4 * s))
        m = np.maximum(m, capsule_mask(xx, yy, cx + 25 * s, bot - 59 * s, cx + 34 * s, bot - 57 * s, 3.6 * s, 2.3 * s))
        # Four legs
        for lx1, lx2 in ((cx - 15 * s, cx - 18 * s), (cx - 9 * s, cx - 6 * s), (cx + 9 * s, cx + 6 * s), (cx + 15 * s, cx + 18 * s)):
            m = np.maximum(m, capsule_mask(xx, yy, lx1, bot - 28 * s, lx2, bot, 2.7 * s, 1.9 * s))

        edge = smoothstep(0.18, 0.85, m) * smoothstep(0.99, 0.30, m)
        rim = np.clip(edge * 1.45 * smoothstep(bot - 12 * s, bot - 64 * s, yy), 0.0, 1.0)
        self.camel_rgb = mix(SILH_DARK, MOON_GOLD, rim).astype(np.float32)
        self.camel_alpha = m.astype(np.float32)
        self.camel_w, self.camel_h = w, h

    def render(self, t_sec: float):
        bf = ease(0.0, 1.35, t_sec)
        h, w = self.height, self.width
        s = self.s

        canvas = self.backdrop.copy()
        mat_buf = self.base_mat.copy()

        # Twinkling stars in desert night sky
        for sx, sy, ph in zip(self.star_x, self.star_y, self.star_ph):
            tw = 0.32 + 0.68 * (0.5 + 0.5 * math.sin(t_sec * 2.1 + float(ph)))
            ix, iy = int(sx), int(sy)
            if 0 <= ix < w and 0 <= iy < h and mat_buf[iy, ix] == SKY_M:
                canvas[iy, ix] += tw * MOON_GOLD * 1.05
                if tw > 0.5:
                    mat_buf[iy, ix] = STAR_M

        # Caravan of 3 camels walking smoothly along the middle golden dune ridge
        cf = ease(0.3, 1.6, t_sec)
        base_walk = w * 0.64 + (t_sec % 30.0) * 6.5 * s
        for i, offset in enumerate((0.0, -76.0, -152.0)):
            cx = base_walk + offset * s
            ry = self._dune_ridge_y(cx) + math.sin(t_sec * 3.8 + i * 1.6) * 1.8 * s
            x0 = int(cx - self.camel_w * 0.5)
            y0 = int(ry - self.camel_h + 7 * s)
            sx0, sx1 = max(0, -x0), min(self.camel_w, w - x0)
            sy0, sy1 = max(0, -y0), min(self.camel_h, h - y0)
            if sx0 < sx1 and sy0 < sy1 and cf > 0.02:
                dst = canvas[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
                a = self.camel_alpha[sy0:sy1, sx0:sx1] * np.float32(cf)
                rgb = self.camel_rgb[sy0:sy1, sx0:sx1]
                dst[:] = dst * (1.0 - a[..., None]) + rgb * a[..., None]
                mat_buf[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1][a > 0.30] = CAMEL_M

                # Warm swaying hand lantern hanging near front of each camel
                lx = cx + 22 * s + math.sin(t_sec * 3.2 + i) * 2.5 * s
                ly = ry - 48 * s
                lx0, lx1 = max(0, int(lx - 14 * s)), min(w, int(lx + 15 * s))
                ly0, ly1 = max(0, int(ly - 14 * s)), min(h, int(ly + 15 * s))
                if lx0 < lx1 and ly0 < ly1:
                    ldx = np.arange(lx0, lx1, dtype=np.float32)[None, :] - lx
                    ldy = np.arange(ly0, ly1, dtype=np.float32)[:, None] - ly
                    lg = np.exp(-(ldx * ldx + ldy * ldy) / ((6.5 * s) ** 2)) * 0.95 * cf
                    canvas[ly0:ly1, lx0:lx1] += lg[..., None] * LANTERN_AMBER
                    mat_buf[ly0:ly1, lx0:lx1][lg > 0.45] = MOON_M

        # Drifting windblown golden sand/star dust across dunes
        for i in range(len(self.dust_x)):
            dx = (float(self.dust_x[i]) + t_sec * float(self.dust_spd[i])) % w
            dy = float(self.dust_y[i]) + math.sin(t_sec * 1.4 + float(self.dust_ph[i])) * 6.0 * s
            ix, iy = int(dx), int(dy)
            if 0 <= ix < w and 0 <= iy < h:
                canvas[iy, ix] += 0.48 * LANTERN_AMBER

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
            sp = (ck.ravel()[edge] == MOON_M) | (ck.ravel()[edge] == STAR_M)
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
