from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 623

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.44
SHARPNESS = 0.88
GLOW_INTENSITY = 0.96
GLOW_TINT = 0.36
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.18
DARKEST_LETTER = 0.026

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.22
BLOOM_CEILING = 1.72
BLOOM_RADII = (2.0, 5.5, 14.0)
BLOOM_GAINS = (0.48, 0.38, 0.26)
BLOOM_TINT = (0.86, 0.84, 1.00)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
MOON_M = 1
TREE_M = 2
SWING_M = 3
LEAF_M = 4
FIREFLY_M = 5

WORDS = {
    MOON_M: "moonlight",
    TREE_M: "willow",
    SWING_M: "dreamdrift",
    LEAF_M: "~.,;",
    FIREFLY_M: "*+.:",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.04, 0.06, 0.16], np.float32)
SKY_LOW = np.array([0.15, 0.12, 0.30], np.float32)
MOON_WHITE = np.array([0.96, 0.94, 1.00], np.float32)
MOON_LAV = np.array([0.62, 0.56, 0.94], np.float32)
TREE_DARK = np.array([0.07, 0.06, 0.12], np.float32)
SWING_RIM = np.array([0.84, 0.78, 1.00], np.float32)
FIREFLY_GOLD = np.array([1.00, 0.86, 0.44], np.float32)
LEAF_SOFT = np.array([0.62, 0.74, 0.96], np.float32)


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
        self.moon_x = width * 0.54
        self.moon_y = height * 0.36
        self.pivot_x = width * 0.44
        self.pivot_y = height * 0.16
        self.rope_len = height * 0.48
        self._build_backdrop()

        n_ff = 34
        self.ff_x = self.rng.uniform(24, width - 24, n_ff).astype(np.float32)
        self.ff_y = self.rng.uniform(height * 0.25, height * 0.90, n_ff).astype(np.float32)
        self.ff_ph = self.rng.uniform(0, TAU, n_ff).astype(np.float32)
        self.ff_spd = self.rng.uniform(0.6, 1.5, n_ff).astype(np.float32)

        n_leaf = 22
        self.lf_x = self.rng.uniform(0, width, n_leaf).astype(np.float32)
        self.lf_y = self.rng.uniform(0, height, n_leaf).astype(np.float32)
        self.lf_spd = self.rng.uniform(28, 56, n_leaf).astype(np.float32)
        self.lf_ph = self.rng.uniform(0, TAU, n_leaf).astype(np.float32)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = mix(SKY_TOP, SKY_LOW, (yy / h) ** 1.15)

        # Giant luminous moon with delicate craters & atmospheric corona
        md = np.sqrt((xx - self.moon_x) ** 2 + (yy - self.moon_y) ** 2)
        bg += (np.exp(-(md / (135 * s)) ** 2) * 0.46)[..., None] * MOON_LAV
        moon_m = smoothstep(82 * s, 77 * s, md)
        crater = 0.08 * np.sin(xx * 0.07 + yy * 0.05) + 0.06 * np.cos(xx * 0.11 - yy * 0.09)
        moon_col = mix(MOON_LAV * 0.92, MOON_WHITE, np.clip(0.76 + crater, 0.0, 1.0))
        bg = bg * (1.0 - moon_m[..., None]) + moon_col * moon_m[..., None]

        # Curved ancient willow branch framing the top & left edge
        trunk = capsule_mask(xx, yy, -8 * s, h * 0.96, 38 * s, h * 0.42, 32 * s, 20 * s)
        trunk = np.maximum(trunk, capsule_mask(xx, yy, 38 * s, h * 0.42, 68 * s, h * 0.14, 20 * s, 14 * s))
        branch = capsule_mask(xx, yy, 54 * s, h * 0.18, w * 0.62, h * 0.15, 13 * s, 6 * s)
        branch = np.maximum(branch, capsule_mask(xx, yy, w * 0.56, h * 0.15, w * 0.96, h * 0.08, 6 * s, 3 * s))
        foliage = np.zeros_like(md)
        for bx, by, rx, ry in ((0.14, 0.10, 74, 48), (0.34, 0.08, 86, 44), (0.62, 0.07, 72, 38), (0.86, 0.09, 68, 42)):
            foliage = np.maximum(foliage, smoothstep(1.0, 0.65, np.sqrt(((xx - bx * w) / (rx * s)) ** 2 + ((yy - by * h) / (ry * s)) ** 2)))
        # Rolling hill bottom silhouette
        hill = h * 0.87 - 22 * s * np.sin((xx / w) * math.pi * 1.15 - 0.3)
        hill_m = smoothstep(hill - 2, hill + 3, yy)
        tree_m = np.maximum.reduce([trunk, branch, foliage, hill_m])
        bg = bg * (1.0 - tree_m[..., None]) + TREE_DARK * tree_m[..., None]

        # Delicate hanging willow tendrils
        tendril = np.zeros_like(md)
        for tx in (0.16, 0.24, 0.31, 0.72, 0.80, 0.88):
            x0 = tx * w
            tlen = (92 + 38 * math.sin(tx * 19.0)) * s
            wob = 5 * s * np.sin(yy * 0.045 + tx * 12)
            tendril = np.maximum(tendril, smoothstep(2.0 * s, 0.6 * s, np.abs(xx - x0 - wob)) * smoothstep(h * 0.08, h * 0.14, yy) * smoothstep(h * 0.08 + tlen, h * 0.08 + tlen * 0.6, yy))
        bg = bg * (1.0 - tendril[..., None] * 0.75) + TREE_DARK * (tendril * 0.75)[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.zeros((h, w), np.uint8)
        self.base_mat[moon_m > 0.35] = MOON_M
        self.base_mat[tree_m > 0.35] = TREE_M

    def _draw_swing_figure(self, canvas, mat_buf, t_sec: float, fade: float):
        if fade <= 0.01:
            return
        s = self.s
        ang = math.sin(t_sec * 1.18) * 0.24
        sx = self.pivot_x + math.sin(ang) * self.rope_len
        sy = self.pivot_y + math.cos(ang) * self.rope_len
        x0 = max(0, int(min(self.pivot_x, sx) - 70 * s))
        x1 = min(self.width, int(max(self.pivot_x, sx) + 75 * s))
        y0 = max(0, int(self.pivot_y - 4))
        y1 = min(self.height, int(sy + 72 * s))
        if x0 >= x1 or y0 >= y1:
            return
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]

        # Twin ropes & wooden seat
        rope = np.maximum(
            capsule_mask(xx, yy, self.pivot_x - 8 * s, self.pivot_y, sx - 12 * s, sy, 1.3 * s),
            capsule_mask(xx, yy, self.pivot_x + 8 * s, self.pivot_y, sx + 12 * s, sy, 1.3 * s),
        )
        seat = capsule_mask(xx, yy, sx - 20 * s, sy + 2 * s, sx + 20 * s, sy + 2 * s, 3.2 * s)

        # Seated dreamer leaning back gently with flowing scarf & hair
        ca, sa = math.cos(ang), math.sin(ang)
        def pt(dx, dy):
            return sx + (dx * ca + dy * sa) * s, sy + (-dx * sa + dy * ca) * s

        hx, hy = pt(-2, -52)
        shx, shy = pt(-4, -36)
        hipx, hipy = pt(2, -3)
        kx, ky = pt(24, 2)
        fx, fy = pt(30 + math.sin(t_sec * 1.18 - 0.5) * 8, 36)
        fx2, fy2 = pt(22 + math.sin(t_sec * 1.18 - 0.8) * 6, 42)
        fig = np.zeros_like(rope)
        fig = np.maximum(fig, capsule_mask(xx, yy, hipx, hipy, shx, shy, 9.5 * s, 8.0 * s))
        fig = np.maximum(fig, capsule_mask(xx, yy, hipx, hipy, kx, ky, 6.2 * s, 4.8 * s))
        fig = np.maximum(fig, capsule_mask(xx, yy, kx, ky, fx, fy, 4.6 * s, 3.0 * s))
        fig = np.maximum(fig, capsule_mask(xx, yy, kx - 4 * s, ky + 2 * s, fx2, fy2, 4.2 * s, 2.8 * s))
        # Holding rope + head
        fig = np.maximum(fig, capsule_mask(xx, yy, shx, shy + 4 * s, sx + 10 * s, sy - 24 * s, 3.6 * s, 2.6 * s))
        fig = np.maximum(fig, smoothstep(10.5 * s, 8.5 * s, np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)))
        # Trailing scarf / hair ribbon streaming behind the swing motion
        sc1x, sc1y = pt(-18, -42 + math.sin(t_sec * 2.4) * 5)
        sc2x, sc2y = pt(-40, -34 + math.sin(t_sec * 2.4 - 1.0) * 9)
        fig = np.maximum(fig, capsule_mask(xx, yy, hx - 4 * s, hy + 4 * s, sc1x, sc1y, 4.2 * s, 2.8 * s))
        fig = np.maximum(fig, capsule_mask(xx, yy, sc1x, sc1y, sc2x, sc2y, 2.8 * s, 1.4 * s))

        mask = np.maximum.reduce([rope, seat, fig])
        edge = smoothstep(0.18, 0.85, mask) * smoothstep(0.99, 0.30, mask)
        col = mix(TREE_DARK, SWING_RIM, np.clip(edge * 1.45, 0.0, 1.0))
        dst = canvas[y0:y1, x0:x1]
        a = mask * np.float32(fade)
        dst[:] = dst * (1.0 - a[..., None]) + col * a[..., None]
        mat_buf[y0:y1, x0:x1][a > 0.30] = SWING_M

    def render(self, t_sec: float):
        bf = ease(0.0, 1.4, t_sec)
        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Gentle drifting mist bands across the moon
        hf = ease(0.1, 1.6, t_sec)
        for by, sp, amp in ((0.30, 10.0, 0.14), (0.44, -7.5, 0.11)):
            cy = int(by * self.height)
            y0, y1 = max(0, cy - int(22 * self.s)), min(self.height, cy + int(22 * self.s))
            dx = (np.arange(self.width, dtype=np.float32)[None, :] - ((self.width * 0.5 + t_sec * sp) % (self.width + 160) - 80)) / (115 * self.s)
            dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / (18 * self.s)
            canvas[y0:y1] += (np.exp(-(dx * dx + dy * dy)) * amp * hf)[..., None] * MOON_WHITE

        self._draw_swing_figure(canvas, mat_buf, t_sec, ease(0.4, 1.8, t_sec))

        # Drifting silver leaves
        for lx0, ly0, spd, ph in zip(self.lf_x, self.lf_y, self.lf_spd, self.lf_ph):
            py = int((float(ly0) + t_sec * float(spd)) % self.height)
            px = int((float(lx0) + math.sin(t_sec * 1.4 + float(ph)) * 22 * self.s) % self.width)
            for ox in (-1, 0, 1):
                ix = px + ox
                if 0 <= ix < self.width and 0 <= py < self.height:
                    canvas[py, ix] += hf * 0.52 * LEAF_SOFT
                    mat_buf[py, ix] = LEAF_M

        # Twinkling golden fireflies rising softly
        for fx0, fy0, ph, spd in zip(self.ff_x, self.ff_y, self.ff_ph, self.ff_spd):
            fx = int(float(fx0) + math.sin(t_sec * float(spd) + float(ph)) * 16 * self.s)
            fy = int(float(fy0) + math.cos(t_sec * float(spd) * 0.7 + float(ph)) * 12 * self.s)
            tw = hf * (0.25 + 0.75 * (0.5 + 0.5 * math.sin(t_sec * 2.8 + float(ph)))) ** 2
            if 1 <= fx < self.width - 1 and 1 <= fy < self.height - 1 and tw > 0.12:
                canvas[fy - 1:fy + 2, fx - 1:fx + 2] += tw * 0.55 * FIREFLY_GOLD
                canvas[fy, fx] += tw * 0.9 * MOON_WHITE
                mat_buf[fy, fx] = FIREFLY_M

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
        self.letters = np.full((FIREFLY_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == FIREFLY_M) | (ck.ravel()[edge] == LEAF_M)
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
        pygame.image.save(Painter(WIDTH, HEIGHT).draw(8.0), str(Path(__file__).with_suffix(".png")))
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
