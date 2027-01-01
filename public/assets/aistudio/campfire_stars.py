from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 647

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
BLOOM_TINT = (1.00, 0.82, 0.62)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
PINE_M = 1
SILH_M = 2
FIRE_M = 3
EMBER_M = 4
STAR_M = 5

WORDS = {
    PINE_M: "forestpine",
    SILH_M: "warmnight",
    FIRE_M: "^*#@",
    EMBER_M: "*+.:",
    STAR_M: ".*+",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.03, 0.05, 0.15], np.float32)
SKY_LOW = np.array([0.09, 0.12, 0.24], np.float32)
MILKY_TINT = np.array([0.34, 0.42, 0.68], np.float32)
PINE_DARK = np.array([0.05, 0.08, 0.09], np.float32)
SILH_DARK = np.array([0.09, 0.07, 0.09], np.float32)
FIRE_ORANGE = np.array([1.00, 0.42, 0.10], np.float32)
FIRE_GOLD = np.array([1.00, 0.82, 0.34], np.float32)
FIRE_WHITE = np.array([1.00, 0.96, 0.78], np.float32)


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
        self.ground_y = height * 0.78
        self.fire_x = width * 0.50
        self._build_backdrop()
        self._build_campers()

        n_stars = 72
        self.star_x = self.rng.uniform(8, width - 8, n_stars).astype(np.float32)
        self.star_y = self.rng.uniform(8, height * 0.54, n_stars).astype(np.float32)
        self.star_ph = self.rng.uniform(0, TAU, n_stars).astype(np.float32)

        n_emb = 32
        self.emb_t0 = self.rng.uniform(0, 1, n_emb).astype(np.float32)
        self.emb_spd = self.rng.uniform(0.14, 0.30, n_emb).astype(np.float32)
        self.emb_dx = self.rng.uniform(-42, 42, n_emb).astype(np.float32) * self.s
        self.emb_ph = self.rng.uniform(0, TAU, n_emb).astype(np.float32)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = mix(SKY_TOP, SKY_LOW, np.clip(yy / self.ground_y, 0.0, 1.0))

        # Diagonal Milky Way nebula band
        band_d = ((xx - w * 0.25) * 0.72 + (yy - h * 0.48) * 0.69) / (85 * s)
        mw = np.exp(-(band_d ** 2)) * smoothstep(self.ground_y, h * 0.15, yy) * (0.28 + 0.12 * np.sin(xx * 0.06 - yy * 0.05))
        bg += mw[..., None] * MILKY_TINT

        # Pine tree forest skyline framing left & right
        forest = np.zeros_like(yy)
        for tx, th, tw in ((0.06, 220, 46), (0.17, 175, 38), (0.28, 125, 30), (0.74, 130, 32), (0.85, 185, 40), (0.95, 225, 46)):
            px = tx * w
            top_y = self.ground_y - th * s
            for tier in range(3):
                ty = top_y + tier * (th * 0.24 * s)
                uh = th * 0.34 * s
                dy = np.clip((yy - ty) / max(1.0, uh), 0.0, 1.0)
                hw = tw * s * (0.2 + 0.9 * (tier / 2.0 + 0.25)) * dy
                tm = smoothstep(hw + 2, hw - 1, np.abs(xx - px)) * smoothstep(ty - 1, ty + 2, yy) * smoothstep(ty + uh + 2, ty + uh - 2, yy)
                forest = np.maximum(forest, tm)
        ground_m = smoothstep(self.ground_y - 3, self.ground_y + 4, yy)
        bg = bg * (1.0 - forest[..., None]) + PINE_DARK * forest[..., None]
        bg = bg * (1.0 - ground_m[..., None]) + (PINE_DARK * 0.95) * ground_m[..., None]

        # Campfire logs
        logs = np.maximum(
            capsule_mask(xx, yy, self.fire_x - 28 * s, self.ground_y + 8 * s, self.fire_x + 26 * s, self.ground_y + 2 * s, 5.5 * s),
            capsule_mask(xx, yy, self.fire_x - 26 * s, self.ground_y + 2 * s, self.fire_x + 28 * s, self.ground_y + 8 * s, 5.5 * s),
        )
        bg = bg * (1.0 - logs[..., None]) + (FIRE_ORANGE * 0.22) * logs[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.zeros((h, w), np.uint8)
        self.base_mat[forest > 0.35] = PINE_M
        self.base_mat[ground_m > 0.35] = PINE_M

    def _build_campers(self) -> None:
        s = self.s
        w, h = self.width, self.height
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gy = self.ground_y + 6 * s

        # Left camper seated on a log leaning toward fire
        lx = self.fire_x - 94 * s
        left = np.zeros((h, w), np.float32)
        left = np.maximum(left, capsule_mask(xx, yy, lx - 12 * s, gy - 18 * s, lx + 6 * s, gy - 68 * s, 14 * s, 12 * s))
        left = np.maximum(left, capsule_mask(xx, yy, lx, gy - 26 * s, lx + 28 * s, gy - 22 * s, 9 * s, 7 * s))
        left = np.maximum(left, capsule_mask(xx, yy, lx + 28 * s, gy - 22 * s, lx + 34 * s, gy + 6 * s, 7 * s, 5.5 * s))
        left = np.maximum(left, capsule_mask(xx, yy, lx + 4 * s, gy - 58 * s, lx + 26 * s, gy - 42 * s, 5.2 * s, 3.8 * s))
        left = np.maximum(left, smoothstep(12.0 * s, 9.6 * s, np.sqrt((xx - (lx + 10 * s)) ** 2 + ((yy - (gy - 84 * s)) / 1.08) ** 2)))

        # Right camper seated close facing the glowing flames
        rx = self.fire_x + 92 * s
        right = np.zeros((h, w), np.float32)
        right = np.maximum(right, capsule_mask(xx, yy, rx + 12 * s, gy - 18 * s, rx - 4 * s, gy - 64 * s, 13 * s, 11 * s))
        right = np.maximum(right, capsule_mask(xx, yy, rx, gy - 24 * s, rx - 26 * s, gy - 20 * s, 8.5 * s, 6.5 * s))
        right = np.maximum(right, capsule_mask(xx, yy, rx - 26 * s, gy - 20 * s, rx - 32 * s, gy + 6 * s, 6.5 * s, 5 * s))
        right = np.maximum(right, capsule_mask(xx, yy, rx - 2 * s, gy - 56 * s, rx - 24 * s, gy - 40 * s, 4.8 * s, 3.5 * s))
        right = np.maximum(right, smoothstep(11.0 * s, 8.8 * s, np.sqrt((xx - (rx - 8 * s)) ** 2 + ((yy - (gy - 79 * s)) / 1.08) ** 2)))

        self.campers_mask = np.maximum(left, right).astype(np.float32)
        # Warm rim facing the center campfire!
        toward_fire = np.clip(1.0 - np.abs(xx - self.fire_x) / (118 * s), 0.0, 1.0)
        edge = smoothstep(0.18, 0.85, self.campers_mask) * smoothstep(0.99, 0.30, self.campers_mask)
        self.campers_rim = np.clip(edge * 1.9 * toward_fire + toward_fire * 0.28, 0.0, 1.0).astype(np.float32)

    def render(self, t_sec: float):
        s = self.s
        bf = ease(0.0, 1.4, t_sec)
        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Twinkling stars + occasional shooting star
        for sx, sy, ph in zip(self.star_x, self.star_y, self.star_ph):
            tw = bf * (0.28 + 0.72 * (0.5 + 0.5 * math.sin(t_sec * 2.4 + float(ph))))
            ix, iy = int(sx), int(sy)
            if 0 <= ix < self.width and 0 <= iy < self.height:
                canvas[iy, ix] += tw * FIRE_WHITE
                if tw > 0.55:
                    mat_buf[iy, ix] = STAR_M

        st_u = (t_sec * 0.26) % 1.0
        if st_u < 0.35:
            p = st_u / 0.35
            hx = self.width * (0.82 - 0.52 * p)
            hy = self.height * (0.08 + 0.22 * p)
            for k in range(18):
                tx = int(hx + k * 2.8 * s)
                ty = int(hy - k * 1.2 * s)
                if 0 <= tx < self.width and 0 <= ty < self.height:
                    canvas[ty, tx] += (1.0 - k / 18.0) * math.sin(p * math.pi) * 1.1 * FIRE_WHITE

        # Flickering campfire glow + animated flames
        flick = 0.88 + 0.14 * math.sin(t_sec * 8.5) + 0.08 * math.cos(t_sec * 13.7)
        ff = ease(0.25, 1.6, t_sec) * flick
        fy0, fy1 = max(0, int(self.ground_y - 165 * s)), min(self.height, int(self.ground_y + 85 * s))
        fx0, fx1 = max(0, int(self.fire_x - 165 * s)), min(self.width, int(self.fire_x + 165 * s))
        xx = np.arange(fx0, fx1, dtype=np.float32)[None, :]
        yy = np.arange(fy0, fy1, dtype=np.float32)[:, None]
        gd = np.sqrt(((xx - self.fire_x) / (108 * s)) ** 2 + ((yy - (self.ground_y - 22 * s)) / (78 * s)) ** 2)
        canvas[fy0:fy1, fx0:fx1] += (np.exp(-(gd * gd)) * 0.62 * ff)[..., None] * FIRE_ORANGE

        # Sculpted flickering tongues of flame
        dy = (self.ground_y + 4 * s - yy) / max(1.0, 56 * s * flick)
        dy_pos = np.clip(dy, 0.0, 1.0)
        sway = (10 * s * np.sin(dy_pos * 5.2 - t_sec * 9.5) + 5 * s * np.cos(dy_pos * 8.0 - t_sec * 13.2)) * dy_pos
        hw = 26 * s * np.clip(1.0 - dy_pos ** 0.85, 0.0, 1.0)
        flame = smoothstep(hw + 3, hw - 2, np.abs(xx - self.fire_x - sway)) * smoothstep(-0.05, 0.08, dy) * smoothstep(1.05, 0.72, dy)
        fcol = mix(FIRE_ORANGE, FIRE_GOLD, smoothstep(0.0, 0.55, 1.0 - dy_pos * 0.75))
        fcol = mix(fcol, FIRE_WHITE, smoothstep(0.65, 1.0, (1.0 - dy_pos) * smoothstep(hw * 0.55, 0.0, np.abs(xx - self.fire_x - sway))))
        canvas[fy0:fy1, fx0:fx1] += (flame * ff * 1.38)[..., None] * fcol
        mat_buf[fy0:fy1, fx0:fx1][flame * ff > 0.30] = FIRE_M

        # Campers with live flickering rim light
        cf = ease(0.45, 1.8, t_sec)
        if cf > 0.02:
            c_col = mix(SILH_DARK, FIRE_GOLD, self.campers_rim * np.float32(flick))
            a = self.campers_mask * np.float32(cf)
            canvas[:] = canvas * (1.0 - a[..., None]) + c_col * a[..., None]
            mat_buf[a > 0.30] = SILH_M

        # Rising glowing embers swirling upward
        for t0, spd, dx0, ph in zip(self.emb_t0, self.emb_spd, self.emb_dx, self.emb_ph):
            life = (float(t0) + t_sec * float(spd)) % 1.0
            ex = int(self.fire_x + life * float(dx0) + math.sin(t_sec * 3.8 + float(ph)) * 12 * s)
            ey = int(self.ground_y - 16 * s - life * (self.height * 0.58))
            a = float(ff * (1.0 - life) ** 0.7)
            if 1 <= ex < self.width - 1 and 1 <= ey < self.height - 1 and a > 0.08:
                canvas[ey, ex] += a * 1.35 * FIRE_GOLD
                mat_buf[ey, ex] = EMBER_M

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
            sp = (ck.ravel()[edge] == FIRE_M) | (ck.ravel()[edge] == EMBER_M) | (ck.ravel()[edge] == STAR_M)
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
