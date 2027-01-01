from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 659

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
BLOOM_TINT = (0.86, 0.92, 1.00)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
CITY_M = 1
ROOF_M = 2
SILH_M = 3
WIN_M = 4
LIGHT_M = 5

WORDS = {
    CITY_M: "skyline",
    ROOF_M: "rooftop",
    SILH_M: "aboveall",
    WIN_M: "=:.*",
    LIGHT_M: "*+.:",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.05, 0.09, 0.24], np.float32)
SKY_MID = np.array([0.26, 0.16, 0.36], np.float32)
SKY_HORIZON = np.array([0.92, 0.42, 0.38], np.float32)
CITY_DARK = np.array([0.06, 0.08, 0.15], np.float32)
ROOF_DARK = np.array([0.08, 0.08, 0.12], np.float32)
WIN_GOLD = np.array([1.00, 0.82, 0.44], np.float32)
WIN_CYAN = np.array([0.48, 0.86, 1.00], np.float32)
RIM_ROSE = np.array([1.00, 0.68, 0.56], np.float32)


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
        self.ledge_y = height * 0.72
        self._build_backdrop()
        self._build_couple()

        # Blinking skyscraper beacon lights
        self.beacons = [(b[0] + b[1] * 0.5, b[2] - 12 * self.s, i * 1.4) for i, b in enumerate(self.towers[:6])]
        # Twinkling stars high above the city glow
        n_st = 36
        self.star_x = self.rng.uniform(10, width - 10, n_st).astype(np.float32)
        self.star_y = self.rng.uniform(10, height * 0.34, n_st).astype(np.float32)
        self.star_ph = self.rng.uniform(0, TAU, n_st).astype(np.float32)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t_sky = np.clip(yy / self.ledge_y, 0.0, 1.0)
        bg = mix(SKY_TOP, SKY_MID, smoothstep(0.0, 0.65, t_sky))
        bg = mix(bg, SKY_HORIZON * 0.72, smoothstep(0.55, 1.0, t_sky))

        # City skyline towers with illuminated window grids
        mat = np.zeros((h, w), np.uint8)
        self.towers = []
        bx = 0.0
        while bx < w + 20:
            tw = float(self.rng.uniform(28, 56)) * s
            top_y = float(self.rng.uniform(h * 0.32, h * 0.60))
            self.towers.append((bx, tw, top_y))
            x0, x1 = max(0, int(bx)), min(w, int(bx + tw))
            y0, y1 = max(0, int(top_y)), int(self.ledge_y + 12)
            bg[y0:y1, x0:x1] = CITY_DARK
            mat[y0:y1, x0:x1] = CITY_M
            # Antenna
            ax = int(bx + tw * 0.5)
            if 0 <= ax < w:
                bg[max(0, y0 - int(12 * s)):y0, ax:min(w, ax + 1)] = CITY_DARK * 1.4
            # Warm & cyan window dots
            wy = y0 + int(6 * s)
            while wy < y1 - int(8 * s):
                wx = x0 + int(5 * s)
                while wx < x1 - int(6 * s):
                    if self.rng.random() < 0.42:
                        col = WIN_GOLD if self.rng.random() < 0.76 else WIN_CYAN
                        bg[wy:wy + max(2, int(3 * s)), wx:wx + max(2, int(4 * s))] = col * float(self.rng.uniform(0.65, 1.15))
                        mat[wy:wy + max(2, int(3 * s)), wx:wx + max(2, int(4 * s))] = WIN_M
                    wx += max(5, int(8 * s))
                wy += max(6, int(9 * s))
            bx += tw - float(self.rng.uniform(-3, 5)) * s

        # Rooftop parapet ledge in foreground
        ledge_m = smoothstep(self.ledge_y - 2, self.ledge_y + 3, yy)
        bg = bg * (1.0 - ledge_m[..., None]) + ROOF_DARK * ledge_m[..., None]
        rim = smoothstep(self.ledge_y + 5, self.ledge_y, yy) * smoothstep(self.ledge_y - 3, self.ledge_y, yy)
        bg += (rim * 0.45)[..., None] * RIM_ROSE
        mat[ledge_m > 0.4] = ROOF_M

        self.backdrop = bg.astype(np.float32)
        self.base_mat = mat

    def _build_couple(self) -> None:
        s = self.s
        w, h = self.width, self.height
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, ly = w * 0.50, self.ledge_y + 2 * s

        # Partner 1 (left) sitting on ledge with dangling legs
        c = np.zeros((h, w), np.float32)
        c = np.maximum(c, capsule_mask(xx, yy, cx - 22 * s, ly - 4 * s, cx - 20 * s, ly - 60 * s, 13 * s, 13 * s))
        c = np.maximum(c, capsule_mask(xx, yy, cx - 28 * s, ly + 2 * s, cx - 32 * s, ly + 56 * s, 6.2 * s, 4.5 * s))
        c = np.maximum(c, capsule_mask(xx, yy, cx - 14 * s, ly + 2 * s, cx - 16 * s, ly + 54 * s, 6.2 * s, 4.5 * s))
        c = np.maximum(c, smoothstep(12.0 * s, 9.8 * s, np.sqrt((xx - (cx - 19 * s)) ** 2 + ((yy - (ly - 78 * s)) / 1.08) ** 2)))

        # Partner 2 (right) leaning head softly onto partner 1's shoulder
        c = np.maximum(c, capsule_mask(xx, yy, cx + 16 * s, ly - 2 * s, cx + 12 * s, ly - 52 * s, 11.5 * s, 11 * s))
        c = np.maximum(c, capsule_mask(xx, yy, cx + 10 * s, ly + 2 * s, cx + 8 * s, ly + 50 * s, 5.5 * s, 4.0 * s))
        c = np.maximum(c, capsule_mask(xx, yy, cx + 24 * s, ly + 2 * s, cx + 24 * s, ly + 48 * s, 5.5 * s, 4.0 * s))
        c = np.maximum(c, smoothstep(11.0 * s, 8.8 * s, np.sqrt((xx - (cx + 1 * s)) ** 2 + ((yy - (ly - 68 * s)) / 1.08) ** 2)))

        # Backlit warm sunset rim along heads & shoulders
        edge = smoothstep(0.18, 0.85, c) * smoothstep(0.99, 0.30, c)
        top_lit = smoothstep(ly + 10 * s, ly - 80 * s, yy)
        self.couple_mask = c.astype(np.float32)
        self.couple_rgb = mix(ROOF_DARK * 0.9, RIM_ROSE, np.clip(edge * 1.55 * (0.45 + 0.65 * top_lit), 0.0, 1.0)).astype(np.float32)

    def render(self, t_sec: float):
        s = self.s
        bf = ease(0.0, 1.4, t_sec)
        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        # Twinkling stars above skyline
        for sx, sy, ph in zip(self.star_x, self.star_y, self.star_ph):
            tw = bf * (0.3 + 0.7 * (0.5 + 0.5 * math.sin(t_sec * 2.2 + float(ph))))
            ix, iy = int(sx), int(sy)
            if 0 <= ix < self.width and 0 <= iy < self.height:
                canvas[iy, ix] += tw * WIN_GOLD
                if tw > 0.55:
                    mat_buf[iy, ix] = LIGHT_M

        # Soft drifting evening clouds glowing pink beneath
        for cy_f, spd in ((0.18, 12.0), (0.28, -8.5)):
            cy = int(cy_f * self.height)
            y0, y1 = max(0, cy - int(24 * s)), min(self.height, cy + int(24 * s))
            cx_c = (self.width * 0.5 + t_sec * spd) % (self.width + 180) - 90
            dx = (np.arange(self.width, dtype=np.float32)[None, :] - cx_c) / (105 * s)
            dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / (18 * s)
            canvas[y0:y1] += (np.exp(-(dx * dx + dy * dy)) * 0.16 * bf)[..., None] * SKY_HORIZON

        # Blinking red/amber skyscraper beacons
        for bx, by, ph in self.beacons:
            pulse = (0.5 + 0.5 * math.sin(t_sec * 3.1 + ph)) ** 4 * bf
            ix, iy = int(bx), int(by)
            if 1 <= ix < self.width - 1 and 1 <= iy < self.height - 1 and pulse > 0.1:
                canvas[iy - 1:iy + 2, ix - 1:ix + 2] += pulse * 0.9 * SKY_HORIZON
                mat_buf[iy, ix] = LIGHT_M

        # Gentle breeze sway on dangling legs/scarf shimmer
        cf = ease(0.4, 1.8, t_sec)
        if cf > 0.02:
            a = self.couple_mask * np.float32(cf)
            canvas[:] = canvas * (1.0 - a[..., None]) + self.couple_rgb * a[..., None]
            mat_buf[a > 0.30] = SILH_M

        # Rising tiny city bokeh sparkles drifting upward
        for i in range(12):
            sx = int((self.width * ((i * 0.618 + 0.1) % 1.0) + math.sin(t_sec * 0.8 + i) * 14 * s) % self.width)
            sy = int((self.ledge_y - ((t_sec * 18 + i * 37) % (self.ledge_y * 0.8))))
            if 0 <= sx < self.width and 0 <= sy < self.height:
                canvas[sy, sx] += bf * 0.55 * WIN_GOLD
                mat_buf[sy, sx] = LIGHT_M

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
        self.letters = np.full((LIGHT_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == WIN_M) | (ck.ravel()[edge] == LIGHT_M)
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
