from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 619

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
BLOOM_TINT = (1.00, 0.84, 0.62)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
WALL_M = 1
TABLE_M = 2
CUP_M = 3
STEAM_M = 4
BOKEH_M = 5

WORDS = {
    WALL_M: "rainycafe",
    TABLE_M: "warmwood",
    CUP_M: "coffeetime",
    STEAM_M: "~*^s",
    BOKEH_M: "o*+.",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

NIGHT_TOP = np.array([0.05, 0.07, 0.17], np.float32)
NIGHT_LOW = np.array([0.16, 0.12, 0.22], np.float32)
TABLE_WOOD = np.array([0.28, 0.16, 0.10], np.float32)
CUP_CREAM = np.array([0.92, 0.84, 0.72], np.float32)
COFFEE_DARK = np.array([0.24, 0.12, 0.06], np.float32)
STEAM_COL = np.array([1.00, 0.90, 0.76], np.float32)
AMBER_BOKEH = np.array([1.00, 0.68, 0.28], np.float32)
ROSE_BOKEH = np.array([1.00, 0.48, 0.42], np.float32)
CYAN_RAIN = np.array([0.62, 0.84, 1.00], np.float32)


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


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)

        self.table_y = height * 0.69
        self.cup_x = width * 0.46
        self.cup_y = height * 0.72
        self.candle_x = width * 0.74
        self.candle_y = height * 0.69

        self._build_backdrop()

        n_bokeh = 16
        self.bk_x = self.rng.uniform(width * 0.08, width * 0.92, n_bokeh).astype(np.float32)
        self.bk_y = self.rng.uniform(height * 0.10, self.table_y - 32 * self.s, n_bokeh).astype(np.float32)
        self.bk_r = self.rng.uniform(12.0, 32.0, n_bokeh).astype(np.float32) * self.s
        self.bk_ph = self.rng.uniform(0, TAU, n_bokeh).astype(np.float32)
        self.bk_kind = self.rng.integers(0, 3, n_bokeh)
        self.bk_cols = [AMBER_BOKEH, ROSE_BOKEH, CYAN_RAIN]

        n_rain = 58
        self.rain_x = self.rng.uniform(8, width - 8, n_rain).astype(np.float32)
        self.rain_y0 = self.rng.uniform(0.0, 1.0, n_rain).astype(np.float32)
        self.rain_spd = self.rng.uniform(0.14, 0.36, n_rain).astype(np.float32)
        self.rain_len = self.rng.uniform(10.0, 28.0, n_rain).astype(np.float32) * self.s

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        t_sky = np.clip(yy / max(1.0, self.table_y), 0.0, 1.0)
        bg = mix(NIGHT_TOP, NIGHT_LOW, t_sky ** 1.15)

        # Café window mullions framing the dusk view
        mullion_v = smoothstep(5.0 * s, 2.0 * s, np.abs(xx - w * 0.50))
        mullion_h = smoothstep(4.5 * s, 1.5 * s, np.abs(yy - h * 0.38))
        border_m = np.maximum(
            smoothstep(18 * s, 14 * s, xx),
            np.maximum(smoothstep(w - 18 * s, w - 14 * s, xx), smoothstep(18 * s, 14 * s, yy)),
        )
        frame = np.maximum(np.maximum(mullion_v, mullion_h), border_m) * smoothstep(self.table_y + 2, self.table_y - 2, yy)
        bg = bg * (1.0 - frame[..., None]) + np.array([0.05, 0.04, 0.06], np.float32) * frame[..., None]

        # Warm wooden tabletop
        tab_m = smoothstep(self.table_y - 2, self.table_y + 2, yy)
        plank = 0.80 + 0.20 * np.sin((yy - self.table_y) * 0.28 / s)
        glow_tab = np.exp(-((xx - self.candle_x) / (115 * s)) ** 2) * 0.65 + np.exp(-((xx - self.cup_x) / (125 * s)) ** 2) * 0.30
        tab_col = TABLE_WOOD * plank[..., None] + (glow_tab * 0.34)[..., None] * AMBER_BOKEH
        bg = bg * (1.0 - tab_m[..., None]) + tab_col * tab_m[..., None]

        # Ceramic saucer beneath the coffee cup
        saucer_d = np.sqrt(((xx - self.cup_x) / (68 * s)) ** 2 + ((yy - (self.cup_y + 30 * s)) / (13 * s)) ** 2)
        saucer_m = smoothstep(1.05, 0.85, saucer_d)
        saucer_col = CUP_CREAM * (0.55 + 0.45 * smoothstep(self.cup_y + 42 * s, self.cup_y + 18 * s, yy))[..., None]
        bg = bg * (1.0 - saucer_m[..., None]) + saucer_col * saucer_m[..., None]

        # Cup handle on the right
        hd = np.sqrt(((xx - (self.cup_x + 48 * s)) / (20 * s)) ** 2 + ((yy - (self.cup_y - 2 * s)) / (22 * s)) ** 2)
        handle_m = smoothstep(1.12, 0.90, hd) * smoothstep(0.55, 0.72, hd) * smoothstep(self.cup_x + 36 * s, self.cup_x + 44 * s, xx)
        bg = bg * (1.0 - handle_m[..., None]) + (CUP_CREAM * 0.84) * handle_m[..., None]

        # Tapered ceramic coffee mug body
        t_c = np.clip((yy - (self.cup_y - 36 * s)) / (66 * s), 0.0, 1.0)
        cw = (44.0 - 7.0 * t_c) * s
        cup_body = smoothstep(cw + 1.5, cw - 1.2, np.abs(xx - self.cup_x)) * smoothstep(self.cup_y - 38 * s, self.cup_y - 34 * s, yy) * smoothstep(self.cup_y + 32 * s, self.cup_y + 26 * s, yy)
        # Warm directional candle highlight on right side of mug
        shade = 0.44 + 0.56 * smoothstep(self.cup_x - 42 * s, self.cup_x + 42 * s, xx)
        cup_col = mix(CUP_CREAM * 0.62, AMBER_BOKEH * 1.05, np.clip(smoothstep(self.cup_x + 4 * s, self.cup_x + 40 * s, xx) * 0.75, 0, 1)) * shade[..., None]
        # Elliptical dark espresso surface at mug rim
        rim_d = np.sqrt(((xx - self.cup_x) / (44 * s)) ** 2 + ((yy - (self.cup_y - 36 * s)) / (11.5 * s)) ** 2)
        rim_m = smoothstep(1.06, 0.88, rim_d)
        in_coffee = smoothstep(0.84, 0.72, rim_d)
        rim_col = mix(CUP_CREAM, COFFEE_DARK, in_coffee)

        bg = bg * (1.0 - cup_body[..., None]) + cup_col * cup_body[..., None]
        bg = bg * (1.0 - rim_m[..., None]) + rim_col * rim_m[..., None]

        # Small wax tea candle resting right of the mug
        can_m = smoothstep(14 * s, 11 * s, np.abs(xx - self.candle_x)) * smoothstep(self.candle_y - 14 * s, self.candle_y - 10 * s, yy) * smoothstep(self.candle_y + 22 * s, self.candle_y + 18 * s, yy)
        bg = bg * (1.0 - can_m[..., None]) + (CUP_CREAM * 0.86) * can_m[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), WALL_M, np.uint8)
        self.base_mat[tab_m > 0.35] = TABLE_M
        self.base_mat[(cup_body > 0.35) | (saucer_m > 0.35) | (handle_m > 0.35) | (rim_m > 0.35) | (can_m > 0.35)] = CUP_M

    def render(self, t_sec: float):
        bf = ease(0.0, 1.35, t_sec)
        h, w = self.height, self.width
        s = self.s

        canvas = self.backdrop.copy()
        mat_buf = self.base_mat.copy()

        # Soft dreamy pulsing amber/rose bokeh lights outside window
        for i in range(len(self.bk_x)):
            bx, by, br = float(self.bk_x[i]), float(self.bk_y[i]), float(self.bk_r[i])
            pulse = 0.65 + 0.35 * math.sin(t_sec * 1.1 + float(self.bk_ph[i]))
            x0, x1 = max(0, int(bx - br * 1.3)), min(w, int(bx + br * 1.3 + 1))
            y0, y1 = max(0, int(by - br * 1.3)), min(int(self.table_y), int(by + br * 1.3 + 1))
            if x0 < x1 and y0 < y1:
                dx = np.arange(x0, x1, dtype=np.float32)[None, :] - bx
                dy = np.arange(y0, y1, dtype=np.float32)[:, None] - by
                d = np.sqrt(dx * dx + dy * dy) / br
                disc = smoothstep(1.05, 0.72, d) * 0.42 * pulse
                col = self.bk_cols[int(self.bk_kind[i])]
                canvas[y0:y1, x0:x1] += disc[..., None] * col
                mat_buf[y0:y1, x0:x1][disc > 0.25] = BOKEH_M

        # Rain streaks sliding down dusk café glass
        for i in range(len(self.rain_x)):
            ry = ((float(self.rain_y0[i]) + t_sec * float(self.rain_spd[i])) % 1.0) * (self.table_y - 12 * s)
            rx = float(self.rain_x[i]) + math.sin(ry * 0.04 + i) * 2.0 * s
            rlen = int(self.rain_len[i])
            for k in range(0, rlen, 2):
                ix, iy = int(rx), int(ry - k)
                if 16 * s < ix < w - 16 * s and 16 * s < iy < self.table_y - 4:
                    fade = (1.0 - k / max(1, rlen)) * 0.52
                    canvas[iy, ix] += fade * CYAN_RAIN

        # Flickering candle flame + warm halo
        fx = self.candle_x + math.sin(t_sec * 5.2) * 1.8 * s
        fy = self.candle_y - 26 * s + math.cos(t_sec * 6.8) * 1.2 * s
        flick = 0.88 + 0.12 * math.sin(t_sec * 7.5)
        fx0, fx1 = max(0, int(fx - 72 * s)), min(w, int(fx + 73 * s))
        fy0, fy1 = max(0, int(fy - 72 * s)), min(h, int(fy + 73 * s))
        if fx0 < fx1 and fy0 < fy1:
            dx = np.arange(fx0, fx1, dtype=np.float32)[None, :] - fx
            dy = np.arange(fy0, fy1, dtype=np.float32)[:, None] - fy
            halo = np.exp(-(dx * dx + dy * dy) / ((42 * s) ** 2)) * 0.52 * flick
            flame = np.exp(-((dx / (5.5 * s)) ** 2 + (dy / (12.0 * s)) ** 2)) * 1.35 * flick
            canvas[fy0:fy1, fx0:fx1] += halo[..., None] * AMBER_BOKEH + flame[..., None] * STEAM_COL
            mat_buf[fy0:fy1, fx0:fx1][flame > 0.45] = BOKEH_M

        # Curling luminous steam ribbons rising gracefully from the hot coffee mug
        for k in range(3):
            phase_k = k * 2.1
            for st in range(58):
                u = st / 57.0
                sy = (self.cup_y - 40 * s) - u * 165 * s
                sx = (
                    self.cup_x
                    + (k - 1) * 12 * s * (1.0 - u * 0.4)
                    + math.sin(t_sec * 2.0 + u * 5.2 + phase_k) * (10.0 + 18.0 * u) * s
                )
                rw = int((4.5 + 8.5 * u) * s)
                x0, x1 = max(0, int(sx - rw)), min(w, int(sx + rw + 1))
                y0, y1 = max(0, int(sy - 3)), min(h, int(sy + 4))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - sx) / max(1.0, rw * 0.65)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - sy) / 2.6
                    env = math.sin(u * math.pi) ** 0.72
                    wisp = np.exp(-(dx * dx + dy * dy)) * env * 0.28
                    canvas[y0:y1, x0:x1] += wisp[..., None] * STEAM_COL
                    mat_buf[y0:y1, x0:x1][wisp > 0.14] = STEAM_M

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
        self.letters = np.full((BOKEH_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == STEAM_M) | (ck.ravel()[edge] == BOKEH_M)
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
