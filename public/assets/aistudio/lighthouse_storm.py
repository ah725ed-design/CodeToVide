from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 617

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
BLOOM_TINT = (0.82, 0.96, 1.00)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
SKY_M = 1
SEA_M = 2
TOWER_M = 3
BEAM_M = 4
RAIN_M = 5

WORDS = {
    SKY_M: "stormsky",
    SEA_M: "wildwave",
    TOWER_M: "keepwatch",
    BEAM_M: "*+^=",
    RAIN_M: "/|:",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

STORM_TOP = np.array([0.02, 0.05, 0.12], np.float32)
STORM_MID = np.array([0.06, 0.14, 0.24], np.float32)
SEA_DEEP = np.array([0.02, 0.08, 0.16], np.float32)
SEA_FOAM = np.array([0.62, 0.90, 1.00], np.float32)
CLIFF_COL = np.array([0.06, 0.08, 0.12], np.float32)
TOWER_WHITE = np.array([0.78, 0.84, 0.90], np.float32)
TOWER_RED = np.array([0.78, 0.20, 0.24], np.float32)
BEAM_GOLD = np.array([1.00, 0.90, 0.58], np.float32)
RAIN_CYAN = np.array([0.54, 0.84, 0.98], np.float32)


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

        self.horizon_y = height * 0.68
        self.tx = width * 0.56
        self.lamp_y = height * 0.30
        self.base_y = height * 0.69

        self._build_backdrop()
        self._build_grids()

        n_rain = 110
        self.rain_x = self.rng.uniform(-40, width + 40, n_rain).astype(np.float32)
        self.rain_y = self.rng.uniform(0, height, n_rain).astype(np.float32)
        self.rain_spd = self.rng.uniform(220.0, 390.0, n_rain).astype(np.float32) * self.s
        self.rain_len = self.rng.uniform(11.0, 22.0, n_rain).astype(np.float32) * self.s

    def _build_grids(self) -> None:
        yy, xx = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
        self.dx = xx - self.tx
        self.dy = yy - self.lamp_y
        self.dist = np.sqrt(self.dx * self.dx + self.dy * self.dy) + 1e-4
        self.ang = np.arctan2(self.dy, self.dx)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        t_sky = np.clip(yy / max(1.0, self.horizon_y), 0.0, 1.0)
        bg = mix(STORM_TOP, STORM_MID, t_sky ** 1.15)
        clouds = (0.5 + 0.5 * np.sin(xx * 0.018 + np.cos(yy * 0.032) * 2.1)) * (1.0 - t_sky * 0.4)
        bg += (clouds * 0.08)[..., None] * RAIN_CYAN

        # Sea base
        sea_m = smoothstep(self.horizon_y - 2, self.horizon_y + 4, yy)
        bg = bg * (1.0 - sea_m[..., None]) + SEA_DEEP * sea_m[..., None]

        # Cliff rock silhouette on right supporting lighthouse
        cliff_top = self.base_y + (xx - self.tx) * 0.06 + (12 * np.sin(xx * 0.045) + 7 * np.cos(xx * 0.09)) * s
        cliff_left = smoothstep(self.tx - 95 * s, self.tx - 38 * s, xx)
        cliff_m = smoothstep(cliff_top - 2, cliff_top + 2, yy) * cliff_left
        bg = bg * (1.0 - cliff_m[..., None]) + CLIFF_COL * cliff_m[..., None]

        # Striped lighthouse tower
        t_h = np.clip((yy - self.lamp_y) / max(1.0, self.base_y - self.lamp_y), 0.0, 1.0)
        half_w = (12.0 + 18.0 * t_h) * s
        in_body = smoothstep(half_w + 1.5, half_w - 1.2, np.abs(xx - self.tx))
        in_y = smoothstep(self.lamp_y + 10 * s, self.lamp_y + 14 * s, yy) * smoothstep(self.base_y + 6 * s, self.base_y - 2 * s, yy)
        tower_m = in_body * in_y

        stripe_idx = ((yy - (self.lamp_y + 14 * s)) / (36 * s)).astype(np.int32) % 2
        tower_col = np.where(stripe_idx[..., None] == 0, TOWER_RED, TOWER_WHITE)
        # Cylindrical side shading
        shade = np.clip(0.45 + 0.55 * (1.0 - np.abs(xx - (self.tx - 5 * s)) / np.maximum(half_w, 1.0)), 0.25, 1.0)
        tower_col = tower_col * shade[..., None]

        # Balcony rail & dark dome cap
        rail = smoothstep(3.5 * s, 1.0 * s, np.abs(yy - (self.lamp_y + 15 * s))) * smoothstep(23 * s, 20 * s, np.abs(xx - self.tx))
        cap_d = np.sqrt(((xx - self.tx) / (17 * s)) ** 2 + ((yy - (self.lamp_y - 12 * s)) / (14 * s)) ** 2)
        cap_m = smoothstep(1.05, 0.85, cap_d) * smoothstep(self.lamp_y - 8 * s, self.lamp_y - 12 * s, yy)

        # Warm glowing lantern room window
        win_m = smoothstep(12 * s, 9 * s, np.abs(xx - self.tx)) * smoothstep(11 * s, 8 * s, np.abs(yy - self.lamp_y))

        bg = bg * (1.0 - tower_m[..., None]) + tower_col * tower_m[..., None]
        bg = bg * (1.0 - rail[..., None]) + (CLIFF_COL * 1.4) * rail[..., None]
        bg = bg * (1.0 - cap_m[..., None]) + (CLIFF_COL * 1.3) * cap_m[..., None]
        bg = bg * (1.0 - win_m[..., None]) + BEAM_GOLD * 1.35 * win_m[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.zeros((h, w), np.uint8)
        self.base_mat[yy < self.horizon_y] = SKY_M
        self.base_mat[sea_m > 0.35] = SEA_M
        self.base_mat[(tower_m > 0.35) | (cliff_m > 0.35)] = TOWER_M
        self.base_mat[win_m > 0.4] = BEAM_M

    def render(self, t_sec: float):
        bf = ease(0.0, 1.35, t_sec)
        h, w = self.height, self.width
        s = self.s

        canvas = self.backdrop.copy()
        mat_buf = self.base_mat.copy()

        # Distant storm lightning glint in upper-left clouds
        flash = max(0.0, math.sin(t_sec * 0.92 + 0.4)) ** 18 * 0.42
        if flash > 0.01:
            yy_t = np.arange(int(self.horizon_y), dtype=np.float32)[:, None]
            sky_f = (1.0 - yy_t / max(1.0, self.horizon_y)) * flash
            canvas[: int(self.horizon_y)] += sky_f[..., None] * RAIN_CYAN

        # Sweeping dual volumetric light beams rotating smoothly from lantern room
        beam_ang = math.sin(t_sec * 0.72) * 0.28 + 3.06  # sweeping mostly left across dark storm sea/sky
        beam_ang2 = beam_ang + math.pi
        for ang, gain in ((beam_ang, 0.72), (beam_ang2, 0.44)):
            da = np.abs(np.arctan2(np.sin(self.ang - ang), np.cos(self.ang - ang)))
            cone = smoothstep(0.24, 0.02, da) * np.exp(-self.dist / (275 * s)) * smoothstep(4 * s, 26 * s, self.dist)
            canvas += (cone * gain)[..., None] * BEAM_GOLD
            mat_buf[cone * gain > 0.26] = BEAM_M

        # Core lamp halo
        halo = np.exp(-(self.dist / (32 * s)) ** 2) * 0.65
        canvas += halo[..., None] * BEAM_GOLD

        # Rolling foaming ocean waves below horizon
        wy0 = int(self.horizon_y)
        yy_w = np.arange(wy0, h, dtype=np.float32)[:, None]
        xx_w = np.arange(w, dtype=np.float32)[None, :]
        wt = (yy_w - wy0) / max(1.0, h - wy0)
        row_phase = np.sqrt(wt + 0.06) * 28.0
        wave = np.sin(row_phase - t_sec * 3.0 + np.sin(xx_w * 0.022 + t_sec * 1.1) * 0.95 + np.cos(xx_w * 0.051 - t_sec * 1.6) * 0.45)
        foam = smoothstep(0.64, 0.95, wave) * (0.24 + 0.58 * wt)
        swell_tint = (0.5 + 0.5 * wave) * (0.08 + 0.14 * wt)
        canvas[wy0:] += swell_tint[..., None] * np.array([0.10, 0.28, 0.46], np.float32) + foam[..., None] * SEA_FOAM
        mat_buf[wy0:][foam > 0.40] = RAIN_M

        # Golden light reflection rippling across sea surface
        ref_x = np.exp(-((xx_w - (self.tx - 65 * s + math.sin(t_sec * 0.72) * 80 * s)) / (75 * s)) ** 2)
        ref = ref_x * (0.45 + 0.55 * np.maximum(0.0, wave)) * (1.0 - wt * 0.50) * 0.34
        canvas[wy0:] += ref[..., None] * BEAM_GOLD

        # Slanted storm rain streaks
        for i in range(len(self.rain_x)):
            rx = (float(self.rain_x[i]) - t_sec * float(self.rain_spd[i]) * 0.36) % (w + 60) - 30
            ry = (float(self.rain_y[i]) + t_sec * float(self.rain_spd[i])) % (h + 30) - 15
            rlen = int(self.rain_len[i])
            for k in range(0, rlen, 2):
                ix, iy = int(rx + k * 0.36), int(ry - k)
                if 0 <= ix < w and 0 <= iy < h:
                    alpha = (1.0 - k / max(1, rlen)) * 0.52
                    canvas[iy, ix] += alpha * RAIN_CYAN
                    if alpha > 0.30:
                        mat_buf[iy, ix] = RAIN_M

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
        self.letters = np.full((RAIN_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == BEAM_M) | (ck.ravel()[edge] == RAIN_M)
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
