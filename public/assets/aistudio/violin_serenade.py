from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 635

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.46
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
BLOOM_TINT = (1.00, 0.84, 0.66)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
ARCH_M = 1
PLAYER_M = 2
VIOLIN_M = 3
NOTE_M = 4
DUST_M = 5

WORDS = {
    ARCH_M: "stonearch",
    PLAYER_M: "melody",
    VIOLIN_M: "strings",
    NOTE_M: "♪♫*+",
    DUST_M: ".:+*",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

BG_DEEP = np.array([0.08, 0.05, 0.12], np.float32)
SPOT_GOLD = np.array([1.00, 0.78, 0.38], np.float32)
SPOT_AMBER = np.array([0.94, 0.46, 0.18], np.float32)
ARCH_DARK = np.array([0.12, 0.09, 0.14], np.float32)
SILH_DARK = np.array([0.09, 0.08, 0.12], np.float32)
VIOLIN_WOOD = np.array([0.84, 0.38, 0.16], np.float32)
NOTE_GLOW = np.array([1.00, 0.88, 0.56], np.float32)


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
        self.cx = width * 0.44
        self.ground_y = height * 0.82
        self._build_backdrop()

        n_notes = 18
        self.note_t0 = self.rng.uniform(0.0, 1.0, n_notes).astype(np.float32)
        self.note_spd = self.rng.uniform(0.09, 0.16, n_notes).astype(np.float32)
        self.note_drift = self.rng.uniform(22.0, 115.0, n_notes).astype(np.float32) * self.s
        self.note_ph = self.rng.uniform(0, TAU, n_notes).astype(np.float32)

        n_dust = 38
        self.dust_x = self.rng.uniform(width * 0.12, width * 0.88, n_dust).astype(np.float32)
        self.dust_y = self.rng.uniform(height * 0.10, height * 0.82, n_dust).astype(np.float32)
        self.dust_ph = self.rng.uniform(0, TAU, n_dust).astype(np.float32)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = BG_DEEP * (1.0 - 0.35 * (yy / h))[..., None]

        # Warm diagonal volumetric stage/lantern spotlight cone
        sx0, sy0 = w * 0.24, h * 0.04
        cone_dx = xx - (sx0 + (yy - sy0) * 0.38)
        cone_w = np.clip(26 * s + (yy - sy0) * 0.36, 26 * s, 185 * s)
        cone = np.exp(-((cone_dx / cone_w) ** 2)) * smoothstep(h, self.ground_y - 12 * s, yy)
        bg += (cone * 0.42)[..., None] * SPOT_AMBER
        bg += (np.exp(-(((xx - self.cx) / (95 * s)) ** 2 + ((yy - (self.ground_y - 115 * s)) / (135 * s)) ** 2)) * 0.36)[..., None] * SPOT_GOLD

        # Stone archway silhouette behind musician
        ad = np.sqrt(((xx - w * 0.5) / (156 * s)) ** 2 + ((yy - h * 0.44) / (196 * s)) ** 2)
        arch_hole = (ad < 1.0) | ((np.abs(xx - w * 0.5) < 156 * s) & (yy > h * 0.44) & (yy < self.ground_y))
        arch_m = (~arch_hole).astype(np.float32) * smoothstep(h * 0.06, h * 0.14, yy) * smoothstep(self.ground_y + 4, self.ground_y - 2, yy)
        bg = bg * (1.0 - arch_m[..., None] * 0.85) + ARCH_DARK * (arch_m * 0.85)[..., None]

        # Reflective floor
        fl = smoothstep(self.ground_y - 2, self.ground_y + 4, yy)
        pool = np.exp(-(((xx - self.cx) / (110 * s)) ** 2 + ((yy - (self.ground_y + 34 * s)) / (36 * s)) ** 2))
        floor_col = mix(ARCH_DARK * 0.72, SPOT_AMBER * 0.65, pool * 0.88)
        bg = bg * (1.0 - fl[..., None]) + floor_col * fl[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.zeros((h, w), np.uint8)
        self.base_mat[arch_m > 0.4] = ARCH_M
        self.base_mat[fl > 0.35] = ARCH_M

    def _draw_violinist(self, canvas, mat_buf, t_sec: float, fade: float):
        if fade <= 0.01:
            return
        s = self.s
        cx, gy = self.cx, self.ground_y
        sway = math.sin(t_sec * 1.15) * 6.0 * s
        bow_slide = math.sin(t_sec * 2.35) * 18.0 * s
        x0, x1 = max(0, int(cx - 88 * s)), min(self.width, int(cx + 125 * s))
        y0, y1 = max(0, int(gy - 220 * s)), min(self.height, int(gy + 8 * s))
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]

        # Legs & flowing coat
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        m = np.maximum(m, capsule_mask(xx, yy, cx - 10 * s, gy - 88 * s, cx - 16 * s, gy - 2 * s, 9.5 * s, 6.2 * s))
        m = np.maximum(m, capsule_mask(xx, yy, cx + 6 * s, gy - 88 * s, cx + 16 * s, gy - 2 * s, 9.5 * s, 6.2 * s))
        # Torso leaning with music
        sx, sy = cx + 2 * s + sway, gy - 146 * s
        m = np.maximum(m, capsule_mask(xx, yy, cx - 2 * s, gy - 84 * s, sx, sy, 14 * s, 18 * s))
        # Coat tail
        m = np.maximum(m, capsule_mask(xx, yy, cx - 10 * s, gy - 86 * s, cx - 28 * s - sway * 0.4, gy - 32 * s, 10 * s, 4 * s))
        # Head tilted toward chinrest
        hx, hy = sx + 8 * s, sy - 22 * s
        m = np.maximum(m, smoothstep(13.2 * s, 10.8 * s, np.sqrt((xx - hx) ** 2 + ((yy - hy) / 1.12) ** 2)))
        # Violin holding arm
        vx_tip, vy_tip = sx + 54 * s, sy - 10 * s - sway * 0.25
        m = np.maximum(m, capsule_mask(xx, yy, sx + 8 * s, sy + 6 * s, vx_tip - 12 * s, vy_tip + 6 * s, 5.2 * s, 3.6 * s))
        # Bowing arm moving rhythmically
        hand_x, hand_y = sx + 22 * s + bow_slide * 0.45, sy + 20 * s + bow_slide * 0.55
        m = np.maximum(m, capsule_mask(xx, yy, sx - 6 * s, sy + 8 * s, hand_x, hand_y, 5.2 * s, 3.4 * s))

        # Violin body & neck
        v_body = capsule_mask(xx, yy, sx + 12 * s, sy - 4 * s, sx + 30 * s, sy - 7 * s, 9.5 * s, 8.2 * s)
        v_neck = capsule_mask(xx, yy, sx + 28 * s, sy - 7 * s, vx_tip, vy_tip, 2.2 * s, 1.8 * s)
        violin = np.maximum(v_body, v_neck)
        # Bow gliding perpendicular across the strings
        bx1, by1 = hand_x - 22 * s, hand_y - 24 * s
        bx2, by2 = hand_x + 28 * s, hand_y + 18 * s
        bow = capsule_mask(xx, yy, bx1, by1, bx2, by2, 1.2 * s)

        edge = smoothstep(0.18, 0.85, m) * smoothstep(0.99, 0.30, m)
        p_col = mix(SILH_DARK, SPOT_GOLD, np.clip(edge * 1.55 + smoothstep(gy, sy - 20 * s, yy) * 0.18, 0.0, 1.0))
        dst = canvas[y0:y1, x0:x1]
        pa = m * np.float32(fade)
        dst[:] = dst * (1.0 - pa[..., None]) + p_col * pa[..., None]
        mat_buf[y0:y1, x0:x1][pa > 0.30] = PLAYER_M

        va = violin * np.float32(fade)
        dst[:] = dst * (1.0 - va[..., None]) + VIOLIN_WOOD * va[..., None]
        mat_buf[y0:y1, x0:x1][va > 0.30] = VIOLIN_M
        ba = bow * np.float32(fade)
        dst[:] = dst * (1.0 - ba[..., None]) + NOTE_GLOW * ba[..., None]

    def _draw_notes(self, canvas, mat_buf, t_sec: float, fade: float):
        s = self.s
        ox, oy = self.cx + 38 * s, self.ground_y - 160 * s
        for t0, spd, drift, ph in zip(self.note_t0, self.note_spd, self.note_drift, self.note_ph):
            life = (float(t0) + t_sec * float(spd)) % 1.0
            px = ox + life * float(drift) + math.sin(t_sec * 2.2 + float(ph)) * 12 * s
            py = oy - life * (self.height * 0.46)
            alpha = float(fade * math.sin(life * math.pi) ** 0.75)
            ix, iy = int(px), int(py)
            if 2 <= ix < self.width - 2 and 2 <= iy < self.height - 2 and alpha > 0.08:
                canvas[iy - 2:iy + 3, ix - 2:ix + 3] += alpha * 0.42 * SPOT_GOLD
                canvas[iy, ix] += alpha * 1.1 * NOTE_GLOW
                mat_buf[iy - 1:iy + 2, ix - 1:ix + 2] = NOTE_M

    def render(self, t_sec: float):
        bf = ease(0.0, 1.4, t_sec)
        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)
        self._draw_violinist(canvas, mat_buf, t_sec, ease(0.35, 1.7, t_sec))
        self._draw_notes(canvas, mat_buf, t_sec, ease(0.6, 1.9, t_sec))
        for dx, dy, ph in zip(self.dust_x, self.dust_y, self.dust_ph):
            ix, iy = int((float(dx) + math.sin(t_sec * 0.7 + float(ph)) * 9 * self.s) % self.width), int((float(dy) - t_sec * 12) % (self.height * 0.85))
            tw = bf * (0.25 + 0.75 * (0.5 + 0.5 * math.sin(t_sec * 2.0 + float(ph))))
            if 0 <= ix < self.width and 0 <= iy < self.height:
                canvas[iy, ix] += tw * 0.75 * NOTE_GLOW
                if tw > 0.5:
                    mat_buf[iy, ix] = DUST_M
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
        self.letters = np.full((DUST_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == NOTE_M) | (ck.ravel()[edge] == DUST_M)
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
