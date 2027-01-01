from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 620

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
BLOOM_TINT = (1.00, 0.82, 0.88)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
SKY_M = 1
RIDGE_M = 2
BALLOON_M = 3
FLAME_M = 4
CLOUD_M = 5

WORDS = {
    SKY_M: "goldendawn",
    RIDGE_M: "highpeaks",
    BALLOON_M: "riseabove",
    FLAME_M: "*+^o",
    CLOUD_M: "~.-=",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

SKY_TOP = np.array([0.10, 0.08, 0.26], np.float32)
SKY_MID = np.array([0.46, 0.18, 0.36], np.float32)
SKY_SUN = np.array([1.00, 0.62, 0.30], np.float32)
SUN_CORE = np.array([1.00, 0.92, 0.62], np.float32)
RIDGE_FAR = np.array([0.22, 0.12, 0.24], np.float32)
RIDGE_NEAR = np.array([0.09, 0.06, 0.14], np.float32)
BAL_ROSE = np.array([0.96, 0.36, 0.56], np.float32)
BAL_GOLD = np.array([1.00, 0.78, 0.28], np.float32)
BAL_TEAL = np.array([0.28, 0.76, 0.88], np.float32)
BASKET_COL = np.array([0.36, 0.20, 0.12], np.float32)
CLOUD_COL = np.array([0.98, 0.76, 0.68], np.float32)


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

        self.horizon_y = height * 0.72
        self._build_backdrop()

        self.clouds = [
            (0.18, 0.24, 58.0 * self.s, 15.0 * self.s, 9.0 * self.s),
            (0.76, 0.18, 66.0 * self.s, 16.0 * self.s, 6.5 * self.s),
            (0.32, 0.56, 78.0 * self.s, 18.0 * self.s, 12.0 * self.s),
            (0.84, 0.52, 62.0 * self.s, 14.0 * self.s, 8.5 * self.s),
        ]

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        t_sky = np.clip(yy / max(1.0, self.horizon_y), 0.0, 1.0)
        bg = mix(SKY_TOP, SKY_MID, smoothstep(0.0, 0.58, t_sky))
        bg = mix(bg, SKY_SUN, smoothstep(0.42, 1.0, t_sky))

        # Sunrise solar disc & warm atmospheric bloom
        sun_d = np.sqrt((xx - w * 0.50) ** 2 + (yy - (self.horizon_y - 10 * s)) ** 2)
        bg += (np.exp(-(sun_d / (115 * s)) ** 2) * 0.45)[..., None] * SKY_SUN
        sun_disc = smoothstep(42 * s, 36 * s, sun_d)
        bg = bg * (1.0 - sun_disc[..., None]) + (SUN_CORE * 1.18) * sun_disc[..., None]

        # Layered misty mountain ridges
        r_far = self.horizon_y - (12 + 34 * np.abs(np.sin(xx * 0.0085 / s + 0.5)) + 14 * np.sin(xx * 0.022 / s)) * s
        r_near = h * 0.83 - (18 + 26 * np.abs(np.cos(xx * 0.011 / s + 1.2)) + 10 * np.cos(xx * 0.027 / s)) * s

        m_far = smoothstep(r_far - 2, r_far + 2, yy)
        m_near = smoothstep(r_near - 2, r_near + 2, yy)

        bg = bg * (1.0 - m_far[..., None]) + RIDGE_FAR * m_far[..., None]
        bg = bg * (1.0 - m_near[..., None]) + RIDGE_NEAR * m_near[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.full((h, w), SKY_M, np.uint8)
        self.base_mat[(m_far > 0.35) | (m_near > 0.35)] = RIDGE_M

    def _stamp_balloon(self, canvas, mat_buf, cx, cy, rad, burner_on=0.0):
        s = self.s
        x0, x1 = max(0, int(cx - rad * 1.2)), min(self.width, int(cx + rad * 1.2 + 1))
        y0, y1 = max(0, int(cy - rad * 1.2)), min(self.height, int(cy + rad * 2.1 + 1))
        if x0 >= x1 or y0 >= y1:
            return
        dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / rad
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / rad

        # Teardrop hot air balloon envelope profile
        taper = np.where(dy > 0.0, np.clip(1.0 - dy * 0.56, 0.28, 1.0), 1.0)
        env_d = np.sqrt((dx / taper) ** 2 + (dy / 1.12) ** 2)
        env_m = smoothstep(1.02, 0.90, env_d) * smoothstep(1.18, 1.00, dy)

        # Vertical striped silk panels (rose / gold / teal)
        stripe = np.cos(dx / np.maximum(taper, 0.25) * math.pi * 2.5)
        col = np.where((stripe > 0.25)[..., None], BAL_ROSE, np.where((stripe > -0.35)[..., None], BAL_GOLD, BAL_TEAL))
        # Equatorial decorative band
        band = smoothstep(0.14, 0.04, np.abs(dy - 0.12))
        col = col * (1.0 - band[..., None]) + SUN_CORE * band[..., None]

        # Subtle 3D shading + burner warmth rising from throat
        shade = np.clip(0.55 + 0.45 * (1.0 - np.abs(dx) / np.maximum(taper, 0.25)), 0.35, 1.0)
        burner_inner = np.exp(-((dx / 0.55) ** 2 + ((dy - 0.85) / 0.65) ** 2)) * burner_on
        col = col * shade[..., None] + burner_inner[..., None] * SUN_CORE * 1.1

        dst = canvas[y0:y1, x0:x1]
        dst[:] = dst * (1.0 - env_m[..., None]) + col * env_m[..., None]
        mat_buf[y0:y1, x0:x1][env_m > 0.35] = BALLOON_M

        # Hanging burner flame puff beneath throat
        if burner_on > 0.12:
            fl_y = cy + rad * 1.32
            fl_x0, fl_x1 = max(0, int(cx - rad * 0.35)), min(self.width, int(cx + rad * 0.36 + 1))
            fl_y0, fl_y1 = max(0, int(fl_y - rad * 0.25)), min(self.height, int(fl_y + rad * 0.28 + 1))
            if fl_x0 < fl_x1 and fl_y0 < fl_y1:
                fdx = (np.arange(fl_x0, fl_x1, dtype=np.float32)[None, :] - cx) / max(1.0, rad * 0.14)
                fdy = (np.arange(fl_y0, fl_y1, dtype=np.float32)[:, None] - fl_y) / max(1.0, rad * 0.18)
                fg = np.exp(-(fdx * fdx + fdy * fdy)) * burner_on * 1.35
                canvas[fl_y0:fl_y1, fl_x0:fl_x1] += fg[..., None] * SUN_CORE
                mat_buf[fl_y0:fl_y1, fl_x0:fl_x1][fg > 0.4] = FLAME_M

        # Suspension cords & woven basket
        bk_y = cy + rad * 1.56
        bk_hw = max(3, int(rad * 0.24))
        bk_hh = max(3, int(rad * 0.22))
        for k in range(int(rad * 0.40)):
            iy = int(cy + rad * 1.15 + k)
            if 0 <= iy < self.height:
                for side in (-1, 1):
                    ix = int(cx + side * rad * (0.28 - 0.08 * (k / max(1, rad * 0.40))))
                    if 0 <= ix < self.width:
                        canvas[iy, ix] = BASKET_COL * 1.2
        bx0, bx1 = max(0, int(cx - bk_hw)), min(self.width, int(cx + bk_hw + 1))
        by0, by1 = max(0, int(bk_y - bk_hh)), min(self.height, int(bk_y + bk_hh + 1))
        if bx0 < bx1 and by0 < by1:
            canvas[by0:by1, bx0:bx1] = BASKET_COL
            mat_buf[by0:by1, bx0:bx1] = BALLOON_M

    def render(self, t_sec: float):
        bf = ease(0.0, 1.35, t_sec)
        h, w = self.height, self.width
        s = self.s

        canvas = self.backdrop.copy()
        mat_buf = self.base_mat.copy()

        # Soft drifting sunrise clouds
        for fx, fy, rx, ry, spd in self.clouds:
            cx = (fx * w + t_sec * spd) % (w + 160 * s) - 80 * s
            cy = fy * h
            x0, x1 = max(0, int(cx - rx * 1.2)), min(w, int(cx + rx * 1.2 + 1))
            y0, y1 = max(0, int(cy - ry * 1.2)), min(h, int(cy + ry * 1.2 + 1))
            if x0 < x1 and y0 < y1:
                dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / rx
                dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) / ry
                cm = np.exp(-(dx * dx + dy * dy)) * 0.28
                canvas[y0:y1, x0:x1] += cm[..., None] * CLOUD_COL
                mat_buf[y0:y1, x0:x1][cm > 0.14] = CLOUD_M

        # Two smaller distant hot-air balloons drifting serenely
        self._stamp_balloon(
            canvas, mat_buf,
            w * 0.19 + math.sin(t_sec * 0.35) * 14 * s,
            h * 0.36 + math.cos(t_sec * 0.65) * 9 * s,
            24 * s,
            burner_on=max(0.0, math.sin(t_sec * 1.3 + 1.1)) ** 4 * 0.7,
        )
        self._stamp_balloon(
            canvas, mat_buf,
            w * 0.81 + math.cos(t_sec * 0.32) * 12 * s,
            h * 0.42 + math.sin(t_sec * 0.72) * 8 * s,
            19 * s,
            burner_on=max(0.0, math.sin(t_sec * 1.1 + 2.4)) ** 4 * 0.7,
        )

        # Hero foreground striped hot air balloon bobbing peacefully with periodic golden burner pulse
        hero_x = w * 0.50 + math.sin(t_sec * 0.45) * 14 * s
        hero_y = h * 0.34 + math.sin(t_sec * 0.85) * 12 * s
        burner = max(0.0, math.sin(t_sec * 1.35)) ** 5
        self._stamp_balloon(canvas, mat_buf, hero_x, hero_y, 70 * s, burner_on=burner)

        # Small V-shaped birds gliding gracefully across the golden sunrise sky
        for i in range(4):
            bx = (t_sec * (24 + i * 6) * s + i * 95 * s) % (w + 60 * s) - 30 * s
            by = h * (0.18 + i * 0.065) + math.sin(t_sec * 2.1 + i) * 5 * s
            flap = math.sin(t_sec * 7.5 + i * 1.3) * 4.5 * s
            for side in (-1, 1):
                for k in range(1, 8):
                    ix = int(bx + side * k * 1.2 * s)
                    iy = int(by + flap * (k / 7.0) - abs(k - 3.5) * 0.6 * s)
                    if 0 <= ix < w and 0 <= iy < h:
                        canvas[iy, ix] = RIDGE_NEAR * 0.6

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
        self.letters = np.full((CLOUD_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = (ck.ravel()[edge] == FLAME_M) | (ck.ravel()[edge] == CLOUD_M)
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
