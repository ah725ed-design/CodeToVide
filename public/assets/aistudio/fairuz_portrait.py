from __future__ import annotations

import base64
import math
import os
import zlib
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 424

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.92
GLOW_INTENSITY = 1.02
GLOW_TINT = 0.36
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.24
DARKEST_LETTER = 0.025

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.28
BLOOM_CEILING = 1.62
BLOOM_RADII = (1.6, 4.6, 11.5)
BLOOM_GAINS = (0.40, 0.28, 0.18)
BLOOM_TINT = (0.98, 0.90, 0.84)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

BG_M = 0
HAIR_M = 1
FACE_M = 2
EAR_M = 3
CALLIG_M = 4
SPARK_M = 5

WORDS = {
    HAIR_M: "Beirut",
    FACE_M: "Fairuz",
    EAR_M: "pearl",
    CALLIG_M: "Fairuz",
    SPARK_M: "*+^o",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Midnight Beirut twilight + warm golden spotlight & velvet ink portrait palette
SKY_TOP = np.array([0.014, 0.016, 0.050], np.float32)
SKY_MID = np.array([0.052, 0.032, 0.110], np.float32)
SKY_BOT = np.array([0.090, 0.038, 0.105], np.float32)

HALO_GOLD = np.array([0.92, 0.66, 0.42], np.float32)
HALO_ROSE = np.array([0.78, 0.28, 0.46], np.float32)

FACE_IVORY = np.array([0.97, 0.92, 0.86], np.float32)
FACE_SHADE = np.array([0.82, 0.68, 0.62], np.float32)
INK_VELVET = np.array([0.032, 0.022, 0.054], np.float32)

HAIR_RIM_GOLD = np.array([0.98, 0.80, 0.56], np.float32)
HAIR_RIM_ROSE = np.array([0.92, 0.44, 0.58], np.float32)
EARRING_PEARL = np.array([1.00, 0.95, 0.84], np.float32)
CALLIG_GOLD = np.array([1.00, 0.86, 0.56], np.float32)
CALLIG_ROSE = np.array([0.96, 0.46, 0.54], np.float32)
SPARK_GOLD = np.array([1.00, 0.88, 0.58], np.float32)

MASK_W, MASK_H = 216, 316

INK_MASK_B64 = (
    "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"
)

FACE_MASK_B64 = (
    "eNrtlr1NxTAUhW94xaNzQQ15iA1ooPMIrJAR2MCRGICRiERByQikpMMdRgRfbAdRnZMOqvu1nxId3x8nIsZ/sdPEVK86chWJCsre"
    "2KlqZikKWO2rwjl8VRNLoTpDVQ1J31Ri2VUXmh0frGXHB9tQblUjrPtroKo9iMrhP7Qj5QglOFWxljHCOo1c1b6cQFXK5xdB9a1F"
    "90muUeHLq3yUY65gu+Yjri6J2ul0e6BKDn3EnZxaeKjiejbY/7jHA+X4QPV8avqtqVG2KT9q5iqyxctXC1PLuTIVB5TDv9QQQwCl"
    "8m8teshkyZ8F1SO8t1WG6pMq/WrpocpKat/9qhHcGoGocms8aHtyxBfKE1LrreHuQDPbU9mdoj6vfTxDquabJkGq9qvTKYCZqrNR"
    "Bttn0uX77BeiHrVfyLDFwSWiktwksinxAo1Nq1R0aHxbpRJUndJ92FCyoTzfPceVbKieq60v4tppoR9ZpiTQv4ByAv5jMdi/lWEY"
    "hmEYhmEYhmEYhmEYhmH8Nd+Tws+0"
)

EAR_MASK_B64 = (
    "eNrt0yEKwmAYgOGJsIFBxtLKQAXL0uBfGExhxVNYLCaDWSy2XWNH8QA7hG3VI3iCt2j0feoL//fxwR9FkiTpVzmn3Vep4ZRyqji9"
    "OQ1YZidM8xenFaaYt1hwympMmxLTJTwoHRJM1xEfbGs8Rzh2lO5nnHV7Ylp3mIoJ077H5bd83sBp6deWJEmSJEmSJP25DyZlEAw="
)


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


def _bilinear_resize(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    sh, sw = src.shape
    ys = np.linspace(0.0, sh - 1.0, out_h, dtype=np.float32)
    xs = np.linspace(0.0, sw - 1.0, out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _decode_1bit(b64_tuple) -> np.ndarray:
    packed = zlib.decompress(base64.b64decode("".join(b64_tuple)))
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: MASK_W * MASK_H]
    return bits.reshape(MASK_H, MASK_W).astype(np.float32)


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.s = width / 420.0
        self.rng = np.random.default_rng(SEED)
        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)
        self.cx = width * 0.50

        self._decode_portrait_masks()
        self._build_backdrop()

        n_stars = 58
        self.st_x = self.rng.uniform(10.0, width - 10.0, n_stars).astype(np.float32)
        self.st_y = self.rng.uniform(10.0, height * 0.88, n_stars).astype(np.float32)
        self.st_ph = self.rng.uniform(0.0, TAU, n_stars).astype(np.float32)
        self.st_spd = self.rng.uniform(1.2, 3.2, n_stars).astype(np.float32)
        self.st_sz = self.rng.uniform(0.85, 1.9, n_stars).astype(np.float32) * self.s

        n_motes = 26
        self.mt_x0 = self.rng.uniform(-168.0, 168.0, n_motes).astype(np.float32) * self.s
        self.mt_y0 = self.rng.uniform(0.0, 1.0, n_motes).astype(np.float32)
        self.mt_spd = self.rng.uniform(0.04, 0.11, n_motes).astype(np.float32)
        self.mt_ph = self.rng.uniform(0.0, TAU, n_motes).astype(np.float32)
        self.mt_sz = self.rng.uniform(1.2, 2.3, n_motes).astype(np.float32) * self.s

    def _decode_portrait_masks(self) -> None:
        w, h = self.width, self.height
        raw_packed = zlib.decompress(base64.b64decode("".join(INK_MASK_B64)))
        nib = np.frombuffer(raw_packed, dtype=np.uint8)
        hi = (nib >> 4).astype(np.float32) / 15.0
        lo = (nib & 0x0F).astype(np.float32) / 15.0
        ink_src = np.empty(hi.size * 2, dtype=np.float32)
        ink_src[0::2] = hi
        ink_src[1::2] = lo
        ink_src = ink_src.reshape(MASK_H, MASK_W)

        face_src = _decode_1bit(FACE_MASK_B64)
        ear_src = _decode_1bit(EAR_MASK_B64)

        ph = int(round(h * 0.92))
        pw = int(round(ph * MASK_W / MASK_H))
        px0 = (w - pw) // 2
        py0 = int(round(h * 0.04))

        # Extract all 3 Arabic calligraphy diamond dots: ز (left hair), ف (right hair), ي (bottom right)
        dots_src = np.zeros((MASK_H, MASK_W), dtype=np.float32)
        dots_src[187:201, 62:75] = np.clip(1.0 - ink_src[187:201, 62:75], 0.0, 1.0)
        dots_src[194:208, 180:193] = np.clip(1.0 - ink_src[194:208, 180:193], 0.0, 1.0)
        dots_src[282:300, 141:163] = np.clip(ink_src[282:300, 141:163], 0.0, 1.0)

        ink_full = np.zeros((h, w), dtype=np.float32)
        face_full = np.zeros((h, w), dtype=np.float32)
        ear_full = np.zeros((h, w), dtype=np.float32)
        dots_full = np.zeros((h, w), dtype=np.float32)
        ink_full[py0:py0 + ph, px0:px0 + pw] = _bilinear_resize(ink_src, ph, pw)
        face_full[py0:py0 + ph, px0:px0 + pw] = _bilinear_resize(face_src, ph, pw)
        ear_full[py0:py0 + ph, px0:px0 + pw] = _bilinear_resize(ear_src, ph, pw)
        dots_full[py0:py0 + ph, px0:px0 + pw] = _bilinear_resize(dots_src, ph, pw)

        nx = (self.xx - px0) / max(1.0, float(pw))
        ny = (self.yy - py0) / max(1.0, float(ph))

        self.px0, self.py0, self.pw, self.ph = px0, py0, pw, ph
        self.nx, self.ny = nx, ny
        self.ink = np.clip(ink_full, 0.0, 1.0)
        self.face_raw = np.clip(face_full, 0.0, 1.0)
        self.ear_lace = np.clip(ear_full * (1.0 - self.ink * 0.55), 0.0, 1.0)
        self.dots_mask = np.clip(smoothstep(0.18, 0.55, dots_full), 0.0, 1.0)
        self.dots_cut = np.clip(soft_blur(self.dots_mask, max(1, round(1.8 * self.s))) * 1.45, 0.0, 1.0)
        self.ear_center = (px0 + 0.322 * pw, py0 + 0.258 * ph)

        # TRUE edge-only gradient rim highlights on wavy hair (dark velvet hair interior stays dark!)
        gy = np.zeros_like(self.ink)
        gx = np.zeros_like(self.ink)
        gy[1:-1, :] = self.ink[2:, :] - self.ink[:-2, :]
        gx[:, 1:-1] = self.ink[:, 2:] - self.ink[:, :-2]
        grad = np.sqrt(gx * gx + gy * gy)
        # Keep only outer contours & wispy strands; mask off inside solid hair & face center
        self.hair_rim = np.clip(grad * 1.45, 0.0, 1.0) * smoothstep(0.05, 0.35, self.ink) * (1.0 - 0.82 * soft_blur(self.face_raw, max(1, round(2.0 * self.s))))

        # Subtle delicate curved silk sheen inside dark hair (no rigid vertical stripes)
        wave_tex = np.abs(np.sin((nx * 19.0 + np.sin(ny * 8.5) * 1.4) * math.pi)) ** 5
        self.hair_sheen = wave_tex * smoothstep(0.62, 0.94, self.ink) * (1.0 - self.face_raw)

        # Render the entire "فيروز" calligraphy in velvety black just like her hair (with golden rims),
        # while keeping ALL 3 dots (ف، ز، ي) in radiant glowing champagne gold!
        self.callig_blend = np.zeros_like(self.ink)
        self.callig_ink = self.dots_mask
        self.hair_ink = np.clip(self.ink * (1.0 - self.dots_mask * 0.98), 0.0, 1.0)

        # Very subtle warm rose-gold neck/collarbone backlight glow beneath her chin
        self.neck_glow = (
            np.exp(-(((nx - 0.50) / 0.22) ** 2 + ((ny - 0.48) / 0.22) ** 2))
            * smoothstep(0.28, 0.36, ny)
            * smoothstep(0.75, 0.55, ny)
        )

        self.face_cx = px0 + 0.52 * pw
        self.face_cy = py0 + 0.172 * ph
        self.lip_xy = (px0 + 0.535 * pw, py0 + 0.238 * ph)

        self.face_shade = np.clip(
            1.0
            - 0.14 * np.clip((self.xx - self.face_cx) / (52 * self.s), -1.0, 1.0)
            - 0.10 * smoothstep(0.24, 0.30, ny),
            0.72,
            1.04,
        )

        # Soft golden backlight hugging the silhouette contour behind dark hair
        self.sil_aura = soft_blur(smoothstep(0.22, 0.65, self.ink * (1.0 - self.callig_blend) + self.face_raw), max(3, round(10.0 * self.s)))

        # Crisp hand-drawn contour sketch lines (face features + hair outline + wavy strands)
        face_edge_raw = np.zeros_like(self.face_raw)
        face_edge_raw[1:-1, :] += np.abs(self.face_raw[2:, :] - self.face_raw[:-2, :])
        face_edge_raw[:, 1:-1] += np.abs(self.face_raw[:, 2:] - self.face_raw[:, :-2])
        self.sketch_lines = np.clip(np.maximum(self.hair_rim * 1.15, np.clip(face_edge_raw * 0.9, 0.0, 1.0)) + self.ear_lace * 0.95, 0.0, 1.0)

        # Organic drawing stroke progression field: crown & face sketch FIRST, then flow outward down hair locks!
        dist_face = np.sqrt(((nx - 0.52) / 0.50) ** 2 + ((ny - 0.19) / 0.68) ** 2)
        wave_jit = 0.035 * np.sin(nx * 24.0 + ny * 18.0) + 0.020 * np.cos(nx * 41.0 - ny * 27.0)
        self.sketch_order = np.clip(dist_face * 0.88 + wave_jit, 0.0, 1.0)

        # Delicate angled pencil-hatching brush pattern revealed while shading fills in
        self.hatch = 0.5 + 0.5 * np.sin((nx * 54.0 + ny * 40.0 + 0.35 * np.sin(ny * 16.0)) * math.pi)

        # Authentic right-to-left reveal order for Arabic calligraphy & dots: ف -> ي -> ر -> و -> ز
        self.callig_order = np.clip((0.90 - nx) / 0.86 + (ny - 0.70) * 0.18, 0.0, 1.0)

        # Soft halo precompute for face & earring so ALL light parts glow like "فيروز"!
        self.face_halo = soft_blur(self.face_raw, max(2, round(5.2 * self.s)))
        self.ear_halo = soft_blur(self.ear_lace, max(1, round(2.5 * self.s)))

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        t = np.clip(yy / max(1.0, float(h)), 0.0, 1.0)
        bg = np.where(
            (t < 0.52)[..., None],
            mix(SKY_TOP, SKY_MID, np.clip(t / 0.52, 0.0, 1.0)),
            mix(SKY_MID, SKY_BOT, np.clip((t - 0.52) / 0.48, 0.0, 1.0)),
        )

        # Classic warm Beirut vinyl-stage golden halo behind Fairuz
        d_face = np.sqrt(((xx - self.face_cx) / (178 * s)) ** 2 + ((yy - (self.face_cy + 16 * s)) / (186 * s)) ** 2)
        bg += (np.exp(-(d_face * d_face)) * 0.34)[..., None] * HALO_GOLD

        # Subtle vintage rose aura behind the flowing lower hair & signature
        d_sig = np.sqrt(((xx - self.cx) / (196 * s)) ** 2 + ((yy - h * 0.74) / (128 * s)) ** 2)
        bg += (np.exp(-(d_sig * d_sig)) * 0.24)[..., None] * HALO_ROSE

        self.backdrop = bg.astype(np.float32)

    def render(self, t_sec: float):
        h, w = self.height, self.width
        s = self.s

        # Choreography timeline (live drawing reveal + unified golden-rose "فيروز" glow):
        # 0.0 -> 0.9: Midnight Beirut sky, stars & subtle stage glow fade in
        # 0.2 -> 3.4: Glowing golden-rose pencil sketch traces face features, earring & wavy hair contours
        # 1.8 -> 4.6: Dark velvet hair & eye/lip shading fill in via diagonal pencil-brush hatching
        # 2.4 -> 4.6: Warm luminous golden-ivory wash illuminates face & filigree earring (matching "فيروز"!)
        # 3.9 -> 6.9: Sweeping Arabic calligraphy "فيروز" + dots draw right-to-left in radiant gold
        # 6.4 -> 15+: Unified golden shimmer sweeps across the whole portrait, dots & signature!
        bf = ease(0.0, 0.8, t_sec)
        sketch_u = ease(0.15, 3.2, t_sec)
        shade_u = ease(1.6, 4.4, t_sec)
        wash_u = ease(2.2, 4.4, t_sec)
        callig_u = ease(3.5, 6.7, t_sec)
        shimmer_on = ease(6.3, 7.2, t_sec)
        breath = 0.94 + 0.06 * math.sin(t_sec * 1.65)

        # Single unified diagonal golden shimmer wave matching the "فيروز" effect across ALL light elements!
        sw_pos = 1.15 - (((t_sec * 0.26) % 1.55) - 0.15)
        diag_coord = self.nx * 0.80 + self.ny * 0.35
        uni_shim = np.exp(-((diag_coord - sw_pos) / 0.14) ** 2) * shimmer_on
        gold_glow_col = mix(CALLIG_GOLD, EARRING_PEARL, np.clip(uni_shim * 0.65, 0.0, 1.0)) * (0.94 + 0.08 * breath)

        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.zeros((h, w), np.uint8)

        # Twinkling golden dots/stars with the EXACT same gold core + rose halo + shimmer as "فيروز"!
        if bf > 0.08:
            for i in range(len(self.st_x)):
                tw = 0.40 + 0.60 * (0.5 + 0.5 * math.sin(t_sec * float(self.st_spd[i]) + float(self.st_ph[i])))
                sx, sy = float(self.st_x[i]), float(self.st_y[i])
                sz = float(self.st_sz[i])
                ix, iy = min(w - 1, max(0, int(sx))), min(h - 1, max(0, int(sy)))
                s_sh = float(uni_shim[iy, ix])
                pad = max(3, int(sz * 3.0))
                x0, x1 = max(0, int(sx - pad)), min(w, int(sx + pad + 1))
                y0, y1 = max(0, int(sy - pad)), min(h, int(sy + pad + 1))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - sx) / max(0.85, sz)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - sy) / max(0.85, sz)
                    d2 = dx * dx + dy * dy
                    halo = np.exp(-d2 * 0.38) * tw * bf * 0.42
                    core = np.exp(-d2 * 1.45) * tw * bf * (0.95 + 0.35 * s_sh)
                    canvas[y0:y1, x0:x1] += halo[..., None] * CALLIG_ROSE
                    canvas[y0:y1, x0:x1] += core[..., None] * (CALLIG_GOLD * (1.0 - 0.45 * s_sh) + EARRING_PEARL * (0.45 * s_sh))
                    mat_buf[y0:y1, x0:x1][core > 0.34] = CALLIG_M

        # Soft golden aura hugging behind her dark hair silhouette as the sketch progresses
        sil_rev = smoothstep(shade_u * 1.08 + 0.06, shade_u * 1.08 - 0.18, self.sketch_order)
        canvas += (self.sil_aura * 0.24 * breath * sil_rev)[..., None] * HALO_GOLD

        # Gentle warm rose-gold mist connecting chin down to calligraphy
        canvas += (self.neck_glow * 0.13 * wash_u * breath)[..., None] * CALLIG_GOLD

        # 1) LIVE PEN-SKETCH CONTOURS (razor-sharp golden lines traced first; calligraphy & dots stay hidden until written!)
        sk_rev = smoothstep(sketch_u * 1.10, sketch_u * 1.10 - 0.10, self.sketch_order)
        sk_area = (1.0 - self.callig_blend) * (1.0 - self.dots_cut)
        sk_mask = self.sketch_lines * sk_area * sk_rev
        sk_front = (
            np.exp(-((self.sketch_order - (sketch_u * 1.05)) / 0.026) ** 2)
            * (1.0 if 0.02 < sketch_u < 0.96 else 0.0)
            * smoothstep(0.10, 0.44, self.sketch_lines)
            * sk_area
        )
        # Active sketch strokes shine warmly like golden ink right before filling in
        line_fade = 1.0 - 0.22 * shade_u
        canvas += (soft_blur(sk_mask, max(1, round(2.2 * self.s))) * 0.26 * breath)[..., None] * CALLIG_ROSE
        canvas += sk_mask[..., None] * gold_glow_col * (0.96 * line_fade)
        canvas += sk_front[..., None] * EARRING_PEARL * 1.10
        mat_buf[sk_mask > 0.22] = CALLIG_M

        # 2) VELVETY DARK HAIR & FACIAL SHADING (fills smoothly with soft diagonal pencil-hatching!)
        sh_rev = smoothstep(shade_u * 1.14, shade_u * 1.14 - 0.20, self.sketch_order)
        hatch_mix = np.clip(0.42 + 0.58 * self.hatch, 0.0, 1.0) * (1.0 - shade_u * 0.88) + shade_u * 0.88
        hair_body = self.hair_ink * sh_rev * np.clip(hatch_mix, 0.0, 1.0)
        sheen_m = self.hair_sheen * sk_area * sh_rev * (0.05 + 0.09 * uni_shim)

        canvas = canvas * (1.0 - hair_body[..., None] * 0.97) + INK_VELVET * (hair_body[..., None] * 0.97)
        # Re-apply luminous contour gold rim on TOP of dark hair body (exact "فيروز" rim effect!)
        rim_top = self.hair_rim * sk_area * sk_rev
        canvas += rim_top[..., None] * gold_glow_col * (0.86 + 0.28 * uni_shim)[..., None]
        canvas += sheen_m[..., None] * CALLIG_GOLD
        mat_buf[hair_body > 0.28] = HAIR_M
        mat_buf[rim_top > 0.20] = CALLIG_M

        # 3) LUMINOUS GOLDEN-IVORY FACE (same warm rose-amber halo + shimmering golden effect as "فيروز"!)
        wash_rev = smoothstep(wash_u * 1.15, wash_u * 1.15 - 0.22, self.sketch_order)
        skin_m = self.face_raw * wash_rev
        canvas += (self.face_halo * 0.38 * wash_u * breath)[..., None] * CALLIG_ROSE
        skin_base = mix(FACE_SHADE, mix(FACE_IVORY, CALLIG_GOLD, np.full_like(self.face_shade, 0.34)), self.face_shade)
        skin_col = skin_base * (0.94 + 0.06 * breath) + EARRING_PEARL * (uni_shim * 0.30)[..., None]
        canvas = canvas * (1.0 - skin_m[..., None] * 0.96) + skin_col * (skin_m[..., None] * 0.98)
        mat_buf[skin_m > 0.26] = FACE_M

        # Delicate golden highlight on her sculpted lower lip (same warm halo!)
        if wash_u > 0.35:
            lx, ly = self.lip_xy
            ld2 = ((self.xx - lx) / (6.8 * s)) ** 2 + ((self.yy - ly) / (2.4 * s)) ** 2
            lip_gl = np.exp(-ld2) * 0.44 * wash_u * (0.90 + 0.22 * uni_shim)
            canvas += lip_gl[..., None] * gold_glow_col

        # 4) DELICATE FILIGREE EARRING (crisp lace loops with exact same golden-rose glow as "فيروز"!)
        ear_m = self.ear_lace * np.maximum(sk_rev * 0.70, wash_rev)
        ear_tw = 0.94 + 0.16 * math.sin(t_sec * 3.4)
        canvas += (self.ear_halo * 0.24 * wash_u * breath)[..., None] * CALLIG_ROSE
        canvas = canvas * (1.0 - ear_m[..., None] * 0.88) + (gold_glow_col * ear_tw) * (ear_m[..., None] * 0.98)
        mat_buf[ear_m > 0.20] = CALLIG_M
        if wash_u > 0.50:
            ex, ey = self.ear_center
            tw_pk = max(0.0, math.sin(t_sec * 2.2)) ** 5
            if tw_pk > 0.05:
                gl_r = int(13 * s)
                x0, x1 = max(0, int(ex - gl_r)), min(w, int(ex + gl_r + 1))
                y0, y1 = max(0, int(ey - gl_r)), min(h, int(ey + gl_r + 1))
                if x0 < x1 and y0 < y1:
                    dx = np.arange(x0, x1, dtype=np.float32)[None, :] - ex
                    dy = np.arange(y0, y1, dtype=np.float32)[:, None] - ey
                    halo = np.exp(-(dx * dx + dy * dy) / ((3.8 * s) ** 2)) * 0.46
                    rh = np.exp(-(np.abs(dy) / (0.8 * s)) ** 1.4) * np.exp(-np.abs(dx) / (9.5 * s)) * 0.78
                    rv = np.exp(-(np.abs(dx) / (0.8 * s)) ** 1.4) * np.exp(-np.abs(dy) / (9.5 * s)) * 0.78
                    canvas[y0:y1, x0:x1] += ((halo + rh + rv) * tw_pk * wash_u)[..., None] * CALLIG_GOLD

        # 5) SWEEPING ARABIC CALLIGRAPHY "فيروز" + ALL DOTS ("نقط") emerging right-to-left in radiant gold!
        if callig_u > 0.01:
            c_rev = smoothstep(callig_u * 1.12, callig_u * 1.12 - 0.14, self.callig_order)
            c_mask = self.callig_ink * c_rev
            front_glow = (
                np.exp(-((self.callig_order - (callig_u * 1.08)) / 0.036) ** 2)
                * (1.0 if callig_u < 0.96 else 0.0)
                * smoothstep(0.08, 0.45, self.callig_ink)
            )
            c_halo = soft_blur(c_mask, max(2, round(4.0 * self.s)))
            canvas += (c_halo * 0.44 * breath)[..., None] * CALLIG_ROSE
            c_col = gold_glow_col + EARRING_PEARL * (uni_shim * 0.34)[..., None]
            canvas = canvas * (1.0 - c_mask[..., None] * 0.96) + c_col * (c_mask[..., None] * 1.04)
            canvas += front_glow[..., None] * EARRING_PEARL * 0.92
            mat_buf[c_mask > 0.22] = CALLIG_M

        # Soft rising golden stardust dots with the EXACT same gold core + rose halo + shimmer as "فيروز"!
        if bf > 0.15:
            for i in range(len(self.mt_x0)):
                life = (float(self.mt_y0[i]) + t_sec * float(self.mt_spd[i])) % 1.0
                fx = self.cx + float(self.mt_x0[i]) + math.sin(t_sec * 1.4 + float(self.mt_ph[i])) * 10.0 * s
                fy = h * 0.94 - life * (h * 0.88)
                fade = (math.sin(life * math.pi) ** 0.75) * bf * 0.78
                if (fx - self.face_cx) ** 2 + (fy - self.face_cy) ** 2 < (58 * s) ** 2:
                    fade *= 0.15
                ix, iy = min(w - 1, max(0, int(fx))), min(h - 1, max(0, int(fy)))
                s_sh = float(uni_shim[iy, ix])
                sz = float(self.mt_sz[i])
                pad = max(3, int(sz * 3.0))
                x0, x1 = max(0, int(fx - pad)), min(w, int(fx + pad + 1))
                y0, y1 = max(0, int(fy - pad)), min(h, int(fy + pad + 1))
                if x0 < x1 and y0 < y1:
                    dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - fx) / max(1.0, sz)
                    dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - fy) / max(1.0, sz)
                    d2 = dx * dx + dy * dy
                    halo = np.exp(-d2 * 0.40) * fade * 0.44
                    core = np.exp(-d2 * 1.50) * fade * (0.95 + 0.35 * s_sh)
                    canvas[y0:y1, x0:x1] += halo[..., None] * CALLIG_ROSE
                    canvas[y0:y1, x0:x1] += core[..., None] * (CALLIG_GOLD * (1.0 - 0.45 * s_sh) + EARRING_PEARL * (0.45 * s_sh))
                    mat_buf[y0:y1, x0:x1][core > 0.34] = CALLIG_M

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
        self.letters = np.full((SPARK_M + 1, self.rows, self.cols), self.blank, np.intp)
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
            sp = ck.ravel()[edge] == SPARK_M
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
