from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 420, 560
BACKGROUND = (0, 0, 0)
SEED = 412

USERNAME = "ahm3d.dev"
FONT_NAMES = "jetbrainsmono,dejavusansmono,consolas,couriernew,monospace"

# ASCII mosaic & optical grading parameters
CHAR_SIZE = 5
LINE_HEIGHT = 0.90
BOLD = True
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.64
BRIGHTNESS = 1.48
SHARPNESS = 0.90
GLOW_INTENSITY = 1.00
GLOW_TINT = 0.38
EDGE_CONTRAST, EDGE_SHARE = 0.08, 0.28
EDGE_FILL = 0.32
EDGE_LIGHT = 1.22
DARKEST_LETTER = 0.025

BLOOM_SCALE = 3
BLOOM_THRESHOLD = 0.22
BLOOM_CEILING = 1.76
BLOOM_RADII = (2.0, 5.5, 14.0)
BLOOM_GAINS = (0.50, 0.40, 0.28)
BLOOM_TINT = (1.00, 0.86, 0.70)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
TAU = 2.0 * math.pi

# Material IDs
BG_M = 0
STREET_M = 1
COAT_M = 2
DRESS_M = 3
RAIN_M = 4
LAMP_M = 5

WORDS = {
    STREET_M: "wetstones",
    COAT_M: "nightwaltz",
    DRESS_M: "silkscarlet",
    RAIN_M: "/|\\:",
    LAMP_M: "*+.:",
}
EDGE_CHARS = ".,'\":;!/\\|()<>[]{}*^~"

# Cinematic palette: deep midnight-blue avenue vs warm golden lamp & scarlet silk gown
SKY_TOP = np.array([0.02, 0.04, 0.11], np.float32)
SKY_MID = np.array([0.05, 0.09, 0.20], np.float32)
LAMP_GOLD = np.array([1.00, 0.85, 0.46], np.float32)
LAMP_AMBER = np.array([0.96, 0.56, 0.20], np.float32)
COOL_MIST = np.array([0.16, 0.28, 0.50], np.float32)

IRON_DARK = np.array([0.05, 0.06, 0.10], np.float32)
COAT_DARK = np.array([0.08, 0.09, 0.15], np.float32)
COAT_RIM = np.array([1.00, 0.78, 0.44], np.float32)

SKIN_SHADE = np.array([0.28, 0.16, 0.16], np.float32)
SKIN_RIM = np.array([0.98, 0.76, 0.56], np.float32)

DRESS_SHADOW = np.array([0.36, 0.04, 0.12], np.float32)
DRESS_DEEP = np.array([0.62, 0.08, 0.20], np.float32)
DRESS_MID = np.array([0.92, 0.22, 0.34], np.float32)
DRESS_HI = np.array([1.00, 0.72, 0.56], np.float32)

RAIN_WARM = np.array([1.00, 0.88, 0.64], np.float32)
RAIN_COOL = np.array([0.46, 0.66, 0.90], np.float32)
PAVEMENT_DARK = np.array([0.04, 0.06, 0.12], np.float32)


def smoothstep(a: np.ndarray | float, b: np.ndarray | float, x: np.ndarray | float) -> np.ndarray | float:
    span = b - a
    safe_span = np.where(np.abs(span) < 1e-6, np.where(span < 0, -1e-6, 1e-6), span)
    t = np.clip((x - a) / safe_span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def mix(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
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


def capsule_mask(
    xx: np.ndarray,
    yy: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    r1: float,
    r2: float | None = None,
) -> np.ndarray:
    if r2 is None:
        r2 = r1
    vx, vy = x2 - x1, y2 - y1
    len2 = max(1e-4, vx * vx + vy * vy)
    t = np.clip(((xx - x1) * vx + (yy - y1) * vy) / len2, 0.0, 1.0)
    px = x1 + t * vx
    py = y1 + t * vy
    rad = r1 + (r2 - r1) * t
    d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
    return smoothstep(rad + 1.4, rad - 0.8, d)


def ellipse_mask(xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, rx: float, ry: float, ang: float = 0.0) -> np.ndarray:
    dx = xx - cx
    dy = yy - cy
    if abs(ang) > 1e-4:
        ca, sa = math.cos(ang), math.sin(ang)
        dx, dy = ca * dx + sa * dy, -sa * dx + ca * dy
    d = np.sqrt((dx / max(1e-4, rx)) ** 2 + (dy / max(1e-4, ry)) ** 2)
    return smoothstep(1.05, 0.84, d)


def draw_waltz_couple(
    canvas: np.ndarray,
    mat_buf: np.ndarray,
    cx: float,
    ground_y: float,
    s: float,
    t_sec: float,
    fade: float,
) -> tuple[float, float]:
    """Renders an expressive, anatomically graceful waltzing couple in warm backlit rim light.

    Returns (dress_center_x, dress_intensity) so the wet street reflection sways synchronously.
    """
    if fade <= 0.01:
        return cx, 0.0

    # Smooth continuous waltz phrase: sway, graceful rise-and-fall, subtle dramatic dip
    phase = t_sec * 1.15
    sway = math.sin(phase) * 16.0 * s
    dip = (0.5 + 0.5 * math.sin(phase * 0.5 - 0.4)) ** 2.6  # gentle periodic dip
    rise = abs(math.cos(phase)) * 5.0 * s
    flare = 0.5 + 0.5 * math.sin(phase * 2.0 - 0.6)

    x0 = max(0, int(cx - 145 * s))
    x1 = min(canvas.shape[1], int(cx + 165 * s))
    y0 = max(0, int(ground_y - 235 * s))
    y1 = min(canvas.shape[0], int(ground_y + 12 * s))
    if x0 >= x1 or y0 >= y1:
        return cx, 0.0

    xx = np.arange(x0, x1, dtype=np.float32)[None, :]
    yy = np.arange(y0, y1, dtype=np.float32)[:, None]

    # --- 1) GENTLEMAN (left, sleek tailored coat leaning in to lead) ---
    mx_hip = cx - 22.0 * s + sway * 0.60
    my_hip = ground_y - 86.0 * s - rise * 0.4 + dip * 8.0 * s
    m_lean = 10.0 * s + dip * 12.0 * s + math.sin(phase) * 5.0 * s
    mx_sh = mx_hip + m_lean * 0.55
    my_sh = my_hip - 56.0 * s + dip * 5.0 * s
    mx_hd = mx_sh + 5.0 * s + dip * 4.0 * s
    my_hd = my_sh - 21.0 * s

    # Tapered trousers & dress shoes grounded cleanly on cobblestones
    m_leg_b = capsule_mask(xx, yy, mx_hip - 5 * s, my_hip, mx_hip - 16 * s - sway * 0.25, ground_y - 3 * s, 7.6 * s, 4.6 * s)
    m_leg_f = capsule_mask(xx, yy, mx_hip + 5 * s, my_hip, mx_hip + 10 * s + sway * 0.15, ground_y - 2 * s, 7.6 * s, 4.6 * s)
    m_shoe_b = ellipse_mask(xx, yy, mx_hip - 14 * s - sway * 0.25, ground_y - 2 * s, 7.0 * s, 3.2 * s)
    m_shoe_f = ellipse_mask(xx, yy, mx_hip + 13 * s + sway * 0.15, ground_y - 1.5 * s, 7.2 * s, 3.2 * s)

    # Tailored slim-waist tuxedo torso & gently fluttering coat tail behind him
    m_torso = capsule_mask(xx, yy, mx_hip, my_hip + 2 * s, mx_sh, my_sh, 10.5 * s, 14.5 * s)
    m_coat_tail = capsule_mask(
        xx, yy,
        mx_hip - 6 * s, my_hip - 6 * s,
        mx_hip - (24 + 8 * flare) * s - sway * 0.4, my_hip + 34 * s,
        9.0 * s, 5.2 * s,
    )
    # Gentleman's head + swept hair contour
    m_neck = capsule_mask(xx, yy, mx_sh + 1 * s, my_sh - 2 * s, mx_hd, my_hd + 8 * s, 4.6 * s, 4.4 * s)
    m_head = ellipse_mask(xx, yy, mx_hd, my_hd, 10.2 * s, 11.8 * s, 0.14)
    # Classic subtle fedora brim silhouette tilted romantically
    brim = ellipse_mask(xx, yy, mx_hd + 1 * s, my_hd - 8.5 * s, 16.5 * s, 3.2 * s, 0.18)
    crown = ellipse_mask(xx, yy, mx_hd - 1 * s, my_hd - 13 * s, 10.5 * s, 6.2 * s, 0.18)
    m_hat = np.maximum(brim, crown)

    # Joined raised hands arcing cleanly between & above their heads
    hand_x = cx + 4.0 * s + sway * 1.10 - dip * 4.0 * s
    hand_y = my_sh - 46.0 * s + math.sin(phase) * 7.0 * s + dip * 6.0 * s
    m_arm_l = capsule_mask(xx, yy, mx_sh - 6 * s, my_sh + 2 * s, hand_x - 10 * s, my_sh - 16 * s, 4.4 * s, 3.4 * s)
    m_fore_l = capsule_mask(xx, yy, hand_x - 10 * s, my_sh - 16 * s, hand_x, hand_y, 3.4 * s, 2.5 * s)

    # --- 2) LADY (right, slender waist, arched graceful back, billowing layered scarlet gown) ---
    wx_hip = cx + 18.0 * s + sway * 0.78 + dip * 4.0 * s
    wy_hip = ground_y - 82.0 * s - rise * 0.55 + dip * 14.0 * s
    arch = 11.0 * s + dip * 22.0 * s - math.sin(phase) * 4.0 * s
    wx_sh = wx_hip + arch * 0.65
    wy_sh = wy_hip - 42.0 * s + dip * 10.0 * s
    wx_hd = wx_sh + 6.0 * s + dip * 10.0 * s
    wy_hd = wy_sh - 17.5 * s + dip * 4.0 * s

    # Gentleman's right arm reaching cleanly around her waist to support the dip
    m_arm_r = capsule_mask(xx, yy, mx_sh + 8 * s, my_sh + 5 * s, wx_hip + 4 * s, wy_hip - 12 * s, 4.8 * s, 3.6 * s)

    m_mask = np.maximum.reduce([m_leg_b, m_leg_f, m_shoe_b, m_shoe_f, m_torso, m_coat_tail, m_neck, m_head, m_hat, m_arm_l, m_fore_l, m_arm_r])
    m_edge = smoothstep(0.16, 0.85, m_mask) * smoothstep(0.99, 0.28, m_mask)
    m_lamp_face = smoothstep(mx_sh + 22 * s, mx_sh - 22 * s, xx) * smoothstep(ground_y - 10 * s, my_hd - 16 * s, yy)
    m_col = mix(COAT_DARK, COAT_RIM, np.clip(m_edge * (0.65 + 1.35 * m_lamp_face), 0.0, 1.0))

    # Slender graceful upper torso & raised curving arm joining his hand
    w_waist = capsule_mask(xx, yy, wx_hip, wy_hip, wx_sh, wy_sh, 7.2 * s, 8.8 * s)
    w_neck = capsule_mask(xx, yy, wx_sh + 1 * s, wy_sh - 1 * s, wx_hd - 1 * s, wy_hd + 7 * s, 3.6 * s, 3.2 * s)
    w_head = ellipse_mask(xx, yy, wx_hd, wy_hd, 9.2 * s, 10.6 * s, -0.25 - dip * 0.25)
    # Elegant hair bun + sweeping wind-tossed ponytail ribbon
    w_bun = ellipse_mask(xx, yy, wx_hd + 9.0 * s, wy_hd - 2.0 * s, 5.8 * s, 5.2 * s)
    w_arm_up = capsule_mask(xx, yy, wx_sh - 5 * s, wy_sh + 2 * s, hand_x, hand_y, 3.3 * s, 2.3 * s)
    w_arm_sh = capsule_mask(xx, yy, wx_sh - 4 * s, wy_sh + 2 * s, mx_sh + 4 * s, my_sh + 3 * s, 3.2 * s, 2.5 * s)
    # Graceful arched ankle & heel peeking softly beneath the skirt hem
    w_leg_st = capsule_mask(xx, yy, wx_hip, wy_hip + 35 * s, wx_hip - 6 * s, ground_y - 2 * s, 4.4 * s, 2.4 * s)
    w_leg_kick = capsule_mask(xx, yy, wx_hip + 8 * s, wy_hip + 30 * s, wx_hip + 28 * s + dip * 12 * s, ground_y - 12 * s - rise, 4.2 * s, 2.2 * s)

    w_skin = np.maximum.reduce([w_neck, w_head, w_bun, w_arm_up, w_arm_sh, w_leg_st, w_leg_kick])
    w_skin_edge = smoothstep(0.18, 0.85, w_skin) * smoothstep(0.99, 0.28, w_skin)
    w_skin_col = mix(SKIN_SHADE, SKIN_RIM, np.clip(w_skin_edge * 1.4 + smoothstep(wy_hip, wy_hd, yy) * 0.35, 0.0, 1.0))

    # --- 3) SEAMLESS LAYERED SCARLET SATIN WALTZ GOWN (bodice -> cinched waist -> swirling flared skirt) ---
    dy_sk = (yy - wy_hip) / max(1.0, 68.0 * s)
    d_cl = np.clip(dy_sk, 0.0, 1.15)
    # Dynamic curved swirl trailing backward from the waltz momentum
    trail = (16.0 + 26.0 * flare + 14.0 * dip) * s * (d_cl ** 1.35) - sway * 0.55 * d_cl
    sk_cx = wx_hip + 6.0 * s + trail
    # Concave hourglass flare (cinched waist curving smoothly outward into full ballroom hem!)
    sk_hw = (7.4 + (54.0 + 20.0 * flare) * (d_cl ** 1.18)) * s
    # Soft scalloped fluttering silk hemline
    hem_len = (64.0 + 8.0 * flare) * s
    hem_y = wy_hip + hem_len + 6.5 * s * np.sin((xx - sk_cx) * (0.14 / s) + t_sec * 3.8) + 3.5 * s * np.cos((xx - sk_cx) * (0.28 / s) - t_sec * 2.5)
    skirt_m = (
        smoothstep(sk_hw + 2.5, sk_hw - 2.2, np.abs(xx - sk_cx))
        * smoothstep(-0.08, 0.04, dy_sk)
        * smoothstep(hem_y + 2.5, hem_y - 4.0, yy)
    )
    # Flowing crimson bodice seamlessly joined to waist
    bodice_m = capsule_mask(xx, yy, wx_hip, wy_hip + 2 * s, wx_sh - 1 * s, wy_sh + 6 * s, 7.8 * s, 9.8 * s)
    dress_m = np.maximum(skirt_m, bodice_m)

    # Rich silk pleat shading with warm golden streetlamp rim along the leading left edge & swirling folds
    u_x = (xx - sk_cx) / np.maximum(sk_hw, 10.0)
    pleat1 = 0.5 + 0.5 * np.sin(u_x * 9.5 + d_cl * 2.8 - t_sec * 2.2)
    pleat2 = 0.5 + 0.5 * np.cos(u_x * 16.0 - d_cl * 1.9 + t_sec * 1.6)
    lamp_side = smoothstep(0.65, -0.85, u_x)  # brighter toward streetlamp on the left
    hem_glow = smoothstep(0.55, 1.0, d_cl) * 0.25
    silk_lit = np.clip(0.18 + 0.42 * pleat1 + 0.16 * pleat2 + 0.34 * lamp_side + hem_glow, 0.0, 1.0)
    d_edge = smoothstep(0.16, 0.85, dress_m) * smoothstep(0.99, 0.30, dress_m)

    dr_col = mix(DRESS_SHADOW, DRESS_DEEP, smoothstep(0.0, 0.36, silk_lit))
    dr_col = mix(dr_col, DRESS_MID, smoothstep(0.30, 0.72, silk_lit))
    dr_col = mix(dr_col, DRESS_HI, np.clip(smoothstep(0.74, 1.0, silk_lit) + d_edge * lamp_side * 0.75, 0.0, 1.0))

    # Composite in correct depth order: gentleman -> lady skin/hair -> scarlet silk gown -> gentleman's right arm? Wait, coat in front slightly on left!
    dst = canvas[y0:y1, x0:x1]
    mb = mat_buf[y0:y1, x0:x1]

    wa_s = w_skin * np.float32(fade)
    dst[:] = dst * (1.0 - wa_s[..., None]) + w_skin_col * wa_s[..., None]
    mb[wa_s > 0.32] = DRESS_M

    ma = m_mask * np.float32(fade)
    dst[:] = dst * (1.0 - ma[..., None]) + m_col * ma[..., None]
    mb[ma > 0.32] = COAT_M

    # Draw woman's flowing scarlet gown in front so the billowing skirt steals the spotlight
    da = dress_m * np.float32(fade)
    dst[:] = dst * (1.0 - da[..., None]) + dr_col * da[..., None]
    mb[da > 0.30] = DRESS_M

    # Re-stamp gentleman's protective right arm subtly over waist edge so their hold looks physically connected
    arm_f = m_arm_r * np.float32(fade * 0.85)
    dst[:] = dst * (1.0 - arm_f[..., None]) + m_col * arm_f[..., None]

    # Tiny glowing highlight ring around joined hands
    hd = np.sqrt((xx - hand_x) ** 2 + (yy - hand_y) ** 2)
    dst[:] += (np.exp(-(hd / (9.0 * s)) ** 2) * 0.35 * fade)[..., None] * LAMP_GOLD

    return float(np.mean(sk_cx)), float(fade)


class Scene:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(SEED)
        s = width / 420.0
        self.s = s
        self.ground_y = height * 0.77
        self.lamp_x = width * 0.27
        self.lamp_y = height * 0.21
        self.cx = width * 0.54

        self.yy, self.xx = np.mgrid[0:height, 0:width].astype(np.float32)
        self._build_backdrop()

        # Sparkling slanted falling rain streaks
        n_rain = 135
        self.rain_x = self.rng.uniform(-45.0, width + 45.0, n_rain).astype(np.float32)
        self.rain_y = self.rng.uniform(0.0, height, n_rain).astype(np.float32)
        self.rain_spd = self.rng.uniform(225.0, 385.0, n_rain).astype(np.float32) * s
        self.rain_len = self.rng.uniform(13.0, 27.0, n_rain).astype(np.float32) * s

        # Concentric splash ripple rings on wet cobblestones
        n_rip = 15
        self.rip_x = self.rng.uniform(24.0, width - 24.0, n_rip).astype(np.float32)
        self.rip_y = self.rng.uniform(self.ground_y + 10.0 * s, height - 14.0 * s, n_rip).astype(np.float32)
        self.rip_ph = self.rng.uniform(0.0, TAU, n_rip).astype(np.float32)

    def _build_backdrop(self) -> None:
        h, w = self.height, self.width
        s = self.s
        xx, yy = self.xx, self.yy

        # Deep twilight avenue sky gradient
        t_sky = np.clip(yy / max(1.0, self.ground_y), 0.0, 1.0)
        bg = mix(SKY_TOP, SKY_MID, t_sky ** 1.1)
        bg += (0.22 * np.exp(-((yy - self.ground_y) / (115 * s)) ** 2))[..., None] * COOL_MIST

        # Volumetric golden light cone pouring diagonally from the lantern down onto the dancers
        cone_cx = self.lamp_x + (yy - self.lamp_y) * 0.36
        cone_w = np.clip(16.0 * s + (yy - self.lamp_y) * 0.44, 16.0 * s, 215.0 * s)
        cone = (
            np.exp(-(((xx - cone_cx) / cone_w) ** 2))
            * smoothstep(self.lamp_y - 10 * s, self.lamp_y + 16 * s, yy)
            * smoothstep(self.ground_y + 50 * s, self.ground_y - 15 * s, yy)
            * np.clip(1.0 - (yy - self.lamp_y) / (h * 0.88), 0.16, 1.0)
        )
        bg += (cone * 0.38)[..., None] * LAMP_AMBER

        # Distant warm golden bokeh city/café lights lining the misty evening avenue
        bokeh_pts = [
            (0.76, 0.56, 17, 0.28),
            (0.88, 0.60, 13, 0.26),
            (0.11, 0.60, 12, 0.22),
            (0.66, 0.65, 10, 0.24),
            (0.84, 0.47, 15, 0.20),
            (0.94, 0.54, 9, 0.18),
            (0.06, 0.52, 10, 0.18),
        ]
        for bx, by, br, gain in bokeh_pts:
            bd = np.sqrt((xx - bx * w) ** 2 + (yy - by * h) ** 2)
            bg += (smoothstep(br * s, br * s * 0.15, bd) * gain)[..., None] * LAMP_AMBER

        # Ornate vintage wrought-iron streetlamp (fluted base + tall pole + curved bracket + hexagonal lantern)
        post_x = self.lamp_x - 36.0 * s
        pole = smoothstep(4.2 * s, 1.8 * s, np.abs(xx - post_x)) * smoothstep(self.lamp_y - 4 * s, self.lamp_y + 4 * s, yy) * smoothstep(self.ground_y + 8 * s, self.ground_y - 2 * s, yy)
        base_t = np.clip((yy - (self.ground_y - 42 * s)) / (46 * s), 0.0, 1.0)
        base_w = (4.5 + 8.5 * base_t) * s
        base = smoothstep(base_w + 1.2, base_w - 0.8, np.abs(xx - post_x)) * smoothstep(self.ground_y - 44 * s, self.ground_y - 36 * s, yy) * smoothstep(self.ground_y + 8 * s, self.ground_y, yy)
        # Smooth upward-arching bracket joining pole cleanly to top of lantern cap
        arc_x = np.clip((xx - post_x) / max(1.0, self.lamp_x - post_x), 0.0, 1.0)
        arc_y = (self.lamp_y - 16 * s) - 18.0 * s * np.sin(arc_x * math.pi)
        arm = (
            smoothstep(3.0 * s, 1.2 * s, np.abs(yy - arc_y))
            * smoothstep(post_x - 2 * s, post_x + 1 * s, xx)
            * smoothstep(self.lamp_x + 2 * s, self.lamp_x - 1 * s, xx)
        )
        # Lantern hood cap & bottom finial frame
        cap_dy = yy - (self.lamp_y - 16 * s)
        cap_hw = (3.5 + 12.0 * np.clip(cap_dy / (10 * s), 0.0, 1.0)) * s
        cap = smoothstep(cap_hw + 1.0, cap_hw - 0.8, np.abs(xx - self.lamp_x)) * smoothstep(-1 * s, 2 * s, cap_dy) * smoothstep(12 * s, 9 * s, cap_dy)
        fin = smoothstep(9 * s, 7 * s, np.abs(xx - self.lamp_x)) * smoothstep(self.lamp_y + 11 * s, self.lamp_y + 13 * s, yy) * smoothstep(self.lamp_y + 18 * s, self.lamp_y + 15 * s, yy)

        iron_m = np.maximum.reduce([pole, base, arm, cap, fin])
        bg = bg * (1.0 - iron_m[..., None]) + IRON_DARK * iron_m[..., None]

        # Glowing warm lantern bulb inside glass hood
        ld = np.sqrt((xx - self.lamp_x) ** 2 + (yy - self.lamp_y) ** 2)
        bg += (np.exp(-(ld / (34.0 * s)) ** 2) * 0.72)[..., None] * LAMP_AMBER
        bg += (np.exp(-(ld / (11.0 * s)) ** 2) * 1.55)[..., None] * LAMP_GOLD

        # Wet cobblestone street base
        g_m = smoothstep(self.ground_y - 2.0, self.ground_y + 4.0, yy)
        gt = np.clip((yy - self.ground_y) / max(1.0, h - self.ground_y), 0.0, 1.0)
        cobble = 0.84 + 0.16 * np.sin((yy - self.ground_y) * 0.36 / s) * np.cos(xx * 0.08 / s)
        street_col = mix(PAVEMENT_DARK * 1.4, PAVEMENT_DARK, gt) * cobble[..., None]
        # Warm puddle light pool directly underneath the lamp beam
        lamp_pool = np.exp(-(((xx - self.lamp_x) / (58 * s)) ** 2 + ((yy - (self.ground_y + 22 * s)) / (46 * s)) ** 2)) * 0.58
        dancer_pool = np.exp(-(((xx - self.cx) / (112 * s)) ** 2 + ((yy - (self.ground_y + 38 * s)) / (48 * s)) ** 2)) * 0.44
        street_col += (lamp_pool + dancer_pool)[..., None] * LAMP_AMBER
        bg = bg * (1.0 - g_m[..., None]) + street_col * g_m[..., None]

        self.backdrop = bg.astype(np.float32)
        self.base_mat = np.zeros((h, w), np.uint8)
        self.base_mat[ld < 13.0 * s] = LAMP_M
        self.base_mat[g_m > 0.35] = STREET_M

    def _draw_live_reflection(self, canvas: np.ndarray, t_sec: float, dress_cx: float, fade: float) -> None:
        """Draws a shimmering wet-pavement reflection of the dancing scarlet dress & streetlamp."""
        if fade <= 0.01:
            return
        s = self.s
        gy = int(self.ground_y)
        yy = self.yy[gy:]
        xx = self.xx[gy:]
        wt = np.clip((yy - self.ground_y) / max(1.0, self.height - self.ground_y), 0.0, 1.0)

        ripple = np.sin(yy * 0.48 / s - t_sec * 3.8 + np.sin(xx * 0.05 + t_sec * 1.3) * 1.6)
        shimmer = 0.55 + 0.45 * ripple

        # Inverted crimson gown reflection swaying smoothly with the live dress center
        ref_x = np.exp(-((xx - (dress_cx + 12 * s)) / (44 * s + 18 * s * wt)) ** 2)
        ref_y = np.exp(-((wt - 0.18) / 0.42) ** 2)
        dress_ref = ref_x * ref_y * shimmer * 0.48 * fade
        canvas[gy:] += dress_ref[..., None] * DRESS_MID

        # Dark suit reflection hint
        suit_x = np.exp(-((xx - (self.cx - 18 * s)) / (22 * s)) ** 2)
        suit_ref = suit_x * np.exp(-((wt - 0.12) / 0.28) ** 2) * shimmer * 0.18 * fade
        canvas[gy:] += suit_ref[..., None] * LAMP_GOLD

        # Shimmering vertical lamp streak
        lamp_ref = np.exp(-((xx - self.lamp_x) / (18 * s + 14 * s * wt)) ** 2) * (1.0 - wt * 0.72) * shimmer * 0.34 * fade
        canvas[gy:] += lamp_ref[..., None] * LAMP_GOLD

    def _draw_rain_and_ripples(self, canvas: np.ndarray, mat_buf: np.ndarray, t_sec: float, fade: float) -> None:
        if fade <= 0.01:
            return
        s = self.s
        # Expanding elliptical puddle ripple rings
        for rx, ry, ph in zip(self.rip_x, self.rip_y, self.rip_ph):
            life = (t_sec * 0.85 + float(ph) / TAU) % 1.0
            rad = (3.5 + 24.0 * life) * s
            amt = float(fade * (1.0 - life) * 0.56)
            lx0, lx1 = max(0, int(rx - rad - 3)), min(self.width, int(rx + rad + 4))
            ly0, ly1 = max(int(self.ground_y), int(ry - rad * 0.30 - 3)), min(self.height, int(ry + rad * 0.30 + 4))
            if lx0 >= lx1 or ly0 >= ly1:
                continue
            dx = np.arange(lx0, lx1, dtype=np.float32)[None, :] - rx
            dy = (np.arange(ly0, ly1, dtype=np.float32)[:, None] - ry) / 0.28
            ring = (amt * np.exp(-((np.sqrt(dx * dx + dy * dy) - rad) / 1.6) ** 2)).astype(np.float32)
            canvas[ly0:ly1, lx0:lx1] += ring[..., None] * LAMP_GOLD

        # Slanted sparkling rain streaks glowing gold inside the streetlamp beam
        slant_x = -0.22
        for rx, ry, spd, rlen in zip(self.rain_x, self.rain_y, self.rain_spd, self.rain_len):
            y_head = (float(ry) + t_sec * float(spd)) % (self.height + 36) - 18
            x_head = (float(rx) + t_sec * float(spd) * slant_x) % (self.width + 36) - 18
            cone_cx = self.lamp_x + (y_head - self.lamp_y) * 0.36
            in_cone = math.exp(-((x_head - cone_cx) / (98.0 * s)) ** 2)
            col = RAIN_COOL * (1.0 - in_cone) + RAIN_WARM * in_cone
            for k in range(12):
                u = k / 11.0
                px = int(x_head - u * float(rlen) * slant_x)
                py = int(y_head - u * float(rlen))
                if 0 <= px < self.width and 0 <= py < self.height:
                    amt = float(fade * (1.0 - u * 0.68) * (0.42 + 0.58 * in_cone))
                    canvas[py, px] += amt * col
                    if amt > 0.36:
                        mat_buf[py, px] = RAIN_M

    def render(self, t_sec: float) -> tuple[np.ndarray, np.ndarray]:
        bf = ease(0.0, 1.4, t_sec)
        canvas = self.backdrop * np.float32(bf)
        mat_buf = np.where(bf > 0.25, self.base_mat, 0).astype(np.uint8)

        couple_fade = ease(0.4, 1.85, t_sec)
        dress_cx = self.cx + 22.0 * self.s
        self._draw_live_reflection(canvas, t_sec, dress_cx + math.sin(t_sec * 1.15) * 14.0 * self.s, couple_fade)
        draw_waltz_couple(canvas, mat_buf, self.cx, self.ground_y, self.s, t_sec, couple_fade)
        self._draw_rain_and_ripples(canvas, mat_buf, t_sec, ease(0.1, 1.3, t_sec))
        return canvas, mat_buf


class Painter:
    def __init__(self, width: int, height: int):
        self.scene = Scene(width, height)
        self.chars = sorted({char for word in WORDS.values() for char in word} | set(EDGE_CHARS) | {" "})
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
        if not path:
            raise SystemExit("Monospace font not found")
        self.font = pygame.font.Font(path, CHAR_SIZE)
        width = max(1, max(self.font.size(char)[0] for char in self.chars))
        height = max(1, round(self.font.get_linesize() * LINE_HEIGHT))
        return width, height

    def _build_atlas(self) -> None:
        cw, ch = self.cell
        self.atlas = np.zeros((len(self.chars), cw, ch), np.uint32)
        shapes = np.zeros((len(self.chars), CELL_SAMPLES[0] * CELL_SAMPLES[1]), np.float32)
        for i, char in enumerate(self.chars):
            cell = pygame.Surface((cw, ch))
            cell.fill((0, 0, 0))
            if char != " ":
                glyph = self.font.render(char, True, (255, 255, 255))
                cell.blit(glyph, ((cw - glyph.get_width()) // 2, (ch - glyph.get_height()) // 2))
            self.atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].astype(np.uint32) * 0x010101
            small = pygame.transform.smoothscale(cell, CELL_SAMPLES)
            shapes[i] = pygame.surfarray.array3d(small)[:, :, 0].T.ravel() / 255.0
        self.edge_codes = np.array([self.chars.index(char) for char in dict.fromkeys(EDGE_CHARS)], np.intp)
        shapes = shapes[self.edge_codes]
        shapes = shapes - shapes.mean(axis=1, keepdims=True)
        self.edge_shapes = (shapes / np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-6)).T

    def _build_letters(self) -> None:
        row, col = np.mgrid[0:self.rows, 0:self.cols]
        self.letters = np.full((LAMP_M + 1, self.rows, self.cols), self.blank, np.intp)
        for kind, word in WORDS.items():
            codes = np.array([self.chars.index(char) for char in word], np.intp)
            self.letters[kind] = codes[(col + 5 * row) % len(word)]

    def _build_bloom(self) -> None:
        self.shrink = max(1, round(BLOOM_SCALE * self.scene.width / 420.0))
        self.small = tuple(max(2, math.ceil(side / self.shrink)) for side in (self.scene.height, self.scene.width))
        self.lerp = []
        for full, small in zip((self.scene.height, self.scene.width), self.small):
            place = np.clip((np.arange(full) + 0.5) / self.shrink - 0.5, 0, small - 1)
            low = np.minimum(place.astype(np.intp), small - 2)
            self.lerp.append((low, (place - low).astype(np.float32)))

    def _bloom(self, image: np.ndarray) -> np.ndarray:
        rows, cols = self.small
        padded = np.zeros((rows * self.shrink, cols * self.shrink, 3), np.float32)
        h = min(image.shape[0], padded.shape[0])
        w = min(image.shape[1], padded.shape[1])
        padded[:h, :w] = np.minimum(image[:h, :w], BLOOM_CEILING)
        small = padded.reshape(rows, self.shrink, cols, self.shrink, 3).mean(axis=(1, 3))
        peak = small.max(axis=2, keepdims=True)
        bright = small * np.clip((peak - BLOOM_THRESHOLD) / (1.0 - BLOOM_THRESHOLD), 0.0, 1.0)
        glow = sum(
            gain * soft_blur(bright, max(1, round(radius * self.scene.width / 420.0 / self.shrink * BLOOM_SCALE)))
            for radius, gain in zip(BLOOM_RADII, BLOOM_GAINS)
        )
        glow = np.maximum(glow * np.array(BLOOM_TINT, np.float32) * GLOW_INTENSITY - 0.002, 0.0)
        (low, part), (left, share) = self.lerp
        glow = glow[low] * (1.0 - part)[:, None, None] + glow[low + 1] * part[:, None, None]
        return glow[:, left] * (1.0 - share)[None, :, None] + glow[:, left + 1] * share[None, :, None]

    def _characters(self, image: np.ndarray, kind: np.ndarray):
        across, down = CELL_SAMPLES
        blocks = image.reshape(self.rows, down, self.cols, across, 3).transpose(0, 2, 1, 3, 4).reshape(self.rows, self.cols, down * across, 3)
        cell_kind = kind.reshape(self.rows, down, self.cols, across).max(axis=(1, 3))

        color = blocks.mean(axis=2)
        char = np.take_along_axis(self.letters, cell_kind[None].astype(np.intp), axis=0)[0]
        char[color.max(axis=2) < DARKEST_LETTER] = self.blank

        level = np.maximum(color @ LUMA, 1e-4)
        around = box_blur(box_blur(level, 1, 0), 1, 1)
        color = color * np.clip(1.0 + SHARPNESS * (1.0 - around / level), 0.65, 1.5)[..., None]

        front = self._expose(color)
        back = front * CELL_FILL

        light = blocks @ LUMA
        low, high = light.min(axis=2), light.max(axis=2)
        edge = np.flatnonzero(((high - low) > np.maximum(EDGE_CONTRAST, EDGE_SHARE * high)).ravel())
        if len(edge) > 0:
            block = blocks.reshape(-1, *blocks.shape[2:])[edge]
            e_light = light.reshape(-1, light.shape[2])[edge]
            lo, hi = low.ravel()[edge, None], high.ravel()[edge, None]
            share = (e_light - lo) / np.maximum(hi - lo, 1e-5)
            match = (share - share.mean(axis=1, keepdims=True)) @ self.edge_shapes
            special = (cell_kind.ravel()[edge] == LAMP_M) | (cell_kind.ravel()[edge] == RAIN_M)
            char.reshape(-1)[edge] = np.where(special, char.ravel()[edge], self.edge_codes[np.argmax(match, axis=1)])
            bright = (block * (share ** 2)[..., None]).sum(axis=1) / np.maximum((share ** 2).sum(axis=1, keepdims=True), 1e-5)
            dark = (block * ((1.0 - share) ** 2)[..., None]).sum(axis=1) / np.maximum(((1.0 - share) ** 2).sum(axis=1, keepdims=True), 1e-5)
            front.reshape(-1, 3)[edge] = self._expose(bright * EDGE_LIGHT)
            back.reshape(-1, 3)[edge] = self._expose(dark + (block.mean(axis=1) - dark) * EDGE_FILL) * CELL_FILL
        return char, front, back

    @staticmethod
    def _expose(color: np.ndarray) -> np.ndarray:
        color = color * BRIGHTNESS
        peak = np.maximum(color.max(axis=-1, keepdims=True), 1e-6)
        shown = np.where(peak > 0.75, 1.0 - 0.25 * np.exp(-(np.maximum(peak, 0.75) - 0.75) / 0.25), peak)
        soft = np.where(color > 0.75, 1.0 - 0.25 * np.exp(-(np.maximum(color, 0.75) - 0.75) / 0.25), color)
        return 0.5 * (color * (shown / peak) + soft)

    def _layer(self, color: np.ndarray) -> pygame.Surface:
        pixels = (np.clip(color, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.scale(pygame.surfarray.make_surface(pixels), self.grid_size).convert(self.canvas)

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

        light = pygame.surfarray.make_surface((np.clip(glow, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).transpose(1, 0, 2))
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(pygame.transform.smoothscale(light, self.grid_size), (0, 0))
        self.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        return self.canvas


_PAINTER: Painter | None = None


def art(t: float) -> np.ndarray:
    """Returns a rendered RGB frame at time t (seconds)."""
    global _PAINTER
    if _PAINTER is None:
        _PAINTER = Painter(WIDTH, HEIGHT)
    surf = _PAINTER.draw(t)
    return pygame.surfarray.array3d(surf).transpose(1, 0, 2)


def main() -> None:
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        pygame.display.set_mode((1, 1), pygame.HIDDEN)
        painter = Painter(WIDTH, HEIGHT)
        image = painter.draw(8.0)
        path = Path(__file__).with_suffix(".png")
        pygame.image.save(image, str(path))
        print(f"Saved: {path}")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
