from __future__ import annotations

import math
import os
import sys

if sys.platform != "emscripten":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
else:
    os.environ.pop("SDL_VIDEODRIVER", None)
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

import tulip


WIDTH = 720
HEIGHT = 1280
FPS = 20
TOTAL_FRAMES = 280
DURATION = TOTAL_FRAMES / FPS  # 14.0 seconds


def _ensure_display() -> None:
    pygame.init()
    pygame.font.init()
    if pygame.display.get_surface() is None:
        try:
            pygame.display.init()
            pygame.display.set_mode((1, 1), pygame.HIDDEN)
        except pygame.error:
            if os.environ.get("SDL_VIDEODRIVER") == "dummy":
                os.environ.pop("SDL_VIDEODRIVER", None)
                pygame.display.quit()
                pygame.display.init()
                pygame.display.set_mode((1, 1), pygame.HIDDEN)
            else:
                raise


def _patch_font_loader() -> None:
    orig_load = tulip.load_font

    def _safe_load_font(size: int, bold: bool = False) -> pygame.font.Font:
        matched = pygame.font.match_font(tulip.FONT_NAMES, bold=bold)
        if matched:
            try:
                return orig_load(size, bold=bold)
            except Exception:
                pass
        fallback = "/fonts/DejaVuSansMono-Bold.ttf" if bold else "/fonts/DejaVuSansMono.ttf"
        if os.path.exists(fallback):
            return pygame.font.Font(fallback, max(1, int(size)))
        return pygame.font.Font(None, max(1, int(size)))

    tulip.load_font = _safe_load_font


def _build_animation_state(painter: tulip.Painter):
    scene = painter.scene
    bouquet = scene.bouquet
    petals = scene.petals
    rng = np.random.default_rng(int(tulip.SEED) + 17)

    knot = np.asarray(tulip.KNOT, np.float32)
    base_pos = (knot + bouquet.offset + bouquet.local).astype(np.float32)
    opening = np.asarray(bouquet.opening, np.float32)
    open_idx = np.flatnonzero(np.any(opening != 0.0, axis=1)).astype(np.intp)

    item = np.asarray(bouquet.item, np.intp)
    item_count = int(len(bouquet.kind))
    item_angle = rng.uniform(0.0, tulip.TAU, item_count).astype(np.float32)

    bend = np.asarray(bouquet.bend, np.float32)
    bend_idx = np.flatnonzero(bend > 1e-5).astype(np.intp)
    # Give stems, twigs, leaves, blossoms, and tulips a graceful flex curve anchored at KNOT (y=0)
    # so stems visibly sway in the wind instead of barely moving inside the wrapping cone.
    stem_y = np.asarray(bouquet.offset[bend_idx, 1], np.float32)
    stem_flex = (np.clip(stem_y / 3.4, 0.0, 1.35) ** 1.45).astype(np.float32)
    bend_w = np.maximum(bend[bend_idx], stem_flex * 0.85).astype(np.float32)

    mat_arr = np.asarray(bouquet.material, np.intp)
    ribbon_idx = np.flatnonzero(mat_arr == tulip.RIBBON_M).astype(np.intp)
    rib_x = np.asarray(bouquet.local[ribbon_idx, 0], np.float32)
    rib_y = np.asarray(bouquet.local[ribbon_idx, 1], np.float32)
    rib_tail_w = np.clip((-rib_y - 0.12) / 1.85, 0.0, 1.0) ** 1.35
    rib_loop_w = np.where(
        (rib_y > 0.08) & (np.abs(rib_x) > 0.25),
        0.22 * np.clip((np.abs(rib_x) - 0.25) / 0.85, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    rib_phase = (np.sign(rib_x) * 0.75 - rib_y * 1.9).astype(np.float32)

    leaf_idx = np.flatnonzero(mat_arr == tulip.LEAF_M).astype(np.intp)
    leaf_amp = (np.clip((bouquet.offset[leaf_idx, 1] + 0.4) / 3.6, 0.0, 1.0) ** 1.25).astype(np.float32)
    leaf_phase = (item_angle[item[leaf_idx]] + bouquet.offset[leaf_idx, 0] * 0.95).astype(np.float32)

    spray_idx = np.flatnonzero(np.isin(mat_arr, (tulip.STEM_M, tulip.BLOSSOM_M))).astype(np.intp)
    spray_y = np.asarray(bouquet.offset[spray_idx, 1], np.float32)
    spray_amp = (np.clip(spray_y / 3.8, 0.0, 1.35) ** 1.35).astype(np.float32)
    spray_phase = (item_angle[item[spray_idx]] + bouquet.offset[spray_idx, 0] * 0.75).astype(np.float32)

    paper_idx = np.flatnonzero(mat_arr == tulip.PAPER_M).astype(np.intp)
    paper_amp = (np.clip((bouquet.offset[paper_idx, 1] - 1.5) / 3.2, 0.0, 1.0) ** 1.7).astype(np.float32)
    paper_phase = np.arctan2(bouquet.offset[paper_idx, 0], bouquet.offset[paper_idx, 2] + 1e-4).astype(np.float32)

    nrm_base = np.asarray(bouquet.nrm, np.float32)
    nrm_delta = np.asarray(bouquet.nrm_open, np.float32) - nrm_base

    all_mat = np.asarray(scene.material, np.intp)
    all_color = np.asarray(scene.color, np.float32)
    shine_lut = np.array([0, 0.10, 0.08, 0.12, 0.05, 0.08, 0.40, 0.10], np.float32)
    ambient_lut = np.array([0, 0.50, 0.42, 0.36, 0.66, 0.42, 0.50, 0.60], np.float32)

    n_petals = len(petals.level)
    return {
        "base_pos": base_pos,
        "opening": opening,
        "open_idx": open_idx,
        "item": item,
        "item_open": item[open_idx],
        "item_bend": item[bend_idx],
        "item_angle": item_angle,
        "bend_idx": bend_idx,
        "bend_w": bend_w,
        "ribbon_idx": ribbon_idx,
        "rib_tail_w": rib_tail_w,
        "rib_loop_w": rib_loop_w,
        "rib_phase": rib_phase,
        "leaf_idx": leaf_idx,
        "leaf_amp": leaf_amp,
        "leaf_phase": leaf_phase,
        "spray_idx": spray_idx,
        "spray_amp": spray_amp,
        "spray_phase": spray_phase,
        "paper_idx": paper_idx,
        "paper_amp": paper_amp,
        "paper_phase": paper_phase,
        "nrm_base": nrm_base,
        "nrm_delta": nrm_delta,
        "all_mat": all_mat,
        "all_color": all_color,
        "all_shine": shine_lut[all_mat],
        "all_ambient": ambient_lut[all_mat],
        "all_trans": np.isin(all_mat, (tulip.TULIP_M, tulip.PETAL_M, tulip.LEAF_M)).astype(np.float32),
        "key_light": np.asarray(tulip.KEY_LIGHT, np.float32),
        "sun_color": np.asarray(tulip.SUN_COLOR, np.float32) / 255.0,
        "shade_color": np.asarray(tulip.SHADE_COLOR, np.float32) / 255.0,
        "shade_diff": (np.asarray(tulip.SUN_COLOR, np.float32) - np.asarray(tulip.SHADE_COLOR, np.float32)) / 255.0,
        "solid": int(scene.fixed),
        "solid_ids": np.arange(int(scene.fixed), dtype=np.intp),
        "base_level": petals.level.copy(),
        "base_angle": petals.angle.copy(),
        "base_home": petals.home.copy(),
        # Integer cycles per full 14s loop so frame 280 connects seamlessly to frame 0
        "petal_cycles": rng.integers(2, 4, n_petals).astype(np.float32),
        "spin_cycles": rng.choice(np.array([-3, -2, 2, 3], np.float32), size=n_petals),
        "drift_amp": rng.uniform(0.22, 0.42, n_petals).astype(np.float32),
        "drift_phase": rng.uniform(0.0, tulip.TAU, n_petals).astype(np.float32),
        "base_dust": painter.dust.copy(),
        "dust_cycles": rng.integers(1, 3, len(painter.dust)).astype(np.float32),
        "rows_cols": np.indices((int(scene.rows), int(scene.cols))),
    }


def _render_frame(painter: tulip.Painter, s: dict, index: int) -> np.ndarray:
    scene = painter.scene
    petals = scene.petals
    rows, cols = int(scene.rows), int(scene.cols)
    total = rows * cols
    shape = (rows, cols)

    u = (index % TOTAL_FRAMES) / float(TOTAL_FRAMES)
    phase = tulip.TAU * u
    cam_dist = float(tulip.CAMERA_DISTANCE)

    # 1. Bouquet 3D turn & gentle tilt
    yaw = math.radians(float(tulip.TURN_ANGLE) + 16.0 * math.sin(phase) + 3.5 * math.sin(2.0 * phase))
    tilt = math.radians(float(tulip.CAMERA_TILT) + 2.8 * math.sin(phase + 0.6))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(tilt), math.sin(tilt)
    turn = np.array(
        [[cy, sx * sy, -cx * sy], [0.0, cx, sx], [sy, -sx * cy, cx * cy]],
        dtype=np.float32,
    )

    # 2. Tulip breathing / opening morph (follows tulip.py's LEAN + angle * 0.3 formula)
    lean_phase = float(tulip.LEAN) + phase
    breath_amp = max(float(tulip.BREATH), 0.28)
    item_angle = s["item_angle"]
    item_open = np.clip(
        1.0 - breath_amp * (0.5 - 0.5 * np.cos(lean_phase + phase + item_angle * 0.3)),
        0.0,
        1.0,
    ).astype(np.float32)

    pos = s["base_pos"].copy()
    if s["open_idx"].size > 0:
        pos[s["open_idx"]] += s["opening"][s["open_idx"]] * item_open[s["item_open"]][:, None]

    # 3. Wind sway on tulips, stems, leaves & filler sprays (follows tulip.py's lean x/z equations)
    sway_amp = max(float(tulip.SWAY) * 3.8, 0.22)
    lean_x = (sway_amp * (0.65 * np.sin(2.0 * lean_phase + item_angle) + 0.45 * math.sin(phase))).astype(np.float32)
    lean_z = (sway_amp * (0.55 * np.cos(lean_phase + item_angle) + 0.35 * math.cos(2.0 * phase))).astype(np.float32)
    if s["bend_idx"].size > 0:
        ib = s["item_bend"]
        bw = s["bend_w"]
        pos[s["bend_idx"], 0] += lean_x[ib] * bw
        pos[s["bend_idx"], 2] += lean_z[ib] * bw

    # 4. Individual stem & filler spray breeze whip (anchored at knot)
    if s["spray_idx"].size > 0:
        sp = s["spray_phase"]
        sa = s["spray_amp"]
        pos[s["spray_idx"], 0] += 0.11 * np.sin(2.0 * phase + sp) * sa
        pos[s["spray_idx"], 2] += 0.08 * np.cos(3.0 * phase + sp * 0.85) * sa

    # 5. Secondary leaf flutter
    if s["leaf_idx"].size > 0:
        lp = s["leaf_phase"]
        la = s["leaf_amp"]
        pos[s["leaf_idx"], 0] += 0.085 * np.sin(3.0 * phase + lp) * la
        pos[s["leaf_idx"], 2] += 0.062 * np.cos(2.0 * phase + lp) * la

    # 6. Ribbon bow loop breath & hanging satin tail ripple
    if s["ribbon_idx"].size > 0:
        tw = s["rib_tail_w"]
        lw = s["rib_loop_w"]
        rp = s["rib_phase"]
        pos[s["ribbon_idx"], 0] += 0.26 * tw * np.sin(3.0 * phase + rp) + 0.075 * lw * math.sin(2.0 * phase)
        pos[s["ribbon_idx"], 2] += 0.15 * tw * np.cos(2.0 * phase + rp * 0.85) + 0.055 * lw * math.cos(2.0 * phase)

    # 7. Delicate wrapping-paper rim rustle
    if s["paper_idx"].size > 0:
        pa = s["paper_amp"]
        pp = s["paper_phase"]
        pos[s["paper_idx"], 0] += 0.055 * pa * np.sin(2.0 * phase + pp * 2.0)
        pos[s["paper_idx"], 2] += 0.036 * pa * np.cos(2.0 * phase + pp * 2.0)

    # 7. tulip.py's own falling Petals merged into the same 3D z-buffer
    petals.level = (s["base_level"] + u * s["petal_cycles"]) % 1.0
    petals.angle = s["base_angle"] + phase * s["spin_cycles"]
    petals.home = s["base_home"] + s["drift_amp"] * np.sin(phase + s["drift_phase"])
    loose_ids, loose_pos, loose_nrm = petals.points()

    solid = s["solid"]
    pos_world = np.concatenate([pos @ turn, loose_pos]) if loose_pos.shape[0] > 0 else (pos @ turn)
    ids_all = (
        np.concatenate([s["solid_ids"], (solid + loose_ids).astype(np.intp, copy=False)])
        if loose_pos.shape[0] > 0
        else s["solid_ids"]
    )

    cell, depth, inside = scene._cells(pos_world)
    cell = np.asarray(cell, dtype=np.intp)
    near = np.full(total, np.inf, np.float32)
    np.minimum.at(near, cell[inside], depth[inside])
    front = np.flatnonzero(inside & (depth <= near[cell] + 0.045)).astype(np.intp, copy=False)

    if front.size > 0:
        edge = int(np.searchsorted(front, solid))
        held = front[:edge]
        loose = front[edge:] - solid
        ids_f = ids_all[front]
        pos_f = pos_world[front]
        cell_f = cell[front].astype(np.intp, copy=False)
        depth_f = depth[front]

        nrm_held = (s["nrm_base"][held] + s["nrm_delta"][held] * item_open[s["item"][held]][:, None]) @ turn
        nrm_f = np.concatenate([nrm_held, loose_nrm[loose]]) if loose.size > 0 else nrm_held
        nrm_f /= np.maximum(np.linalg.norm(nrm_f, axis=-1, keepdims=True), 1e-9)

        view_v = np.empty_like(pos_f)
        view_v[:, 0] = -pos_f[:, 0]
        view_v[:, 1] = -pos_f[:, 1]
        view_v[:, 2] = cam_dist - pos_f[:, 2]
        view_v /= np.maximum(np.linalg.norm(view_v, axis=-1, keepdims=True), 1e-9)

        facing = np.einsum("ij,ij->i", nrm_f, view_v)
        nrm_f *= np.where(facing < 0.0, -1.0, 1.0)[:, None]

        key_light = s["key_light"]
        ndotl = nrm_f @ key_light
        diffuse = np.maximum((ndotl + 0.30) * (1.0 / 1.30), 0.0)
        half_v = key_light + view_v
        half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-9)
        mirror = np.maximum(np.einsum("ij,ij->i", nrm_f, half_v), 0.0)

        sun_shift = float(tulip.SUN_SHIFT) + 0.90 * math.sin(phase)
        across = pos_f[:, 0] * 0.80 + pos_f[:, 1] * 0.60 - pos_f[:, 2] * 0.25 + sun_shift
        s_in = np.clip((np.sin(across * 1.55 + 0.9) + 0.45 + 0.35) * (1.0 / 0.70), 0.0, 1.0)
        sun = s_in * s_in * (3.0 - 2.0 * s_in)

        shine = s["all_shine"][ids_f]
        ambient = s["all_ambient"][ids_f]
        through = np.maximum(-ndotl, 0.0) * s["all_trans"][ids_f]
        light = (ambient + (1.12 - ambient) * diffuse + float(tulip.TRANSLUCENCY) * through) * (
            1.0 - float(tulip.SUN_SHADOW) * (1.0 - sun)
        )
        sun_tint = s["shade_color"][None, :] + s["shade_diff"][None, :] * sun[:, None]
        shaded = s["all_color"][ids_f] * (light[:, None] * sun_tint) + (255.0 * shine * sun * (mirror ** 20))[:, None]

        count = np.maximum(np.bincount(cell_f, minlength=total), 1)
        color = np.stack([np.bincount(cell_f, shaded[:, k], minlength=total) / count for k in range(3)], axis=1)
        material = np.zeros(total, np.intp)
        first = depth_f == near[cell_f]
        material[cell_f[first]] = s["all_mat"][ids_f[first]]
        near_2d = near.reshape(shape)
        mat_2d = material.reshape(shape)
        color = color.reshape(*shape, 3) * scene._contact(near_2d, mat_2d == tulip.PETAL_M)[..., None] * float(tulip.BRIGHTNESS)
        color *= 255.0 / np.maximum(color.max(axis=2, keepdims=True), 255.0)
        color = np.clip(color, 0, 255)
    else:
        mat_2d = np.zeros(shape, np.intp)
        color = np.zeros((*shape, 3), np.float32)

    rows_i, cols_i = s["rows_cols"]
    luma = color @ np.array([0.30, 0.59, 0.11], np.float32)
    token = mat_2d * 3 + (luma > 52).astype(np.intp) + (luma > 118).astype(np.intp)
    char = painter.tokens[token, (cols_i + 5 * rows_i) % painter.token_len[token]]
    char[luma < 6] = painter.blank

    pixels = painter.atlas[char.T].transpose(0, 2, 1, 3).reshape(painter.grid_size)
    pygame.surfarray.blit_array(painter.mask, pixels)
    tint = pygame.surfarray.make_surface(np.clip(color, 0, 255).astype(np.uint8).transpose(1, 0, 2))
    tint = pygame.transform.scale(tint, painter.grid_size).convert(painter.mask)
    painter.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

    # tulip.py's own sunbeams & background glow
    angle, fade, halo = painter.ray_map
    shaft_phase = 0.65 * math.sin(phase)
    shafts = 0.5 + 0.28 * np.sin(angle * 23 - 0.891 + shaft_phase) + 0.22 * np.sin(angle * 41 + 0.851 - shaft_phase * 0.7)
    beams = np.clip(shafts, 0, 1) ** 2 * fade
    glow = float(tulip.RAY_LIGHT) * (0.75 * beams + 0.55 * halo * (0.90 + 0.10 * math.sin(phase)))
    bg = np.array(tulip.BACKGROUND, np.float32)
    ray_rgb = np.maximum(glow[..., None] * np.array(tulip.RAY_COLOR, np.float32), bg) + painter.grain
    small = pygame.surfarray.make_surface(np.clip(ray_rgb, 0, 255).astype(np.uint8)).convert(painter.canvas)
    pygame.transform.smoothscale(small, painter.size, painter.canvas)

    painter.canvas.blit(painter.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)

    # tulip.py's own golden dust motes
    for idx, (x, y0, shade0, glow_idx) in enumerate(s["base_dust"]):
        y = (y0 - u * s["dust_cycles"][idx]) % 1.0
        px = (x + 0.009 * math.sin(phase + idx)) * painter.size[0]
        py = y * painter.size[1]
        row, col = int(py // painter.cell_h), int(px // painter.cell_w)
        if not (0 <= row < mat_2d.shape[0] and 0 <= col < mat_2d.shape[1]) or mat_2d[row, col]:
            continue
        shine = (0.5 + 0.5 * math.sin(tulip.TAU * (shade0 + u * 2.0))) ** 2 * math.sin(math.pi * y)
        alpha = int(255 * shine)
        if alpha <= 2:
            continue
        glyph = painter.dust_glyphs[min(len(painter.dust_glyphs) - 1, int(glow_idx * 3))]
        glyph.set_alpha(alpha)
        painter.canvas.blit(glyph, glyph.get_rect(center=(round(px), round(py))))

    return np.ascontiguousarray(pygame.surfarray.array3d(painter.canvas).transpose(1, 0, 2), dtype=np.uint8)


def frames():
    """Yields 280 exact 720x1280 RGB uint8 frames at 20 fps driven solely by tulip.py."""
    _ensure_display()
    _patch_font_loader()
    painter = tulip.Painter(WIDTH, HEIGHT)
    state = _build_animation_state(painter)
    for i in range(TOTAL_FRAMES):
        yield _render_frame(painter, state, i)
