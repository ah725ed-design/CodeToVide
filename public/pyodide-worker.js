/* eslint-disable no-restricted-globals */
/**
 * Pyodide Web Worker for running unchanged Python art templates
 * (both `art(t)` scripts and `pygame` Painter/Scene scripts like peony_bouquet.py)
 * using numpy + pillow + DejaVuSansMono.ttf inside the browser.
 *
 * Never calls `main()`.
 */

const PYODIDE_VERSION = '0.27.5';
const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const FONT_REGULAR_PATH = new URL('fonts/DejaVuSansMono.ttf', self.location.href).href;
const FONT_BOLD_PATH = new URL('fonts/DejaVuSansMono-Bold.ttf', self.location.href).href;
const FONT_UI_REGULAR_PATH = new URL('fonts/JetBrainsMono-Regular.ttf', self.location.href).href;
const FONT_UI_BOLD_PATH = new URL('fonts/JetBrainsMono-Bold.ttf', self.location.href).href;
const DEFAULT_TULIP_MODULE_PATH = new URL('assets/aistudio/tulip_bouquet_5d17f71e.py', self.location.href).href;

const PYODIDE_CACHE_NAME = `athar-pyodide-v${PYODIDE_VERSION}`;
const _origFetch = self.fetch.bind(self);

function _isCacheableRuntimeUrl(url) {
  return (
    typeof url === 'string' &&
    (url.startsWith(PYODIDE_INDEX_URL) || url.includes('/fonts/'))
  );
}

async function _cachedFetch(input, init) {
  const method = (init && init.method ? init.method : input instanceof Request ? input.method : 'GET').toUpperCase();
  const url = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
  if (method !== 'GET' || !_isCacheableRuntimeUrl(url) || typeof caches === 'undefined') {
    return _origFetch(input, init);
  }
  try {
    const cache = await caches.open(PYODIDE_CACHE_NAME);
    const cached = await cache.match(url, { ignoreVary: true });
    if (cached) return cached;
    const res = await _origFetch(input, init);
    if (res && res.ok && res.type !== 'opaque') {
      cache.put(url, res.clone()).catch(() => {});
    }
    return res;
  } catch {
    return _origFetch(input, init);
  }
}

self.fetch = _cachedFetch;

let pyodide = null;
let initPromise = null;
let activeScriptKey = null;

function postProgress(stage, message, percent) {
  self.postMessage({ type: 'progress', stage, message, percent });
}

const PYTHON_BOOTSTRAP = `
import inspect
import io
import math
import os
import sys
import types

if sys.platform != "emscripten":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
else:
    os.environ.pop("SDL_VIDEODRIVER", None)
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Lightweight pygame compatibility shim backed by NumPy + Pillow
# Allows running unchanged pygame scripts inside Pyodide without SDL/display.
# ---------------------------------------------------------------------------

def _clamp_u8(arr):
    return np.clip(arr, 0, 255).astype(np.uint8)

def _unpack_color(color):
    if isinstance(color, (tuple, list, np.ndarray)):
        r = int(color[0]) if len(color) > 0 else 0
        g = int(color[1]) if len(color) > 1 else 0
        b = int(color[2]) if len(color) > 2 else 0
        return (r, g, b)
    v = int(color)
    return ((v >> 16) & 255, (v >> 8) & 255, v & 255)

class _Rect:
    def __init__(self, x, y, w, h):
        self.x = int(x)
        self.y = int(y)
        self.width = int(w)
        self.height = int(h)

    @property
    def w(self):
        return self.width

    @property
    def h(self):
        return self.height

    @property
    def topleft(self):
        return (self.x, self.y)

    @property
    def center(self):
        return (self.x + self.width // 2, self.y + self.height // 2)

    def __getitem__(self, idx):
        if idx == 0:
            return self.x
        if idx == 1:
            return self.y
        if idx == 2:
            return self.width
        if idx == 3:
            return self.height
        raise IndexError(idx)

    def __len__(self):
        return 4

class _Surface:
    def __init__(self, size, flags=0, depth=32):
        w, h = max(1, int(size[0])), max(1, int(size[1]))
        self._arr = np.zeros((h, w, 3), dtype=np.uint8)
        self._has_alpha = False
        self._alpha = None
        self._alpha_mask = None

    def get_width(self):
        return int(self._arr.shape[1])

    def get_height(self):
        return int(self._arr.shape[0])

    def get_size(self):
        return (int(self._arr.shape[1]), int(self._arr.shape[0]))

    def get_rect(self, **kwargs):
        w, h = self.get_size()
        x, y = 0, 0
        if "center" in kwargs:
            cx, cy = kwargs["center"]
            x = int(round(cx - w / 2.0))
            y = int(round(cy - h / 2.0))
        elif "topleft" in kwargs:
            x, y = int(kwargs["topleft"][0]), int(kwargs["topleft"][1])
        elif "midtop" in kwargs:
            mx, my = kwargs["midtop"]
            x, y = int(round(mx - w / 2.0)), int(my)
        elif "bottomleft" in kwargs:
            bx, by = kwargs["bottomleft"]
            x, y = int(bx), int(by - h)
        if "x" in kwargs:
            x = int(kwargs["x"])
        if "y" in kwargs:
            y = int(kwargs["y"])
        return _Rect(x, y, w, h)

    def set_alpha(self, alpha):
        self._alpha = None if alpha is None else max(0, min(255, int(alpha)))

    def get_alpha(self):
        return self._alpha

    def fill(self, color):
        r, g, b = _unpack_color(color)
        self._arr[:, :, 0] = r
        self._arr[:, :, 1] = g
        self._arr[:, :, 2] = b

    def convert(self, other=None):
        s = _Surface(self.get_size())
        s._arr = self._arr.copy()
        s._has_alpha = False
        s._alpha = self._alpha
        s._alpha_mask = None
        return s

    def convert_alpha(self, other=None):
        s = _Surface(self.get_size())
        s._arr = self._arr.copy()
        s._has_alpha = True
        s._alpha = self._alpha
        s._alpha_mask = self._alpha_mask.copy() if self._alpha_mask is not None else None
        return s

    def copy(self):
        s = _Surface(self.get_size())
        s._arr = self._arr.copy()
        s._has_alpha = self._has_alpha
        s._alpha = self._alpha
        s._alpha_mask = self._alpha_mask.copy() if self._alpha_mask is not None else None
        return s

    def blit(self, source, dest=(0, 0), area=None, special_flags=0):
        src = source._arr
        src_mask = source._alpha_mask if source._has_alpha else None
        if area is not None:
            ax, ay, aw, ah = [int(v) for v in area]
            y_slice = slice(max(0, ay), max(0, ay + ah))
            x_slice = slice(max(0, ax), max(0, ax + aw))
            src = src[y_slice, x_slice]
            if src_mask is not None:
                src_mask = src_mask[y_slice, x_slice]
        dx = int(dest.x) if isinstance(dest, _Rect) else int(dest[0])
        dy = int(dest.y) if isinstance(dest, _Rect) else int(dest[1])
        sh, sw = src.shape[:2]
        dh, dw = self._arr.shape[:2]

        sx0 = max(0, -dx)
        sy0 = max(0, -dy)
        dx0 = max(0, dx)
        dy0 = max(0, dy)
        cw = min(sw - sx0, dw - dx0)
        ch = min(sh - sy0, dh - dy0)
        if cw <= 0 or ch <= 0:
            return

        dst_view = self._arr[dy0:dy0 + ch, dx0:dx0 + cw]
        src_view = src[sy0:sy0 + ch, sx0:sx0 + cw]

        if special_flags == BLEND_RGB_MULT:
            buf = _get_scratch_u16(dst_view.shape)
            np.multiply(dst_view, src_view, out=buf, dtype=np.uint16)
            np.floor_divide(buf, 255, out=buf)
            np.copyto(dst_view, buf, casting="unsafe")
        elif special_flags == BLEND_RGB_ADD:
            buf = _get_scratch_u16(dst_view.shape)
            np.add(dst_view, src_view, out=buf, dtype=np.uint16)
            np.minimum(buf, 255, out=buf)
            np.copyto(dst_view, buf, casting="unsafe")
        elif special_flags == BLEND_RGB_MAX:
            np.maximum(dst_view, src_view, out=dst_view)
        elif source._has_alpha or source._alpha is not None:
            sa = 1.0 if source._alpha is None else (source._alpha / 255.0)
            if sa <= 0.0:
                return
            if src_mask is not None:
                m = src_mask[sy0:sy0 + ch, sx0:sx0 + cw].astype(np.float32)[..., None] * np.float32(sa / 255.0)
                blended = dst_view.astype(np.float32) * (1.0 - m) + src_view.astype(np.float32) * np.float32(sa)
            else:
                blended = dst_view.astype(np.float32) * np.float32(1.0 - sa) + src_view.astype(np.float32) * np.float32(sa)
            np.copyto(dst_view, np.clip(blended + 0.5, 0, 255).astype(np.uint8))
        else:
            dst_view[:] = src_view

_SCRATCH_U16 = {}

def _get_scratch_u16(shape):
    buf = _SCRATCH_U16.get(shape)
    if buf is None:
        buf = np.empty(shape, dtype=np.uint16)
        _SCRATCH_U16[shape] = buf
    return buf

BLEND_RGB_ADD = 1
BLEND_RGB_MULT = 3
BLEND_RGB_MAX = 8
HIDDEN = 0x80
QUIT = 256
KEYDOWN = 768
K_ESCAPE = 27

def _arr_to_rgb_hwc(arr):
    a = np.asarray(arr)
    if a.ndim == 2:
        # Packed 0xRRGGBB shape (W, H) -> (H, W, 3) via little-endian byte view (zero bit shifts)
        u = np.ascontiguousarray(a, dtype=np.uint32)
        bytes_view = u.view(np.uint8).reshape(u.shape[0], u.shape[1], 4)
        return bytes_view[:, :, 2::-1].transpose(1, 0, 2)
    elif a.ndim == 3:
        # (W, H, 3) -> (H, W, 3)
        if a.dtype == np.uint8:
            return a[:, :, :3].transpose(1, 0, 2)
        return a[:, :, :3].astype(np.uint8).transpose(1, 0, 2)
    raise ValueError(f"Unsupported surfarray shape: {a.shape}")

class _SurfarrayModule:
    @staticmethod
    def array3d(surface):
        return surface._arr.transpose(1, 0, 2).copy()

    @staticmethod
    def make_surface(arr):
        rgb = _arr_to_rgb_hwc(arr)
        s = _Surface((rgb.shape[1], rgb.shape[0]))
        s._arr[:] = rgb
        return s

    @staticmethod
    def blit_array(surface, arr):
        rgb = _arr_to_rgb_hwc(arr)
        if rgb.shape[:2] != surface._arr.shape[:2]:
            img = Image.fromarray(rgb, mode="RGB").resize(surface.get_size(), Image.Resampling.NEAREST)
            rgb = np.asarray(img, dtype=np.uint8)
        surface._arr[:] = rgb

class _TransformModule:
    @staticmethod
    def scale(surface, size, dest_surface=None):
        w, h = max(1, int(size[0])), max(1, int(size[1]))
        img = Image.fromarray(surface._arr, mode="RGB").resize((w, h), Image.Resampling.NEAREST)
        arr = np.asarray(img, dtype=np.uint8)
        if dest_surface is not None:
            dest_surface._arr[:] = arr
            return dest_surface
        out = _Surface((w, h))
        out._arr[:] = arr
        return out

    @staticmethod
    def smoothscale(surface, size, dest_surface=None):
        w, h = max(1, int(size[0])), max(1, int(size[1]))
        img = Image.fromarray(surface._arr, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
        if dest_surface is not None:
            dest_surface._arr[:] = arr
            return dest_surface
        out = _Surface((w, h))
        out._arr[:] = arr
        return out

_FONT_REGULAR = "/fonts/DejaVuSansMono.ttf"
_FONT_BOLD = "/fonts/DejaVuSansMono-Bold.ttf"
_FONT_UI_REGULAR = "/fonts/JetBrainsMono-Regular.ttf"
_FONT_UI_BOLD = "/fonts/JetBrainsMono-Bold.ttf"
_FONT_CACHE = {}

def _get_pil_font(path, size):
    key = (path, max(1, int(size)))
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    chosen = path if (path and os.path.exists(path)) else _FONT_REGULAR
    try:
        f = ImageFont.truetype(chosen, key[1])
    except Exception:
        f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f

class _Font:
    def __init__(self, path, size):
        self._size = max(1, int(size))
        self._font = _get_pil_font(path, self._size)
        try:
            ascent, descent = self._font.getmetrics()
            self._linesize = max(1, int(ascent + descent))
        except Exception:
            self._linesize = max(1, int(round(self._size * 1.18)))

    def size(self, text):
        if not text:
            return (0, self._linesize)
        try:
            advance = int(math.ceil(self._font.getlength(text)))
        except Exception:
            bbox = self._font.getbbox(text)
            advance = max(1, int(bbox[2] - bbox[0]))
        return (max(1, advance), self._linesize)

    def get_linesize(self):
        return self._linesize

    def get_height(self):
        return self._linesize

    def render(self, text, antialias, color, background=None):
        w, h = self.size(text)
        w = max(1, w)
        h = max(1, h)
        bg = _unpack_color(background) if background is not None else (0, 0, 0)
        fg = _unpack_color(color)
        img = Image.new("RGB", (w, h), bg)
        alpha_mask = None
        if text:
            draw = ImageDraw.Draw(img)
            draw.text((0, 0), text, font=self._font, fill=fg)
            if background is None:
                m_img = Image.new("L", (w, h), 0)
                ImageDraw.Draw(m_img).text((0, 0), text, font=self._font, fill=255)
                alpha_mask = np.asarray(m_img, dtype=np.uint8).copy()
        s = _Surface((w, h))
        s._arr = np.asarray(img, dtype=np.uint8).copy()
        s._alpha_mask = alpha_mask
        return s

class _FontModule:
    Font = _Font

    @staticmethod
    def init():
        pass

    @staticmethod
    def match_font(names, bold=False, italic=False):
        if bold and os.path.exists(_FONT_BOLD):
            return _FONT_BOLD
        return _FONT_REGULAR

class _DisplayModule:
    @staticmethod
    def get_desktop_sizes():
        return [(1080, 1920)]

    @staticmethod
    def set_mode(size, flags=0):
        return _Surface(size)

    @staticmethod
    def set_caption(title):
        pass

    @staticmethod
    def flip():
        pass

class _ImageModule:
    @staticmethod
    def save(surface, path):
        Image.fromarray(surface._arr, mode="RGB").save(path)

class _EventObj:
    type = QUIT
    key = K_ESCAPE

class _EventModule:
    @staticmethod
    def wait():
        return _EventObj()

def _install_pygame_shim():
    pg = types.ModuleType("pygame")
    pg.Surface = _Surface
    pg.BLEND_RGB_ADD = BLEND_RGB_ADD
    pg.BLEND_RGB_MULT = BLEND_RGB_MULT
    pg.BLEND_RGB_MAX = BLEND_RGB_MAX
    pg.HIDDEN = HIDDEN
    pg.QUIT = QUIT
    pg.KEYDOWN = KEYDOWN
    pg.K_ESCAPE = K_ESCAPE
    pg.init = lambda: (0, 0)
    pg.quit = lambda: None
    pg.surfarray = _SurfarrayModule()
    pg.transform = _TransformModule()
    pg.font = _FontModule()
    pg.display = _DisplayModule()
    pg.image = _ImageModule()
    pg.event = _EventModule()
    sys.modules["pygame"] = pg

_REAL_PYGAME = None
try:
    import pygame as _real_pg
    _REAL_PYGAME = _real_pg
except Exception:
    _REAL_PYGAME = None

def _activate_real_pygame():
    if _REAL_PYGAME is None:
        _install_pygame_shim()
        return False
    if sys.platform != "emscripten":
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    else:
        os.environ.pop("SDL_VIDEODRIVER", None)
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    sys.modules["pygame"] = _REAL_PYGAME
    try:
        _REAL_PYGAME.init()
    except Exception:
        pass
    try:
        _REAL_PYGAME.font.init()
    except Exception:
        pass
    try:
        if _REAL_PYGAME.display.get_surface() is None:
            _REAL_PYGAME.display.init()
            _REAL_PYGAME.display.set_mode((1, 1), _REAL_PYGAME.HIDDEN)
    except Exception:
        pass
    return True

_install_pygame_shim()

# ---------------------------------------------------------------------------
# Template Execution + Dual-Mode Frame Composer (art(t) OR Painter/Scene)
# ---------------------------------------------------------------------------

_STATE = {
    "code": "",
    "lines": [],
    "ns": None,
    "mode": None,      # "art" | "painter" | "static"
    "painter": None,
    "art_size": (540, 720),
    "cached_final_art": None,
    "header_font_cache": {},
    "code_font_cache": {},
    "page_canvas": None,
    "page_canvas_size": None,
    "panel_cache_key": None,
    "panel_cache_img": None,
    "anchor_start": 0,
    "anchor_slice": [],
    "anchor_total_chars": 0,
    "rose_cache": None,
    "tulip_cache": None,
    "sunlit_tulip_cache": None,
    "frames_gen": None,
    "frames_cursor": -1,
    "frames_cache": {},
    "frames_last_rgb": None,
    "frames_exhausted": False,
}

def _normalize_rgb_frame(out):
    """Converts pygame.Surface, PIL.Image, or NumPy array into contiguous uint8 RGB ndarray."""
    if hasattr(out, "_arr"):
        return np.asarray(out._arr, dtype=np.uint8)[:, :, :3]
    if isinstance(out, Image.Image):
        return np.asarray(out.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(out)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        max_val = float(arr.max()) if arr.size else 1.0
        scale = 255.0 if max_val <= 1.0 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    return arr[:, :, :3]

def _reset_frames_generator():
    ns = _STATE.get("ns") or {}
    fn = ns.get("frames")
    if not callable(fn):
        _STATE["frames_gen"] = None
        _STATE["frames_cursor"] = -1
        _STATE["frames_exhausted"] = True
        return None
    art_w, art_h = _STATE.get("art_size", (420, 560))
    try:
        params = list(inspect.signature(fn).parameters.values())
        required = [p for p in params if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if len(required) == 0:
            gen = iter(fn())
        elif len(required) == 1 and _STATE.get("painter") is not None:
            gen = iter(fn(_STATE["painter"]))
        elif len(required) >= 2:
            gen = iter(fn(int(art_w), int(art_h)))
        else:
            gen = iter(fn())
    except Exception:
        gen = iter(fn())
    _STATE["frames_gen"] = gen
    _STATE["frames_cursor"] = -1
    _STATE["frames_exhausted"] = False
    return gen

def _smooth(a, b, x):
    if b == a:
        return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)

import ast

def _compile_for_wasm32(code, filename):
    """
    On 32-bit Pyodide (wasm32), np.intp is int32, so scripts written on 64-bit Python
    that explicitly cast indices with np.int64 fail inside ndarray.take() /
    np.take_along_axis() with:
      TypeError: Cannot cast array data from dtype('int64') to dtype('int32')
    Rewrite np.int64 -> np.intp in the compiled AST only (leaving the user's source
    file completely unchanged on disk and in the editor).
    """
    if np.dtype(np.intp).itemsize >= 8:
        return compile(code, filename, "exec")

    class _Int64ToIntp(ast.NodeTransformer):
        def visit_Attribute(self, node):
            self.generic_visit(node)
            if (
                node.attr == "int64"
                and isinstance(node.value, ast.Name)
                and node.value.id in ("np", "numpy")
            ):
                return ast.copy_location(
                    ast.Attribute(value=node.value, attr="intp", ctx=node.ctx), node
                )
            return node

        def visit_ImportFrom(self, node):
            if node.module == "numpy":
                new_names = []
                changed = False
                for alias in node.names:
                    if alias.name == "int64":
                        new_names.append(
                            ast.alias(name="intp", asname=alias.asname or "int64")
                        )
                        changed = True
                    else:
                        new_names.append(alias)
                if changed:
                    node.names = new_names
            return node

    tree = ast.parse(code, filename=filename)
    tree = _Int64ToIntp().visit(tree)
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec")

def _install_imageio_fallback_shim():
    """Lightweight fallback shim for imageio/imageio.v2 when Pyodide cannot install it offline."""
    if "imageio" in sys.modules:
        return False
    mod = types.ModuleType("imageio")
    v2 = types.ModuleType("imageio.v2")
    class _NoopWriter:
        def append_data(self, _data):
            pass
        def close(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    def _get_writer(*args, **kwargs):
        return _NoopWriter()
    v2.get_writer = _get_writer
    v2.imwrite = lambda *args, **kwargs: None
    v2.mimsave = lambda *args, **kwargs: None
    mod.v2 = v2
    mod.get_writer = _get_writer
    mod.imwrite = v2.imwrite
    mod.mimsave = v2.mimsave
    sys.modules["imageio"] = mod
    sys.modules["imageio.v2"] = v2
    return True

def _detect_painter_layout(painter):
    scene = getattr(painter, "scene", None)
    if scene is None:
        return "static-fallback"
    has_peony_parts = all(
        hasattr(scene, attr)
        for attr in ("back", "front", "skirt", "apron", "stems", "lower_stems",
                     "leaves", "fillers", "sprigs", "peonies", "_dust", "_petals",
                     "_paper", "_ribbon", "_sparkle")
    )
    if has_peony_parts:
        return "peony"
    if all(hasattr(scene, attr) for attr in ("roses", "back", "front", "skirt", "stems", "lower_stems",
                                             "leaves", "bow", "stamp", "halo", "_backdrop")):
        return "firework-rose"
    if all(hasattr(scene, attr) for attr in ("roses", "buds", "tails", "back", "front", "skirt", "stems",
                                             "lower_stems", "leaves", "bow", "_sky", "_dapple", "_petals")):
        return "starlit-rose"
    if all(hasattr(scene, attr) for attr in ("tulips", "_gather", "_shade", "_ribbon", "_lean", "_sky", "_drift")):
        return "tulip-lantern"
    if (all(hasattr(scene, attr) for attr in ("bouquet", "petals", "_cells", "_nearest", "_shade", "_contact"))
            and hasattr(painter, "ray_map") and hasattr(painter, "dust_glyphs")):
        return "sunlit-tulip"
    return "static-fallback"

def _load_template(code, filename="template.py", art_w=540, art_h=720):
    import re as _re
    is_frames_script = bool(_re.search(r"^\\s*def\\s+frames\\s*\\(", code, _re.MULTILINE))
    if is_frames_script and _REAL_PYGAME is not None:
        _activate_real_pygame()
    else:
        _install_pygame_shim()
    import importlib
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    importlib.invalidate_caches()
    ns = {"__name__": "__template__", "__file__": filename}
    exec(_compile_for_wasm32(code, filename), ns)

    lines = code.replace("\\r\\n", "\\n").split("\\n")
    _STATE["code"] = code
    _STATE["lines"] = lines
    _STATE["ns"] = ns
    _STATE["art_size"] = (int(art_w), int(art_h))
    _STATE["cached_final_art"] = None
    _STATE["painter"] = None
    _STATE["panel_cache_key"] = None
    _STATE["panel_cache_img"] = None
    _STATE["rose_cache"] = None
    _STATE["tulip_cache"] = None
    _STATE["sunlit_tulip_cache"] = None
    _STATE["frames_gen"] = None
    _STATE["frames_cursor"] = -1
    _STATE["frames_cache"] = {}
    _STATE["frames_last_rgb"] = None
    _STATE["frames_exhausted"] = False

    # Never invoke interactive show()/main() loops when executing templates in browser
    if "show" in ns and callable(ns["show"]):
        ns["show"] = lambda *args, **kwargs: None

    # Precompute code-window anchor lines once per script load
    total_lines = len(lines)
    start_line = 0
    for marker in (
        "def build_peony",
        "def build_rose",
        "class Tulip",
        "class Bouquet",
        "def build_wing_sprite",
        "def build_sakura_blossom",
        "def build_lotus_layer",
        "def build_rose_petal",
        "def build_pine_bough",
        "def build_snowflake_crystal",
        "def build_bouquet_rose",
        "def build_snow_cottage",
        "def build_wooden_boat",
        "def build_dancing_couple",
        "def build_embrace_umbrella",
    ):
        found = next((i for i, ln in enumerate(lines) if ln.startswith(marker)), None)
        if found is not None:
            start_line = max(0, found - 2)
            break
    lines_to_type = min(68 if total_lines > 120 else total_lines, total_lines - start_line)
    slice_lines = lines[start_line:start_line + lines_to_type]
    _STATE["anchor_start"] = start_line
    _STATE["anchor_slice"] = slice_lines
    _STATE["anchor_total_chars"] = sum(len(l) + 1 for l in slice_lines)

    if "art" in ns and callable(ns["art"]):
        _STATE["mode"] = "art"
        return {
            "mode": "art",
            "username": str(ns.get("USERNAME", "ahm3d.dev")),
            "painterLayout": "art",
            "charSizeUsed": int(ns.get("CHAR_SIZE", 0) or 0),
            "scriptLines": total_lines,
        }

    if "frames" in ns and callable(ns["frames"]):
        if "Painter" in ns:
            try:
                painter = ns["Painter"](int(art_w), int(art_h))
                if hasattr(painter, "_draw_hud"):
                    painter._draw_hud = lambda *args, **kwargs: None
                _STATE["painter"] = painter
            except Exception:
                _STATE["painter"] = None
        _STATE["mode"] = "frames"
        _reset_frames_generator()
        fps_val = int(ns.get("FPS", 20) or 20)
        total_frames_val = ns.get("TOTAL_FRAMES", ns.get("FRAMES", None))
        total_frames_int = int(total_frames_val) if isinstance(total_frames_val, (int, float)) and total_frames_val > 0 else 0
        dur_val = ns.get("DURATION", None)
        if not (isinstance(dur_val, (int, float)) and dur_val > 0):
            dur_val = (total_frames_int / max(1, fps_val)) if total_frames_int > 0 else 15.0
        w_val = int(ns.get("WIDTH", art_w) or art_w)
        h_val = int(ns.get("HEIGHT", art_h) or art_h)
        return {
            "mode": "frames",
            "username": str(ns.get("USERNAME", "")),
            "painterLayout": "frames",
            "charSizeUsed": int(ns.get("CHAR_SIZE", 0) or 0),
            "scriptLines": total_lines,
            "fps": fps_val,
            "totalFrames": total_frames_int,
            "duration": float(dur_val),
            "width": w_val,
            "height": h_val,
            "pygameBackend": "pygame-ce" if (_REAL_PYGAME is not None and sys.modules.get("pygame") is _REAL_PYGAME) else "shim",
        }

    if "Painter" in ns:
        painter = ns["Painter"](int(art_w), int(art_h))
        # Suppress hardcoded in-canvas HUD/watermarks (e.g. "diamondart.dev / bloom 100% / letters ...")
        if hasattr(painter, "_draw_hud"):
            painter._draw_hud = lambda *args, **kwargs: None
        _STATE["painter"] = painter
        _STATE["mode"] = "painter"
        layout = _detect_painter_layout(painter)
        char_size = getattr(painter, "cell_h", None)
        if char_size is None:
            char_size = ns.get("CHAR_SIZE", None)
        return {
            "mode": "painter",
            "username": str(ns.get("USERNAME", "ahm3d.dev")),
            "painterLayout": layout,
            "charSizeUsed": int(char_size) if char_size is not None else 0,
            "scriptLines": total_lines,
        }

    if "render_frame" in ns and callable(ns["render_frame"]):
        _STATE["mode"] = "render_frame"
        return {
            "mode": "render_frame",
            "username": str(ns.get("USERNAME", "ahm3d.dev")),
            "painterLayout": "render_frame",
            "charSizeUsed": 0,
            "scriptLines": total_lines,
        }

    raise RuntimeError("يجب أن يحتوي ملف بايثون على دالة art(t) أو frames() أو render_frame(frame) أو كلاس Painter.")

def _finish_painter_surface(painter, image, kind, bg_color, glow_tint, show_glow=True):
    """Runs the original Painter bloom + ASCII cell + atlas composite without HUD text."""
    glow = painter._bloom(image) if show_glow else np.zeros_like(image)
    char, front, back = painter._characters(*painter._cells(image + glow_tint * glow, kind))

    import pygame
    ink = painter.atlas[char.T].transpose(0, 2, 1, 3).reshape(painter.grid_size)
    mask = pygame.Surface(painter.grid_size, 0, 32)
    pygame.surfarray.blit_array(mask, ink)
    letters = painter._layer(front)
    letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
    pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
    ground = painter._layer(back)
    ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
    letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    painter.canvas.fill(bg_color)
    if show_glow:
        light = pygame.surfarray.make_surface(
            (np.clip(glow, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        )
        painter.canvas.blit(pygame.transform.smoothscale(light, painter.grid_size), (0, 0))
    painter.canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
    return painter.canvas._arr.copy()

def _build_rose_cache(scene, ns):
    """Precomputes heavy static rose-bouquet sublayers (tails, backdrop, petals, embers) once."""
    w, h = int(scene.width), int(scene.height)
    n_ch = 5
    knot = ns.get("KNOT", (310.0, 805.0))
    seed = int(ns.get("SEED", 47))
    tails_spec = ns.get("TAILS", ())
    petals_spec = ns.get("PETALS", ())
    front_embers = int(ns.get("FRONT_EMBERS", 0))

    saved_image = getattr(scene, "image", None)
    saved_kind = getattr(scene, "kind", None)
    orig_stamp = scene.stamp

    # 1. Precompute ribbon tail sprites by capturing calls from scene._tail()
    tail_sprites = []
    if tails_spec and hasattr(scene, "_tail"):
        def _capture_stamp(sprite, place, angle=0.0, **kwargs):
            tail_sprites.append((sprite, place, angle))
        try:
            scene.stamp = _capture_stamp
            for tail in tails_spec:
                scene._tail(tail)
        except Exception:
            tail_sprites = []
        finally:
            scene.stamp = orig_stamp

    # 2. Precompute backdrop (halo + dust + back embers + firework) on an empty buffer
    backdrop_img = None
    backdrop_kind = None
    if hasattr(scene, "_backdrop"):
        try:
            scene.image = np.zeros((w * h, n_ch), np.float32)
            scene.kind = np.zeros(w * h, np.uint8)
            scene._backdrop(np.random.default_rng((seed, 52)))
            backdrop_img = scene.image[:, :3].copy()
            backdrop_kind = scene.kind.copy()
        except Exception:
            backdrop_img = None
            backdrop_kind = None

    # 3. Precompute floating front petals layer
    petals_img = None
    petals_kind = None
    if petals_spec and hasattr(scene, "_petal"):
        try:
            scene.image = np.zeros((w * h, n_ch), np.float32)
            scene.kind = np.zeros(w * h, np.uint8)
            for petal in petals_spec:
                scene._petal(*petal)
            petals_img = scene.image.copy()
            petals_kind = scene.kind.copy()
        except Exception:
            petals_img = None
            petals_kind = None

    # 4. Precompute front rising embers layer
    embers_img = None
    embers_kind = None
    if front_embers > 0 and hasattr(scene, "_embers"):
        try:
            scene.image = np.zeros((w * h, n_ch), np.float32)
            scene.kind = np.zeros(w * h, np.uint8)
            scene._embers(np.random.default_rng((seed, 53)), front_embers)
            embers_img = scene.image[:, :3].copy()
            embers_kind = scene.kind.copy()
        except Exception:
            embers_img = None
            embers_kind = None

    # 5. Precompute static bouquet rose offsets
    roses_spec = ns.get("ROSES", ())
    rose_lifts = []
    for spec in roses_spec:
        vec = np.array([float(spec[3]), float(spec[4]), 1.0], np.float32)
        nrm = float(np.linalg.norm(vec)) or 1.0
        lift = 0.42 * float(spec[2]) * (vec[:2] / nrm)
        rose_lifts.append((float(spec[0]) - float(lift[0]), float(spec[1]) - float(lift[1])))

    if saved_image is not None:
        scene.image = saved_image
    if saved_kind is not None:
        scene.kind = saved_kind

    return {
        "knot": knot,
        "tails": tail_sprites,
        "backdrop_img": backdrop_img,
        "backdrop_kind": backdrop_kind,
        "petals_img": petals_img,
        "petals_kind": petals_kind,
        "embers_img": embers_img,
        "embers_kind": embers_kind,
        "rose_lifts": rose_lifts,
    }

def _compose_rose_painter_art_at(t_sec, show_glow=True):
    """Animates starlit rose-bouquet Painter/Scene scripts (0..15s) without calling _draw_hud."""
    painter = _STATE["painter"]
    ns = _STATE["ns"]
    scene = painter.scene
    if _STATE["rose_cache"] is None:
        _STATE["rose_cache"] = _build_rose_cache(scene, ns)
    cache = _STATE["rose_cache"]

    w, h = int(scene.width), int(scene.height)
    bg_color = ns.get("BACKGROUND", (0, 0, 0))
    glow_tint = float(ns.get("GLOW_TINT", 0.24)) if show_glow else 0.0
    sheen_base = float(ns.get("SHEEN_PLACE", 1.714))
    sheen = sheen_base + 0.35 * math.sin(t_sec * 0.90)
    knot = cache["knot"]

    back_angles = ns.get("BACK_ANGLES", ())
    front_angles = ns.get("FRONT_ANGLES", ())
    skirt_angle = float(ns.get("SKIRT_ANGLE", 0.0))
    leaves_spec = ns.get("LEAVES", ())
    leaf_angles = ns.get("LEAF_ANGLES", ())
    bow_angle = float(ns.get("BOW_ANGLE", 0.0))
    sparkles_spec = ns.get("SPARKLES", ())

    scene.image = np.zeros((w * h, 5), np.float32)
    scene.kind = np.zeros(w * h, np.uint8)

    # 0.2s -> 1.6s: Lower stems
    lstem_fade = _smooth(0.25, 1.45, t_sec)
    if lstem_fade > 0.01:
        scene.stamp(scene.lower_stems, knot, fade=lstem_fade)

    # 0.5s -> 2.0s: Back wrapping papers
    for i, paper in enumerate(scene.back):
        angle = float(back_angles[i]) if i < len(back_angles) else 0.0
        fade = _smooth(0.45 + i * 0.25, 1.65 + i * 0.25, t_sec)
        if fade > 0.01:
            scene.stamp(paper, knot, angle, sheen=sheen - i * 0.4, fade=fade)

    # 1.0s -> 2.4s: Main stems
    stem_fade = _smooth(1.0, 2.15, t_sec)
    if stem_fade > 0.01:
        scene.stamp(scene.stems, knot, fade=stem_fade)

    # 1.3s -> 3.0s: Leaves unfurl
    n_leaves = max(1, len(scene.leaves))
    for i, leaf in enumerate(scene.leaves):
        spec = leaves_spec[i] if i < len(leaves_spec) else ((knot[0], knot[1]),)
        angle = float(leaf_angles[i]) if i < len(leaf_angles) else 0.0
        st = 1.25 + (i / n_leaves) * 1.1
        fade = _smooth(st, st + 0.65, t_sec)
        if fade > 0.01:
            scene.stamp(leaf, spec[0], angle, sheen=sheen, fade=fade)

    # 1.8s -> 5.2s: Roses bloom one by one
    rose_lifts = cache["rose_lifts"]
    for i, rose in enumerate(scene.roses):
        st = 1.75 + i * 0.46
        fade = _smooth(st, st + 0.95, t_sec)
        if fade > 0.01:
            place = rose_lifts[i] if i < len(rose_lifts) else knot
            scene.stamp(rose, place, sheen=sheen - 1.9 * i, fade=fade)

    # 4.2s -> 5.8s: Front wrapping paper sheets & skirt
    for i, paper in enumerate(scene.front):
        angle = float(front_angles[i]) if i < len(front_angles) else 0.0
        fade = _smooth(4.15 + i * 0.35, 5.25 + i * 0.35, t_sec)
        if fade > 0.01:
            scene.stamp(paper, knot, angle, sheen=sheen - i, fade=fade)

    skirt_fade = _smooth(4.45, 5.55, t_sec)
    if skirt_fade > 0.01:
        scene.stamp(scene.skirt, knot, skirt_angle, sheen=sheen, fade=skirt_fade)

    # 4.8s -> 6.5s: Precomputed satin ribbon tails & bow
    tail_fade = _smooth(4.8, 6.1, t_sec)
    if tail_fade > 0.01:
        for tail_sprite, t_place, t_angle in cache["tails"]:
            scene.stamp(tail_sprite, t_place, t_angle, sheen=sheen, fade=tail_fade)
        bow_fade = _smooth(5.2, 6.4, t_sec)
        if bow_fade > 0.01:
            scene.stamp(scene.bow, knot, bow_angle, sheen=sheen, fade=bow_fade)

    # Subtle animated firelight flicker & firework flashes on lit bouquet pixels
    if hasattr(scene, "_firelight") and t_sec > 1.2:
        try:
            scene._firelight()
        except Exception:
            pass
    if hasattr(scene, "_flash") and t_sec > 1.8:
        flash_pulse = 0.72 + 0.28 * math.sin(t_sec * 1.85)
        try:
            lit = np.flatnonzero(scene.kind)
            if lit.size > 0:
                saved_rgb = scene.image[lit, :3].copy()
                scene._flash()
                scene.image[lit, :3] = saved_rgb + (scene.image[lit, :3] - saved_rgb) * np.float32(flash_pulse)
        except Exception:
            pass

    # 0.0s -> 1.8s: Warm halo, dust & firework backdrop behind bouquet with gentle pulse
    bd_fade = _smooth(0.0, 1.8, t_sec) * (0.86 + 0.14 * math.sin(t_sec * 1.15))
    if cache["backdrop_img"] is not None and bd_fade > 0.01:
        alpha_front = scene.image[:, 4:5]
        bg_layer = cache["backdrop_img"] * np.float32(bd_fade)
        scene.image[:, :3] = bg_layer * (1.0 - alpha_front) + scene.image[:, :3]
        if cache["backdrop_kind"] is not None:
            scene.kind = np.where(alpha_front[:, 0] > 0.5, scene.kind, np.maximum(scene.kind, cache["backdrop_kind"]))

    # 5.3s+: Twinkling star sparkles
    spark_fade = _smooth(5.2, 6.8, t_sec)
    if spark_fade > 0.01 and sparkles_spec and hasattr(scene, "_star"):
        for idx, (sx, sy, s_size, s_light) in enumerate(sparkles_spec):
            twinkle = 0.62 + 0.38 * math.sin(t_sec * 2.6 + idx * 1.7)
            scene._star((sx, sy), s_size, float(s_light) * spark_fade * twinkle)

    # 5.8s+: Floating petals (precomputed sprite buffer faded cleanly)
    petal_fade = _smooth(5.8, 7.6, t_sec)
    if cache["petals_img"] is not None and petal_fade > 0.01:
        p_img = cache["petals_img"] * np.float32(petal_fade)
        p_a = p_img[:, 4:5]
        scene.image[:, :3] = scene.image[:, :3] * (1.0 - p_a) + p_img[:, :3]
        if cache["petals_kind"] is not None:
            p_mask = cache["petals_kind"] > 0
            scene.kind[p_mask] = cache["petals_kind"][p_mask]

    # 1.0s+: Warm rising front embers with subtle breathing glow
    ember_fade = _smooth(0.8, 2.6, t_sec) * (0.78 + 0.22 * math.sin(t_sec * 2.1))
    if cache["embers_img"] is not None and ember_fade > 0.01:
        scene.image[:, :3] += cache["embers_img"] * np.float32(ember_fade)
        if cache["embers_kind"] is not None:
            e_mask = cache["embers_kind"] > 0
            scene.kind[e_mask] = cache["embers_kind"][e_mask]

    return _finish_painter_surface(painter, scene.image[:, :3].reshape(h, w, 3), scene.kind.reshape(h, w), bg_color, glow_tint, show_glow)

def _compose_starlit_rose_art_at(t_sec, show_glow=True):
    """Animates 3-channel starlit_roses_c3454c51.py Painter/Scene scripts (0..15s) without calling _draw_hud."""
    painter = _STATE["painter"]
    ns = _STATE["ns"]
    scene = painter.scene
    w, h = int(scene.width), int(scene.height)
    bg_color = ns.get("BACKGROUND", (0, 0, 0))
    glow_tint = float(ns.get("GLOW_TINT", 0.24)) if show_glow else 0.0
    knot = ns.get("KNOT", (250.0, 900.0))
    sheen_base = float(ns.get("SHEEN", 0.0))
    sheen = sheen_base + 0.35 * math.sin(t_sec * 0.85)
    paper_tilts = ns.get("PAPER_TILTS", ())
    leaf_tilts = ns.get("LEAF_TILTS", ())
    leaves_spec = ns.get("LEAVES", ())
    buds_spec = ns.get("BUDS", ())
    roses_spec = ns.get("ROSES", ())
    bow_tilt = float(ns.get("BOW_TILT", 0.0))
    back_petals = ns.get("BACK_PETALS", ())
    front_petals = ns.get("FRONT_PETALS", ())
    sparkle_light_mult = float(ns.get("SPARKLE_LIGHT", 1.0))

    scene.image = np.zeros((w * h, 3), np.float32)
    scene.kind = np.zeros(w * h, np.uint8)

    # 0.0s -> 1.6s: Starry sky fade in
    sky_fade = _smooth(0.0, 1.6, t_sec)
    if sky_fade > 0.01:
        scene._sky()
        if sky_fade < 0.99:
            scene.image *= np.float32(sky_fade)

    if back_petals and t_sec > 0.2:
        scene._petals(back_petals)

    # 0.3s -> 2.1s: Lower stems, skirt & back wrapping papers
    lstem_fade = _smooth(0.3, 1.4, t_sec)
    if lstem_fade > 0.01:
        scene.stamp(scene.lower_stems, knot, sheen=sheen, fade=lstem_fade)
    skirt_fade = _smooth(0.5, 1.6, t_sec)
    if skirt_fade > 0.01:
        scene.stamp(scene.skirt, knot, sheen=sheen, fade=skirt_fade)
    for i, paper in enumerate(scene.back):
        tilt = float(paper_tilts[i]) if i < len(paper_tilts) else 0.0
        fade = _smooth(0.6 + i * 0.25, 1.7 + i * 0.25, t_sec)
        if fade > 0.01:
            scene.stamp(paper, knot, tilt, sheen=sheen - i, fade=fade)

    # 1.1s -> 2.5s: Stems & leaves
    stem_fade = _smooth(1.1, 2.2, t_sec)
    if stem_fade > 0.01:
        scene.stamp(scene.stems, knot, sheen=sheen, fade=stem_fade)
    n_leaves = max(1, len(scene.leaves))
    for i, leaf in enumerate(scene.leaves):
        spec = leaves_spec[i] if i < len(leaves_spec) else (knot,)
        tilt = float(leaf_tilts[i]) if i < len(leaf_tilts) else 0.0
        st = 1.3 + (i / n_leaves) * 1.0
        fade = _smooth(st, st + 0.65, t_sec)
        if fade > 0.01:
            scene.stamp(leaf, spec[0], tilt, sheen=sheen, fade=fade)

    # 1.8s -> 5.0s: Buds & roses bloom one by one
    for i, (bud, spec) in enumerate(zip(scene.buds, buds_spec)):
        st = 1.75 + i * 0.28
        fade = _smooth(st, st + 0.75, t_sec)
        if fade > 0.01:
            scene.stamp(bud, spec[:2], spec[8], sheen=sheen, fade=fade)
    for i, (rose, spec) in enumerate(zip(scene.roses, roses_spec)):
        st = 2.0 + i * 0.45
        fade = _smooth(st, st + 0.95, t_sec)
        if fade > 0.01:
            vec = np.array([float(spec[3]), float(spec[4]), 1.0], np.float32)
            nrm = float(np.linalg.norm(vec)) or 1.0
            lift = 0.42 * float(spec[2]) * (vec[:2] / nrm)
            scene.stamp(rose, (float(spec[0]) - float(lift[0]), float(spec[1]) - float(lift[1])), spec[8], sheen=sheen, fade=fade)

    # 4.2s -> 6.4s: Front wrapping papers, ribbon tails & bow
    offset = len(scene.back)
    for i, paper in enumerate(scene.front):
        idx = offset + i
        tilt = float(paper_tilts[idx]) if idx < len(paper_tilts) else 0.0
        fade = _smooth(4.15 + i * 0.35, 5.25 + i * 0.35, t_sec)
        if fade > 0.01:
            scene.stamp(paper, knot, tilt, sheen=sheen - idx, fade=fade)
    rib_fade = _smooth(4.85, 6.2, t_sec)
    if rib_fade > 0.01:
        for tail in scene.tails:
            scene.stamp(tail, knot, fade=rib_fade)
        bow_fade = _smooth(5.2, 6.4, t_sec)
        if bow_fade > 0.01:
            scene.stamp(scene.bow, knot, bow_tilt, sheen=sheen, fade=bow_fade)

    if t_sec > 1.2:
        try:
            scene._dapple()
        except Exception:
            pass

    spark_fade = _smooth(5.4, 7.0, t_sec)
    if spark_fade > 0.01 and hasattr(scene, "sparkle_rose"):
        places = scene.places[scene.sparkle_rose] + scene.sparkle_offset
        for idx, (place, light, size) in enumerate(zip(places, scene.sparkle_light, scene.sparkle_reach)):
            twinkle = 0.65 + 0.35 * math.sin(t_sec * 2.5 + idx * 1.6)
            scene._star(place, size, sparkle_light_mult * float(light) * spark_fade * twinkle)

    if front_petals and t_sec > 5.8:
        scene._petals(front_petals)

    return _finish_painter_surface(painter, scene.image.reshape(h, w, 3), scene.kind.reshape(h, w), bg_color, glow_tint, show_glow)

def _build_tulip_cache(scene, ns):
    """Precomputes heavy 3D Tulip bouquet geometry/shadow/ribbon once so each frame only animates glow & stars."""
    w, h = int(scene.width), int(scene.height)
    lamps = ns.get("LAMPS", (1.0,))
    lamp_dim = float(ns.get("LAMP_DIM", 0.66))
    lamp_light = float(ns.get("LAMP_LIGHT", 1.30))
    lamp_color = np.array(ns.get("LAMP_COLOR", (255, 150, 84)), np.float32) / 255.0

    scene.dawn = 1.0 - lamp_dim * float(np.clip(lamps, 0, 1).mean())
    shown, traits, kind = scene._gather()

    # Separate base bouquet shading from the internal warm lantern glow inside each tulip
    shaded_full = scene._shade(shown, traits)
    lamp_contrib = (lamp_light * traits[:, 11])[:, None] * lamp_color * (0.16 + 0.84 * traits[:, 3:6])
    shaded_base = np.maximum(shaded_full - lamp_contrib, 0.0)

    # Render base bouquet (without internal lantern glow) + organza ribbon through _lean
    scene.image = np.zeros((w * h, 3), np.float32)
    scene.kind = kind.copy()
    scene.image[shown] = shaded_base
    if hasattr(scene, "_ribbon"):
        scene._ribbon()
    base_img, leaned_kind = scene._lean(scene.image.reshape(h, w, 3), scene.kind.reshape(h, w))

    # Render full bouquet (with internal lantern glow) + organza ribbon through the exact same _lean warp
    # so the semi-transparent organza ribbon & bow accurately occlude the internal lantern glow.
    scene.image = np.zeros((w * h, 3), np.float32)
    scene.kind = kind.copy()
    scene.image[shown] = shaded_full
    if hasattr(scene, "_ribbon"):
        scene._ribbon()
    full_img, _ = scene._lean(scene.image.reshape(h, w, 3), scene.kind.reshape(h, w))
    lamp_img = np.maximum(full_img - base_img, 0.0)

    # Precompute starry sky + dust layer
    sky_img = np.zeros((w * h, 3), np.float32)
    sky_kind = np.zeros(w * h, np.uint8)
    if hasattr(scene, "_sky"):
        scene.image = sky_img
        scene.kind = sky_kind
        scene._sky()
        sky_img = scene.image.reshape(h, w, 3).copy()
        sky_kind = scene.kind.reshape(h, w).copy()
    else:
        sky_img = sky_img.reshape(h, w, 3)
        sky_kind = sky_kind.reshape(h, w)

    # Precompute drifting petals layer
    drift_img = np.zeros((w * h, 3), np.float32)
    drift_kind = np.zeros(w * h, np.uint8)
    if hasattr(scene, "_drift"):
        scene.image = drift_img
        scene.kind = drift_kind
        scene._drift()
        drift_img = scene.image.reshape(h, w, 3).copy()
        drift_kind = scene.kind.reshape(h, w).copy()
    else:
        drift_img = drift_img.reshape(h, w, 3)
        drift_kind = drift_kind.reshape(h, w)

    return {
        "base_img": base_img.astype(np.float32),
        "base_kind": leaned_kind.copy(),
        "lamp_img": lamp_img.astype(np.float32),
        "sky_img": sky_img,
        "sky_kind": sky_kind,
        "drift_img": drift_img,
        "drift_kind": drift_kind,
    }

def _compose_tulip_art_at(t_sec, show_glow=True):
    """Animates Tulip Lantern Bouquet Painter scripts (0..15s) smoothly using cached 3D geometry."""
    painter = _STATE["painter"]
    ns = _STATE["ns"]
    scene = painter.scene
    if _STATE["tulip_cache"] is None:
        _STATE["tulip_cache"] = _build_tulip_cache(scene, ns)
    cache = _STATE["tulip_cache"]

    w, h = int(scene.width), int(scene.height)
    bg_color = ns.get("BACKGROUND", (0, 0, 0))
    glow_tint = float(ns.get("GLOW_TINT", 0.25)) if show_glow else 0.0
    sparkles_spec = ns.get("SPARKLES", ())
    sparkle_color = np.array(ns.get("SPARKLE_COLOR", (255, 236, 204)), np.float32) / 255.0

    # 0.0s -> 2.4s: Tulip bouquet & organza ribbons emerge softly
    bouquet_fade = _smooth(0.0, 2.3, t_sec)
    # 1.0s -> 3.8s+: Internal tulip lanterns illuminate and breathe warmly
    lamp_fade = _smooth(0.9, 3.6, t_sec) * (0.76 + 0.24 * math.sin(t_sec * 1.45))
    # 0.0s -> 1.8s+: Starry sky & gold dust fade in and gently twinkle
    sky_fade = _smooth(0.0, 1.8, t_sec) * (0.82 + 0.18 * math.sin(t_sec * 1.15))
    # 3.8s -> 5.8s: Floating petals fade in
    drift_fade = _smooth(3.8, 5.8, t_sec)

    img = cache["base_img"] * np.float32(bouquet_fade)
    if lamp_fade > 0.01:
        img = img + cache["lamp_img"] * np.float32(lamp_fade)
    kind = cache["base_kind"].copy()

    if sky_fade > 0.01:
        free_sky = kind == 0
        img[free_sky] += cache["sky_img"][free_sky] * np.float32(sky_fade)
        sky_mask = free_sky & (cache["sky_kind"] > 0)
        kind[sky_mask] = cache["sky_kind"][sky_mask]

    if drift_fade > 0.01:
        d_mask = cache["drift_kind"] > 0
        img[d_mask] = img[d_mask] * np.float32(1.0 - drift_fade) + cache["drift_img"][d_mask] * np.float32(drift_fade)
        kind[d_mask] = cache["drift_kind"][d_mask]

    # Twinkling star sparkles using the script's original _star() method
    spark_fade = _smooth(3.2, 5.0, t_sec)
    if spark_fade > 0.01 and sparkles_spec and hasattr(scene, "_star"):
        scene.image = img.reshape(-1, 3)
        scene.kind = kind.reshape(-1)
        for idx, (sx, sy, s_reach, s_light) in enumerate(sparkles_spec):
            twinkle = 0.58 + 0.42 * math.sin(t_sec * 2.5 + idx * 1.65)
            pos = np.array([sx, sy], np.float32) * scene.k + scene.shift
            scene._star(float(pos[0]), float(pos[1]), float(s_reach), float(s_light) * spark_fade * twinkle, sparkle_color)
        img = scene.image.reshape(h, w, 3)
        kind = scene.kind.reshape(h, w)

    return _finish_painter_surface(painter, img, kind, bg_color, glow_tint, show_glow)



def _build_sunlit_tulip_cache(painter, ns):
    """Precomputes per-cluster 3D fly-in scatter, reveal timings, sway curves, and LUTs once for sunlit_tulip_bouquet.py."""
    scene = painter.scene
    bouquet = scene.bouquet
    petals = scene.petals
    seed = int(ns.get("SEED", 7))
    rng = np.random.default_rng(seed + 17)

    knot = np.asarray(ns.get("KNOT", (0.0, -2.30, 0.0)), np.float32)
    base_pos = (knot + bouquet.offset + bouquet.local).astype(np.float32)
    opening = np.asarray(bouquet.opening, np.float32)
    open_idx = np.flatnonzero(np.any(opening != 0.0, axis=1)).astype(np.intp)

    item = np.asarray(bouquet.item, np.intp)
    item_count = int(len(bouquet.kind))
    item_angle = rng.uniform(0.0, math.tau, item_count).astype(np.float32)
    kind_arr = np.asarray(bouquet.kind, np.intp)
    mat_arr = np.asarray(bouquet.material, np.intp)
    n_pts = len(mat_arr)

    TULIP_M = int(ns.get("TULIP_M", 1))
    STEM_M = int(ns.get("STEM_M", 2))
    LEAF_M = int(ns.get("LEAF_M", 3))
    BLOSSOM_M = int(ns.get("BLOSSOM_M", 4))
    PAPER_M = int(ns.get("PAPER_M", 5))
    RIBBON_M = int(ns.get("RIBBON_M", 6))
    PETAL_M = int(ns.get("PETAL_M", 7))

    off_y = np.asarray(bouquet.offset[:, 1], np.float32)
    world_x = base_pos[:, 0]
    world_y = base_pos[:, 1]
    world_z = base_pos[:, 2]

    # Spatial quantization creates crisp flying petal/blossom/leaf clusters (~0.32 units)
    # matching the diamond/square ASCII chunks converging in the reference video.
    qx = np.floor((world_x + 5.0) / 0.34).astype(np.int32)
    qy = np.floor((world_y + 5.0) / 0.34).astype(np.int32)
    qz = np.floor((world_z + 5.0) / 0.42).astype(np.int32)
    cluster_key = (
        (item.astype(np.int64) * 1000003)
        ^ (qx.astype(np.int64) * 73856093)
        ^ (qy.astype(np.int64) * 19349663)
        ^ (qz.astype(np.int64) * 83492791)
    )
    _, cluster_id = np.unique(cluster_key, return_inverse=True)
    n_clusters = int(cluster_id.max()) + 1 if n_pts > 0 else 1

    # Random outward 3D burst direction per cluster
    c_theta = rng.uniform(0.0, math.tau, n_clusters).astype(np.float32)
    c_rad = rng.uniform(1.4, 3.6, n_clusters).astype(np.float32)
    c_up = rng.uniform(-0.8, 2.5, n_clusters).astype(np.float32)
    c_depth = rng.uniform(-1.5, 1.8, n_clusters).astype(np.float32)
    c_jitter = rng.uniform(0.0, 1.0, n_clusters).astype(np.float32)
    c_spin = rng.uniform(-1.8, 1.8, n_clusters).astype(np.float32)

    p_theta = c_theta[cluster_id]
    p_rad = c_rad[cluster_id]
    p_up = c_up[cluster_id]
    p_depth = c_depth[cluster_id]
    p_jit = c_jitter[cluster_id]
    p_spin = c_spin[cluster_id]

    start_t = np.zeros(n_pts, np.float32)
    dur_t = np.full(n_pts, 0.90, np.float32)
    scatter_vec = np.zeros((n_pts, 3), np.float32)
    fly_start = np.zeros(n_pts, np.float32)
    fly_dur = np.full(n_pts, 1.20, np.float32)
    fly_spin = np.zeros(n_pts, np.float32)

    # 1. Wrapping paper (0.00s -> 1.45s): starts from the very center knot cuff immediately at t=0
    m_paper = mat_arr == PAPER_M
    p_dist = np.clip((off_y[m_paper] + 1.85) / 6.3, 0.0, 1.0)
    # Inner cuff near knot shows immediately on frame 0; upper flaring kraft paper unfolds smoothly upward
    start_t[m_paper] = np.where(off_y[m_paper] < -0.55, -0.30, 0.06 + 0.78 * (p_dist ** 1.05))
    dur_t[m_paper] = 0.55
    fly_start[m_paper] = np.where(off_y[m_paper] < -0.55, -0.30, 0.04 + 0.45 * p_dist)
    fly_dur[m_paper] = 0.90 + 0.35 * p_jit[m_paper]
    # Gentle outward petal-wrap unfurl from slightly compressed/lower state
    scatter_vec[m_paper, 0] = world_x[m_paper] * 0.26 + np.cos(p_theta[m_paper]) * 0.42 * p_dist
    scatter_vec[m_paper, 1] = -0.35 * p_dist + np.sin(p_theta[m_paper]) * 0.16 * p_dist
    scatter_vec[m_paper, 2] = world_z[m_paper] * 0.24 + p_depth[m_paper] * 0.20 * p_dist

    # 2. Stems & twigs (0.20s -> 1.25s): shoot rapidly straight upward from the knot
    m_stem = mat_arr == STEM_M
    s_frac = np.clip(off_y[m_stem] / 4.2, 0.0, 1.0)
    start_t[m_stem] = 0.18 + 0.65 * s_frac
    dur_t[m_stem] = 0.32
    fly_start[m_stem] = 0.18 + 0.45 * s_frac
    fly_dur[m_stem] = 0.52
    scatter_vec[m_stem, 0] = world_x[m_stem] * 0.10
    scatter_vec[m_stem, 1] = -0.55 * s_frac
    scatter_vec[m_stem, 2] = world_z[m_stem] * 0.10

    # 3. Leaves (0.35s -> 2.15s): sweep in as crisp green ribbons from sides
    m_leaf = mat_arr == LEAF_M
    leaf_items = np.flatnonzero(kind_arr == LEAF_M)
    leaf_rank = np.zeros(item_count, np.float32)
    if leaf_items.size > 0:
        leaf_rank[leaf_items] = np.linspace(0.0, 1.0, leaf_items.size, dtype=np.float32)
    lr = leaf_rank[item[m_leaf]]
    start_t[m_leaf] = 0.25 + 0.55 * lr
    dur_t[m_leaf] = 0.35
    fly_start[m_leaf] = 0.22 + 0.55 * lr
    fly_dur[m_leaf] = 1.05 + 0.35 * p_jit[m_leaf]
    scatter_vec[m_leaf, 0] = np.cos(p_theta[m_leaf]) * p_rad[m_leaf] * 0.72
    scatter_vec[m_leaf, 1] = p_up[m_leaf] * 0.55 + 0.35
    scatter_vec[m_leaf, 2] = p_depth[m_leaf] * 0.65
    fly_spin[m_leaf] = p_spin[m_leaf] * 0.35

    # 4. Filler sprays & white baby's-breath blossoms (0.25s -> 2.45s): burst inward as sparkles
    m_blossom = mat_arr == BLOSSOM_M
    spray_items = np.flatnonzero(kind_arr == BLOSSOM_M)
    spray_rank = np.zeros(item_count, np.float32)
    if spray_items.size > 0:
        spray_rank[spray_items] = np.linspace(0.0, 1.0, spray_items.size, dtype=np.float32)
    sr = spray_rank[item[m_blossom]]
    start_t[m_blossom] = 0.18 + 0.45 * sr
    dur_t[m_blossom] = 0.28
    fly_start[m_blossom] = 0.15 + 0.70 * p_jit[m_blossom]
    fly_dur[m_blossom] = 1.15 + 0.55 * sr
    scatter_vec[m_blossom, 0] = np.cos(p_theta[m_blossom]) * (p_rad[m_blossom] * 0.95)
    scatter_vec[m_blossom, 1] = p_up[m_blossom] * 0.85 + 0.65
    scatter_vec[m_blossom, 2] = p_depth[m_blossom] * 0.85
    fly_spin[m_blossom] = p_spin[m_blossom] * 0.55

    # 5. 12 Pink Tulip Heads (0.25s -> 3.35s): signature explosive chunked fly-in from wide swirling cloud!
    m_tulip = mat_arr == TULIP_M
    tulip_items = np.flatnonzero(kind_arr == TULIP_M)
    tulip_rank = np.zeros(item_count, np.float32)
    tulip_start_item = np.zeros(item_count, np.float32)
    if tulip_items.size > 0:
        tulip_rank[tulip_items] = np.linspace(0.0, 1.0, tulip_items.size, dtype=np.float32)
        tulip_start_item[tulip_items] = 1.65 + 1.45 * tulip_rank[tulip_items]
    tr = tulip_rank[item[m_tulip]]
    start_t[m_tulip] = 0.16 + 0.45 * p_jit[m_tulip]
    dur_t[m_tulip] = 0.24
    fly_start[m_tulip] = 0.14 + 0.72 * p_jit[m_tulip] + 0.28 * tr
    fly_dur[m_tulip] = 1.55 + 0.65 * (1.0 - tr * 0.30) + 0.35 * p_jit[m_tulip]
    # Push chunks radially wide into the black void around & above the bouquet
    out_dir_x = np.sign(world_x[m_tulip] + np.where(world_x[m_tulip] == 0, 1.0, 0.0)) * 0.42 + np.cos(p_theta[m_tulip]) * 0.90
    scatter_vec[m_tulip, 0] = out_dir_x * (p_rad[m_tulip] * 1.05)
    scatter_vec[m_tulip, 1] = np.maximum(-0.6, p_up[m_tulip] * 0.88 + 0.55)
    scatter_vec[m_tulip, 2] = p_depth[m_tulip] * 0.95
    fly_spin[m_tulip] = p_spin[m_tulip] * 0.50

    # 6. Satin ribbon bow & hanging tails (2.35s -> 3.85s): ties onto the knot right after tulips converge
    m_ribbon = mat_arr == RIBBON_M
    ry = np.asarray(bouquet.local[m_ribbon, 1], np.float32)
    rx = np.asarray(bouquet.local[m_ribbon, 0], np.float32)
    r_frac = np.clip(-ry / 2.1, 0.0, 1.0)
    start_t[m_ribbon] = 2.35 + 0.55 * r_frac
    dur_t[m_ribbon] = 0.42
    fly_start[m_ribbon] = 2.35 + 0.45 * r_frac
    fly_dur[m_ribbon] = 0.85 + 0.25 * p_jit[m_ribbon]
    scatter_vec[m_ribbon, 0] = np.sign(rx + 1e-4) * 0.75 + np.cos(p_theta[m_ribbon]) * 0.35
    scatter_vec[m_ribbon, 1] = -0.35 * r_frac + 0.25
    scatter_vec[m_ribbon, 2] = 0.95

    # Flexible sway curve anchored cleanly at KNOT (y=0)
    bend = np.asarray(bouquet.bend, np.float32)
    bend_idx = np.flatnonzero(bend > 1e-5).astype(np.intp)
    stem_y = np.asarray(bouquet.offset[bend_idx, 1], np.float32)
    stem_flex = (np.clip(stem_y / 3.4, 0.0, 1.35) ** 1.45).astype(np.float32)
    bend_w = np.maximum(bend[bend_idx], stem_flex * 0.85).astype(np.float32)

    ribbon_idx = np.flatnonzero(m_ribbon).astype(np.intp)
    rib_x = np.asarray(bouquet.local[ribbon_idx, 0], np.float32)
    rib_y = np.asarray(bouquet.local[ribbon_idx, 1], np.float32)
    rib_tail_w = (np.clip((-rib_y - 0.12) / 1.85, 0.0, 1.0) ** 1.35).astype(np.float32)
    rib_loop_w = np.where(
        (rib_y > 0.08) & (np.abs(rib_x) > 0.25),
        0.22 * np.clip((np.abs(rib_x) - 0.25) / 0.85, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    rib_phase = (np.sign(rib_x) * 0.75 - rib_y * 1.9).astype(np.float32)

    leaf_idx = np.flatnonzero(m_leaf).astype(np.intp)
    leaf_amp = (np.clip((bouquet.offset[leaf_idx, 1] + 0.4) / 3.6, 0.0, 1.0) ** 1.25).astype(np.float32)
    leaf_phase = (item_angle[item[leaf_idx]] + bouquet.offset[leaf_idx, 0] * 0.95).astype(np.float32)

    spray_idx = np.flatnonzero(m_stem | m_blossom).astype(np.intp)
    spray_y = np.asarray(bouquet.offset[spray_idx, 1], np.float32)
    spray_amp = (np.clip(spray_y / 3.8, 0.0, 1.35) ** 1.35).astype(np.float32)
    spray_phase = (item_angle[item[spray_idx]] + bouquet.offset[spray_idx, 0] * 0.75).astype(np.float32)

    paper_idx = np.flatnonzero(m_paper).astype(np.intp)
    paper_amp = (np.clip((bouquet.offset[paper_idx, 1] - 1.5) / 3.2, 0.0, 1.0) ** 1.7).astype(np.float32)
    paper_phase = np.arctan2(bouquet.offset[paper_idx, 0], bouquet.offset[paper_idx, 2] + 1e-4).astype(np.float32)

    # Precompute smooth edge-feather vignette so rays/glow melt seamlessly into pure #000000 (no box seams)
    rows, cols = int(scene.rows), int(scene.cols)
    gw, gh = painter.size
    vx = np.linspace(-1.0, 1.0, 108, dtype=np.float32)[:, None]
    vy = np.linspace(-1.0, 1.0, 192, dtype=np.float32)[None, :]
    vign_x = np.clip(1.0 - np.maximum(0.0, np.abs(vx) - 0.62) / 0.38, 0.0, 1.0)
    vign_y = np.clip(1.0 - np.maximum(0.0, np.abs(vy) - 0.72) / 0.28, 0.0, 1.0)
    edge_vign = (vign_x * vign_x * (3.0 - 2.0 * vign_x)) * (vign_y * vign_y * (3.0 - 2.0 * vign_y))

    nrm_base = np.asarray(bouquet.nrm, np.float32)
    nrm_delta = np.asarray(bouquet.nrm_open, np.float32) - nrm_base
    all_mat = np.asarray(scene.material, np.intp)
    all_color = np.asarray(scene.color, np.float32)
    shine_lut = np.array([0, 0.10, 0.08, 0.12, 0.05, 0.08, 0.40, 0.10], np.float32)
    ambient_lut = np.array([0, 0.56, 0.44, 0.38, 0.72, 0.46, 0.56, 0.68], np.float32)

    # Widen & enrich falling petals so they float visibly across the whole black frame right from t=0
    n_petals = len(petals.level)
    view_w = float(ns.get("VIEW_WIDTH", 5.7))
    side_sign = np.where(np.arange(n_petals) % 2 == 0, 1.0, -1.0).astype(np.float32)
    wide_home = (side_sign * (rng.uniform(0.18, 1.0, n_petals) ** 0.62) * view_w * 0.56).astype(np.float32)
    petals.size = rng.uniform(0.24, 0.39, n_petals).astype(np.float32)

    return {
        "TULIP_M": TULIP_M,
        "LEAF_M": LEAF_M,
        "PETAL_M": PETAL_M,
        "base_pos": base_pos,
        "opening": opening,
        "open_idx": open_idx,
        "item": item,
        "item_open": item[open_idx],
        "item_bend": item[bend_idx],
        "item_angle": item_angle,
        "tulip_start_item": tulip_start_item,
        "start_t": start_t,
        "dur_t": dur_t,
        "fly_start": fly_start,
        "fly_dur": fly_dur,
        "scatter_vec": scatter_vec,
        "fly_spin": fly_spin,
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
        "all_trans": np.isin(all_mat, (TULIP_M, PETAL_M, LEAF_M)).astype(np.float32),
        "key_light": np.asarray(ns.get("KEY_LIGHT", (-0.62, 0.55, 0.56)), np.float32),
        "sun_color": np.asarray(ns.get("SUN_COLOR", (255, 232, 198)), np.float32) / 255.0,
        "shade_color": np.asarray(ns.get("SHADE_COLOR", (236, 198, 188)), np.float32) / 255.0,
        "shade_diff": (
            np.asarray(ns.get("SUN_COLOR", (255, 232, 198)), np.float32)
            - np.asarray(ns.get("SHADE_COLOR", (236, 198, 188)), np.float32)
        ) / 255.0,
        "solid": int(scene.fixed),
        "solid_ids": np.arange(int(scene.fixed), dtype=np.intp),
        "base_level": petals.level.copy(),
        "base_angle": petals.angle.copy(),
        "base_home": wide_home,
        "petal_speed": rng.uniform(0.11, 0.21, n_petals).astype(np.float32),
        "spin_speed": rng.choice(np.array([-1.6, -1.1, 1.1, 1.6], np.float32), size=n_petals),
        "drift_amp": rng.uniform(0.22, 0.44, n_petals).astype(np.float32),
        "drift_phase": rng.uniform(0.0, math.tau, n_petals).astype(np.float32),
        "base_dust": painter.dust.copy(),
        "dust_speed": rng.uniform(0.04, 0.12, len(painter.dust)).astype(np.float32),
        "edge_vign": edge_vign,
        "rows_cols": np.indices((rows, cols)),
    }


def _compose_sunlit_tulip_art_at(t_sec, show_glow=True):
    """Animates the user's unchanged sunlit_tulip_bouquet.py with the exact chunked 3D fly-in assembly, jet-black seamless canvas, and falling petals of the reference video."""
    import pygame
    painter = _STATE["painter"]
    ns = _STATE["ns"]
    scene = painter.scene
    petals = scene.petals

    if _STATE["sunlit_tulip_cache"] is None:
        _STATE["sunlit_tulip_cache"] = _build_sunlit_tulip_cache(painter, ns)
    s = _STATE["sunlit_tulip_cache"]

    rows, cols = int(scene.rows), int(scene.cols)
    total = rows * cols
    shape = (rows, cols)
    t = max(0.0, float(t_sec))
    phase = t * 0.56
    cam_dist = float(ns.get("CAMERA_DISTANCE", 17.0))

    # 1. Gentle bouquet 3D turn & tilt (centered, balanced like reference video)
    yaw = math.radians(float(ns.get("TURN_ANGLE", -22.77)) + 10.5 * math.sin(phase) + 2.5 * math.sin(2.0 * phase))
    tilt = math.radians(float(ns.get("CAMERA_TILT", 20.0)) + 2.2 * math.sin(phase + 0.6))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cx, sx = math.cos(tilt), math.sin(tilt)
    turn = np.array(
        [[cy, sx * sy, -cx * sy], [0.0, cx, sx], [sy, -sx * cy, cx * cy]],
        dtype=np.float32,
    )

    # 2. Tulip closed -> open bloom morph + continuous breathing
    lean_phase = float(ns.get("LEAN", 4.570)) + phase
    breath_amp = max(float(ns.get("BREATH", 0.22)), 0.26)
    item_angle = s["item_angle"]
    bloom_in = np.clip((t - s["tulip_start_item"]) / 1.55, 0.0, 1.0)
    bloom_in = bloom_in * bloom_in * (3.0 - 2.0 * bloom_in)
    breath = 1.0 - breath_amp * (0.5 - 0.5 * np.cos(lean_phase + phase + item_angle * 0.3))
    item_open = np.clip(bloom_in * breath, 0.0, 1.0).astype(np.float32)

    pos = s["base_pos"].copy()
    if s["open_idx"].size > 0:
        pos[s["open_idx"]] += s["opening"][s["open_idx"]] * item_open[s["item_open"]][:, None]

    # 3. Wind sway on tulips, stems, leaves & filler sprays (anchored at KNOT)
    sway_amp = max(float(ns.get("SWAY", 0.05)) * 3.4, 0.19)
    lean_x = (sway_amp * (0.65 * np.sin(2.0 * lean_phase + item_angle) + 0.45 * math.sin(phase))).astype(np.float32)
    lean_z = (sway_amp * (0.55 * np.cos(lean_phase + item_angle) + 0.35 * math.cos(2.0 * phase))).astype(np.float32)
    if s["bend_idx"].size > 0:
        ib = s["item_bend"]
        bw = s["bend_w"]
        pos[s["bend_idx"], 0] += lean_x[ib] * bw
        pos[s["bend_idx"], 2] += lean_z[ib] * bw

    # 4. Individual stem & filler spray breeze whip
    if s["spray_idx"].size > 0:
        sp = s["spray_phase"]
        sa = s["spray_amp"]
        pos[s["spray_idx"], 0] += 0.10 * np.sin(2.0 * phase + sp) * sa
        pos[s["spray_idx"], 2] += 0.075 * np.cos(3.0 * phase + sp * 0.85) * sa

    # 5. Secondary leaf flutter
    if s["leaf_idx"].size > 0:
        lp = s["leaf_phase"]
        la = s["leaf_amp"]
        pos[s["leaf_idx"], 0] += 0.08 * np.sin(3.0 * phase + lp) * la
        pos[s["leaf_idx"], 2] += 0.055 * np.cos(2.0 * phase + lp) * la

    # 6. Satin ribbon bow loop breath & flowing tail ripple
    if s["ribbon_idx"].size > 0:
        tw = s["rib_tail_w"]
        lw = s["rib_loop_w"]
        rp = s["rib_phase"]
        pos[s["ribbon_idx"], 0] += 0.24 * tw * np.sin(3.0 * phase + rp) + 0.07 * lw * math.sin(2.0 * phase)
        pos[s["ribbon_idx"], 2] += 0.14 * tw * np.cos(2.0 * phase + rp * 0.85) + 0.05 * lw * math.cos(2.0 * phase)

    # 7. Delicate wrapping-paper rim rustle
    if s["paper_idx"].size > 0:
        pa = s["paper_amp"]
        pp = s["paper_phase"]
        pos[s["paper_idx"], 0] += 0.05 * pa * np.sin(2.0 * phase + pp * 2.0)
        pos[s["paper_idx"], 2] += 0.032 * pa * np.cos(2.0 * phase + pp * 2.0)

    # 8. Signature chunked 3D fly-in convergence (matches reference video 0.0s -> 4.0s!)
    if t < 4.2:
        fly_u = np.clip((t - s["fly_start"]) / s["fly_dur"], 0.0, 1.0)
        # Swift inward swoop with smooth deceleration into place: (1 - u)^3
        inv = 1.0 - fly_u
        ease_rem = inv * inv * inv
        flying = ease_rem > 0.002
        if np.any(flying):
            sv = s["scatter_vec"][flying]
            rem = ease_rem[flying]
            spin_a = s["fly_spin"][flying] * rem
            cs = np.cos(spin_a)
            sn = np.sin(spin_a)
            dx = sv[:, 0] * cs - sv[:, 2] * sn
            dz = sv[:, 0] * sn + sv[:, 2] * cs
            pos[flying, 0] += dx * rem
            pos[flying, 1] += sv[:, 1] * rem
            pos[flying, 2] += dz * rem

    # Visibility fade per point
    solid_vis = np.clip((t - s["start_t"]) / s["dur_t"], 0.0, 1.0)
    solid_vis = (solid_vis * solid_vis * (3.0 - 2.0 * solid_vis)).astype(np.float32)
    keep_solid = np.flatnonzero(solid_vis > 0.04).astype(np.intp)

    # 9. Rich falling curved 3D petals active throughout (gentle ramp from 0.15s onward!)
    petal_fade = _smooth(0.10, 0.90, t)
    if petal_fade > 0.02:
        petals.level = (s["base_level"] + t * s["petal_speed"]) % 1.0
        petals.angle = s["base_angle"] + t * s["spin_speed"]
        petals.home = s["base_home"] + s["drift_amp"] * np.sin(phase + s["drift_phase"])
        loose_ids, loose_pos, loose_nrm = petals.points()
    else:
        loose_ids = np.empty(0, np.intp)
        loose_pos = np.empty((0, 3), np.float32)
        loose_nrm = np.empty((0, 3), np.float32)

    solid = s["solid"]
    held_world = pos[keep_solid] @ turn if keep_solid.size > 0 else np.empty((0, 3), np.float32)
    held_ids = keep_solid
    if loose_pos.shape[0] > 0:
        pos_world = np.concatenate([held_world, loose_pos]) if held_world.size > 0 else loose_pos
        ids_all = np.concatenate([held_ids, (solid + loose_ids).astype(np.intp, copy=False)]) if held_ids.size > 0 else (solid + loose_ids).astype(np.intp, copy=False)
        vis_all = np.concatenate([solid_vis[keep_solid], np.full(loose_pos.shape[0], petal_fade, np.float32)]) if held_ids.size > 0 else np.full(loose_pos.shape[0], petal_fade, np.float32)
        edge_count = int(keep_solid.size)
    else:
        pos_world = held_world
        ids_all = held_ids
        vis_all = solid_vis[keep_solid]
        edge_count = int(keep_solid.size)

    if pos_world.shape[0] > 0:
        cell, depth, inside = scene._cells(pos_world)
        cell = np.asarray(cell, dtype=np.intp)
        near = np.full(total, np.inf, np.float32)
        np.minimum.at(near, cell[inside], depth[inside])
        front = np.flatnonzero(inside & (depth <= near[cell] + 0.045)).astype(np.intp, copy=False)
    else:
        front = np.empty(0, np.intp)
        near = np.full(total, np.inf, np.float32)

    if front.size > 0:
        edge = int(np.searchsorted(front, edge_count))
        held_f = front[:edge]
        loose_f = front[edge:] - edge_count
        orig_held = keep_solid[held_f] if held_f.size > 0 else np.empty(0, np.intp)
        ids_f = ids_all[front]
        pos_f = pos_world[front]
        cell_f = cell[front].astype(np.intp, copy=False)
        depth_f = depth[front]
        vis_f = vis_all[front]

        if orig_held.size > 0:
            nrm_held = (s["nrm_base"][orig_held] + s["nrm_delta"][orig_held] * item_open[s["item"][orig_held]][:, None]) @ turn
        else:
            nrm_held = np.empty((0, 3), np.float32)
        nrm_f = np.concatenate([nrm_held, loose_nrm[loose_f]]) if loose_f.size > 0 else nrm_held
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
        diffuse = np.maximum((ndotl + 0.34) * (1.0 / 1.34), 0.0)
        half_v = key_light + view_v
        half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-9)
        mirror = np.maximum(np.einsum("ij,ij->i", nrm_f, half_v), 0.0)

        sun_shift = float(ns.get("SUN_SHIFT", -0.891)) + 0.85 * math.sin(phase)
        across = pos_f[:, 0] * 0.80 + pos_f[:, 1] * 0.60 - pos_f[:, 2] * 0.25 + sun_shift
        s_in = np.clip((np.sin(across * 1.55 + 0.9) + 0.50 + 0.35) * (1.0 / 0.70), 0.0, 1.0)
        sun = s_in * s_in * (3.0 - 2.0 * s_in)

        shine = s["all_shine"][ids_f]
        ambient = s["all_ambient"][ids_f]
        through = np.maximum(-ndotl, 0.0) * s["all_trans"][ids_f]
        light = (ambient + (1.16 - ambient) * diffuse + float(ns.get("TRANSLUCENCY", 0.42)) * through) * (
            1.0 - float(ns.get("SUN_SHADOW", 0.22)) * (1.0 - sun)
        )
        sun_tint = s["shade_color"][None, :] + s["shade_diff"][None, :] * sun[:, None]
        shaded = (
            s["all_color"][ids_f] * (light[:, None] * sun_tint)
            + (255.0 * shine * sun * (mirror ** 20))[:, None]
        ) * vis_f[:, None]

        count = np.maximum(np.bincount(cell_f, minlength=total), 1)
        color = np.stack([np.bincount(cell_f, shaded[:, k], minlength=total) / count for k in range(3)], axis=1)
        material = np.zeros(total, np.intp)
        first = depth_f == near[cell_f]
        material[cell_f[first]] = s["all_mat"][ids_f[first]]
        near_2d = near.reshape(shape)
        mat_2d = material.reshape(shape)
        brightness = max(float(ns.get("BRIGHTNESS", 1.55)), 1.62)
        color = color.reshape(*shape, 3) * scene._contact(near_2d, mat_2d == s["PETAL_M"])[..., None] * brightness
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

    # 10. Velvety pure-black seamless background with VERY subtle edge-feathered warm halo & rays
    # (No harsh orange beams, zero rectangular border against the #000000 frame!)
    if show_glow:
        ray_fade = _smooth(0.4, 2.8, t)
        angle, fade, halo = painter.ray_map
        shaft_phase = 0.55 * math.sin(phase)
        shafts = 0.5 + 0.28 * np.sin(angle * 23 - 0.891 + shaft_phase) + 0.22 * np.sin(angle * 41 + 0.851 - shaft_phase * 0.7)
        beams = np.clip(shafts, 0, 1) ** 2 * fade
        glow = 0.085 * ray_fade * (0.45 * beams + 0.75 * halo * (0.90 + 0.10 * math.sin(phase))) * s["edge_vign"]
        ray_rgb = glow[..., None] * np.array(ns.get("RAY_COLOR", (255, 176, 104)), np.float32)
        small = pygame.surfarray.make_surface(np.clip(ray_rgb, 0, 255).astype(np.uint8)).convert(painter.canvas)
        pygame.transform.smoothscale(small, painter.size, painter.canvas)
    else:
        painter.canvas.fill((0, 0, 0))

    painter.canvas.blit(painter.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)

    # 11. Subtle twinkling golden dust motes floating in the dark space
    dust_fade = _smooth(0.8, 2.6, t)
    if dust_fade > 0.02:
        for idx, (x, y0, shade0, glow_idx) in enumerate(s["base_dust"]):
            y = (y0 - t * s["dust_speed"][idx]) % 1.0
            px = (x + 0.008 * math.sin(phase + idx)) * painter.size[0]
            py = y * painter.size[1]
            row, col = int(py // painter.cell_h), int(px // painter.cell_w)
            if not (0 <= row < mat_2d.shape[0] and 0 <= col < mat_2d.shape[1]) or mat_2d[row, col]:
                continue
            shine = (0.5 + 0.5 * math.sin(math.tau * (shade0 + t * 0.24))) ** 2 * math.sin(math.pi * y) * dust_fade
            alpha = int(190 * shine)
            if alpha <= 2:
                continue
            glyph = painter.dust_glyphs[min(len(painter.dust_glyphs) - 1, int(glow_idx * 3))]
            glyph.set_alpha(alpha)
            painter.canvas.blit(glyph, glyph.get_rect(center=(round(px), round(py))))

    return _normalize_rgb_frame(painter.canvas)


def _compose_painter_art_at(t_sec, show_glow=True):
    """
    Renders unchanged Painter/Scene Python objects at time t_sec (0..15s),
    supporting peony-style, 5-channel firework rose bouquet, 3-channel
    starlit rose bouquet, tulip lantern bouquet, and 3D sunlit tulip bouquet
    Painter scripts while suppressing _draw_hud text.
    """
    painter = _STATE["painter"]
    ns = _STATE["ns"]
    scene = painter.scene

    has_peony_parts = all(
        hasattr(scene, attr)
        for attr in ("back", "front", "skirt", "apron", "stems", "lower_stems",
                     "leaves", "fillers", "sprigs", "peonies", "_dust", "_petals",
                     "_paper", "_ribbon", "_sparkle")
    )

    has_firework_rose_parts = (not has_peony_parts) and all(
        hasattr(scene, attr)
        for attr in ("roses", "back", "front", "skirt", "stems", "lower_stems",
                     "leaves", "bow", "stamp", "halo", "_backdrop")
    )

    if has_firework_rose_parts:
        return _compose_rose_painter_art_at(t_sec, show_glow=show_glow)

    has_starlit_rose_parts = (not has_peony_parts) and all(
        hasattr(scene, attr)
        for attr in ("roses", "buds", "tails", "back", "front", "skirt", "stems",
                     "lower_stems", "leaves", "bow", "_sky", "_dapple", "_petals")
    )

    if has_starlit_rose_parts:
        return _compose_starlit_rose_art_at(t_sec, show_glow=show_glow)

    has_tulip_parts = (not has_peony_parts) and all(
        hasattr(scene, attr)
        for attr in ("tulips", "_gather", "_shade", "_ribbon", "_lean", "_sky", "_drift")
    )

    if has_tulip_parts:
        return _compose_tulip_art_at(t_sec, show_glow=show_glow)

    has_sunlit_tulip_parts = (not has_peony_parts) and (
        all(hasattr(scene, attr) for attr in ("bouquet", "petals", "_cells", "_nearest", "_shade", "_contact"))
        and hasattr(painter, "ray_map")
        and hasattr(painter, "dust_glyphs")
    )

    if has_sunlit_tulip_parts:
        return _compose_sunlit_tulip_art_at(t_sec, show_glow=show_glow)

    if not has_peony_parts:
        if _STATE["cached_final_art"] is None:
            surf = painter.draw()
            _STATE["cached_final_art"] = _normalize_rgb_frame(surf)
        return _STATE["cached_final_art"]

    knot = ns.get("KNOT", (243.0, 965.0))
    sheen_base = float(ns.get("SHEEN", 0.0))
    sheen = sheen_base + 0.35 * math.sin(t_sec * 0.85)
    glow_tint = float(ns.get("GLOW_TINT", 0.28)) if show_glow else 0.0
    bg_color = ns.get("BACKGROUND", (0, 0, 0))
    back_petals = ns.get("BACK_PETALS", ())
    front_petals = ns.get("FRONT_PETALS", ())
    sprigs_spec = ns.get("SPRIGS", ())
    sprig_tilts = ns.get("SPRIG_TILTS", ())
    leaves_spec = ns.get("LEAVES", ())
    leaf_tilts = ns.get("LEAF_TILTS", ())
    fillers_spec = ns.get("FILLERS", ())
    flowers_spec = ns.get("FLOWERS", ())
    bow_tilt = float(ns.get("BOW_TILT", 0.0))
    tails_spec = ns.get("TAILS", ())
    ribbon_wave = float(ns.get("RIBBON_WAVE", 0.0))

    # Build frame buffers identically to Scene.render()
    scene.image = np.zeros((scene.width * scene.height, 3), np.float32)
    scene.kind = np.zeros(scene.width * scene.height, np.uint8)

    # 0.0s -> 1.5s: Dust & soft floating back petals
    dust_fade = _smooth(0.0, 1.4, t_sec)
    if dust_fade > 0.01:
        scene._dust()
        if dust_fade < 0.99:
            scene.image *= np.float32(dust_fade)

    if back_petals and t_sec > 0.2:
        p_fade = _smooth(0.2, 2.2, t_sec)
        drift_y = (t_sec - 0.2) * 4.5
        shifted_back = [
            ((spot[0] + math.sin(t_sec * 0.6 + idx) * 6.0, spot[1] + drift_y * (0.4 + 0.1 * (idx % 3))),
             size, (pose[0] + t_sec * 0.08, pose[1] + t_sec * 0.05, pose[2]), light, fade * p_fade)
            for idx, (spot, size, pose, light, fade) in enumerate(back_petals)
        ]
        scene._petals(shifted_back)

    # 0.3s -> 2.4s: Back wrapping papers
    for i, paper in enumerate(scene.back):
        fade = _smooth(0.35 + i * 0.26, 1.45 + i * 0.26, t_sec)
        if fade > 0.01:
            scene.stamp(paper, knot, sheen=sheen - i, fade=fade)

    # 0.9s -> 2.6s: Skirt, lower stems, apron
    skirt_fade = _smooth(0.9, 2.0, t_sec)
    if skirt_fade > 0.01:
        scene.stamp(scene.skirt, knot, sheen=sheen, fade=skirt_fade)
    lstem_fade = _smooth(1.1, 2.1, t_sec)
    if lstem_fade > 0.01:
        scene.stamp(scene.lower_stems, knot, sheen=sheen, fade=lstem_fade)
    apron_fade = _smooth(1.3, 2.35, t_sec)
    if apron_fade > 0.01:
        scene.stamp(scene.apron, knot, sheen=sheen, fade=apron_fade)

    # 1.2s -> 3.0s: Sprigs, main stems, leaves
    n_sprigs = max(1, len(scene.sprigs))
    for i, (sprig, spec, tilt) in enumerate(zip(scene.sprigs, sprigs_spec, sprig_tilts)):
        st = 1.2 + (i / n_sprigs) * 1.1
        fade = _smooth(st, st + 0.65, t_sec)
        if fade > 0.01:
            scene.stamp(sprig, spec[0], tilt, sheen=sheen, fade=fade)

    stem_fade = _smooth(1.3, 2.25, t_sec)
    if stem_fade > 0.01:
        scene.stamp(scene.stems, knot, sheen=sheen, fade=stem_fade)

    n_leaves = max(1, len(scene.leaves))
    for i, (leaf, spec, tilt) in enumerate(zip(scene.leaves, leaves_spec, leaf_tilts)):
        st = 1.5 + (i / n_leaves) * 0.9
        fade = _smooth(st, st + 0.65, t_sec)
        if fade > 0.01:
            scene.stamp(leaf, spec[0], tilt, sheen=sheen, fade=fade)

    # 2.0s -> 4.2s: Baby's-breath / filler blossoms
    n_fill = max(1, len(scene.fillers))
    for i, (filler, (x, y, _, tilt)) in enumerate(zip(scene.fillers, fillers_spec)):
        st = 1.9 + (i / n_fill) * 1.6
        fade = _smooth(st, st + 0.55, t_sec)
        if fade > 0.01:
            scene.stamp(filler, (x, y), tilt, sheen=sheen, fade=fade)

    # 2.1s -> 5.2s: Peonies bloom one by one
    n_peonies = max(1, len(scene.peonies))
    for i, (peony, (x, y, *_, tilt)) in enumerate(zip(scene.peonies, flowers_spec)):
        st = 2.0 + i * 0.58
        fade = _smooth(st, st + 1.05, t_sec)
        if fade > 0.01:
            scene.stamp(peony, (x, y), tilt + (1.0 - fade) * 0.05, sheen=sheen, fade=fade)

    # 4.2s -> 6.0s: Front wrapping paper sheets
    for i, paper in enumerate(scene.front):
        fade = _smooth(4.15 + i * 0.35, 5.35 + i * 0.35, t_sec)
        if fade > 0.01:
            scene.stamp(paper, knot, sheen=sheen - i, fade=fade)

    # 4.9s -> 6.7s: Satin ribbon tails + bow with gentle breeze wave
    rib_fade = _smooth(4.9, 6.2, t_sec)
    if rib_fade > 0.01:
        for tail, (points, _, (first, second)) in zip(scene.tails, tails_spec):
            reach = 1.03 * points[-1][1]
            phase = t_sec * 0.9
            def wave(y, reach=reach, first=first, second=second, phase=phase):
                share = np.maximum(y, 0) / reach
                swing = np.sin(first + phase - 3.0 * share) + 0.35 * np.sin(second + phase * 1.3 - 6.0 * share)
                return ribbon_wave * share ** 1.4 * swing
            scene.stamp(tail, knot, bend=wave, sheen=sheen, fade=rib_fade)
        bow_fade = _smooth(5.3, 6.5, t_sec)
        if bow_fade > 0.01:
            scene.stamp(scene.bow, knot, bow_tilt, sheen=sheen, fade=bow_fade)

    # 5.6s+: Twinkling sparkles
    spark_fade = _smooth(5.6, 7.2, t_sec)
    if spark_fade > 0.01:
        saved_light = scene.sparkle_light
        twinkle = 0.72 + 0.28 * np.sin(t_sec * 2.4 + np.arange(len(saved_light)) * 1.7)
        try:
            scene.sparkle_light = saved_light * (spark_fade * twinkle)
            scene._sparkle()
        finally:
            scene.sparkle_light = saved_light

    # 6.0s+: Drifting front petals
    if front_petals and t_sec > 5.8:
        fp_fade = _smooth(5.8, 7.8, t_sec)
        drift_y = (t_sec - 5.8) * 6.5
        shifted_front = [
            ((spot[0] + math.sin(t_sec * 0.75 + idx * 1.3) * 8.0, spot[1] + drift_y * (0.3 + 0.08 * (idx % 4))),
             size, (pose[0] + t_sec * 0.1, pose[1] - t_sec * 0.06, pose[2]), light, fade * fp_fade)
            for idx, (spot, size, pose, light, fade) in enumerate(front_petals)
        ]
        scene._petals(shifted_front)

    # Run the EXACT unchanged Painter post-pipeline (_bloom -> _cells -> _characters -> atlas composite)
    return _finish_painter_surface(
        painter,
        scene.image.reshape(scene.height, scene.width, 3),
        scene.kind.reshape(scene.height, scene.width),
        bg_color,
        glow_tint,
        show_glow=show_glow,
    )

def _get_art_rgb(t_sec, show_glow=True):
    mode = _STATE["mode"]
    ns = _STATE["ns"]
    if mode == "art":
        return _normalize_rgb_frame(ns["art"](float(t_sec)))
    if mode == "render_frame":
        fps = int(ns.get("FPS", 30))
        return _normalize_rgb_frame(ns["render_frame"](int(round(t_sec * fps))))
    if mode == "frames":
        fps = max(1, int(ns.get("FPS", 30)))
        target_idx = max(0, int(round(float(t_sec) * fps)))
        cache = _STATE["frames_cache"]
        if target_idx in cache:
            return cache[target_idx]
        gen = _STATE["frames_gen"]
        cursor = int(_STATE["frames_cursor"])
        if gen is None or target_idx < cursor:
            gen = _reset_frames_generator()
            cursor = -1
        while cursor < target_idx and gen is not None and not _STATE["frames_exhausted"]:
            try:
                raw_frame = next(gen)
            except StopIteration:
                _STATE["frames_exhausted"] = True
                break
            cursor += 1
            rgb = _normalize_rgb_frame(raw_frame)
            _STATE["frames_cursor"] = cursor
            _STATE["frames_last_rgb"] = rgb
            cache[cursor] = rgb
            if len(cache) > 48:
                oldest = next(iter(cache))
                if oldest != cursor:
                    cache.pop(oldest, None)
        if target_idx in cache:
            return cache[target_idx]
        if _STATE["frames_last_rgb"] is not None:
            return _STATE["frames_last_rgb"]
        aw, ah = _STATE.get("art_size", (420, 560))
        return np.zeros((int(ah), int(aw), 3), dtype=np.uint8)
    return _compose_painter_art_at(float(t_sec), show_glow=show_glow)

def _get_ui_font(size, bold=False):
    cache = _STATE["header_font_cache"] if bold else _STATE["code_font_cache"]
    key = max(8, int(size))
    if key not in cache:
        if bold and os.path.exists(_FONT_UI_BOLD):
            path = _FONT_UI_BOLD
        elif os.path.exists(_FONT_UI_REGULAR):
            path = _FONT_UI_REGULAR
        elif bold and os.path.exists(_FONT_BOLD):
            path = _FONT_BOLD
        else:
            path = _FONT_REGULAR
        cache[key] = ImageFont.truetype(path, key)
    return cache[key]

def _compose_page_layout(art_rgb, t_sec, duration, out_w, out_h, username, show_code=True):
    """
    Composes the reference video page layout using cached canvas and code-panel
    layers. In frames mode with show_code=False, returns the exact raw RGB
    frame from the generator untouched (no added overlays or cropping).
    """
    out_w = int(out_w)
    out_h = int(out_h)
    if _STATE.get("mode") == "frames" and not show_code and not (username or "").strip():
        ah, aw = art_rgb.shape[:2]
        if aw == out_w and ah == out_h:
            return np.ascontiguousarray(art_rgb, dtype=np.uint8)
        return np.asarray(
            Image.fromarray(art_rgb, mode="RGB").resize((out_w, out_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    size_key = (out_w, out_h)
    canvas = _STATE["page_canvas"]
    if canvas is None or _STATE["page_canvas_size"] != size_key:
        canvas = Image.new("RGB", size_key, (0, 0, 0))
        _STATE["page_canvas"] = canvas
        _STATE["page_canvas_size"] = size_key
        _STATE["panel_cache_key"] = None
    else:
        canvas.paste((0, 0, 0), (0, 0, out_w, out_h))

    art_region_h = int(round(out_h * (0.65 if show_code else 1.0)))
    ah, aw = art_rgb.shape[:2]
    scale = min(out_w / max(1, aw), art_region_h / max(1, ah))
    tw = max(1, int(round(aw * scale)))
    th = max(1, int(round(ah * scale)))
    art_img = Image.fromarray(art_rgb, mode="RGB").resize((tw, th), Image.Resampling.BILINEAR)
    ox = (out_w - tw) // 2
    oy = max(0, (art_region_h - th) // 2)
    canvas.paste(art_img, (ox, oy))

    if not show_code:
        label = (username or "").strip()
        if label:
            sig_key = ("sig", out_w, out_h, label)
            if _STATE["panel_cache_key"] != sig_key:
                sig_h = max(24, round(out_h * 0.08))
                sig_img = Image.new("RGB", (out_w, sig_h), (0, 0, 0))
                s_draw = ImageDraw.Draw(sig_img)
                sig_font = _get_ui_font(max(11, round(out_w * 0.022)), bold=False)
                tw_s = int(sig_font.getlength(label))
                s_draw.text(((out_w - tw_s) // 2, max(0, sig_h - round(out_h * 0.055))), label,
                            font=sig_font, fill=(225, 225, 232))
                _STATE["panel_cache_key"] = sig_key
                _STATE["panel_cache_img"] = sig_img
            sig_img = _STATE["panel_cache_img"]
            canvas.paste(sig_img, (0, out_h - sig_img.height))
        return np.asarray(canvas, dtype=np.uint8)

    header_size = max(10, round(out_w * 0.021))
    header_text = (username or _STATE["ns"].get("USERNAME", "ahm3d.dev")).strip()
    header_y = art_region_h - round(header_size * 0.2)
    panel_top_y = max(0, header_y - 8)
    panel_h = max(1, out_h - panel_top_y)

    slice_lines = _STATE["anchor_slice"]
    total_chars = _STATE["anchor_total_chars"]
    progress = max(0.0, min(1.0, t_sec / max(0.1, duration * 0.96)))
    typed_chars = int(round(progress * total_chars)) if total_chars > 0 else 0
    blink_on = (int(t_sec * 2.5) % 2) == 0

    cache_key = ("code", out_w, out_h, header_text, typed_chars, blink_on)
    if _STATE["panel_cache_key"] != cache_key:
        panel_img = Image.new("RGB", (out_w, panel_h), (0, 0, 0))
        draw = ImageDraw.Draw(panel_img)
        pad_x = max(16, round(out_w * 0.036))

        header_font = _get_ui_font(header_size, bold=False)
        hy = header_y - panel_top_y
        draw.text((pad_x, hy), header_text, font=header_font, fill=(214, 216, 222))

        divider_y = hy + round(header_size * 1.7)
        draw.line([(pad_x, divider_y), (out_w - pad_x, divider_y)], fill=(46, 46, 52), width=1)

        if slice_lines:
            start_line = _STATE["anchor_start"]
            code_size = max(9, round(out_w * 0.0175))
            code_font = _get_ui_font(code_size, bold=False)
            line_h = max(12, round(code_size * 1.48))
            code_top = divider_y + max(8, round(code_size * 0.9))
            code_bottom = panel_h - max(18, round(out_h * 0.025))
            max_visible = max(6, (code_bottom - code_top) // line_h)

            rendered_lines = []
            rem = typed_chars
            for idx, text in enumerate(slice_lines):
                if rem <= 0 and idx > 0:
                    break
                line_no = start_line + idx + 1
                if rem >= len(text) + 1:
                    rendered_lines.append((line_no, text, False))
                    rem -= len(text) + 1
                else:
                    rendered_lines.append((line_no, text[:max(0, rem)], True))
                    rem = 0
                    break

            if not rendered_lines:
                rendered_lines = [(start_line + 1, "", True)]

            visible = rendered_lines[-max_visible:]
            num_w = max(26, round(code_size * 2.9))
            code_x = pad_x + num_w + max(8, round(code_size * 0.8))
            max_chars_per_line = max(20, int((out_w - code_x - pad_x) / max(1.0, code_font.getlength("0"))))

            for row_i, (line_no, text, is_cursor_line) in enumerate(visible):
                y = code_top + row_i * line_h
                if y + line_h > panel_h:
                    break
                shown = text[:max_chars_per_line]
                draw.text((pad_x, y), f"{line_no:>3}", font=code_font, fill=(92, 94, 102))
                draw.text((code_x, y), shown, font=code_font, fill=(214, 216, 222))
                if is_cursor_line and blink_on:
                    cx = code_x + int(code_font.getlength(shown)) + 1
                    cw = max(5, round(code_size * 0.56))
                    ch = max(9, round(code_size * 1.08))
                    if cx + cw < out_w - pad_x:
                        draw.rectangle([cx, y + 1, cx + cw, y + ch], fill=(240, 240, 245))

        _STATE["panel_cache_key"] = cache_key
        _STATE["panel_cache_img"] = panel_img

    canvas.paste(_STATE["panel_cache_img"], (0, panel_top_y))
    return np.asarray(canvas, dtype=np.uint8)

def _render_frame_rgba(t_sec, duration, out_w, out_h, username, show_code=True, show_glow=True):
    art_rgb = _get_art_rgb(t_sec, show_glow=show_glow)
    composed = _compose_page_layout(
        art_rgb,
        float(t_sec),
        float(duration),
        int(out_w),
        int(out_h),
        username,
        show_code=bool(show_code),
    )
    shape4 = (composed.shape[0], composed.shape[1], 4)
    rgba = _STATE.get("rgba_buf")
    if rgba is None or rgba.shape != shape4:
        rgba = np.empty(shape4, dtype=np.uint8)
        rgba[:, :, 3] = 255
        _STATE["rgba_buf"] = rgba
    rgba[:, :, :3] = composed
    return rgba.tobytes()
`;

let workerBootMs = null;
let workerCacheStatus = 'unknown';
const workerLoadedPackages = new Set(['numpy', 'pillow']);
let currentWorkerStage = 'idle';

async function ensurePyodide() {
  if (pyodide) return pyodide;
  if (initPromise) return initPromise;

  const bootStart = performance.now();
  initPromise = (async () => {
    let isWarmCache = false;
    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(PYODIDE_CACHE_NAME);
        const keys = await cache.keys();
        isWarmCache = keys.some((req) => req.url.includes('numpy') || req.url.includes('pyodide.asm.wasm'));
      } catch {
        isWarmCache = false;
      }
    }
    workerCacheStatus = isWarmCache ? 'warm' : 'cold';

    currentWorkerStage = 'loading-runtime';
    postProgress(
      'loading-runtime',
      isWarmCache
        ? 'جارٍ تشغيل بيئة بايثون من ذاكرة المتصفح…'
        : 'جارٍ تشغيل بيئة بايثون وتحميل المكتبات (للمرة الأولى)…',
      15
    );

    // Start fetching fonts immediately in parallel with Pyodide runtime + wheel startup
    const fontsPromise = Promise.all([
      _cachedFetch(FONT_REGULAR_PATH, { cache: 'force-cache' }).then((r) =>
        r.ok ? r.arrayBuffer().then((b) => new Uint8Array(b)) : null
      ),
      _cachedFetch(FONT_BOLD_PATH, { cache: 'force-cache' }).then((r) =>
        r.ok ? r.arrayBuffer().then((b) => new Uint8Array(b)) : null
      ),
      _cachedFetch(FONT_UI_REGULAR_PATH, { cache: 'force-cache' }).then((r) =>
        r.ok ? r.arrayBuffer().then((b) => new Uint8Array(b)) : null
      ),
      _cachedFetch(FONT_UI_BOLD_PATH, { cache: 'force-cache' }).then((r) =>
        r.ok ? r.arrayBuffer().then((b) => new Uint8Array(b)) : null
      ),
    ]);

    importScripts(`${PYODIDE_INDEX_URL}pyodide.js`);
    currentWorkerStage = 'loading-packages';
    postProgress(
      'loading-packages',
      isWarmCache
        ? 'جارٍ تفعيل مكتبتَي numpy و pillow من الذاكرة المحلية…'
        : 'جارٍ تحميل مكتبتَي numpy و pillow (للمرة الأولى فقط)…',
      40
    );
    const [py, fontBuffers] = await Promise.all([
      self.loadPyodide({
        indexURL: PYODIDE_INDEX_URL,
        packages: ['numpy', 'pillow', 'micropip'],
      }),
      fontsPromise,
    ]);
    workerLoadedPackages.add('micropip');

    // Minimal headless DOM/canvas shim so Pyodide's pygame-ce (Emscripten SDL2 driver)
    // can initialize display.set_mode((1, 1), pygame.HIDDEN) inside a Web Worker.
    try {
      const makeHeadlessCanvas = () => {
        const c =
          typeof OffscreenCanvas !== 'undefined'
            ? new OffscreenCanvas(1, 1)
            : { width: 1, height: 1, getContext: () => null };
        c.style = { cursor: '', width: '1px', height: '1px', setProperty() {}, removeProperty() {} };
        c.addEventListener = () => {};
        c.removeEventListener = () => {};
        c.setAttribute = () => {};
        c.getAttribute = () => null;
        c.focus = () => {};
        c.blur = () => {};
        c.getBoundingClientRect = () => ({ left: 0, top: 0, right: 1, bottom: 1, width: 1, height: 1, x: 0, y: 0 });
        return c;
      };
      if (typeof self.screen === 'undefined') {
        self.screen = {
          width: 720,
          height: 1280,
          availWidth: 720,
          availHeight: 1280,
          colorDepth: 24,
          pixelDepth: 24,
        };
      }
      if (typeof self.window === 'undefined') {
        self.window = self;
      }
      if (typeof self.devicePixelRatio === 'undefined') {
        self.devicePixelRatio = 1;
      }
      if (typeof self.matchMedia === 'undefined') {
        self.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
      }
      const headlessCanvas = makeHeadlessCanvas();
      if (py && py._module && !py._module.canvas) {
        py._module.canvas = headlessCanvas;
      }
      if (typeof self.document === 'undefined') {
        self.document = {
          createElement: makeHeadlessCanvas,
          getElementById: () => headlessCanvas,
          querySelector: () => headlessCanvas,
          querySelectorAll: () => [headlessCanvas],
          addEventListener: () => {},
          removeEventListener: () => {},
          hidden: false,
          visibilityState: 'visible',
          pointerLockElement: null,
          fullscreenElement: null,
          activeElement: headlessCanvas,
          body: { appendChild: () => {}, removeChild: () => {}, style: {} },
          documentElement: { style: {} },
        };
      }
    } catch {
      // non-fatal
    }

    currentWorkerStage = 'loading-packages';
    postProgress('loading-packages', 'جارٍ تثبيت numpy و pygame-ce و imageio…', 56);
    // Install real pygame-ce (Pyodide package first, micropip fallback)
    try {
      await py.loadPackage(['pygame-ce']);
      workerLoadedPackages.add('pygame-ce');
    } catch {
      try {
        const micropip = py.pyimport('micropip');
        await micropip.install(['pygame-ce']);
        micropip.destroy?.();
        workerLoadedPackages.add('pygame-ce');
      } catch {
        // Fallback shim remains available if pygame-ce cannot be downloaded
      }
    }
    // Ensure imageio is always installed (Pyodide package first, micropip fallback, shim offline)
    let imageioReady = false;
    try {
      await py.loadPackage(['imageio']);
      workerLoadedPackages.add('imageio');
      imageioReady = true;
    } catch {
      try {
        const micropip = py.pyimport('micropip');
        await micropip.install(['imageio']);
        micropip.destroy?.();
        workerLoadedPackages.add('imageio');
        imageioReady = true;
      } catch {
        imageioReady = false;
      }
    }

    currentWorkerStage = 'loading-fonts';
    postProgress('loading-fonts', 'جارٍ تثبيت الخطوط وحفظ tulip.py داخل بيئة بايثون…', 68);
    try {
      py.FS.mkdir('/fonts');
    } catch {
      // directory may already exist
    }
    const [regBuf, boldBuf, uiRegBuf, uiBoldBuf] = fontBuffers;
    if (!regBuf) {
      throw new Error('تعذّر تحميل ملف الخط الأساسي');
    }
    py.FS.writeFile('/fonts/DejaVuSansMono.ttf', regBuf);
    if (boldBuf) py.FS.writeFile('/fonts/DejaVuSansMono-Bold.ttf', boldBuf);
    if (uiRegBuf) py.FS.writeFile('/fonts/JetBrainsMono-Regular.ttf', uiRegBuf);
    if (uiBoldBuf) py.FS.writeFile('/fonts/JetBrainsMono-Bold.ttf', uiBoldBuf);

    try {
      py.FS.mkdir('/workspace');
    } catch {
      // directory may already exist
    }
    // Save user's tulip bouquet script permanently as /workspace/tulip.py
    try {
      const tulipRes = await _origFetch(DEFAULT_TULIP_MODULE_PATH, { cache: 'no-cache' });
      if (tulipRes && tulipRes.ok) {
        const tulipCode = await tulipRes.text();
        py.FS.writeFile('/workspace/tulip.py', tulipCode);
        workerHelperModules.set('tulip.py', tulipCode.length);
      }
    } catch {
      // non-fatal; user can still upload tulip.py manually
    }

    currentWorkerStage = 'bootstrapping';
    postProgress('bootstrapping', 'جارٍ تهيئة محرّك الرسوم (SDL_VIDEODRIVER=dummy)…', 80);
    await py.runPythonAsync(PYTHON_BOOTSTRAP);
    if (!imageioReady) {
      await py.runPythonAsync('_install_imageio_fallback_shim()');
      workerLoadedPackages.add('imageio (shim)');
    }
    if (!workerLoadedPackages.has('pygame-ce')) {
      workerLoadedPackages.add('pygame (SDL=dummy)');
    }
    py._renderFrameFn = py.globals.get('_render_frame_rgba');

    workerBootMs = Math.round(performance.now() - bootStart);
    pyodide = py;
    currentWorkerStage = 'ready';
    return py;
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    currentWorkerStage = 'error';
    throw err;
  }
}

async function autoLoadMissingPackages(py, code) {
  const autoInstalled = [];
  const missing = [];
  if (typeof py.loadPackagesFromImports !== 'function') {
    return { autoInstalled, missing };
  }

  try {
    const imports = Array.from(
      new Set(
        (code.match(/^\s*(?:import|from)\s+([a-zA-Z_][a-zA-Z0-9_]*)/gm) || [])
          .map((line) => line.replace(/^\s*(?:import|from)\s+/, '').trim())
      )
    );
    const needsImageio = imports.includes('imageio');

    const STOP_WORDS = new Set([
      'from', 'to', 'for', 'the', 'in', 'on', 'at', 'with', 'via', 'and', 'or',
      'package', 'packages', 'import', 'imports', 'all', 'already', 'loaded', 'loading', 'no', 'new',
    ]);
    await py.loadPackagesFromImports(code, {
      messageCallback: (msg) => {
        const text = String(msg || '');
        const pkgMatch = text.match(/^(?:Loaded|Loading)\s+([a-zA-Z0-9_.,\s-]+?)(?:\s+(?:from|in|already)\b|\s*$)/i);
        if (pkgMatch) {
          const names = pkgMatch[1]
            .split(/[,\s]+/)
            .map((s) => s.trim().replace(/[.:]+$/g, ''))
            .filter((s) => /^[a-zA-Z][a-zA-Z0-9_-]*$/.test(s) && !STOP_WORDS.has(s.toLowerCase()));
          if (names.length > 0 && /^Loading\b/i.test(text)) {
            currentWorkerStage = 'loading-packages';
            postProgress('loading-packages', `جارٍ تثبيت مكتبة مطلوبة: ${names.join(', ')}`, 82);
          }
          names.forEach((pkg) => {
            workerLoadedPackages.add(pkg);
            if (pkg !== 'numpy' && pkg !== 'pillow' && !autoInstalled.includes(pkg)) {
              autoInstalled.push(pkg);
            }
          });
        }
      },
      errorCallback: (msg) => {
        const text = String(msg || '').trim();
        if (text && !missing.includes(text)) {
          missing.push(text);
        }
      },
    });

    if (needsImageio) {
      const hasImageio = await py.runPythonAsync(`
try:
    import imageio.v2
    True
except Exception:
    False
`);
      if (!hasImageio) {
        const shimmed = await py.runPythonAsync('_install_imageio_fallback_shim()');
        if (shimmed) {
          autoInstalled.push('imageio (shim)');
        }
      }
    }
  } catch (err) {
    const text = err instanceof Error ? err.message : String(err);
    missing.push(text);
    // If imageio specifically failed to load offline/from CDN, provide lightweight fallback shim
    if (/\bimageio\b/.test(code)) {
      try {
        const shimmed = await py.runPythonAsync('_install_imageio_fallback_shim()');
        if (shimmed) {
          autoInstalled.push('imageio (shim)');
        }
      } catch {
        // leave error to surface naturally if exec fails
      }
    }
  }

  return { autoInstalled, missing };
}

async function loadScript(code, filename, artWidth, artHeight) {
  const py = await ensurePyodide();
  const key = `${filename}:${artWidth}x${artHeight}:${code.length}:${code.slice(0, 64)}:${code.slice(-64)}`;
  if (activeScriptKey === key) {
    return {
      skipped: true,
      bootMs: workerBootMs,
      cacheStatus: workerCacheStatus,
      loadedPackages: Array.from(workerLoadedPackages),
      pyodideVersion: PYODIDE_VERSION,
      artWidth,
      artHeight,
    };
  }

  const initStart = performance.now();
  currentWorkerStage = 'loading-packages';
  const pkgInfo = await autoLoadMissingPackages(py, code);

  currentWorkerStage = 'building-scene';
  postProgress('building-scene', 'جارٍ تجهيز عناصر مشهد بايثون (التشغيل الأول قد يستغرق لحظات)…', 88);
  const lowerName = String(filename || '').toLowerCase();
  if (lowerName === 'tulip.py' || lowerName === 'tulip_bouquet_5d17f71e.py') {
    try {
      py.FS.mkdir('/workspace');
    } catch {
      // exists
    }
    py.FS.writeFile('/workspace/tulip.py', code);
    workerHelperModules.set('tulip.py', code.length);
    await py.runPythonAsync(`
import sys, importlib
sys.modules.pop("tulip", None)
importlib.invalidate_caches()
`);
  }
  py.globals.set('_TMP_CODE', code);
  py.globals.set('_TMP_FILE', filename || 'template.py');
  py.globals.set('_TMP_W', artWidth);
  py.globals.set('_TMP_H', artHeight);
  const infoProxy = await py.runPythonAsync('_load_template(_TMP_CODE, _TMP_FILE, _TMP_W, _TMP_H)');
  const info = infoProxy.toJs ? Object.fromEntries(infoProxy.toJs()) : { mode: 'painter', username: '' };
  if (infoProxy && typeof infoProxy.destroy === 'function') {
    infoProxy.destroy();
  }
  const initMs = Math.round(performance.now() - initStart);
  activeScriptKey = key;
  currentWorkerStage = 'ready';
  postProgress('ready', 'مشهد بايثون جاهز', 100);
  return {
    ...info,
    initMs,
    bootMs: workerBootMs,
    cacheStatus: workerCacheStatus,
    pyodideVersion: PYODIDE_VERSION,
    loadedPackages: Array.from(workerLoadedPackages),
    autoInstalledPackages: pkgInfo.autoInstalled,
    missingPackages: pkgInfo.missing,
    artWidth,
    artHeight,
  };
}

const workerHelperModules = new Map();

async function registerHelperModule(filename, code) {
  const py = await ensurePyodide();
  const cleanName = String(filename || '')
    .trim()
    .replace(/^.*[\\/]/, '')
    .replace(/[^a-zA-Z0-9_.-]/g, '_');
  if (!cleanName || !cleanName.endsWith('.py')) {
    throw new Error('يجب أن ينتهي اسم الملف المرافق بـ .py');
  }
  try {
    py.FS.mkdir('/workspace');
  } catch {
    // directory may already exist
  }
  py.FS.writeFile(`/workspace/${cleanName}`, String(code || ''));
  workerHelperModules.set(cleanName, String(code || '').length);
  const modName = cleanName.replace(/\.py$/i, '');
  py.globals.set('_TMP_MOD_NAME', modName);
  await py.runPythonAsync(`
import sys, importlib
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")
sys.modules.pop(_TMP_MOD_NAME, None)
importlib.invalidate_caches()
`);
  activeScriptKey = null;
  return {
    filename: cleanName,
    moduleName: modName,
    helperModules: Array.from(workerHelperModules.keys()),
  };
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const { id, type } = msg;

  try {
    if (type === 'preload') {
      await ensurePyodide();
      self.postMessage({
        type: 'preloaded',
        id,
        diagnostics: {
          pyodideVersion: PYODIDE_VERSION,
          bootMs: workerBootMs,
          cacheStatus: workerCacheStatus,
          loadedPackages: Array.from(workerLoadedPackages),
        },
      });
      return;
    }

    if (type === 'register-module') {
      const info = await registerHelperModule(msg.filename, msg.code);
      self.postMessage({ type: 'module-registered', id, info });
      return;
    }

    if (type === 'init-script') {
      const info = await loadScript(
        msg.code,
        msg.filename || 'peony_bouquet.py',
        msg.artWidth || 420,
        msg.artHeight || 560
      );
      self.postMessage({
        type: 'script-ready',
        id,
        info: { ...info, helperModules: Array.from(workerHelperModules.keys()) },
      });
      return;
    }

    if (type === 'render-frame') {
      const py = await ensurePyodide();
      if (msg.code) {
        await loadScript(
          msg.code,
          msg.filename || 'peony_bouquet.py',
          msg.artWidth || 420,
          msg.artHeight || 560
        );
      }

      const renderStart = performance.now();
      const outW = Math.max(2, Math.round(msg.width || 720));
      const outH = Math.max(2, Math.round(msg.height || 1280));
      const bytesProxy = py._renderFrameFn(
        Number(msg.t || 0),
        Number(msg.duration || 15),
        outW,
        outH,
        String(msg.username || ''),
        msg.showCode !== false,
        msg.showGlow !== false
      );
      const u8 = bytesProxy.toJs({ create_pyproxies: false });
      bytesProxy.destroy();
      const renderMs = Math.round(performance.now() - renderStart);

      // Transfer directly when standalone ArrayBuffer; otherwise copy once into transferable buffer
      const isWasmHeap = Boolean(py._module && py._module.HEAPU8 && u8.buffer === py._module.HEAPU8.buffer);
      let outBuf;
      if (!isWasmHeap && u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength) {
        outBuf = u8.buffer;
      } else {
        const copy = new Uint8Array(u8.byteLength);
        copy.set(u8);
        outBuf = copy.buffer;
      }
      self.postMessage(
        { type: 'frame', id, t: msg.t, width: outW, height: outH, renderMs, rgba: outBuf },
        [outBuf]
      );
      return;
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      id,
      error: err instanceof Error ? err.message : String(err),
      stage: currentWorkerStage,
      filename: msg.filename || null,
    });
  }
};
