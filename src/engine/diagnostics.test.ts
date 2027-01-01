import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  analyzeFrameHealth,
  computeOptimalArtDimensions,
  detectPainterLayoutHint,
  diagnosePythonError,
  extractScriptImports,
  normalizeMonotonicTimestampUs,
} from './diagnostics.ts';

test('extractScriptImports ignores stdlib and comments and deduplicates modules', () => {
  const code = `
# import fake_comment_pkg
import math
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import numpy
import os, sys, random
`;
  const imports = extractScriptImports(code);
  assert.deepEqual(imports, ['numpy', 'imageio', 'PIL', 'scipy']);
});

test('computeOptimalArtDimensions upscales sunlit_tulip_bouquet-style 1080x1920 scripts with max(8, ...) clamp', () => {
  const sunlitCode = `
WIDTH, HEIGHT = 1080, 1920
CHAR_SIZE = 9
class Bouquet:
    pass
class Painter:
    def __init__(self, width, height):
        self.k = width / WIDTH
        size = max(8, round(CHAR_SIZE * self.k))
        self.ray_map = ()
        self.dust_glyphs = []
`;
  const dims = computeOptimalArtDimensions(sunlitCode, 420, 560);
  assert.equal(dims.artWidth, 720);
  assert.equal(dims.artHeight, 1280);
  assert.equal(dims.nativeWidth, 1080);
  assert.equal(dims.nativeHeight, 1920);

  const regularCode = `
WIDTH, HEIGHT = 486, 1080
def art(t):
    return None
`;
  const regDims = computeOptimalArtDimensions(regularCode, 420, 560);
  assert.equal(regDims.artWidth, 420);
  assert.equal(regDims.artHeight, 560);
});

test('detectPainterLayoutHint classifies all known Python script structures', () => {
  assert.equal(detectPainterLayoutHint('def art(t):\n    pass'), 'art-fn');
  assert.equal(detectPainterLayoutHint('def frames():\n    yield None'), 'frames-gen');
  assert.equal(detectPainterLayoutHint('def render_frame(frame):\n    pass'), 'render-frame-fn');
  assert.equal(
    detectPainterLayoutHint('class Painter:\n  pass\nclass Bouquet:\n  pass\nself.ray_map = 1\nself.dust_glyphs = []'),
    'sunlit-tulip'
  );
  assert.equal(
    detectPainterLayoutHint('class Painter:\n  def _lean(self): pass\n  def _drift(self): pass'),
    'tulip-lantern'
  );
  assert.equal(
    detectPainterLayoutHint('class Painter:\n  def _dapple(self): pass\n  self.buds = []'),
    'starlit-rose'
  );
  assert.equal(
    detectPainterLayoutHint('class Painter:\n  def _backdrop(self): pass\n  self.halo = []'),
    'firework-rose'
  );
  assert.equal(
    detectPainterLayoutHint('class Painter:\n  self.peonies = []\n  self.fillers = []'),
    'peony'
  );
});

test('diagnosePythonError identifies missing module, broadcast error, syntax, and int64 cast', () => {
  const modErr = diagnosePythonError(
    `Traceback (most recent call last):\n  File "bouquet_animation.py", line 13, in <module>\nModuleNotFoundError: No module named 'imageio'`
  );
  assert.equal(modErr.category, 'module_missing');
  assert.equal(modErr.missingModule, 'imageio');
  assert.equal(modErr.isLocalModule, false);
  assert.equal(modErr.line, 13);
  assert.equal(modErr.filename, 'bouquet_animation.py');

  const localModErr = diagnosePythonError(
    `Traceback (most recent call last):\n  File "custom_script.py", line 6, in <module>\nModuleNotFoundError: No module named 'rose'`
  );
  assert.equal(localModErr.category, 'module_missing');
  assert.equal(localModErr.missingModule, 'rose');
  assert.equal(localModErr.isLocalModule, true);
  assert.match(localModErr.title, /rose\.py/);
  assert.equal(localModErr.line, 6);

  const shapeErr = diagnosePythonError(
    `Traceback (most recent call last):\n  File "snowy_village.py", line 149, in build_snow_cottage\nValueError: operands could not be broadcast together with shapes (68,76,3) (68,76)`
  );
  assert.equal(shapeErr.category, 'shape_broadcast');
  assert.equal(shapeErr.line, 149);
  assert.match(shapeErr.cause, /\(68,76,3\)/);

  const synErr = diagnosePythonError(`  File "demo.py", line 42\nSyntaxError: invalid syntax`);
  assert.equal(synErr.category, 'syntax');
  assert.equal(synErr.line, 42);

  const int64Err = diagnosePythonError(
    `File "x.py", line 9\nTypeError: Cannot cast array data from dtype('int64') to dtype('int32')`
  );
  assert.equal(int64Err.category, 'type_error');
  assert.match(int64Err.title, /int64/);

  const codecErr = diagnosePythonError('NO_WEBCODECS_H264');
  assert.equal(codecErr.category, 'video_codec');
});

test('analyzeFrameHealth distinguishes empty, blank, dark, and healthy frames', () => {
  assert.equal(analyzeFrameHealth(new Uint8Array(0), 0, 0).status, 'empty');

  const black = new Uint8Array(40 * 40 * 4);
  for (let i = 3; i < black.length; i += 4) black[i] = 255;
  const blackHealth = analyzeFrameHealth(black, 40, 40, true);
  assert.equal(blackHealth.status, 'blank');
  assert.equal(blackHealth.isAllBlack, true);

  const dim = new Uint8Array(40 * 40 * 4);
  for (let i = 0; i < dim.length; i += 4) {
    dim[i] = 20;
    dim[i + 1] = 20;
    dim[i + 2] = 20;
    dim[i + 3] = 255;
  }
  // Only 1 pixel lit in art region => dark
  const single = new Uint8Array(40 * 40 * 4);
  for (let i = 3; i < single.length; i += 4) single[i] = 255;
  for (let y = 0; y < 2; y++) {
    for (let x = 0; x < 4; x++) {
      const idx = (y * 40 + x) * 4;
      single[idx] = 200;
      single[idx + 1] = 100;
      single[idx + 2] = 120;
    }
  }
  assert.equal(analyzeFrameHealth(single, 40, 40, true).status, 'dark');

  const bright = new Uint8Array(40 * 40 * 4);
  for (let i = 0; i < bright.length; i += 4) {
    bright[i] = 180;
    bright[i + 1] = 90;
    bright[i + 2] = 120;
    bright[i + 3] = 255;
  }
  const okHealth = analyzeFrameHealth(bright, 40, 40, true);
  assert.equal(okHealth.status, 'ok');
  assert.ok(okHealth.nonBlackRatio > 0.9);
});

test('normalizeMonotonicTimestampUs enforces strict monotonicity and respects B-frame fallback', () => {
  // Normal zero-B-frame stream uses real chunk timestamp
  assert.equal(normalizeMonotonicTimestampUs(33333, 40000, 0, false), 33333);
  // Out-of-order chunk gets clamped strictly above previous timestamp
  assert.equal(normalizeMonotonicTimestampUs(20000, 20000, 33333, false), 33334);
  // B-frame profile uses deterministic CFR fallback timestamp
  assert.equal(normalizeMonotonicTimestampUs(99999, 66667, 33333, true), 66667);
  // First chunk clamps negatives to 0
  assert.equal(normalizeMonotonicTimestampUs(-500, 0, null, false), 0);
});
