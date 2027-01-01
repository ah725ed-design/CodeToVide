export type DiagnosticSeverity = 'info' | 'warning' | 'error';

export type DiagnosticCategory =
  | 'module_missing'
  | 'shape_broadcast'
  | 'syntax'
  | 'name_error'
  | 'type_error'
  | 'memory'
  | 'runtime_python'
  | 'worker'
  | 'video_codec'
  | 'video_playback'
  | 'cache'
  | 'unknown';

export interface StructuredErrorDiagnosis {
  category: DiagnosticCategory;
  title: string;
  cause: string;
  suggestion: string;
  line: number | null;
  filename: string | null;
  missingModule: string | null;
  isLocalModule?: boolean;
  raw: string;
}

export interface FrameHealthMetrics {
  nonBlackRatio: number;
  avgLuminance: number;
  artCoverage: number;
  isAllBlack: boolean;
  status: 'ok' | 'dark' | 'blank' | 'empty';
}

export interface OptimalArtDimensions {
  artWidth: number;
  artHeight: number;
  nativeWidth: number | null;
  nativeHeight: number | null;
  reason: string;
}

export interface DiagnosticEvent {
  id: number;
  ts: number;
  severity: DiagnosticSeverity;
  source: 'pyodide' | 'render' | 'video' | 'export' | 'cache' | 'ui';
  message: string;
  detail?: string;
}

export interface DiagnosticsSnapshot {
  pyodide: {
    version: string;
    stage: string;
    bootMs: number | null;
    initMs: number | null;
    cacheStatus: 'unknown' | 'warm' | 'cold';
    loadedPackages: string[];
    autoInstalledPackages: string[];
    missingPackages: string[];
  };
  script: {
    filename: string;
    executionMode: string;
    painterLayout: string;
    scriptLines: number;
    artWidth: number;
    artHeight: number;
    artReason: string;
    charSizeUsed: number | null;
    detectedImports: string[];
  };
  render: {
    currentTime: number;
    lastRenderMs: number | null;
    avgRenderMs: number | null;
    effectiveFps: number | null;
    framesRendered: number;
    cacheHits: number;
    cacheMisses: number;
    droppedFrames: number;
    frameHealth: FrameHealthMetrics | null;
    lastError: StructuredErrorDiagnosis | null;
  };
  video: {
    webCodecsSupported: boolean;
    mediaRecorderSupported: boolean;
    selectedCodec: string | null;
    hardwareAcceleration: string | null;
    latencyMode: string | null;
    exportBackend: 'webcodecs' | 'mediarecorder' | 'none';
    fallbackReason: string | null;
    lastBlobBytes: number | null;
    lastExportError: string | null;
    readyState: number | null;
    videoWidth: number | null;
    videoHeight: number | null;
    duration: number | null;
    paused: boolean | null;
    errorCode: number | null;
    errorMessage: string | null;
  };
  events: DiagnosticEvent[];
}

const KNOWN_STDLIB = new Set([
  '__future__',
  'abc',
  'argparse',
  'array',
  'ast',
  'asyncio',
  'base64',
  'bisect',
  'collections',
  'colorsys',
  'contextlib',
  'copy',
  'csv',
  'dataclasses',
  'datetime',
  'decimal',
  'enum',
  'fractions',
  'functools',
  'gc',
  'glob',
  'hashlib',
  'heapq',
  'io',
  'itertools',
  'json',
  'logging',
  'math',
  'numbers',
  'operator',
  'os',
  'pathlib',
  'pickle',
  'platform',
  'random',
  're',
  'shutil',
  'statistics',
  'string',
  'struct',
  'sys',
  'tempfile',
  'textwrap',
  'time',
  'traceback',
  'types',
  'typing',
  'unicodedata',
  'urllib',
  'uuid',
  'warnings',
  'zlib',
]);

/**
 * Extracts unique top-level non-stdlib Python imports from source code
 * (ignoring comments and triple-quoted strings crudely where possible).
 */
export function extractScriptImports(code: string): string[] {
  const seen = new Set<string>();
  const lines = code.replace(/\r\n/g, '\n').split('\n');
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const importMatch = line.match(/^import\s+(.+)$/);
    if (importMatch) {
      const parts = importMatch[1].split('#')[0].split(',');
      for (const part of parts) {
        const mod = part.trim().split(/\s+as\s+/)[0]?.split('.')[0]?.trim();
        if (mod && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(mod) && !KNOWN_STDLIB.has(mod)) {
          seen.add(mod);
        }
      }
      continue;
    }
    const fromMatch = line.match(/^from\s+([a-zA-Z_][a-zA-Z0-9_.]*)\s+import\s+/);
    if (fromMatch) {
      const mod = fromMatch[1].split('.')[0]?.trim();
      if (mod && !KNOWN_STDLIB.has(mod)) {
        seen.add(mod);
      }
    }
  }
  return Array.from(seen);
}

/**
 * Detects known Painter / Scene animation structures inside a Python script.
 */
export function detectPainterLayoutHint(code: string): string {
  if (/def\s+art\s*\(/.test(code)) return 'art-fn';
  if (/def\s+frames\s*\(/.test(code)) return 'frames-gen';
  if (/def\s+render_frame\s*\(/.test(code)) return 'render-frame-fn';
  if (!/class\s+Painter\b/.test(code)) return 'unknown';
  if (/self\.ray_map/.test(code) && /self\.dust_glyphs/.test(code) && /class\s+Bouquet\b/.test(code)) {
    return 'sunlit-tulip';
  }
  if (/def\s+_lean\s*\(/.test(code) && /def\s+_drift\s*\(/.test(code)) {
    return 'tulip-lantern';
  }
  if (/def\s+_dapple\s*\(/.test(code) && /self\.buds/.test(code)) {
    return 'starlit-rose';
  }
  if (/def\s+_backdrop\s*\(/.test(code) && /self\.halo/.test(code)) {
    return 'firework-rose';
  }
  if (/self\.peonies/.test(code) && /self\.fillers/.test(code)) {
    return 'peony';
  }
  return 'painter-generic';
}

function toEvenDim(n: number): number {
  const v = Math.max(2, Math.round(n));
  return v % 2 === 0 ? v : v - 1;
}

/**
 * Computes crisp art-buffer dimensions tailored to the Python script's native
 * geometry and font-size clamp rules so scripts like sunlit_tulip_bouquet.py
 * (WIDTH=1080, HEIGHT=1920, max(8, round(CHAR_SIZE * k))) do not turn into
 * coarse blocky mosaics at 420x560.
 */
export function computeOptimalArtDimensions(
  code: string,
  fallbackW = 420,
  fallbackH = 560
): OptimalArtDimensions {
  const pairMatch = code.match(/^\s*(?:WIDTH|W)\s*,\s*(?:HEIGHT|H)\s*=\s*(\d+)\s*,\s*(\d+)/m);
  const wMatch = pairMatch ? null : code.match(/^\s*WIDTH\s*=\s*(\d+)/m);
  const hMatch = pairMatch ? null : code.match(/^\s*HEIGHT\s*=\s*(\d+)/m);

  const nativeWidth = pairMatch
    ? Number(pairMatch[1])
    : wMatch
      ? Number(wMatch[1])
      : null;
  const nativeHeight = pairMatch
    ? Number(pairMatch[2])
    : hMatch
      ? Number(hMatch[1])
      : null;

  const hasLargeFontClamp = /max\(\s*8\s*,\s*round\(\s*CHAR_SIZE\s*\*\s*self\.k\s*\)\s*\)/.test(code);
  const isSunlitTulip =
    hasLargeFontClamp &&
    /self\.ray_map/.test(code) &&
    /class\s+Bouquet\b/.test(code);

  if (
    isSunlitTulip ||
    (hasLargeFontClamp && nativeWidth !== null && nativeHeight !== null && nativeWidth >= 900)
  ) {
    const nw = nativeWidth && nativeWidth > 0 ? nativeWidth : 1080;
    const nh = nativeHeight && nativeHeight > 0 ? nativeHeight : 1920;
    const targetW = 720;
    const targetH = toEvenDim((targetW * nh) / nw);
    return {
      artWidth: targetW,
      artHeight: targetH,
      nativeWidth: nw,
      nativeHeight: nh,
      reason: `رفع دقة اللوحة إلى ${targetW}×${targetH} لمطابقة نسبة ${nw}×${nh} وتفادي تكبير خلايا النص (max 8px).`,
    };
  }

  return {
    artWidth: fallbackW,
    artHeight: fallbackH,
    nativeWidth,
    nativeHeight,
    reason: `الدقة الافتراضية السريعة ${fallbackW}×${fallbackH}.`,
  };
}

/**
 * Ensures muxed WebCodecs chunk timestamps remain strictly monotonic even when
 * falling back to Main/High H.264 profiles that may reorder frames (B-frames).
 */
export function normalizeMonotonicTimestampUs(
  chunkTsUs: number | undefined | null,
  fallbackTsUs: number,
  prevTsUs: number | null,
  hasBFrames: boolean
): number {
  const base =
    !hasBFrames && typeof chunkTsUs === 'number' && Number.isFinite(chunkTsUs) && chunkTsUs >= 0
      ? Math.round(chunkTsUs)
      : Math.round(fallbackTsUs);

  if (prevTsUs === null) return Math.max(0, base);
  if (base <= prevTsUs) return prevTsUs + 1;
  return base;
}

/**
 * Parses raw Python/Worker/WebCodecs errors into structured Arabic root-cause guidance.
 */
export function diagnosePythonError(
  rawError: string,
  context?: { filename?: string; stage?: string }
): StructuredErrorDiagnosis {
  const raw = String(rawError || '').trim() || 'حدث خطأ غير معروف';

  // Extract file + line from Python traceback
  let filename: string | null = context?.filename ?? null;
  let line: number | null = null;
  const tbMatches = Array.from(raw.matchAll(/File "([^"]+)", line (\d+)/g));
  if (tbMatches.length > 0) {
    // Prefer the user script frame over <exec>/internal helper frames
    const preferred =
      [...tbMatches]
        .reverse()
        .find((m) => !m[1].includes('pyodide') && !m[1].includes('<exec>')) ??
      tbMatches[tbMatches.length - 1];
    filename = preferred[1];
    line = Number(preferred[2]);
  }

  // Missing module: distinguish known Pyodide/PyPI packages from local companion .py files (e.g. rose.py)
  const modMatch = raw.match(/ModuleNotFoundError:\s*No module named ['"]([^'"]+)['"]/i);
  if (modMatch) {
    const missingModule = modMatch[1];
    const rootMod = missingModule.split('.')[0];
    const KNOWN_PYODIDE_PACKAGES = new Set([
      'imageio',
      'scipy',
      'matplotlib',
      'pandas',
      'sympy',
      'sklearn',
      'cv2',
      'skimage',
      'networkx',
      'pytz',
      'lxml',
      'bs4',
      'requests',
      'yaml',
      'numba',
      'pillow',
      'PIL',
      'numpy',
    ]);
    const isLocalModule = !KNOWN_PYODIDE_PACKAGES.has(rootMod);
    return {
      category: 'module_missing',
      title: isLocalModule
        ? `ملف مرافق مفقود: ${rootMod}.py`
        : `مكتبة مفقودة: ${missingModule}`,
      cause: isLocalModule
        ? `السكربت يستورد الوحدة المحلية «${missingModule}» وهي غير مرفقة داخل بيئة التشغيل (غالباً ملف ${rootMod}.py بجانب السكربت الرئيسي).`
        : `السكربت يستورد المكتبة «${missingModule}» وهي غير مثبّتة داخل بيئة بايثون الحالية.`,
      suggestion: isLocalModule
        ? `اضغط «إرفاق ${rootMod}.py» لرفع الملف المرافق وسيُعاد تشغيل المشهد تلقائياً، أو استورد الملفين معاً من «فتح ملف .py».`
        : 'تأكد من الاتصال بالإنترنت لإعادة تحميل المكتبة تلقائياً من Pyodide أو اضغط «إعادة المحاولة».',
      line,
      filename,
      missingModule,
      isLocalModule,
      raw,
    };
  }

  // NumPy broadcasting error
  if (/operands could not be broadcast together with shapes/i.test(raw)) {
    const shapeMatch = raw.match(/shapes\s*(\([^)]+\))\s*(\([^)]+\))/i);
    const shapesText = shapeMatch ? `${shapeMatch[1]} مع ${shapeMatch[2]}` : '';
    return {
      category: 'shape_broadcast',
      title: 'عدم تطابق أبعاد مصفوفة NumPy',
      cause: `حاول الكود دمج أو ضرب مصفوفتين بأبعاد غير متوافقة${shapesText ? ` (${shapesText})` : ''}.`,
      suggestion: 'إذا كانت إحداهما قناعاً ثنائي الأبعاد (H,W) والأخرى لوناً ثلاثي الأبعاد (H,W,3)، أضف [..., None] للقناع.',
      line,
      filename,
      missingModule: null,
      raw,
    };
  }

  // Syntax / Indentation errors
  if (/SyntaxError|IndentationError|TabError/i.test(raw)) {
    const synLineMatch = raw.match(/line\s+(\d+)/i);
    return {
      category: 'syntax',
      title: 'خطأ في صياغة كود بايثون',
      cause: 'يحتوي الكود على خطأ نحوي أو عدم توازن في المسافات البادئة (Indentation).',
      suggestion: 'راجع السطر الموضّح وما قبله مباشرة وتأكد من إغلاق الأقواس وعلامات التنصيص.',
      line: line ?? (synLineMatch ? Number(synLineMatch[1]) : null),
      filename,
      missingModule: null,
      raw,
    };
  }

  // NameError
  const nameMatch = raw.match(/NameError:\s*name ['"]([^'"]+)['"] is not defined/i);
  if (nameMatch) {
    return {
      category: 'name_error',
      title: `اسم غير معرّف: ${nameMatch[1]}`,
      cause: `تم استخدام المتغيّر أو الدالة «${nameMatch[1]}» قبل تعريفها.`,
      suggestion: 'تأكد من تهجئة الاسم أو إضافة الاستيراد/التعريف المفقود أعلى الملف.',
      line,
      filename,
      missingModule: null,
      raw,
    };
  }

  // TypeError
  if (/TypeError:/i.test(raw)) {
    const int64Cast = /int64.*int32/i.test(raw);
    return {
      category: 'type_error',
      title: int64Cast ? 'عدم توافق نوع int64 داخل المتصفح' : 'خطأ في نوع البيانات (TypeError)',
      cause: int64Cast
        ? 'بيئة WebAssembly تعمل بمعمارية 32-بت، مما يرفض تحويل np.int64 إلى فهرس مصفوفة int32.'
        : 'تم تمرير قيمة بنوع بيانات غير متوافق لدالة أو عملية حسابية.',
      suggestion: int64Cast
        ? 'استخدم np.intp بدلاً من np.int64 للفهارس.'
        : 'راجع القيم والمعاملات الممررة في السطر الموضّح.',
      line,
      filename,
      missingModule: null,
      raw,
    };
  }

  // MemoryError / OOM
  if (/MemoryError|out of memory|RangeError:\s*Array buffer allocation failed/i.test(raw)) {
    return {
      category: 'memory',
      title: 'نفاد الذاكرة أثناء المعالجة',
      cause: 'استهلك المشهد ذاكرة أكبر من المتاح في متصفح الجهاز عند الدقة الحالية.',
      suggestion: 'جرّب خفض الدقة أو إغلاق علامات التبويب الأخرى ثم أعد تشغيل المشهد.',
      line,
      filename,
      missingModule: null,
      raw,
    };
  }

  // Video codec / export errors
  if (/NO_WEBCODECS_H264|VideoEncoder|EncodingError|MediaRecorder/i.test(raw)) {
    return {
      category: 'video_codec',
      title: 'تعذّر ترميز الفيديو',
      cause: 'لم يقبل المتصفح إعدادات ترميز H.264 أو حدث خطأ في مسار التسجيل.',
      suggestion: 'جرّب خفض الدقة أو معدل الإطارات إلى 30fps أو استخدم متصفح Chrome حديثاً.',
      line: null,
      filename,
      missingModule: null,
      raw,
    };
  }

  // Worker / network errors
  if (/Failed to fetch|NetworkError|importScripts|تعذّر بدء تشغيل محرّك/i.test(raw)) {
    return {
      category: 'worker',
      title: 'تعذّر تحميل محرّك بايثون',
      cause: 'فشل تحميل ملفات بيئة Pyodide أو الخطوط من الشبكة أو الذاكرة المحلية.',
      suggestion: 'تحقق من اتصال الإنترنت ثم أعد تحميل الصفحة أو اضغط «إعادة المحاولة».',
      line: null,
      filename,
      missingModule: null,
      raw,
    };
  }

  return {
    category: 'runtime_python',
    title: 'خطأ أثناء تشغيل الكود',
    cause: raw.split('\n').filter(Boolean).slice(-1)[0]?.slice(0, 180) || raw,
    suggestion: 'افتح تفاصيل الخطأ الكاملة لمراجعة السطر المسبب أو افحص لوحة «التشخيص».',
    line,
    filename,
    missingModule: null,
    raw,
  };
}

/**
 * Samples an RGBA buffer quickly (strided sampling) to detect blank/all-black/dim frames
 * without slowing down rendering.
 */
export function analyzeFrameHealth(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
  showCode = true
): FrameHealthMetrics {
  const totalPixels = Math.max(0, width * height);
  if (totalPixels === 0 || rgba.length < totalPixels * 4) {
    return {
      nonBlackRatio: 0,
      avgLuminance: 0,
      artCoverage: 0,
      isAllBlack: true,
      status: 'empty',
    };
  }

  const artLimitY = showCode ? Math.max(1, Math.round(height * 0.65)) : height;
  const stepX = Math.max(1, Math.floor(width / 48));
  const stepY = Math.max(1, Math.floor(height / 48));

  let samples = 0;
  let nonBlack = 0;
  let lumSum = 0;
  let artSamples = 0;
  let artNonBlack = 0;

  for (let y = 0; y < height; y += stepY) {
    const rowOff = y * width * 4;
    const inArt = y < artLimitY;
    for (let x = 0; x < width; x += stepX) {
      const i = rowOff + x * 4;
      const r = rgba[i] ?? 0;
      const g = rgba[i + 1] ?? 0;
      const b = rgba[i + 2] ?? 0;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      samples++;
      lumSum += lum;
      const lit = r > 12 || g > 12 || b > 12;
      if (lit) nonBlack++;
      if (inArt) {
        artSamples++;
        if (lit) artNonBlack++;
      }
    }
  }

  const nonBlackRatio = samples > 0 ? nonBlack / samples : 0;
  const avgLuminance = samples > 0 ? lumSum / samples : 0;
  const artCoverage = artSamples > 0 ? artNonBlack / artSamples : 0;
  const isAllBlack = nonBlackRatio < 0.005;

  let status: FrameHealthMetrics['status'] = 'ok';
  if (isAllBlack) {
    status = 'blank';
  } else if (artCoverage < 0.025 && avgLuminance < 8) {
    status = 'dark';
  }

  return {
    nonBlackRatio,
    avgLuminance,
    artCoverage,
    isAllBlack,
    status,
  };
}

// ---------------------------------------------------------------------------
// Reactive diagnostics store (rolling 40-entry log, zero React dependency)
// ---------------------------------------------------------------------------

const MAX_EVENTS = 40;
let nextEventId = 1;
const renderTimesMs: number[] = [];

const hasWebCodecs =
  typeof window !== 'undefined' &&
  typeof (window as unknown as { VideoEncoder?: unknown }).VideoEncoder === 'function' &&
  typeof (window as unknown as { VideoFrame?: unknown }).VideoFrame === 'function';

const hasMediaRecorder = typeof MediaRecorder !== 'undefined';

let snapshot: DiagnosticsSnapshot = {
  pyodide: {
    version: '0.27.5',
    stage: 'idle',
    bootMs: null,
    initMs: null,
    cacheStatus: 'unknown',
    loadedPackages: [],
    autoInstalledPackages: [],
    missingPackages: [],
  },
  script: {
    filename: '',
    executionMode: 'unknown',
    painterLayout: 'unknown',
    scriptLines: 0,
    artWidth: 420,
    artHeight: 560,
    artReason: '',
    charSizeUsed: null,
    detectedImports: [],
  },
  render: {
    currentTime: 0,
    lastRenderMs: null,
    avgRenderMs: null,
    effectiveFps: null,
    framesRendered: 0,
    cacheHits: 0,
    cacheMisses: 0,
    droppedFrames: 0,
    frameHealth: null,
    lastError: null,
  },
  video: {
    webCodecsSupported: hasWebCodecs,
    mediaRecorderSupported: hasMediaRecorder,
    selectedCodec: null,
    hardwareAcceleration: null,
    latencyMode: null,
    exportBackend: 'none',
    fallbackReason: null,
    lastBlobBytes: null,
    lastExportError: null,
    readyState: null,
    videoWidth: null,
    videoHeight: null,
    duration: null,
    paused: null,
    errorCode: null,
    errorMessage: null,
  },
  events: [],
};

type DiagnosticsListener = (next: DiagnosticsSnapshot) => void;
const listeners = new Set<DiagnosticsListener>();
let emitScheduled = false;

function emit() {
  if (emitScheduled) return;
  emitScheduled = true;
  const run = () => {
    emitScheduled = false;
    listeners.forEach((cb) => cb(snapshot));
  };
  if (typeof queueMicrotask === 'function') {
    queueMicrotask(run);
  } else {
    Promise.resolve().then(run);
  }
}

export function getDiagnosticsSnapshot(): DiagnosticsSnapshot {
  return snapshot;
}

export function subscribeDiagnostics(listener: DiagnosticsListener): () => void {
  listeners.add(listener);
  listener(snapshot);
  return () => {
    listeners.delete(listener);
  };
}

export function updateDiagnostics(patch: {
  pyodide?: Partial<DiagnosticsSnapshot['pyodide']>;
  script?: Partial<DiagnosticsSnapshot['script']>;
  render?: Partial<DiagnosticsSnapshot['render']>;
  video?: Partial<DiagnosticsSnapshot['video']>;
}): void {
  snapshot = {
    ...snapshot,
    pyodide: patch.pyodide ? { ...snapshot.pyodide, ...patch.pyodide } : snapshot.pyodide,
    script: patch.script ? { ...snapshot.script, ...patch.script } : snapshot.script,
    render: patch.render ? { ...snapshot.render, ...patch.render } : snapshot.render,
    video: patch.video ? { ...snapshot.video, ...patch.video } : snapshot.video,
  };
  emit();
}

export function recordFrameRenderTiming(renderMs: number): void {
  if (!Number.isFinite(renderMs) || renderMs < 0) return;
  renderTimesMs.push(renderMs);
  if (renderTimesMs.length > 24) renderTimesMs.shift();
  const avg = renderTimesMs.reduce((a, b) => a + b, 0) / renderTimesMs.length;
  updateDiagnostics({
    render: {
      lastRenderMs: Math.round(renderMs),
      avgRenderMs: Math.round(avg),
      effectiveFps: avg > 0 ? Number((1000 / avg).toFixed(1)) : null,
      framesRendered: snapshot.render.framesRendered + 1,
    },
  });
}

export function resetFrameRenderStats(): void {
  renderTimesMs.length = 0;
  updateDiagnostics({
    render: {
      lastRenderMs: null,
      avgRenderMs: null,
      effectiveFps: null,
      framesRendered: 0,
      cacheHits: 0,
      cacheMisses: 0,
      droppedFrames: 0,
      frameHealth: null,
      lastError: null,
    },
  });
}

export function pushDiagnosticEvent(
  severity: DiagnosticSeverity,
  source: DiagnosticEvent['source'],
  message: string,
  detail?: string
): void {
  const now = Date.now();
  const prev = snapshot.events[0];
  if (
    prev &&
    now - prev.ts < 500 &&
    prev.severity === severity &&
    prev.source === source &&
    prev.message === message &&
    prev.detail === detail
  ) {
    return;
  }
  const entry: DiagnosticEvent = {
    id: nextEventId++,
    ts: now,
    severity,
    source,
    message,
    detail,
  };
  const nextEvents = [entry, ...snapshot.events].slice(0, MAX_EVENTS);
  snapshot = { ...snapshot, events: nextEvents };
  emit();
}

export function clearDiagnosticEvents(): void {
  snapshot = { ...snapshot, events: [] };
  emit();
}

export function formatDiagnosticsReport(snap: DiagnosticsSnapshot = snapshot): string {
  const lines = [
    '=== Athar Studio Diagnostics ===',
    `Time: ${new Date().toISOString()}`,
    `Pyodide: v${snap.pyodide.version} | stage=${snap.pyodide.stage} | cache=${snap.pyodide.cacheStatus} | bootMs=${snap.pyodide.bootMs ?? '-'} | initMs=${snap.pyodide.initMs ?? '-'}`,
    `Packages loaded: ${snap.pyodide.loadedPackages.join(', ') || 'none'}`,
    `Packages auto-installed: ${snap.pyodide.autoInstalledPackages.join(', ') || 'none'}`,
    `Packages missing: ${snap.pyodide.missingPackages.join(', ') || 'none'}`,
    `Script: ${snap.script.filename} | mode=${snap.script.executionMode} | layout=${snap.script.painterLayout} | lines=${snap.script.scriptLines} | art=${snap.script.artWidth}x${snap.script.artHeight} | charSize=${snap.script.charSizeUsed ?? '-'}`,
    `Imports: ${snap.script.detectedImports.join(', ') || 'none'}`,
    `Render: t=${snap.render.currentTime.toFixed(2)}s | last=${snap.render.lastRenderMs ?? '-'}ms | avg=${snap.render.avgRenderMs ?? '-'}ms | effFps=${snap.render.effectiveFps ?? '-'} | frames=${snap.render.framesRendered} | hits=${snap.render.cacheHits} | misses=${snap.render.cacheMisses} | dropped=${snap.render.droppedFrames}`,
    `Frame health: ${snap.render.frameHealth ? `${snap.render.frameHealth.status} (nonBlack=${(snap.render.frameHealth.nonBlackRatio * 100).toFixed(1)}%, lum=${snap.render.frameHealth.avgLuminance.toFixed(1)}, artCov=${(snap.render.frameHealth.artCoverage * 100).toFixed(1)}%)` : '-'}`,
    `Last error: ${snap.render.lastError ? `${snap.render.lastError.category} | ${snap.render.lastError.title} | line=${snap.render.lastError.line ?? '-'} | ${snap.render.lastError.raw}` : 'none'}`,
    `Video: webCodecs=${snap.video.webCodecsSupported} | mediaRecorder=${snap.video.mediaRecorderSupported} | backend=${snap.video.exportBackend} | codec=${snap.video.selectedCodec ?? '-'} | accel=${snap.video.hardwareAcceleration ?? '-'} | latency=${snap.video.latencyMode ?? '-'}`,
    `Fallback reason: ${snap.video.fallbackReason ?? 'none'} | lastBlobBytes=${snap.video.lastBlobBytes ?? '-'} | lastExportError=${snap.video.lastExportError ?? 'none'}`,
    `Video element: readyState=${snap.video.readyState ?? '-'} | size=${snap.video.videoWidth ?? '-'}x${snap.video.videoHeight ?? '-'} | dur=${snap.video.duration ?? '-'} | paused=${snap.video.paused ?? '-'} | err=${snap.video.errorCode ?? '-'}:${snap.video.errorMessage ?? '-'}`,
    'Recent events:',
    ...snap.events.slice(0, 15).map((e) => `  [${new Date(e.ts).toISOString().slice(11, 23)}] [${e.severity}] [${e.source}] ${e.message}${e.detail ? ` :: ${e.detail}` : ''}`),
  ];
  return lines.join('\n');
}
