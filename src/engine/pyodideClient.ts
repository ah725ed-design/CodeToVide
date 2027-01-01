import {
  diagnosePythonError,
  pushDiagnosticEvent,
  recordFrameRenderTiming,
  updateDiagnostics,
} from './diagnostics';

export type PyodideStage =
  | 'idle'
  | 'loading-runtime'
  | 'loading-packages'
  | 'loading-fonts'
  | 'bootstrapping'
  | 'building-scene'
  | 'ready'
  | 'rendering'
  | 'error';

export interface PyodideProgress {
  stage: PyodideStage;
  message: string;
  percent: number;
}

export interface RenderedPyFrame {
  t: number;
  width: number;
  height: number;
  renderMs?: number;
  rgba: Uint8ClampedArray;
}

export interface ScriptInitInfo {
  mode: string;
  username: string;
  skipped?: boolean;
  painterLayout?: string;
  charSizeUsed?: number;
  scriptLines?: number;
  initMs?: number;
  bootMs?: number | null;
  cacheStatus?: 'unknown' | 'warm' | 'cold';
  pyodideVersion?: string;
  loadedPackages?: string[];
  autoInstalledPackages?: string[];
  missingPackages?: string[];
  artWidth?: number;
  artHeight?: number;
  fps?: number;
  totalFrames?: number;
  duration?: number;
  width?: number;
  height?: number;
  pygameBackend?: string;
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

type ProgressListener = (progress: PyodideProgress) => void;

class PyodideWorkerClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private progressListeners = new Set<ProgressListener>();
  private activeScriptKey: string | null = null;
  private lastScriptInfo: ScriptInitInfo | null = null;
  private lastProgress: PyodideProgress = {
    stage: 'idle',
    message: '',
    percent: 0,
  };

  computeScriptKey(code: string, filename: string, artWidth = 420, artHeight = 560): string {
    return `${filename}:${artWidth}x${artHeight}:${code.length}:${code.slice(0, 64)}:${code.slice(-64)}`;
  }

  isScriptLoaded(code: string, filename: string, artWidth = 420, artHeight = 560): boolean {
    return this.activeScriptKey !== null && this.activeScriptKey === this.computeScriptKey(code, filename, artWidth, artHeight);
  }

  getLastScriptInfo(): ScriptInitInfo | null {
    return this.lastScriptInfo;
  }

  invalidateScriptCache(): void {
    this.activeScriptKey = null;
    this.lastScriptInfo = null;
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(`${import.meta.env.BASE_URL}pyodide-worker.js?v=29`);
    worker.onmessage = (event: MessageEvent) => {
      const msg = event.data || {};
      if (msg.type === 'progress') {
        const next: PyodideProgress = {
          stage: msg.stage as PyodideStage,
          message: String(msg.message || ''),
          percent: Number(msg.percent || 0),
        };
        this.lastProgress = next;
        updateDiagnostics({ pyodide: { stage: next.stage } });
        this.progressListeners.forEach((cb) => cb(next));
        return;
      }

      if (msg.type === 'preloaded') {
        if (msg.diagnostics) {
          updateDiagnostics({
            pyodide: {
              version: String(msg.diagnostics.pyodideVersion || '0.27.5'),
              bootMs: typeof msg.diagnostics.bootMs === 'number' ? msg.diagnostics.bootMs : null,
              cacheStatus: msg.diagnostics.cacheStatus || 'unknown',
              loadedPackages: Array.isArray(msg.diagnostics.loadedPackages)
                ? msg.diagnostics.loadedPackages
                : [],
              stage: 'ready',
            },
          });
          pushDiagnosticEvent(
            'info',
            'pyodide',
            `تم تجهيز Pyodide (${msg.diagnostics.cacheStatus || 'unknown'})`,
            `${msg.diagnostics.bootMs ?? '-'}ms`
          );
        }
        const req = this.pending.get(msg.id);
        if (req) {
          this.pending.delete(msg.id);
          req.resolve(true);
        }
        return;
      }

      if (msg.type === 'module-registered') {
        const req = this.pending.get(msg.id);
        if (req) {
          this.pending.delete(msg.id);
          req.resolve(msg.info);
        }
        return;
      }

      if (msg.type === 'script-ready') {
        const info = (msg.info || {}) as ScriptInitInfo;
        updateDiagnostics({
          pyodide: {
            version: info.pyodideVersion || '0.27.5',
            bootMs: info.bootMs ?? null,
            initMs: typeof info.initMs === 'number' ? info.initMs : undefined,
            cacheStatus: info.cacheStatus || 'unknown',
            loadedPackages: info.loadedPackages ?? [],
            autoInstalledPackages: info.autoInstalledPackages ?? [],
            missingPackages: info.missingPackages ?? [],
            stage: 'ready',
          },
          script: info.skipped
            ? undefined
            : {
                executionMode: info.mode || 'unknown',
                painterLayout: info.painterLayout || 'unknown',
                scriptLines: info.scriptLines ?? 0,
                charSizeUsed: info.charSizeUsed ? info.charSizeUsed : null,
              },
        });
        if (!info.skipped) {
          this.lastScriptInfo = info;
          pushDiagnosticEvent(
            info.missingPackages && info.missingPackages.length > 0 ? 'warning' : 'info',
            'pyodide',
            `جاهز: ${info.mode || 'painter'} (${info.painterLayout || 'unknown'})`,
            `${info.initMs ?? '-'}ms · auto=${(info.autoInstalledPackages || []).join(',') || 'none'}`
          );
        }
        const req = this.pending.get(msg.id);
        if (req) {
          this.pending.delete(msg.id);
          req.resolve(info);
        }
        return;
      }

      if (msg.type === 'frame') {
        const renderMs = typeof msg.renderMs === 'number' ? msg.renderMs : undefined;
        if (renderMs !== undefined) {
          recordFrameRenderTiming(renderMs);
        }
        const req = this.pending.get(msg.id);
        if (req) {
          this.pending.delete(msg.id);
          req.resolve({
            t: Number(msg.t),
            width: Number(msg.width),
            height: Number(msg.height),
            renderMs,
            rgba: new Uint8ClampedArray(msg.rgba as ArrayBuffer),
          } satisfies RenderedPyFrame);
        }
        return;
      }

      if (msg.type === 'error') {
        const rawErr = String(msg.error || 'حدث خطأ أثناء تشغيل بيئة بايثون');
        const err = new Error(rawErr);
        const diagnosis = diagnosePythonError(rawErr, {
          filename: msg.filename || undefined,
          stage: msg.stage || undefined,
        });
        updateDiagnostics({
          pyodide: { stage: 'error' },
          render: { lastError: diagnosis },
        });
        pushDiagnosticEvent('error', 'pyodide', diagnosis.title, diagnosis.cause);
        if (msg.id !== undefined) {
          const req = this.pending.get(msg.id);
          if (req) {
            this.pending.delete(msg.id);
            req.reject(err);
          }
        } else {
          this.lastProgress = {
            stage: 'error',
            message: err.message,
            percent: 0,
          };
          this.progressListeners.forEach((cb) => cb(this.lastProgress));
        }
      }
    };

    worker.onerror = (event) => {
      const rawErr = event.message || 'تعذّر بدء تشغيل محرّك بايثون في المتصفح';
      const err = new Error(rawErr);
      const diagnosis = diagnosePythonError(rawErr);
      updateDiagnostics({
        pyodide: { stage: 'error' },
        render: { lastError: diagnosis },
      });
      pushDiagnosticEvent('error', 'pyodide', diagnosis.title, diagnosis.cause);
      this.pending.forEach((req) => req.reject(err));
      this.pending.clear();
      this.lastProgress = { stage: 'error', message: err.message, percent: 0 };
      this.progressListeners.forEach((cb) => cb(this.lastProgress));
    };

    this.worker = worker;
    return worker;
  }

  onProgress(listener: ProgressListener): () => void {
    this.progressListeners.add(listener);
    if (this.lastProgress.stage !== 'idle') {
      listener(this.lastProgress);
    }
    return () => {
      this.progressListeners.delete(listener);
    };
  }

  getProgress(): PyodideProgress {
    return this.lastProgress;
  }

  private call<T>(payload: Record<string, unknown>): Promise<T> {
    const worker = this.ensureWorker();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
      });
      worker.postMessage({ ...payload, id });
    });
  }

  preload(): void {
    if (this.lastProgress.stage !== 'idle') return;
    const worker = this.ensureWorker();
    const id = this.nextId++;
    this.pending.set(id, {
      resolve: () => {},
      reject: () => {},
    });
    worker.postMessage({ type: 'preload', id });
  }

  async registerModule(filename: string, code: string): Promise<{
    filename: string;
    moduleName: string;
    helperModules: string[];
  }> {
    const info = await this.call<{
      filename: string;
      moduleName: string;
      helperModules: string[];
    }>({
      type: 'register-module',
      filename,
      code,
    });
    this.activeScriptKey = null;
    pushDiagnosticEvent('info', 'pyodide', `تم إرفاق الملف المرافق: ${info.filename}`, `sys.path += /workspace`);
    return info;
  }

  async initScript(params: {
    code: string;
    filename: string;
    artWidth?: number;
    artHeight?: number;
  }): Promise<ScriptInitInfo> {
    const artWidth = params.artWidth ?? 420;
    const artHeight = params.artHeight ?? 560;
    const key = this.computeScriptKey(params.code, params.filename, artWidth, artHeight);
    if (this.activeScriptKey === key) {
      return { mode: 'cached', username: '', skipped: true };
    }
    const info = await this.call<ScriptInitInfo>({
      type: 'init-script',
      code: params.code,
      filename: params.filename,
      artWidth,
      artHeight,
    });
    this.activeScriptKey = key;
    return info;
  }

  renderFrame(params: {
    t: number;
    duration: number;
    width: number;
    height: number;
    username: string;
    showCode: boolean;
    showGlow: boolean;
    code?: string;
    filename?: string;
    artWidth?: number;
    artHeight?: number;
  }): Promise<RenderedPyFrame> {
    return this.call<RenderedPyFrame>({
      type: 'render-frame',
      ...params,
    });
  }

  dispose(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.activeScriptKey = null;
    this.pending.forEach((req) => req.reject(new Error('تم إيقاف محرّك بايثون')));
    this.pending.clear();
  }
}

export const pyodideClient = new PyodideWorkerClient();

export function drawRgbaToCanvas(
  canvas: HTMLCanvasElement,
  frame: RenderedPyFrame
): void {
  if (canvas.width !== frame.width || canvas.height !== frame.height) {
    canvas.width = frame.width;
    canvas.height = frame.height;
  }
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return;
  const rgba = frame.rgba as Uint8ClampedArray<ArrayBuffer>;
  const imgData = new ImageData(rgba, frame.width, frame.height);
  ctx.putImageData(imgData, 0, 0);
}

export function drawBitmapToCanvas(
  canvas: HTMLCanvasElement,
  bitmap: ImageBitmap
): void {
  if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
  }
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) return;
  ctx.drawImage(bitmap, 0, 0);
}
