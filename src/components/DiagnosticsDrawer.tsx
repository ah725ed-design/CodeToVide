import { AlertTriangle, Check, Copy, Trash2, X } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  clearDiagnosticEvents,
  formatDiagnosticsReport,
  getDiagnosticsSnapshot,
  subscribeDiagnostics,
  type DiagnosticsSnapshot,
} from '../engine/diagnostics';

interface DiagnosticsDrawerProps {
  isOpen: boolean;
  onClose: () => void;
}

function MetricRow({ label, value, tone = 'default' }: { label: string; value: string; tone?: 'default' | 'ok' | 'warn' | 'error' }) {
  const toneClass =
    tone === 'ok'
      ? 'text-[#7fd3a6]'
      : tone === 'warn'
        ? 'text-[#f0c674]'
        : tone === 'error'
          ? 'text-[#f29aa7]'
          : 'text-[#e4e3df]';
  return (
    <div className="flex items-start justify-between gap-3 py-1.5 border-b border-[#191c22] last:border-b-0 text-[11px]">
      <span className="text-[#989ca6] shrink-0">{label}</span>
      <span className={`font-mono tabular-nums text-left break-all ${toneClass}`} dir="ltr">
        {value}
      </span>
    </div>
  );
}

export function DiagnosticsDrawer({ isOpen, onClose }: DiagnosticsDrawerProps) {
  const [snap, setSnap] = useState<DiagnosticsSnapshot>(() => getDiagnosticsSnapshot());
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    return subscribeDiagnostics(setSnap);
  }, [isOpen]);

  if (!isOpen) return null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(formatDiagnosticsReport(snap));
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const health = snap.render.frameHealth;
  const healthLabel = !health
    ? '—'
    : health.status === 'ok'
      ? `سليم (${(health.nonBlackRatio * 100).toFixed(1)}% · lum ${health.avgLuminance.toFixed(0)})`
      : health.status === 'blank'
        ? 'إطار فارغ / أسود بالكامل'
        : health.status === 'dark'
          ? `داكن جداً (${(health.artCoverage * 100).toFixed(1)}%)`
          : 'فارغ';

  const healthTone = !health
    ? 'default'
    : health.status === 'ok'
      ? 'ok'
      : health.status === 'dark'
        ? 'warn'
        : 'error';

  return (
    <div className="fixed inset-0 z-50 flex justify-start bg-black/60" onClick={onClose}>
      <aside
        className="w-full max-w-[400px] h-full bg-[#111317] border-l border-[#232730] flex flex-col shadow-2xl"
        onClick={(e) => e.stopPropagation()}
        aria-label="لوحة تشخيص النظام"
      >
        <div className="h-14 px-4 border-b border-[#232730] flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <h2 className="text-sm font-semibold text-[#f3f2ee] truncate">التشخيص وقيم الفحص</h2>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={handleCopy}
              className="h-8 px-2.5 inline-flex items-center gap-1.5 rounded-md bg-[#181b21] hover:bg-[#232730] border border-[#2a2f3a] text-[11px] text-[#e4e3df] transition-colors cursor-pointer"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-[#7fd3a6]" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'تم النسخ' : 'نسخ التقرير'}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="إغلاق لوحة التشخيص"
              className="w-8 h-8 rounded-md text-[#989ca6] hover:text-[#f3f2ee] hover:bg-[#181b21] flex items-center justify-center transition-colors cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {/* Active Error Summary */}
          {snap.render.lastError && (
            <section className="rounded-lg bg-[#211316] border border-[#4a262c] p-3 space-y-1.5">
              <div className="flex items-center gap-2 text-xs font-medium text-[#f29aa7]">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>{snap.render.lastError.title}</span>
              </div>
              <p className="text-[11px] text-[#f2c9cf] leading-relaxed">{snap.render.lastError.cause}</p>
              <p className="text-[11px] text-[#d6d7dc] leading-relaxed">
                الحل المقترح: {snap.render.lastError.suggestion}
              </p>
              {snap.render.lastError.line !== null && (
                <p className="text-[11px] font-mono text-[#f0c674]" dir="ltr">
                  {snap.render.lastError.filename || snap.script.filename}:{snap.render.lastError.line}
                </p>
              )}
            </section>
          )}

          {/* Pyodide & Packages */}
          <section className="rounded-lg bg-[#090a0c] border border-[#232730] p-3">
            <h3 className="text-xs font-medium text-[#f3f2ee] mb-2">بيئة بايثون والمكتبات</h3>
            <MetricRow label="الإصدار والحالة" value={`Pyodide ${snap.pyodide.version} · ${snap.pyodide.stage}`} tone={snap.pyodide.stage === 'error' ? 'error' : snap.pyodide.stage === 'ready' ? 'ok' : 'default'} />
            <MetricRow label="الذاكرة المؤقتة" value={snap.pyodide.cacheStatus === 'warm' ? 'warm (محلي)' : snap.pyodide.cacheStatus === 'cold' ? 'cold (أول تحميل)' : '—'} />
            <MetricRow label="زمن التشغيل / التهيئة" value={`${snap.pyodide.bootMs ?? '—'}ms / ${snap.pyodide.initMs ?? '—'}ms`} />
            <MetricRow label="المكتبات المحمّلة" value={snap.pyodide.loadedPackages.join(', ') || '—'} />
            <MetricRow label="تثبيت تلقائي إضافي" value={snap.pyodide.autoInstalledPackages.join(', ') || 'لا يوجد'} tone={snap.pyodide.autoInstalledPackages.length > 0 ? 'ok' : 'default'} />
            {snap.pyodide.missingPackages.length > 0 && (
              <MetricRow label="مكتبات تعذّر تحميلها" value={snap.pyodide.missingPackages.join(' | ')} tone="warn" />
            )}
          </section>

          {/* Script & Resolution */}
          <section className="rounded-lg bg-[#090a0c] border border-[#232730] p-3">
            <h3 className="text-xs font-medium text-[#f3f2ee] mb-2">السكربت ودقة الرسم</h3>
            <MetricRow label="الملف" value={snap.script.filename || '—'} />
            <MetricRow label="نمط التنفيذ" value={`${snap.script.executionMode} · ${snap.script.painterLayout}`} tone={snap.script.painterLayout === 'static-fallback' ? 'warn' : 'default'} />
            <MetricRow label="عدد الأسطر" value={String(snap.script.scriptLines || 0)} />
            <MetricRow label="أبعاد لوحة الرسم" value={`${snap.script.artWidth}×${snap.script.artHeight}`} />
            <MetricRow label="حجم خلية النص" value={snap.script.charSizeUsed ? `${snap.script.charSizeUsed}px` : '—'} />
            <MetricRow label="الاستيرادات المكتشفة" value={snap.script.detectedImports.join(', ') || 'stdlib فقط'} />
            {snap.script.artReason && (
              <p className="mt-2 pt-2 border-t border-[#191c22] text-[11px] text-[#989ca6] leading-relaxed">
                {snap.script.artReason}
              </p>
            )}
          </section>

          {/* Render Performance */}
          <section className="rounded-lg bg-[#090a0c] border border-[#232730] p-3">
            <h3 className="text-xs font-medium text-[#f3f2ee] mb-2">الأداء وجودة الإطار</h3>
            <MetricRow label="الموضع الزمني" value={`${snap.render.currentTime.toFixed(2)}s`} />
            <MetricRow label="آخر إطار / المتوسط" value={`${snap.render.lastRenderMs ?? '—'}ms / ${snap.render.avgRenderMs ?? '—'}ms`} />
            <MetricRow label="معدل الرسم الفعلي" value={snap.render.effectiveFps !== null ? `${snap.render.effectiveFps} fps` : '—'} tone={snap.render.effectiveFps !== null && snap.render.effectiveFps < 10 ? 'warn' : 'default'} />
            <MetricRow label="إطارات مرسومة" value={String(snap.render.framesRendered)} />
            <MetricRow label="Cache Hits / Misses" value={`${snap.render.cacheHits} / ${snap.render.cacheMisses}`} />
            <MetricRow label="صحة الإطار" value={healthLabel} tone={healthTone} />
          </section>

          {/* Video & Export */}
          <section className="rounded-lg bg-[#090a0c] border border-[#232730] p-3">
            <h3 className="text-xs font-medium text-[#f3f2ee] mb-2">الفيديو والتصدير</h3>
            <MetricRow label="دعم WebCodecs" value={snap.video.webCodecsSupported ? 'متاح' : 'غير متاح'} tone={snap.video.webCodecsSupported ? 'ok' : 'warn'} />
            <MetricRow label="دعم MediaRecorder" value={snap.video.mediaRecorderSupported ? 'متاح' : 'غير متاح'} />
            <MetricRow label="المسار النشط" value={snap.video.exportBackend} />
            <MetricRow label="الترميز المختار" value={snap.video.selectedCodec || '—'} />
            <MetricRow label="التسريع / الكمون" value={`${snap.video.hardwareAcceleration || '—'} · ${snap.video.latencyMode || '—'}`} />
            {snap.video.fallbackReason && (
              <MetricRow label="سبب المسار البديل" value={snap.video.fallbackReason} tone="warn" />
            )}
            <MetricRow label="حجم آخر ملف" value={snap.video.lastBlobBytes !== null ? `${(snap.video.lastBlobBytes / (1024 * 1024)).toFixed(2)} MB` : '—'} />
            <MetricRow label="حالة مشغل video" value={`readyState=${snap.video.readyState ?? '—'} · ${snap.video.videoWidth ?? '—'}×${snap.video.videoHeight ?? '—'}`} />
            {snap.video.duration !== null && (
              <MetricRow label="مدة الفيديو الفعلي" value={`${snap.video.duration.toFixed(2)}s · paused=${String(snap.video.paused)}`} />
            )}
            {snap.video.errorMessage && (
              <MetricRow label="خطأ التشغيل" value={`${snap.video.errorCode ?? ''}: ${snap.video.errorMessage}`} tone="error" />
            )}
          </section>

          {/* Rolling Event Log */}
          <section className="rounded-lg bg-[#090a0c] border border-[#232730] p-3">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-xs font-medium text-[#f3f2ee]">سجل الأحداث ({snap.events.length})</h3>
              {snap.events.length > 0 && (
                <button
                  type="button"
                  onClick={clearDiagnosticEvents}
                  className="inline-flex items-center gap-1 text-[11px] text-[#989ca6] hover:text-[#f3f2ee] cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                  مسح
                </button>
              )}
            </div>
            {snap.events.length === 0 ? (
              <p className="text-[11px] text-[#6d727e]">لا توجد أحداث مسجّلة حتى الآن.</p>
            ) : (
              <div className="space-y-1.5 max-h-56 overflow-y-auto" dir="ltr">
                {snap.events.map((ev) => (
                  <div
                    key={ev.id}
                    className={`rounded border px-2 py-1.5 text-[10.5px] font-mono leading-snug ${
                      ev.severity === 'error'
                        ? 'border-[#4a262c] bg-[#211316]/60 text-[#f2c9cf]'
                        : ev.severity === 'warning'
                          ? 'border-[#4e3f20] bg-[#221b0f]/60 text-[#f0d8a0]'
                          : 'border-[#1d2129] bg-[#111317] text-[#c8cad0]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 opacity-75">
                      <span>[{ev.source}]</span>
                      <span>{new Date(ev.ts).toISOString().slice(11, 23)}</span>
                    </div>
                    <div className="mt-0.5 text-left" dir="auto">{ev.message}</div>
                    {ev.detail && <div className="mt-0.5 opacity-70 break-all">{ev.detail}</div>}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </aside>
    </div>
  );
}
